import copy
from typing import Optional

import numpy as np
import torch
from accelerate import dispatch_model
from accelerate.hooks import remove_hook_from_submodules
from torch.nn import CrossEntropyLoss
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast

from qmllm.models.base import BaseModel
from qmllm.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("qwen3_vl")
class Qwen3_VL(BaseModel):
    """MBQ-compatible Qwen3-VL adapter with QIG DeepStack calibration inputs."""

    def __init__(self, model, tokenizer, processor):
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.num_params = sum(p.numel() for p in model.parameters())
        self.device_map = getattr(model, "hf_device_map", {})

    def fetch_vit(self):
        return self.model.visual

    def fetch_llm(self):
        return self.model.language_model

    def _visual_token_ids(self):
        token_ids = []
        for name in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
            "vision_token_id",
        ):
            token_id = getattr(self.model.config, name, None)
            if token_id is not None:
                token_ids.append(token_id)
        return set(token_ids)

    def _lm_head_vocab_size(self):
        vocab_size = getattr(self.model.lm_head, "out_features", None)
        if vocab_size is not None:
            return vocab_size
        return getattr(getattr(self.model.config, "text_config", None), "vocab_size", None)

    def _mask_non_text_labels(self, labels, vocab_size=None):
        labels = labels.clone()
        for token_id in self._visual_token_ids():
            labels[labels == token_id] = -100
        invalid = (labels != -100) & (labels < 0)
        if vocab_size is not None:
            invalid = invalid | ((labels != -100) & (labels >= vocab_size))
        labels[invalid] = -100
        return labels

    def _flatten_batched_pixel_values(self, pixel_values, pixel_values_lens=None):
        if pixel_values is None or pixel_values_lens is None or pixel_values.ndim != 3:
            return pixel_values
        pixel_values_lens = pixel_values_lens.to(pixel_values.device)
        patch_indices = torch.arange(pixel_values.shape[1], device=pixel_values.device)
        return pixel_values[patch_indices.unsqueeze(0) < pixel_values_lens.unsqueeze(1)]

    def _loss(self, logits, labels):
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        vocab_size = shift_logits.shape[-1]
        shift_labels = self._mask_non_text_labels(shift_labels, vocab_size)
        shift_logits = shift_logits.view(-1, vocab_size)
        shift_labels = shift_labels.view(-1).to(shift_logits.device)
        if not torch.any(shift_labels != -100):
            return shift_logits.sum() * 0.0
        return CrossEntropyLoss()(shift_logits, shift_labels)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs,
    ):
        # QIG invokes the language model directly after its Catcher records the
        # first decoder input. Keep this branch separate from the MBQ-compatible
        # full-model path below.
        if inputs_embeds is not None and deepstack_visual_embeds is not None:
            text_device = self.model.language_model.embed_tokens.weight.device
            inputs_embeds = inputs_embeds.to(text_device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(text_device)
            if position_ids is not None:
                position_ids = position_ids.to(text_device)
            visual_pos_masks = visual_pos_masks.to(text_device)
            flattened_deepstack = [
                feature.to(text_device, inputs_embeds.dtype)[visual_pos_masks]
                for feature in deepstack_visual_embeds
            ]
            outputs = self.model.language_model(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=flattened_deepstack,
                use_cache=use_cache,
                **kwargs,
            )
        else:
            pixel_values = self._flatten_batched_pixel_values(
                pixel_values, kwargs.pop("pixel_values_lens", None)
            )
            model_device = next(self.model.parameters()).device
            outputs = self.model.model(
                input_ids=input_ids.to(model_device) if input_ids is not None else None,
                attention_mask=attention_mask.to(model_device) if attention_mask is not None else None,
                position_ids=position_ids.to(model_device) if position_ids is not None else None,
                inputs_embeds=inputs_embeds.to(model_device) if inputs_embeds is not None else None,
                pixel_values=pixel_values.to(model_device) if pixel_values is not None else None,
                image_grid_thw=image_grid_thw.to(model_device) if image_grid_thw is not None else None,
                use_cache=use_cache,
                return_dict=return_dict,
                **kwargs,
            )

        hidden_states = outputs[0]
        logits = self.model.lm_head(hidden_states.to(self.model.lm_head.weight.device)).float()
        loss = self._loss(logits, labels) if labels is not None else None

        if return_dict is False:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        return Qwen3VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            rope_deltas=getattr(outputs, "rope_deltas", None),
        )

    def to_cuda(self):
        if self.num_params > 20 * 10**9:
            self.model = dispatch_model(self.model, device_map=self.device_map)
        else:
            self.model = self.model.cuda()

    def to_cpu(self):
        if self.num_params > 20 * 10**9:
            remove_hook_from_submodules(self.model)
        self.model = self.model.cpu()

    def convert_data_item(self, data_item):
        user_text = ""
        assistant_text = ""
        for conversation in data_item["conversations"]:
            if conversation["from"] == "human":
                user_text = conversation["value"].replace("<image>", "").replace("\n", "")
            elif conversation["from"] == "gpt":
                assistant_text = conversation["value"]
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": data_item.get("image")},
                    {"type": "text", "text": user_text},
                ],
            },
            {"role": "assistant", "content": assistant_text},
        ]

    def preprocess_data(self, images, data_item):
        text = self.processor.apply_chat_template(
            self.convert_data_item(data_item),
            tokenize=False,
            add_generation_prompt=False,
        )
        data = self.processor(
            text=text,
            images=images,
            videos=None,
            padding=True,
            return_tensors="pt",
        )
        data = {key: value.squeeze(0) if isinstance(value, torch.Tensor) else value for key, value in data.items()}
        labels = copy.deepcopy(data["input_ids"])
        start_token_id = self.tokenizer.encode("<|im_start|>")[0]
        answer_start = torch.where(labels == start_token_id)[0][-1].item()
        labels[:answer_start] = -100
        data["labels"] = labels
        return data

    @torch.no_grad()
    def generate_input(self, data_samples):
        """Build MBQ-equivalent multimodal inputs plus QIG-only DeepStack cache."""
        text_model = self.model.language_model
        text_device = text_model.embed_tokens.weight.device
        visual_device = next(self.model.visual.parameters()).device

        input_ids = data_samples["input_ids"].to(text_device)
        attention_mask = data_samples["attention_mask"].to(text_device)
        labels = data_samples["labels"].to(text_device)
        labels = self._mask_non_text_labels(labels, self._lm_head_vocab_size())
        image_grid_thw = data_samples["image_grid_thw"].to(visual_device)
        pixel_values = self._flatten_batched_pixel_values(
            data_samples["pixel_values"], data_samples.get("pixel_values_lens")
        ).to(visual_device, self.model.visual.dtype)

        inputs_embeds = text_model.embed_tokens(input_ids)
        image_embeds, deepstack_embeds = self.model.model.get_image_features(pixel_values, image_grid_thw)
        image_embeds = torch.cat(image_embeds, dim=0).to(text_device, inputs_embeds.dtype)
        vision_mask = input_ids == self.model.config.image_token_id
        if image_embeds.shape[0] != vision_mask.sum().item():
            raise ValueError(
                "Image feature count does not match Qwen3-VL image placeholder count: "
                f"{image_embeds.shape[0]} != {vision_mask.sum().item()}"
            )
        expected_features = len(self.model.config.vision_config.deepstack_visual_indexes)
        if len(deepstack_embeds) != expected_features:
            raise ValueError(
                "Unexpected DeepStack feature count: "
                f"{len(deepstack_embeds)} != {expected_features}"
            )
        expanded_mask = vision_mask.unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(expanded_mask, image_embeds)

        dense_deepstack = []
        for feature in deepstack_embeds:
            if feature.shape[0] != vision_mask.sum().item():
                raise ValueError(
                    "DeepStack feature count does not match Qwen3-VL image placeholder count: "
                    f"{feature.shape[0]} != {vision_mask.sum().item()}"
                )
            dense = torch.zeros_like(inputs_embeds)
            dense[vision_mask] = feature.to(text_device, inputs_embeds.dtype)
            dense_deepstack.append(dense)

        position_ids, _ = self.model.model.get_rope_index(
            input_ids,
            image_grid_thw.to(text_device),
            video_grid_thw=None,
            attention_mask=attention_mask,
        )
        return {"inputs_embeds": inputs_embeds}, {
            "labels": labels,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "vision_mask": vision_mask,
            "caption_mask": labels != -100,
            "visual_pos_masks": vision_mask,
            "deepstack_visual_embeds": dense_deepstack,
        }

    def few_shot_data_samples(self, data_samples, pad_side="left", interleave_freq=2):
        return self._merge_sequences(data_samples, None, pad_side, interleave_freq)

    def interleave_data_samples(self, data_samples, pure_text=None, pad_side="left", interleave_freq=2):
        return self._merge_sequences(data_samples, pure_text, pad_side, interleave_freq)

    def _merge_sequences(self, data_samples, pure_text, pad_side, interleave_freq):
        attention_mask = data_samples["attention_mask"].bool()
        input_ids = [value[mask] for value, mask in zip(data_samples["input_ids"], attention_mask)]
        labels = [value[mask] for value, mask in zip(data_samples["labels"], attention_mask)]
        merged_ids = []
        merged_labels = []
        for start in range(0, len(input_ids) - interleave_freq + 1, interleave_freq):
            ids_parts = []
            label_parts = []
            for offset in range(interleave_freq):
                if offset and pure_text is not None:
                    ids_parts.append(pure_text[start + offset - 1])
                    label_parts.append(pure_text[start + offset - 1])
                ids_parts.append(input_ids[start + offset])
                label_parts.append(labels[start + offset])
            merged_ids.append(torch.cat(ids_parts))
            merged_labels.append(torch.cat(label_parts))

        max_length = max(value.shape[0] for value in merged_ids)
        batch_size = len(merged_ids)
        pad_id = self.tokenizer.pad_token_id
        new_ids = torch.full((batch_size, max_length), pad_id, dtype=merged_ids[0].dtype)
        new_labels = torch.full((batch_size, max_length), -100, dtype=merged_labels[0].dtype)
        for idx, (ids, item_labels) in enumerate(zip(merged_ids, merged_labels)):
            target = slice(-ids.shape[0], None) if pad_side == "left" else slice(0, ids.shape[0])
            new_ids[idx, target] = ids
            new_labels[idx, target] = item_labels
        merged = {
            "input_ids": new_ids,
            "labels": new_labels,
            "attention_mask": new_ids.ne(pad_id),
            "pixel_values": data_samples["pixel_values"],
            "image_grid_thw": data_samples["image_grid_thw"],
        }
        if "pixel_values_lens" in data_samples:
            merged["pixel_values_lens"] = data_samples["pixel_values_lens"]
        return merged

    def data_collator(self, instances):
        # This is intentionally the MBQ Qwen3-VL collator: it preserves the
        # padded patch representation and its explicit valid-patch lengths.
        pad_id = self.tokenizer.pad_token_id
        ignore_index = -100
        first = instances[0]
        batch = {}

        max_item_length = max(item["input_ids"].shape[0] for item in instances)
        for item in instances:
            padded_input_ids = torch.full((max_item_length,), pad_id, dtype=torch.long)
            padded_input_ids[-item["input_ids"].shape[0] :] = item["input_ids"]
            item["input_ids"] = padded_input_ids

            padded_labels = torch.full((max_item_length,), ignore_index, dtype=torch.long)
            padded_labels[-item["labels"].shape[0] :] = item["labels"]
            item["labels"] = padded_labels
            item["attention_mask"] = item["input_ids"].ne(pad_id).int()

        if "label" in first and first["label"] is not None:
            label = first["label"].item() if isinstance(first["label"], torch.Tensor) else first["label"]
            dtype = torch.long if isinstance(label, int) else torch.float
            batch["labels"] = torch.tensor([item["label"] for item in instances], dtype=dtype)
        elif "label_ids" in first and first["label_ids"] is not None:
            if isinstance(first["label_ids"], torch.Tensor):
                batch["labels"] = torch.stack([item["label_ids"] for item in instances])
            else:
                dtype = torch.long if isinstance(first["label_ids"][0], int) else torch.float
                batch["labels"] = torch.tensor([item["label_ids"] for item in instances], dtype=dtype)

        for key, value in first.items():
            if key not in ("label", "pixel_values", "image_grid_thw") and value is not None and not isinstance(value, str):
                if isinstance(value, torch.Tensor):
                    batch[key] = torch.stack([item[key] for item in instances])
                elif isinstance(value, np.ndarray):
                    batch[key] = torch.tensor(np.stack([item[key] for item in instances]))
                else:
                    batch[key] = torch.tensor([item[key] for item in instances])

            if key == "pixel_values":
                if isinstance(value, torch.Tensor):
                    pixel_values = [item[key] for item in instances]
                    if not all(item.ndim == 2 for item in pixel_values):
                        raise RuntimeError(
                            "Unexpected pixel_values shape; expected 2D patch tensors, got "
                            f"{[tuple(item.shape) for item in pixel_values]}"
                        )
                    patch_width = pixel_values[0].shape[1]
                    if not all(item.shape[1] == patch_width for item in pixel_values):
                        raise RuntimeError(
                            f"pixel_values patch width mismatch: {[tuple(item.shape) for item in pixel_values]}"
                        )
                    lengths = torch.tensor([item.shape[0] for item in pixel_values], dtype=torch.long)
                    padded = pixel_values[0].new_zeros((len(pixel_values), lengths.max().item(), patch_width))
                    for index, item in enumerate(pixel_values):
                        padded[index, : item.shape[0]] = item
                    batch[key] = padded
                    batch["pixel_values_lens"] = lengths
                elif isinstance(value, np.ndarray):
                    pixel_values = [item[key] for item in instances]
                    lengths = torch.tensor([item.shape[0] for item in pixel_values], dtype=torch.long)
                    padded = np.zeros(
                        (len(pixel_values), lengths.max().item(), pixel_values[0].shape[1]),
                        dtype=pixel_values[0].dtype,
                    )
                    for index, item in enumerate(pixel_values):
                        padded[index, : item.shape[0]] = item
                    batch[key] = torch.tensor(padded)
                    batch["pixel_values_lens"] = lengths
                else:
                    batch[key] = [item[key] for item in instances]

            if key == "image_grid_thw" and isinstance(value, torch.Tensor):
                batch[key] = torch.stack([item[key] for item in instances])
            if key == "sample_id":
                batch[key] = [item[key] for item in instances]

        return batch
