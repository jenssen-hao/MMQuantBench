import numpy as np
import torch

from copy import deepcopy
from typing import Optional

from PIL import Image
from accelerate import dispatch_model
from accelerate.hooks import remove_hook_from_submodules
from torch.nn import CrossEntropyLoss
from transformers.modeling_outputs import CausalLMOutputWithPast

from qmllm.models.base import BaseModel
from qmllm.models.internvl2.constants import IMG_CONTEXT_TOKEN, IMG_END_TOKEN, IMG_START_TOKEN
from qmllm.models.internvl2.conversation import get_conv_template
from qmllm.models.internvl2.dataset import build_transform, dynamic_preprocess
from qmllm.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("internvl3_5")
@MODEL_REGISTRY.register("internvl3")
class InternVL3(BaseModel):
    def __init__(self, model, tokenizer, processor=None):
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor

        self.num_params = sum(p.numel() for p in self.model.parameters())
        self.device_map = getattr(model, "hf_device_map", {})

        config = self.model.config
        vision_config = getattr(config, "vision_config", None)

        self.template_name = getattr(config, "template", "internvl2_5")
        self.num_image_token = self.model.num_image_token
        self.image_size = getattr(config, "force_image_size", None)
        if self.image_size is None and vision_config is not None:
            self.image_size = getattr(vision_config, "image_size", 448)
        if self.image_size is None:
            self.image_size = 448

        self.pad2square = getattr(config, "pad2square", False)
        self.dynamic_image_size = getattr(config, "dynamic_image_size", True)
        self.use_thumbnail = getattr(config, "use_thumbnail", True)
        self.min_dynamic_patch = getattr(config, "min_dynamic_patch", 1)
        self.max_dynamic_patch = getattr(config, "max_dynamic_patch", 12)
        self.normalize_type = "imagenet"
        self.group_by_length = True

    def fetch_vit(self):
        return self.model.vision_model

    def fetch_llm(self):
        return self.model.language_model

    def _build_prompt(self, conversations):
        conv = get_conv_template(self.template_name)
        roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

        if roles[conversations[0]["from"]] != conv.roles[0]:
            conversations = conversations[1:]

        conv.messages = []
        for idx, sentence in enumerate(conversations):
            role = roles[sentence["from"]]
            assert role == conv.roles[idx % 2], f"Unexpected role order at turn {idx}"
            conv.append_message(role, sentence["value"].strip())

        return conv.get_prompt(), conv

    def _replace_image_tokens(self, prompt, num_image_tokens):
        for num_token in num_image_tokens:
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_token + IMG_END_TOKEN
            prompt = prompt.replace("<image>", image_tokens, 1)
        return prompt

    def _tokenize_prompt(self, prompt, conv):
        input_ids = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=False,
            max_length=self.tokenizer.model_max_length,
            truncation=True,
        ).input_ids[0]

        labels = torch.full_like(input_ids, -100)
        assistant_role_ids = self.tokenizer(conv.roles[1], add_special_tokens=False).input_ids
        sep_ids = self.tokenizer(conv.sep, add_special_tokens=False).input_ids
        if not assistant_role_ids:
            raise ValueError(f"Failed to tokenize assistant role for template {self.template_name}")

        cursor = 0
        while cursor <= input_ids.numel() - len(assistant_role_ids):
            if input_ids[cursor: cursor + len(assistant_role_ids)].tolist() == assistant_role_ids:
                answer_start = cursor + len(assistant_role_ids)
                answer_end = input_ids.numel()
                for pos in range(answer_start, input_ids.numel() - len(sep_ids) + 1):
                    if sep_ids and input_ids[pos: pos + len(sep_ids)].tolist() == sep_ids:
                        answer_end = pos + len(sep_ids)
                        break
                labels[answer_start:answer_end] = input_ids[answer_start:answer_end]
                cursor = answer_end
            else:
                cursor += 1

        if not torch.any(labels != -100):
            raise ValueError(
                f"InternVL3 preprocessing produced no supervised labels. "
                f"template={self.template_name}, prompt_prefix={prompt[:200]!r}"
            )

        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

    def _preprocess_conversations(self, conversations, num_image_tokens=None, text_only=False):
        prompt, conv = self._build_prompt(conversations)
        if not text_only:
            prompt = self._replace_image_tokens(prompt, num_image_tokens)
        return self._tokenize_prompt(prompt, conv)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        return_dict = return_dict if return_dict is not None else self.model.config.use_return_dict
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You must specify either input_ids or inputs_embeds")

        lm = self.fetch_llm()
        lm_device = next(lm.parameters()).device
        outputs = lm(
            input_ids=input_ids.to(lm_device) if input_ids is not None else None,
            inputs_embeds=inputs_embeds.to(lm_device) if inputs_embeds is not None else None,
            attention_mask=attention_mask.to(lm_device) if attention_mask is not None else None,
            use_cache=use_cache,
            return_dict=True,
        )

        logits = outputs.logits
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, lm.config.vocab_size)
            shift_labels = shift_labels.view(-1).to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs.to_tuple()[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def to_cuda(self):
        if self.num_params > 20 * 10 ** 9 and self.device_map:
            self.model = dispatch_model(self.model, device_map=self.device_map)
        else:
            self.model = self.model.cuda()

    def to_cpu(self):
        if self.num_params > 20 * 10 ** 9 and self.device_map:
            remove_hook_from_submodules(self.model)
        self.model = self.model.cpu()

    def preprocess_data(self, images, data_item):
        transform = build_transform(
            is_train=False,
            input_size=self.image_size,
            pad2square=self.pad2square,
            normalize_type=self.normalize_type,
        )

        conversations = deepcopy(data_item["conversations"])

        if images is not None:
            if len(images) == 1:
                if self.dynamic_image_size:
                    processed_images = dynamic_preprocess(
                        images[0],
                        min_num=self.min_dynamic_patch,
                        max_num=self.max_dynamic_patch,
                        image_size=self.image_size,
                        use_thumbnail=self.use_thumbnail,
                    )
                else:
                    processed_images = [images[0]]
                num_tiles = [len(processed_images)]
            else:
                processed_images = []
                num_tiles = []
                max_patch_per_image = max(1, self.max_dynamic_patch // len(images))
                for image in images:
                    if self.dynamic_image_size:
                        tiles = dynamic_preprocess(
                            image,
                            min_num=self.min_dynamic_patch,
                            max_num=max_patch_per_image,
                            image_size=self.image_size,
                            use_thumbnail=self.use_thumbnail,
                        )
                    else:
                        tiles = [image]
                    processed_images.extend(tiles)
                    num_tiles.append(len(tiles))

            pixel_values = torch.stack([transform(image) for image in processed_images])
            num_patches = pixel_values.size(0)

            if len(images) == 1 and "<image>" not in conversations[0]["value"]:
                conversations[0]["value"] = "<image>\n" + conversations[0]["value"]

            num_image_tokens = [self.num_image_token * num_tile for num_tile in num_tiles]
            ret = self._preprocess_conversations(conversations, num_image_tokens)

            data_dict = {
                "input_ids": ret["input_ids"],
                "labels": ret["labels"],
                "attention_mask": ret["attention_mask"],
                "pixel_values": pixel_values,
                "image_flags": torch.tensor([1] * num_patches, dtype=torch.long),
            }
        else:
            blank_image = Image.new("RGB", (self.image_size, self.image_size), (255, 255, 255))
            if self.dynamic_image_size:
                processed_images = dynamic_preprocess(
                    blank_image,
                    min_num=self.min_dynamic_patch,
                    max_num=self.max_dynamic_patch,
                    image_size=self.image_size,
                    use_thumbnail=self.use_thumbnail,
                )
            else:
                processed_images = [blank_image]

            pixel_values = torch.stack([transform(image) for image in processed_images])
            num_patches = pixel_values.size(0)

            ret = self._preprocess_conversations(conversations, text_only=True)

            data_dict = {
                "input_ids": ret["input_ids"],
                "labels": ret["labels"],
                "attention_mask": ret["attention_mask"],
                "pixel_values": pixel_values,
                "image_flags": torch.tensor([0] * num_patches, dtype=torch.long),
            }

        if "id" in data_item:
            data_dict["sample_id"] = data_item["id"]

        return data_dict

    @torch.no_grad()
    def generate_input(self, data_samples):
        device = next(self.model.parameters()).device

        input_ids = data_samples["input_ids"].to(device)
        attention_mask = data_samples["attention_mask"].to(device)
        labels = data_samples["labels"].to(device)
        pixel_values = data_samples["pixel_values"].to(device=device, dtype=self.model.dtype)
        image_flags = data_samples["image_flags"].to(device)

        img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.model.img_context_token_id = img_context_token_id

        image_flags = image_flags.squeeze(-1)
        input_embeds = self.model.language_model.get_input_embeddings()(input_ids)

        vit_embeds = self.model.extract_feature(pixel_values)
        vit_embeds = vit_embeds[image_flags == 1]

        batch_size, seq_len, hidden_size = input_embeds.shape
        input_embeds = input_embeds.reshape(batch_size * seq_len, hidden_size)

        flat_input_ids = input_ids.reshape(batch_size * seq_len)
        selected = flat_input_ids == self.model.img_context_token_id
        vit_embeds = vit_embeds.reshape(-1, hidden_size)
        n_selected = selected.sum().item()
        if n_selected != vit_embeds.shape[0]:
            raise ValueError(
                "InternVL3 image token mismatch: "
                f"selected IMG_CONTEXT tokens={n_selected}, visual embeds={vit_embeds.shape[0]}, "
                f"input_ids_shape={tuple(input_ids.shape)}, pixel_values_shape={tuple(pixel_values.shape)}"
            )
        input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds

        input_embeds = input_embeds.reshape(batch_size, seq_len, hidden_size)

        vision_mask = selected.reshape(batch_size, seq_len)
        answer_mask = labels != -100

        prompt_inputs = {
            "inputs_embeds": input_embeds,
        }

        prompt_kwargs = {
            "labels": labels,
            "attention_mask": attention_mask,
            "vision_mask": vision_mask,
            "caption_mask": answer_mask,
        }

        return prompt_inputs, prompt_kwargs

    def data_collator(self, instances):
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = getattr(self.model.config, "pad_token_id", None)
        if pad_id is None:
            raise ValueError("pad_token_id is missing for InternVL3 tokenizer/config")

        ignore_index = -100
        first = instances[0]
        batch = {}

        batch_lens = [feat["input_ids"].shape[0] for feat in instances]
        max_item_length = max(batch_lens)
        for feat in instances:
            temp_input_ids = torch.full((max_item_length,), pad_id, dtype=torch.long)
            temp_input_ids[: feat["input_ids"].shape[0]] = feat["input_ids"]
            feat["input_ids"] = temp_input_ids

            temp_labels = torch.full((max_item_length,), ignore_index, dtype=torch.long)
            temp_labels[: feat["labels"].shape[0]] = feat["labels"]
            feat["labels"] = temp_labels

            feat["attention_mask"] = feat["input_ids"].ne(pad_id)

        if "label" in first and first["label"] is not None:
            label = first["label"].item() if isinstance(first["label"], torch.Tensor) else first["label"]
            dtype = torch.long if isinstance(label, int) else torch.float
            batch["labels"] = torch.tensor([f["label"] for f in instances], dtype=dtype)
        elif "label_ids" in first and first["label_ids"] is not None:
            if isinstance(first["label_ids"], torch.Tensor):
                batch["labels"] = torch.stack([f["label_ids"] for f in instances])
            else:
                dtype = torch.long if isinstance(first["label_ids"][0], int) else torch.float
                batch["labels"] = torch.tensor([f["label_ids"] for f in instances], dtype=dtype)

        for key, value in first.items():
            if key not in ("label", "label_ids", "pixel_values", "image_flags", "sample_id") and \
                    value is not None and not isinstance(value, str):
                if isinstance(value, torch.Tensor):
                    batch[key] = torch.stack([f[key] for f in instances])
                elif isinstance(value, np.ndarray):
                    batch[key] = torch.tensor(np.stack([f[key] for f in instances]))
                else:
                    batch[key] = torch.tensor([f[key] for f in instances])

            if key in ("pixel_values", "image_flags"):
                if isinstance(value, torch.Tensor):
                    batch[key] = torch.cat([f[key] for f in instances], dim=0)
                elif isinstance(value, np.ndarray):
                    batch[key] = torch.tensor(np.concatenate([f[key] for f in instances], axis=0))
                else:
                    batch[key] = torch.cat([f[key] for f in instances], dim=0)

            if key == "sample_id":
                batch[key] = [f[key] for f in instances]

        return batch
