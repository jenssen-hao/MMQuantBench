import torch

import os
import sys
import json
import math
import copy
import random
import traceback
import transformers
import numpy as np
from copy import deepcopy
from torch.nn import CrossEntropyLoss
from accelerate import dispatch_model
from accelerate.hooks import remove_hook_from_submodules
from transformers.modeling_outputs import CausalLMOutputWithPast
from typing import Dict, Optional

try:
    from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLCausalLMOutputWithPast
except ImportError:
    print("Failed to import qwen2_vl; Please update it transformers to 4.45.0`")


try:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast
except ImportError:
    print("Failed to import qwen2_vl; Please update it transformers to 4.57.0`")

from PIL import Image, ImageFile, PngImagePlugin, UnidentifiedImageError

from qmllm.models.base import BaseModel
from qmllm.utils.registry import MODEL_REGISTRY

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    print("Failed to import qwen_vl_utils; Please install it via `pip install qwen-vl-utils`")

@MODEL_REGISTRY.register("qwen3_vl")
class Qwen3_VL(BaseModel):
    def __init__(self, model, tokenizer, processor):
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor

        self.num_params = sum(p.numel() for p in self.model.parameters())
        self.device_map = getattr(model, 'hf_device_map', {})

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

        text_config = getattr(self.model.config, "text_config", None)
        return getattr(text_config, "vocab_size", None)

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
        if pixel_values is None or pixel_values_lens is None or pixel_values.dim() != 3:
            return pixel_values

        pixel_values_lens = pixel_values_lens.to(pixel_values.device)
        patch_idx = torch.arange(pixel_values.shape[1], device=pixel_values.device)
        valid_patch_mask = patch_idx.unsqueeze(0) < pixel_values_lens.unsqueeze(1)
        return pixel_values[valid_patch_mask]

    def fetch_vit(self):
        return self.model.visual

    def fetch_llm(self):
        return self.model.language_model

    def forward(
            self, 
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            pixel_values: Optional[torch.Tensor] = None,
            pixel_values_lens: Optional[torch.LongTensor] = None,
            image_grid_thw: Optional[torch.LongTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ):
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError('You cannot specify both input_ids and inputs_embeds at the same time')

        pixel_values = self._flatten_batched_pixel_values(pixel_values, pixel_values_lens)

        outputs = self.model.model(
            input_ids=input_ids.to(next(self.model.parameters()).device) if input_ids is not None else None,
            attention_mask=attention_mask.to(next(self.model.parameters()).device) if attention_mask is not None else None,
            inputs_embeds=inputs_embeds.to(next(self.model.parameters()).device) if inputs_embeds is not None else None,
            pixel_values=pixel_values.to(next(self.model.parameters()).device) if pixel_values is not None else None,
            image_grid_thw=image_grid_thw.to(next(self.model.parameters()).device) if image_grid_thw is not None else None,
            use_cache=use_cache,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.model.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            vocab_size = shift_logits.shape[-1]
            shift_labels = self._mask_non_text_labels(shift_labels, vocab_size)
            # Flatten the tokens
            shift_logits = shift_logits.view(-1, vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            if torch.any(shift_labels != -100):
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(shift_logits, shift_labels)
            else:
                loss = shift_logits.sum() * 0.0

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen3VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            rope_deltas=None
        )


    def to_cuda(self):
        if self.num_params > 20 * 10 ** 9: # 20B model
            self.model = dispatch_model(self.model, device_map=self.device_map)
        else:
            self.model = self.model.cuda()

    def to_cpu(self):
        if self.num_params > 20 * 10 ** 9: # 20B model
            remove_hook_from_submodules(self.model)
        self.model = self.model.cpu()


    def convert_data_item(self, data_item):
        conversations = data_item["conversations"]
        for conv in conversations:
            if conv["from"] == "human":
                user_text = conv["value"]
                if "<image>" in user_text:
                    user_text = user_text.replace("<image>", "")
                if "\n" in user_text:
                    user_text = user_text.replace("\n", "")
            if conv["from"] == "gpt":
                asst_text = conv["value"]
        # Actually we don't use the image path here
        image_path = data_item["image"]
        item = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": user_text},
                ],
            },
            {
                "role": "assistant",
                "content": asst_text,
            },
        ]

        return item
        

    def preprocess_data(self, images, data_item):
        new_data_item = self.convert_data_item(data_item)
        data_item_text = self.processor.apply_chat_template(
            new_data_item, tokenize=False, add_generation_prompt=False,
        )

        data_dict = self.processor(
            text=data_item_text,
            images=images,
            videos=None,
            padding=True,
            return_tensors="pt",
        )

        for k, v in data_dict.items():
            if isinstance(v, torch.Tensor):
                data_dict[k] = torch.squeeze(v)

        # create labels
        labels = copy.deepcopy(data_dict["input_ids"])
        start_token_id = self.tokenizer.encode("<|im_start|>")[0]
        ans_start_indice = torch.where(labels == start_token_id)[0][-1].item()

        labels[:ans_start_indice] = -100

        data_dict["labels"] = labels

        return data_dict



    @torch.no_grad()
    def generate_input(self, data_samples):
        device = next(self.model.parameters()).device

        input_ids = data_samples["input_ids"].to(device)
        attention_mask = data_samples["attention_mask"].to(device)
        labels = data_samples["labels"].to(device)
        labels = self._mask_non_text_labels(labels, self._lm_head_vocab_size())

        # Qwen3-VL 通常接受 pixel_values + image_grid_thw（由 processor 产出）
        pixel_values = data_samples["pixel_values"].to(device)
        pixel_values_lens = data_samples.get("pixel_values_lens", None)
        if pixel_values_lens is not None:
            pixel_values_lens = pixel_values_lens.to(device)

        # 对视觉输入的 dtype：更稳是跟模型保持一致，但不要强行用 visual.get_dtype()
        # 经验上：pixel_values 用 model.dtype 或保持 processor 输出 dtype 都可以
        pixel_values = pixel_values.to(self.model.dtype)

        image_grid_thw = data_samples["image_grid_thw"].to(device)

        image_token_id = getattr(self.model.config, "image_token_id", None)
        if image_token_id is None:
            raise ValueError("model.config.image_token_id is missing")

        vision_mask = (input_ids == image_token_id)
        caption_mask = (labels != -100)

        # 关键：不要再传 inputs_embeds，让模型自己做视觉融合
        prompt_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        if pixel_values_lens is not None:
            prompt_inputs["pixel_values_lens"] = pixel_values_lens

        # MBQ 需要的额外信息保留在 kwargs（或你也可以放进 inputs 里）
        prompt_kwargs = {
            "labels": labels,
            "vision_mask": vision_mask,
            "caption_mask": caption_mask,
        }

        return prompt_inputs, prompt_kwargs
        

    def data_collator(self, instances):
        # qwen2_vl's padding side is left (原注释保留)
        pad_id = self.tokenizer.pad_token_id
        IGNORE_INDEX = -100
        first = instances[0]
        batch = {}

        batch_lens = [feat['input_ids'].shape for feat in instances]
        max_item_length = max(batch_lens)[0]
        for idx in range(len(instances)):
            feat = instances[idx]
            temp_input_ids = torch.LongTensor([pad_id] * max_item_length)
            temp_input_ids[-feat['input_ids'].shape[0]:] = feat['input_ids']
            feat['input_ids'] = temp_input_ids

            temp_labels = torch.LongTensor([IGNORE_INDEX] * max_item_length)
            temp_labels[-feat['labels'].shape[0]:] = feat['labels']
            feat['labels'] = temp_labels

            feat['attention_mask'] = feat['input_ids'].ne(pad_id).int()

        # 原封不动保留：Special handling for label / label_ids（分类任务等）
        if 'label' in first and first['label'] is not None:
            label = first['label'].item() if isinstance(first['label'], torch.Tensor) else first['label']
            dtype = torch.long if isinstance(label, int) else torch.float
            batch['labels'] = torch.tensor([f['label'] for f in instances], dtype=dtype)
        elif 'label_ids' in first and first['label_ids'] is not None:
            if isinstance(first['label_ids'], torch.Tensor):
                batch['labels'] = torch.stack([f['label_ids'] for f in instances])
            else:
                dtype = torch.long if isinstance(first['label_ids'][0], int) else torch.float
                batch['labels'] = torch.tensor([f['label_ids'] for f in instances], dtype=dtype)

        # Handling of all other possible keys.
        for k, v in first.items():
            if k not in ('label', 'pixel_values', 'image_grid_thw') and \
                    v is not None and not isinstance(v, str):
                if isinstance(v, torch.Tensor):
                    batch[k] = torch.stack([f[k] for f in instances])
                elif isinstance(v, np.ndarray):
                    batch[k] = torch.tensor(np.stack([f[k] for f in instances]))
                else:
                    batch[k] = torch.tensor([f[k] for f in instances])

            # pixel_values 特殊处理
            if k in ('pixel_values'):
                if isinstance(v, torch.Tensor):
                    pv_list = [f[k] for f in instances]

                    # 断言：二维 [L, D]，且 D 在 batch 内一致（你这里是 1536）
                    dims = [x.dim() for x in pv_list]
                    if not all(d == 2 for d in dims):
                        shapes = [tuple(x.shape) for x in pv_list]
                        raise RuntimeError(f"Unexpected pixel_values dims, expect 2D [L,D] but got shapes={shapes}")

                    D = pv_list[0].shape[1]
                    if not all(x.shape[1] == D for x in pv_list):
                        shapes = [tuple(x.shape) for x in pv_list]
                        raise RuntimeError(f"pixel_values hidden_dim mismatch, shapes={shapes}")

                    lens = torch.tensor([x.shape[0] for x in pv_list], dtype=torch.long)
                    max_len = int(lens.max().item())
                    padded = pv_list[0].new_zeros((len(pv_list), max_len, D))
                    for pv_idx, pv in enumerate(pv_list):
                        padded[pv_idx, :pv.shape[0]] = pv
                    batch[k] = padded
                    batch["pixel_values_lens"] = lens

                elif isinstance(v, np.ndarray):
                    pv_list = [f[k] for f in instances]
                    lens = torch.tensor([x.shape[0] for x in pv_list], dtype=torch.long)
                    max_len = int(lens.max().item())
                    padded = np.zeros((len(pv_list), max_len, pv_list[0].shape[1]), dtype=pv_list[0].dtype)
                    for pv_idx, pv in enumerate(pv_list):
                        padded[pv_idx, :pv.shape[0]] = pv
                    batch[k] = torch.tensor(padded)
                    batch["pixel_values_lens"] = lens
                else:
                    batch[k] = [f[k] for f in instances]


            if k in ('image_grid_thw'):
                if isinstance(v, torch.Tensor):
                    batch[k] = torch.stack([f[k] for f in instances])

            if k in ('sample_id'):
                batch[k] = [f[k] for f in instances]

        return batch
