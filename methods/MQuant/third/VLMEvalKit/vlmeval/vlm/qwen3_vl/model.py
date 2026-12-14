from __future__ import annotations

import os
import warnings

import torch

from ..base import BaseModel
from ..qwen2_vl.prompt import Qwen2VLPromptMixin


def ensure_media_url(path: str) -> str:
    prefixes = ["http://", "https://", "file://", "data:image;", "data:video;"]
    if any(path.startswith(prefix) for prefix in prefixes):
        return path
    if os.path.exists(path):
        return "file://" + path
    raise ValueError(f"Invalid media path: {path}")


def get_qwen3_vl_model_cls():
    try:
        from transformers import Qwen3VLForConditionalGeneration

        return Qwen3VLForConditionalGeneration
    except ImportError:
        pass

    try:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText
    except ImportError:
        from transformers import AutoModelForVision2Seq

        return AutoModelForVision2Seq


class Qwen3VLChat(Qwen2VLPromptMixin, BaseModel):
    INSTALL_REQ = False
    INTERLEAVE = True

    def __init__(
        self,
        model_path: str,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        max_new_tokens=2048,
        top_p=0.001,
        top_k=1,
        temperature=0.01,
        repetition_penalty=1.0,
        use_custom_prompt: bool = True,
        system_prompt: str | None = None,
        verbose: bool = True,
    ):
        super().__init__(use_custom_prompt=use_custom_prompt)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.generate_kwargs = dict(
            max_new_tokens=max_new_tokens,
            top_p=top_p,
            top_k=top_k,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
        self.system_prompt = system_prompt
        self.verbose = verbose

        from transformers import AutoProcessor

        assert model_path is not None
        self.model_path = model_path
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        model_cls = get_qwen3_vl_model_cls()
        self.model = model_cls.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
        ).eval()
        torch.cuda.empty_cache()

    def _prepare_content(self, inputs: list[dict[str, str]]) -> list[dict[str, str]]:
        content = []
        for item in inputs:
            if item["type"] == "image":
                prepared = {"type": "image", "image": ensure_media_url(item["value"])}
                if self.min_pixels is not None:
                    prepared["min_pixels"] = self.min_pixels
                if self.max_pixels is not None:
                    prepared["max_pixels"] = self.max_pixels
            elif item["type"] == "video":
                prepared = {"type": "video", "video": ensure_media_url(item["value"])}
            elif item["type"] == "text":
                prepared = {"type": "text", "text": item["value"]}
            else:
                raise ValueError(f"Invalid message type: {item['type']}, {item}")
            content.append(prepared)
        return content

    def generate_inner(self, message, dataset=None):
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError:
            warnings.warn(
                "qwen_vl_utils not found, please install it via 'pip install qwen-vl-utils'"
            )
            raise

        messages = []
        if self.system_prompt is not None:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": self._prepare_content(message)})
        if self.verbose:
            print(f"\033[31m{messages}\033[0m")

        text = self.processor.apply_chat_template(
            [messages], tokenize=False, add_generation_prompt=True
        )
        images, videos = process_vision_info([messages])
        inputs = self.processor(
            text=text,
            images=images,
            videos=videos,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")

        generated_ids = self.model.generate(
            **inputs,
            **self.generate_kwargs,
        )
        generated_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        out = self.processor.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        response = out[0]
        if self.verbose:
            print(f"\033[32m{response}\033[0m")
        return response

