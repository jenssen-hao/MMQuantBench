import os
import numpy as np
import torch
from PIL import Image
from io import BytesIO
from datasets import load_dataset

from qmllm.calibration.tensor_utils import merge_prompt_batches


def _ensure_pil_rgb(img):
    """
    Convert various image formats to PIL.Image in RGB.
    Supports:
      - PIL.Image.Image
      - dict: {"bytes": ..., "path": ...}  (datasets Image feature)
      - bytes / bytearray
      - str path
    """
    if img is None:
        return None

    if isinstance(img, Image.Image):
        return img.convert("RGB")

    if isinstance(img, dict):
        b = img.get("bytes", None)
        p = img.get("path", None)
        if b is not None:
            return Image.open(BytesIO(b)).convert("RGB")
        if p is not None and isinstance(p, str) and len(p) > 0:
            return Image.open(p).convert("RGB")
        return None

    if isinstance(img, (bytes, bytearray)):
        return Image.open(BytesIO(img)).convert("RGB")

    if isinstance(img, str) and len(img) > 0:
        return Image.open(img).convert("RGB")

    return None


def _answers_to_str(answers, joiner=" ", take_first=False):
    """
    answers: list[str] or str or other
    - take_first=True: use first non-empty
    - else: join all non-empty with joiner
    """
    if answers is None:
        return ""

    if isinstance(answers, str):
        return answers.strip()

    if isinstance(answers, (list, tuple)):
        parts = [str(a).strip() for a in answers if a is not None and str(a).strip() != ""]
        if not parts:
            return ""
        return parts[0] if take_first else joiner.join(parts)

    return str(answers).strip()


def _build_llava_style_item(question, answer_str, idx, image_ref):
    """
    Convert OCR-QA sample into LLaVA-style json item.
    IMPORTANT for qwen2_vl:
      - Must include key "image" (even if not used to load image)
      - image_ref can be PIL.Image or a dummy string path
    """
    return {
        "id": f"ocr_parquet_{idx:09d}",
        "image": image_ref,  # qwen2_vl's convert_data_item will read.
        "conversations": [
            {"from": "human", "value": f"{question}\n<image>"},
            {"from": "gpt", "value": answer_str},
        ],
    }


def get_ocr_parquet_calib_dataset(
    data_path,
    image_folder,  # kept for API compatibility; unused for parquet-with-PIL case
    model,
    n_samples=128,
    few_shot_format=False,
    interleave_format=False,
    text_data_path=None,
    shuffle=True,
    micro_bs=8,
    answers_take_first=False,
    answers_joiner=" | ",
):
    # ------------- load parquet dataset -------------
    if not data_path.endswith(".parquet"):
        raise ValueError(f"OCR parquet loader only supports .parquet, got: {data_path}")

    dataset = load_dataset("parquet", data_files=data_path, split="train")
    if shuffle:
        dataset = dataset.shuffle(seed=444)

    # ------------- sanity check -------------
    if few_shot_format and interleave_format:
        raise ValueError("You cannot specify both few_shot_format and interleave_format at the same time!")

    # ------------- build pure_text once (if needed) -------------
    pure_text = None
    if interleave_format:
        if not text_data_path:
            text_ds = load_dataset("mit-han-lab/pile-val-backup", split="validation")
        else:
            text_ds = load_dataset(text_data_path, split="validation")

        if shuffle:
            text_ds = text_ds.shuffle(seed=444)

        samples = []
        n_run = 0
        for item in text_ds:
            line = item["text"].strip()
            ids = model.tokenizer.encode(line)
            if len(ids) > 512:
                samples.append(torch.tensor(ids[:512], dtype=torch.long))
                n_run += 1
            if n_run == 128:
                break
        pure_text = samples

    accumulated = None

    for st in range(0, n_samples, micro_bs):
        micro_data_list = []
        ed = min(st + micro_bs, n_samples)

        for i in range(st, ed):
            idx = i % len(dataset)
            raw = dataset[idx]

            question = raw.get("question", "")
            answers = raw.get("answers", None)
            answer_str = _answers_to_str(
                answers,
                joiner=answers_joiner,
                take_first=answers_take_first
            )

            # image is stored in parquet as actual data
            pil = _ensure_pil_rgb(raw.get("image", None))
            images = [pil] if pil is not None else None

            # For qwen2_vl: data_item, "image" is required
            image_ref = pil if pil is not None else "dummy.jpg"

            data_item = _build_llava_style_item(question, answer_str, idx, image_ref)

            data_dict = model.preprocess_data(images, data_item)
            micro_data_list.append(data_dict)

        examples = model.data_collator(micro_data_list)

        if few_shot_format:
            examples = model.few_shot_data_samples(examples)

        if interleave_format:
            examples = model.interleave_data_samples(examples, pure_text=pure_text)

        prompt_inputs, prompt_kwargs = model.generate_input(examples)
        accumulated = merge_prompt_batches(accumulated, (prompt_inputs, prompt_kwargs))

        del micro_data_list, examples, prompt_inputs, prompt_kwargs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return accumulated
