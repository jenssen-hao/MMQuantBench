import torch
from qmllm.calibration.coco_vl import get_multimodal_calib_dataset
from qmllm.calibration.ocr_vl import get_ocr_parquet_calib_dataset
from qmllm.calibration.tensor_utils import merge_prompt_batches, shuffle_prompt_batch


def _merge_prompt_tensors(
    prompt_inputs_a,
    prompt_kwargs_a,
    prompt_inputs_b,
    prompt_kwargs_b,
    shuffle: bool = True,
    seed: int = 42,
):
    """
    Merge two (prompt_inputs, prompt_kwargs) with pad-aware alignment.
    Expect both to contain:
      prompt_inputs: {"inputs_embeds": [B, N, C]}
      prompt_kwargs: {
        "labels": [B, N],
        "attention_mask": [B, N] (bool),
        "vision_mask": [B, N] (bool),
        "caption_mask": [B, N] (bool),
      }
    """
    if prompt_inputs_a is None:
        return prompt_inputs_b, prompt_kwargs_b
    if prompt_inputs_b is None:
        return prompt_inputs_a, prompt_kwargs_a

    merged = merge_prompt_batches(
        (prompt_inputs_a, prompt_kwargs_a),
        (prompt_inputs_b, prompt_kwargs_b),
    )
    return shuffle_prompt_batch(*merged, seed) if shuffle else merged


def get_mix_vl_calib_dataset(
    *,
    # coco
    coco_data_path: str,
    coco_image_folder: str,
    n_coco: int,
    coco_micro_bs: int = 16,

    # ocr parquet
    ocr_data_path: str,
    ocr_image_folder: str = "",  # kept for API compatibility
    n_ocr: int = 0,
    ocr_micro_bs: int = 2,
    answers_take_first: bool = False,
    answers_joiner: str = " | ",

    # shared
    model=None,
    few_shot_format: bool = False,
    interleave_format: bool = False,
    text_data_path: str = None,
    shuffle_each: bool = True,     # shuffle inside each loader
    shuffle_merged: bool = True,   # shuffle after merging
    seed_merged: int = 42,
    empty_cache: bool = True,
):
    """
    Build a mixed calibration dataset by sampling n_coco from coco(json/jsonl)
    and n_ocr from ocr(parquet), then merging their prompt tensors.

    Return:
      prompt_inputs_all, prompt_kwargs_all
    """
    if model is None:
        raise ValueError("model must be provided (process_model).")

    # 1) COCO part
    coco_inputs, coco_kwargs = (None, None)
    if n_coco and n_coco > 0:
        coco_inputs, coco_kwargs = get_multimodal_calib_dataset(
            data_path=coco_data_path,
            image_folder=coco_image_folder,
            model=model,
            n_samples=n_coco,
            few_shot_format=few_shot_format,
            interleave_format=interleave_format,
            text_data_path=text_data_path,
            shuffle=shuffle_each,
            micro_bs=coco_micro_bs,
        )
        if empty_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2) OCR part
    ocr_inputs, ocr_kwargs = (None, None)
    if n_ocr and n_ocr > 0:
        ocr_inputs, ocr_kwargs = get_ocr_parquet_calib_dataset(
            data_path=ocr_data_path,
            image_folder=ocr_image_folder,
            model=model,
            n_samples=n_ocr,
            few_shot_format=few_shot_format,
            interleave_format=interleave_format,
            text_data_path=text_data_path,
            shuffle=shuffle_each,
            micro_bs=ocr_micro_bs,
            answers_take_first=answers_take_first,
            answers_joiner=answers_joiner,
        )
        if empty_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3) Merge (pad-aware)
    mixed_inputs, mixed_kwargs = _merge_prompt_tensors(
        coco_inputs, coco_kwargs,
        ocr_inputs, ocr_kwargs,
        shuffle=shuffle_merged,
        seed=seed_merged,
    )
    return mixed_inputs, mixed_kwargs
