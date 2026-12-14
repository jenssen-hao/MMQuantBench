#!/usr/bin/env python3
"""Estimate component-wise theoretical compute for MMQuantBench Track 3.

The script counts matrix-multiplication work only. It reports Linear FLOPs,
attention-matrix FLOPs, and their sum. The visual encoder includes its patch
projection because quant_visual_clip quantizes that operation in the
evaluation code. Visual mergers/projectors are reported separately because
the evaluation code controls them with quant_cross_attention.

Quantization kernels, Hadamard transforms, dequantization, and kernel-launch
overhead are outside this theoretical calculation and should be measured
separately.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_MODELS = {
    "InternVL3.5-4B": "InternVL3_5-4B-Instruct",
    "InternVL3.5-8B": "InternVL3_5-8B-Instruct",
    "InternVL3.5-14B": "InternVL3_5-14B-Instruct",
    "Qwen3-VL-4B": "Qwen3-VL-4B-Instruct",
    "Qwen3-VL-8B": "Qwen3-VL-8B-Instruct",
    "Qwen3-VL-32B": "Qwen3-VL-32B-Instruct",
}


@dataclass(frozen=True)
class ComponentConfig:
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int | None = None
    gated_mlp: bool = True


def load_config(model_path: Path) -> dict[str, Any]:
    with (model_path / "config.json").open() as handle:
        return json.load(handle)


def matmul_flops(rows: int, in_features: int, out_features: int) -> int:
    return 2 * rows * in_features * out_features


def conv_flops(rows: int, in_features: int, kernel_volume: int, out_features: int) -> int:
    """Count a convolution as the equivalent multiply-add work."""
    return matmul_flops(rows, in_features * kernel_volume, out_features)


def transformer_flops(
    component: ComponentConfig, rows: int, attention_work: int,
) -> tuple[int, int]:
    """Return (Linear FLOPs, QK^T/AV FLOPs) for a transformer stack."""
    hidden = component.hidden
    if component.kv_heads is None:
        qkv_out = 3 * hidden
    else:
        head_dim = hidden // component.heads
        qkv_out = hidden + 2 * component.kv_heads * head_dim

    linear = (
        matmul_flops(rows, hidden, qkv_out)
        + matmul_flops(rows, hidden, hidden)
    )
    if component.gated_mlp:
        linear += 2 * matmul_flops(rows, hidden, component.intermediate)
    else:
        linear += matmul_flops(rows, hidden, component.intermediate)
    linear += matmul_flops(rows, component.intermediate, hidden)

    # QK^T and AV each require 2 * n^2 * hidden FLOPs for an attention
    # sequence of length n. ``attention_work`` is sum(n^2) over sequences.
    attention = 4 * attention_work * hidden
    return component.layers * linear, component.layers * attention


def read_tokenizer_length(model_path: Path, text: str) -> int:
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), trust_remote_code=True, use_fast=False
        )
        return len(tokenizer(text, add_special_tokens=True)["input_ids"])
    except Exception as exc:  # pragma: no cover - depends on local model files
        print(f"warning: tokenizer failed for {model_path}: {exc}")
        return len(text.split())


def internvl_counts(config: dict[str, Any], text: str, frames: int) -> dict[str, int]:
    vision = config["vision_config"]
    llm = config["llm_config"]
    image_size = int(vision["image_size"])
    patch_size = int(vision["patch_size"])
    tiles = frames
    vision_tokens = (image_size // patch_size) ** 2 + 1
    llm_visual_tokens = int(
        (image_size // patch_size) ** 2 * float(config.get("downsample_ratio", 1.0)) ** 2
    )
    text_tokens = read_tokenizer_length(Path(config["_model_path"]), text)
    return {
        "media_type": "video",
        "frames": frames,
        "patch_rows": tiles * (image_size // patch_size) ** 2,
        "vision_rows": tiles * vision_tokens,
        "vision_attention_work": tiles * vision_tokens * vision_tokens,
        "llm_rows": text_tokens + tiles * llm_visual_tokens,
        "llm_attention_work": (text_tokens + tiles * llm_visual_tokens) ** 2,
        "text_tokens": text_tokens,
        "visual_tokens": tiles * llm_visual_tokens,
        "bridge_rows": tiles * llm_visual_tokens,
    }


def internvl_image_counts(
    config: dict[str, Any], text: str, image: Path, max_tiles: int
) -> dict[str, int | str]:
    """Count the dynamic image tiles used by the InternVL evaluation wrapper."""
    from PIL import Image

    vision = config["vision_config"]
    image_size = int(vision["image_size"])
    patch_size = int(vision["patch_size"])
    with Image.open(image) as loaded:
        width, height = loaded.size

    aspect_ratio = width / height
    area = width * height
    candidates = {
        (cols, rows)
        for count in range(1, max_tiles + 1)
        for cols in range(1, count + 1)
        for rows in range(1, count + 1)
        if 1 <= cols * rows <= max_tiles
    }
    best_ratio = (1, 1)
    best_difference = float("inf")
    for ratio in sorted(candidates, key=lambda value: value[0] * value[1]):
        difference = abs(aspect_ratio - ratio[0] / ratio[1])
        if difference < best_difference:
            best_difference = difference
            best_ratio = ratio
        elif difference == best_difference:
            target_area = image_size**2 * ratio[0] * ratio[1]
            if area > 0.5 * target_area:
                best_ratio = ratio

    blocks = best_ratio[0] * best_ratio[1]
    tiles = blocks + int(blocks != 1)
    vision_tokens_per_tile = (image_size // patch_size) ** 2 + 1
    llm_tokens_per_tile = int(
        (image_size // patch_size) ** 2
        * float(config.get("downsample_ratio", 1.0)) ** 2
    )
    text_tokens = read_tokenizer_length(Path(config["_model_path"]), text)
    return {
        "media_type": "image",
        "frames": 1,
        "image_width": width,
        "image_height": height,
        "image_tiles": tiles,
        "patch_rows": tiles * (image_size // patch_size) ** 2,
        "vision_rows": tiles * vision_tokens_per_tile,
        "vision_attention_work": tiles * vision_tokens_per_tile**2,
        "llm_rows": text_tokens + tiles * llm_tokens_per_tile,
        "llm_attention_work": (text_tokens + tiles * llm_tokens_per_tile) ** 2,
        "text_tokens": text_tokens,
        "visual_tokens": tiles * llm_tokens_per_tile,
        "bridge_rows": tiles * llm_tokens_per_tile,
    }


def qwen_counts(model_path: Path, config: dict[str, Any], text: str, video: Path, max_frames: int) -> dict[str, int]:
    """Use the local Qwen processor when available to obtain actual grids."""
    try:
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(
            str(model_path), trust_remote_code=True
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "video", "video": str(video), "nframes": max_frames},
                {"type": "text", "text": text},
            ],
        }]
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            return_video_kwargs=True,
            return_video_metadata=True,
            image_patch_size=int(config["vision_config"]["patch_size"]),
        )
        if video_inputs is None or len(video_inputs) != 1:
            raise ValueError("processor did not return one video tensor")
        video_inputs, video_metadata = zip(*video_inputs)
        inputs = processor(
            text=[prompt],
            images=image_inputs,
            videos=list(video_inputs),
            video_metadata=list(video_metadata),
            **video_kwargs,
            do_resize=False,
            return_tensors="pt",
        )
        grid = inputs.get("video_grid_thw")
        if grid is None:
            raise ValueError("processor output has no video_grid_thw")
        t, h, w = (int(v) for v in grid[0].tolist())
        merge = int(config["vision_config"]["spatial_merge_size"])
        vision_cfg = config["vision_config"]
        vision_rows = t * h * w
        llm_visual_tokens = t * (h // merge) * (w // merge)
        # The model creates cu_seqlens with one spatial sequence per frame;
        # temporal patches are not jointly attended in the visual encoder.
        vision_attention_work = t * (h * w) ** 2
        llm_rows = int(inputs["input_ids"].shape[-1])
        text_tokens = int(inputs["input_ids"].shape[-1]) - llm_visual_tokens
        return {
            "media_type": "video",
            "frames": t,
            "patch_rows": vision_rows,
            "vision_rows": vision_rows,
            "vision_attention_work": vision_attention_work,
            "llm_rows": llm_rows,
            "llm_attention_work": llm_rows ** 2,
            "text_tokens": text_tokens,
            "visual_tokens": llm_visual_tokens,
            "bridge_rows": llm_visual_tokens,
            "vision_height": h,
            "vision_width": w,
        }
    except Exception as exc:  # pragma: no cover - depends on processor/runtime
        print(f"warning: Qwen processor failed for {model_path}: {exc}")
        vision = config["vision_config"]
        llm = config["text_config"]
        rows = max_frames * 16 * 16
        text_tokens = read_tokenizer_length(model_path, text)
        return {
            "media_type": "video",
            "frames": max_frames,
            "patch_rows": rows,
            "vision_rows": rows,
            "vision_attention_work": max_frames * 256**2,
            "llm_rows": text_tokens + max_frames * 64,
            "llm_attention_work": (text_tokens + max_frames * 64) ** 2,
            "text_tokens": text_tokens,
            "visual_tokens": max_frames * 64,
            "bridge_rows": max_frames * 64,
        }


def qwen_image_counts(
    model_path: Path, config: dict[str, Any], text: str, image: Path
) -> dict[str, int | str]:
    """Use the model processor to obtain the actual image token grid."""
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image)},
                {"type": "text", "text": text},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(
        messages,
        image_patch_size=int(config["vision_config"]["patch_size"]),
    )
    if image_inputs is None or len(image_inputs) != 1 or video_inputs is not None:
        raise ValueError("processor did not return exactly one image")
    inputs = processor(
        text=[prompt],
        images=image_inputs,
        videos=None,
        return_tensors="pt",
    )
    grid = inputs.get("image_grid_thw")
    if grid is None:
        raise ValueError("processor output has no image_grid_thw")
    t, h, w = (int(value) for value in grid[0].tolist())
    merge = int(config["vision_config"]["spatial_merge_size"])
    vision_rows = t * h * w
    llm_visual_tokens = t * (h // merge) * (w // merge)
    llm_rows = int(inputs["input_ids"].shape[-1])
    from PIL import Image

    with Image.open(image) as loaded:
        width, height = loaded.size
    return {
        "media_type": "image",
        "frames": 1,
        "image_width": width,
        "image_height": height,
        "image_tiles": 1,
        "patch_rows": vision_rows,
        "vision_rows": vision_rows,
        "vision_attention_work": t * (h * w) ** 2,
        "llm_rows": llm_rows,
        "llm_attention_work": llm_rows**2,
        "text_tokens": llm_rows - llm_visual_tokens,
        "visual_tokens": llm_visual_tokens,
        "bridge_rows": llm_visual_tokens,
        "vision_height": h,
        "vision_width": w,
    }


def component_flops(
    model_path: Path,
    text: str,
    video: Path | None,
    image: Path | None,
    max_frames: int,
    max_tiles: int,
) -> dict[str, Any]:
    config = load_config(model_path)
    config["_model_path"] = str(model_path)
    if config["model_type"] == "internvl_chat":
        counts = (
            internvl_image_counts(config, text, image, max_tiles)
            if image is not None
            else internvl_counts(config, text, max_frames)
        )
        vision_cfg = config["vision_config"]
        llm_cfg = config["llm_config"]
        vision = ComponentConfig(
            int(vision_cfg["hidden_size"]),
            int(vision_cfg["intermediate_size"]),
            int(vision_cfg["num_hidden_layers"]),
            int(vision_cfg["num_attention_heads"]),
            gated_mlp=False,
        )
        llm = ComponentConfig(
            int(llm_cfg["hidden_size"]),
            int(llm_cfg["intermediate_size"]),
            int(llm_cfg["num_hidden_layers"]),
            int(llm_cfg["num_attention_heads"]),
            int(llm_cfg["num_key_value_heads"]),
        )
        vit_linear_flops, vit_attention_flops = transformer_flops(
            vision, counts["vision_rows"], counts["vision_attention_work"]
        )
        llm_linear_flops, llm_attention_flops = transformer_flops(
            llm, counts["llm_rows"], counts["llm_attention_work"]
        )
        patch_flops = conv_flops(
            counts["patch_rows"],
            int(vision_cfg.get("num_channels", 3)),
            int(vision_cfg["patch_size"]) ** 2,
            int(vision_cfg["hidden_size"]),
        )
        bridge_rows = counts["bridge_rows"]
        bridge_input = int(vision_cfg["hidden_size"]) * int(
            1 / float(config["downsample_ratio"])
        ) ** 2
        bridge_flops = matmul_flops(
            bridge_rows, bridge_input, int(llm_cfg["hidden_size"])
        ) + matmul_flops(
            bridge_rows, int(llm_cfg["hidden_size"]), int(llm_cfg["hidden_size"])
        )
    elif config["model_type"] == "qwen3_vl":
        counts = (
            qwen_image_counts(model_path, config, text, image)
            if image is not None
            else qwen_counts(model_path, config, text, video, max_frames)
        )
        vision_cfg = config["vision_config"]
        llm_cfg = config["text_config"]
        vision = ComponentConfig(
            int(vision_cfg["hidden_size"]),
            int(vision_cfg["intermediate_size"]),
            int(vision_cfg["depth"]),
            int(vision_cfg["num_heads"]),
            gated_mlp=False,
        )
        llm = ComponentConfig(
            int(llm_cfg["hidden_size"]),
            int(llm_cfg["intermediate_size"]),
            int(llm_cfg["num_hidden_layers"]),
            int(llm_cfg["num_attention_heads"]),
            int(llm_cfg["num_key_value_heads"]),
        )
        vit_linear_flops, vit_attention_flops = transformer_flops(
            vision, counts["vision_rows"], counts["vision_attention_work"]
        )
        llm_linear_flops, llm_attention_flops = transformer_flops(
            llm, counts["llm_rows"], counts["llm_attention_work"]
        )
        patch_flops = conv_flops(
            counts["patch_rows"],
            int(vision_cfg["in_channels"]),
            int(vision_cfg["temporal_patch_size"])
            * int(vision_cfg["patch_size"]) ** 2,
            int(vision_cfg["hidden_size"]),
        )
        merge = int(vision_cfg["spatial_merge_size"])
        merger_hidden = int(vision_cfg["hidden_size"]) * merge**2
        bridge_rows = counts["bridge_rows"]
        one_merger = matmul_flops(bridge_rows, merger_hidden, merger_hidden)
        one_merger += matmul_flops(
            bridge_rows, merger_hidden, int(vision_cfg["out_hidden_size"])
        )
        deepstack_count = len(vision_cfg.get("deepstack_visual_indexes", []))
        bridge_flops = one_merger * (1 + deepstack_count)
    else:
        raise ValueError(f"unsupported model type: {config['model_type']}")

    return {
        "model": model_path.name,
        **counts,
        "vit_patch_flops": patch_flops,
        "vit_block_linear_flops": vit_linear_flops,
        "vit_linear_flops": patch_flops + vit_linear_flops,
        "llm_linear_flops": llm_linear_flops,
        "vit_attention_flops": vit_attention_flops,
        "llm_attention_flops": llm_attention_flops,
        "bridge_flops": bridge_flops,
        "vit_total_flops": patch_flops + vit_linear_flops + vit_attention_flops,
        "llm_total_flops": llm_linear_flops + llm_attention_flops,
        "visual_path_total_flops": (
            patch_flops + vit_linear_flops + vit_attention_flops + bridge_flops
        ),
        "vit_low_bit_covered_flops": patch_flops + vit_linear_flops,
        "llm_low_bit_covered_flops": llm_linear_flops,
    }


def add_quantized_columns(row: dict[str, Any], weight_bits: int, activation_bits: int) -> None:
    ratio = weight_bits * activation_bits / (16 * 16)
    suffix = f"w{weight_bits}a{activation_bits}"
    vit_linear = int(row["vit_linear_flops"])
    llm_linear = int(row["llm_linear_flops"])
    vit_total = int(row["vit_total_flops"])
    llm_total = int(row["llm_total_flops"])
    bridge = int(row["bridge_flops"])
    joint_linear = vit_linear + llm_linear
    bf16_total = vit_total + llm_total + bridge
    row["bf16_total_flops"] = bf16_total
    row["vit_flops_share_pct"] = vit_total / bf16_total * 100
    row["llm_flops_share_pct"] = llm_total / bf16_total * 100
    row["bridge_flops_share_pct"] = bridge / bf16_total * 100
    row[f"vit_linear_flops_{suffix}"] = vit_linear * ratio
    row[f"llm_linear_flops_{suffix}"] = llm_linear * ratio
    vit_normalized = vit_total - (1 - ratio) * vit_linear
    llm_normalized = llm_total - (1 - ratio) * llm_linear
    row[f"vit_normalized_bit_compute_{suffix}"] = vit_normalized
    row[f"llm_normalized_bit_compute_{suffix}"] = llm_normalized
    row[f"vision_only_normalized_bit_compute_{suffix}"] = (
        vit_normalized + llm_total + bridge
    )
    row[f"llm_only_normalized_bit_compute_{suffix}"] = (
        vit_total + llm_normalized + bridge
    )
    row[f"joint_normalized_bit_compute_{suffix}"] = (
        vit_normalized + llm_normalized + bridge
    )
    row[f"vit_compute_reduction_{suffix}_pct"] = (
        (1 - ratio) * vit_linear / vit_total * 100
    )
    row[f"llm_compute_reduction_{suffix}_pct"] = (
        (1 - ratio) * llm_linear / llm_total * 100
    )
    row[f"joint_compute_reduction_{suffix}_pct"] = (
        (1 - ratio) * joint_linear / bf16_total * 100
    )
    row[f"vision_only_compute_reduction_{suffix}_pct"] = (
        (1 - ratio) * vit_linear / bf16_total * 100
    )
    row[f"llm_only_compute_reduction_{suffix}_pct"] = (
        (1 - ratio) * llm_linear / bf16_total * 100
    )
    row[f"vit_linear_only_reduction_{suffix}_pct"] = (1 - ratio) * 100
    row[f"llm_linear_only_reduction_{suffix}_pct"] = (1 - ratio) * 100
    row[f"joint_linear_only_reduction_{suffix}_pct"] = (1 - ratio) * 100
    visual_total = int(row["visual_path_total_flops"])
    row[f"visual_path_normalized_bit_compute_{suffix}"] = (
        row[f"vit_normalized_bit_compute_{suffix}"] + bridge
    )
    row[f"visual_path_compute_reduction_{suffix}_pct"] = (
        (1 - ratio) * vit_linear / visual_total * 100
    )
    row[f"visual_path_all_normalized_bit_compute_{suffix}"] = (
        row[f"vit_normalized_bit_compute_{suffix}"] + bridge * ratio
    )
    row[f"visual_path_all_quantized_reduction_{suffix}_pct"] = (
        ((1 - ratio) * (vit_linear + bridge) / visual_total) * 100
    )


def summary_row(row: dict[str, Any]) -> dict[str, Any]:
    """Select the Track 3 quantities used in the paper tables."""
    gigaflops = 1.0e9
    vit_total = float(row["vit_total_flops"])
    llm_total = float(row["llm_total_flops"])
    return {
        "model": row["model"],
        "media_type": row["media_type"],
        "vision_temporal_groups": row["frames"],
        "vision_tokens": row["vision_rows"],
        "llm_tokens": row["llm_rows"],
        "vit_original_gflops": vit_total / gigaflops,
        "llm_original_gflops": llm_total / gigaflops,
        "model_original_gflops": row["bf16_total_flops"] / gigaflops,
        "vit_flops_share_pct": row["vit_flops_share_pct"],
        "llm_flops_share_pct": row["llm_flops_share_pct"],
        "bridge_flops_share_pct": row["bridge_flops_share_pct"],
        "vit_low_bit_covered_gflops": row["vit_low_bit_covered_flops"] / gigaflops,
        "llm_low_bit_covered_gflops": row["llm_low_bit_covered_flops"] / gigaflops,
        "bridge_gflops": float(row["bridge_flops"]) / gigaflops,
        "vit_normalized_bit_compute_w8a8_gflops": (
            row["vit_normalized_bit_compute_w8a8"] / gigaflops
        ),
        "llm_normalized_bit_compute_w8a8_gflops": (
            row["llm_normalized_bit_compute_w8a8"] / gigaflops
        ),
        "vision_only_normalized_bit_compute_w8a8_gflops": (
            row["vision_only_normalized_bit_compute_w8a8"] / gigaflops
        ),
        "llm_only_normalized_bit_compute_w8a8_gflops": (
            row["llm_only_normalized_bit_compute_w8a8"] / gigaflops
        ),
        "joint_normalized_bit_compute_w8a8_gflops": (
            row["joint_normalized_bit_compute_w8a8"] / gigaflops
        ),
        "vision_only_compute_reduction_w8a8_pct": (
            row["vision_only_compute_reduction_w8a8_pct"]
        ),
        "llm_only_compute_reduction_w8a8_pct": (
            row["llm_only_compute_reduction_w8a8_pct"]
        ),
        "vit_compute_reduction_w8a8_pct": row["vit_compute_reduction_w8a8_pct"],
        "llm_compute_reduction_w8a8_pct": row["llm_compute_reduction_w8a8_pct"],
        "joint_compute_reduction_w8a8_pct": row["joint_compute_reduction_w8a8_pct"],
        "vit_normalized_bit_compute_w4a8_gflops": (
            row["vit_normalized_bit_compute_w4a8"] / gigaflops
        ),
        "llm_normalized_bit_compute_w4a8_gflops": (
            row["llm_normalized_bit_compute_w4a8"] / gigaflops
        ),
        "vision_only_normalized_bit_compute_w4a8_gflops": (
            row["vision_only_normalized_bit_compute_w4a8"] / gigaflops
        ),
        "llm_only_normalized_bit_compute_w4a8_gflops": (
            row["llm_only_normalized_bit_compute_w4a8"] / gigaflops
        ),
        "joint_normalized_bit_compute_w4a8_gflops": (
            row["joint_normalized_bit_compute_w4a8"] / gigaflops
        ),
        "vision_only_compute_reduction_w4a8_pct": (
            row["vision_only_compute_reduction_w4a8_pct"]
        ),
        "llm_only_compute_reduction_w4a8_pct": (
            row["llm_only_compute_reduction_w4a8_pct"]
        ),
        "vit_compute_reduction_w4a8_pct": row["vit_compute_reduction_w4a8_pct"],
        "llm_compute_reduction_w4a8_pct": row["llm_compute_reduction_w4a8_pct"],
        "joint_compute_reduction_w4a8_pct": row["joint_compute_reduction_w4a8_pct"],
    }


def mode_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per bit-width and component-quantization scope."""
    rows = []
    original = row["bf16_total_flops"] / 1.0e9
    for suffix, setting in (("w8a8", "W8A8"), ("w4a8", "W4A8")):
        for field, mode in (
            ("vision_only", "ViT-only"),
            ("llm_only", "LLM-only"),
            ("joint", "ViT+LLM"),
        ):
            rows.append(
                {
                    "model": row["model"],
                    "setting": setting,
                    "quantized_components": mode,
                    "bf16_original_gflops": original,
                    "normalized_bit_compute_gflops": (
                        row[f"{field}_normalized_bit_compute_{suffix}"] / 1.0e9
                    ),
                    "compute_reduction_pct": (
                        row[f"{field}_compute_reduction_{suffix}_pct"]
                    ),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    media = parser.add_mutually_exclusive_group(required=True)
    media.add_argument("--counts-csv", type=Path, help="Recompute bit-compute from saved model/token FLOP counts")
    media.add_argument("--video", type=Path)
    media.add_argument("--image", type=Path)
    parser.add_argument("--prompt", default='Question:What unusual action is the man next to the table tennis players performing? Option: (A) He is trying to catch the ping pong ball with his mouth. (B) He is tapping his own abdomen. (C) He is trying to balance a paddle on his nose. (D) He is hitting a ping pong ball with his elbow. Only give the best option.')
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--max-tiles", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--modes-output", type=Path)
    parser.add_argument("--model-root", type=Path, default=Path("models"))
    parser.add_argument("--model-map", type=Path, help="JSON mapping model labels to local checkpoint paths")
    parser.add_argument("--vision-scope", choices=("blocks", "blocks-plus-patch"), default="blocks")
    parser.add_argument("--models", nargs="*", choices=tuple(DEFAULT_MODELS), default=list(DEFAULT_MODELS))
    args = parser.parse_args()

    rows = []
    model_paths = json.loads(args.model_map.read_text()) if args.model_map else {name:str(args.model_root / value) for name,value in DEFAULT_MODELS.items()}
    if args.counts_csv:
        with args.counts_csv.open() as f:
            for source in csv.DictReader(f):
                row = {}
                for key,value in source.items():
                    try:
                        row[key] = float(value) if "." in value else int(value)
                    except ValueError:
                        row[key] = value
                rows.append(row)
    else:
        for name in args.models:
            rows.append(component_flops(Path(model_paths[name]), args.prompt, args.video,
                                        args.image, args.max_frames, args.max_tiles))
    for row in rows:
        row["vision_scope"] = args.vision_scope
        row["vit_linear_flops"] = int(row["vit_block_linear_flops"])
        if args.vision_scope == "blocks-plus-patch":
            row["vit_linear_flops"] += int(row["vit_patch_flops"])
        row["vit_low_bit_covered_flops"] = row["vit_linear_flops"]
        add_quantized_columns(row, 8, 8)
        add_quantized_columns(row, 4, 8)

    fields = list(dict.fromkeys(field for row in rows for field in row))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    if args.summary_output:
        summary_rows = [summary_row(row) for row in rows]
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_rows[0])
            writer.writeheader()
            writer.writerows(summary_rows)
    if args.modes_output:
        modes = [mode for row in rows for mode in mode_rows(row)]
        args.modes_output.parent.mkdir(parents=True, exist_ok=True)
        with args.modes_output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=modes[0])
            writer.writeheader()
            writer.writerows(modes)
    writer = csv.DictWriter(__import__("sys").stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
