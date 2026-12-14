"""Qwen3-VL fused Linear shapes used by the operator benchmarks.

The shapes are derived from the local Qwen3-VL 4B/8B/32B model configs and
weight headers.  QKV and Gate/Up are represented as fused Linear operators,
matching the existing benchmark convention.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class LinearShape:
    name: str
    model: str
    model_slug: str
    linear_type: str
    k: int
    n: int
    mquant_down_hadamard: bool = False


QWEN3VL_LINEAR_SHAPES = {
    "qkv4b": LinearShape(
        "QKV_Proj_4B", "Qwen3-VL-4B", "qwen3vl4b", "qkv_proj", 2560, 6144
    ),
    "o4b": LinearShape(
        "O_Proj_4B", "Qwen3-VL-4B", "qwen3vl4b", "o_proj", 4096, 2560
    ),
    "gateup4b": LinearShape(
        "GateUp_4B", "Qwen3-VL-4B", "qwen3vl4b", "gateup", 2560, 19456
    ),
    "down4b": LinearShape(
        "Down_4B",
        "Qwen3-VL-4B",
        "qwen3vl4b",
        "down_proj",
        9728,
        2560,
        True,
    ),
    "qkv8b": LinearShape(
        "QKV_Proj_8B", "Qwen3-VL-8B", "qwen3vl8b", "qkv_proj", 4096, 6144
    ),
    "o8b": LinearShape(
        "O_Proj_8B", "Qwen3-VL-8B", "qwen3vl8b", "o_proj", 4096, 4096
    ),
    "gateup8b": LinearShape(
        "GateUp_8B", "Qwen3-VL-8B", "qwen3vl8b", "gateup", 4096, 24576
    ),
    "down8b": LinearShape(
        "Down_8B",
        "Qwen3-VL-8B",
        "qwen3vl8b",
        "down_proj",
        12288,
        4096,
        True,
    ),
    "qkv32b": LinearShape(
        "QKV_Proj_32B",
        "Qwen3-VL-32B",
        "qwen3vl32b",
        "qkv_proj",
        5120,
        10240,
    ),
    "o32b": LinearShape(
        "O_Proj_32B", "Qwen3-VL-32B", "qwen3vl32b", "o_proj", 8192, 5120
    ),
    "gateup32b": LinearShape(
        "GateUp_32B",
        "Qwen3-VL-32B",
        "qwen3vl32b",
        "gateup",
        5120,
        51200,
    ),
    "down32b": LinearShape(
        "Down_32B",
        "Qwen3-VL-32B",
        "qwen3vl32b",
        "down_proj",
        25600,
        5120,
        True,
    ),
}

QWEN3VL_LINEAR_KEYS = tuple(QWEN3VL_LINEAR_SHAPES)

# Preserve the original short 8B CLI names for existing commands and reports.
LEGACY_8B_LINEAR_SHAPES = {
    "qkv": dataclasses.replace(QWEN3VL_LINEAR_SHAPES["qkv8b"], name="QKV_Proj"),
    "o": dataclasses.replace(QWEN3VL_LINEAR_SHAPES["o8b"], name="O_Proj"),
    "gateup": dataclasses.replace(QWEN3VL_LINEAR_SHAPES["gateup8b"], name="GateUp"),
    "down": dataclasses.replace(QWEN3VL_LINEAR_SHAPES["down8b"], name="Down"),
}

LEGACY_8B_LINEAR_KEYS = tuple(LEGACY_8B_LINEAR_SHAPES)
ALL_LINEAR_SHAPES = {**LEGACY_8B_LINEAR_SHAPES, **QWEN3VL_LINEAR_SHAPES}


__all__ = [
    "ALL_LINEAR_SHAPES",
    "LEGACY_8B_LINEAR_KEYS",
    "LEGACY_8B_LINEAR_SHAPES",
    "LinearShape",
    "QWEN3VL_LINEAR_KEYS",
    "QWEN3VL_LINEAR_SHAPES",
]
