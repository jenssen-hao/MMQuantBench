"""Lazy loader for the experimental affine W8A8 M=1 DP4A kernel."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.cpp_extension import load


_ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _extension():
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    return load(
        name="qwen3vl_affine_w8a8_m1_dp4a",
        sources=[str(_ROOT / "w8a8_m1_dp4a_kernel.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        extra_ldflags=["-static-libstdc++", "-static-libgcc"],
        with_cuda=True,
        verbose=os.environ.get("W8A8_M1_VERBOSE", "0") == "1",
    )


def affine_w8a8_m1_dp4a(
    signed_input: Tensor,
    activation_scale: Tensor,
    input_row_sum: Tensor,
    signed_weight_nk: Tensor,
    weight_scale: Tensor,
    weight_column_sum: Tensor,
    *,
    warps_per_block: int = 16,
) -> Tensor:
    """Run exact corrected-affine W8A8 for a single input row."""

    return _extension().affine_w8a8_m1_dp4a(
        signed_input.contiguous(),
        activation_scale.contiguous(),
        input_row_sum.contiguous(),
        signed_weight_nk.contiguous(),
        weight_scale.contiguous(),
        weight_column_sum.contiguous(),
        warps_per_block,
    )


def select_warps_per_block(output_features: int) -> int:
    """Select the measured A800 launch shape for a Qwen3-VL decode GEMV."""

    if output_features <= 0:
        raise ValueError("output_features must be positive")
    return 8 if output_features <= 1024 else 16


def affine_w8a8_m1_dp4a_auto(
    signed_input: Tensor,
    activation_scale: Tensor,
    input_row_sum: Tensor,
    signed_weight_nk: Tensor,
    weight_scale: Tensor,
    weight_column_sum: Tensor,
) -> Tensor:
    """Run the M=1 kernel with the measured A800 warp-count dispatch."""

    return affine_w8a8_m1_dp4a(
        signed_input,
        activation_scale,
        input_row_sum,
        signed_weight_nk,
        weight_scale,
        weight_column_sum,
        warps_per_block=select_warps_per_block(signed_weight_nk.shape[0]),
    )


__all__ = [
    "affine_w8a8_m1_dp4a",
    "affine_w8a8_m1_dp4a_auto",
    "select_warps_per_block",
]
