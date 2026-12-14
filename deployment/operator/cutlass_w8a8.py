"""Lazy loader and Python wrapper for the local CUTLASS W8A8 extension."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.cpp_extension import load


_ROOT = Path(__file__).resolve().parent
_CUTLASS_CANDIDATES = (
    Path(os.environ["CUTLASS_PATH"]) if "CUTLASS_PATH" in os.environ else None,
    Path("/usr/local/cutlass"),
)


def _find_cutlass_include() -> Path:
    for root in _CUTLASS_CANDIDATES:
        if root is None:
            continue
        # Accept either the CUTLASS repository root or its include directory.
        include = root if (root / "cutlass" / "cutlass.h").is_file() else root / "include"
        if (include / "cutlass" / "cutlass.h").is_file():
            return include.resolve()
    raise RuntimeError(
        "CUTLASS headers were not found. Set CUTLASS_PATH to a CUTLASS repository "
        "root (or its include directory)."
    )


@lru_cache(maxsize=1)
def _extension():
    include = _find_cutlass_include()
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    # The extension cache is managed by PyTorch. A rebuild only occurs when the
    # source, compiler flags, PyTorch, CUDA, or Python ABI changes.
    return load(
        name="mmquantbench_cutlass_w8a8",
        sources=[str(_ROOT / "cutlass_w8a8_kernel.cu")],
        extra_include_paths=[str(include)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        # The active Conda environment ships an older libstdc++ than the host
        # GCC. Static runtime linkage keeps the extension self-contained.
        extra_ldflags=["-static-libstdc++", "-static-libgcc"],
        with_cuda=True,
        verbose=os.environ.get("CUTLASS_W8A8_VERBOSE", "0") == "1",
    )


def cutlass_w8a8_gemm(
    quantized_input: Tensor,
    activation_scale: Tensor,
    quantized_weight_nk: Tensor,
    weight_scale: Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """CUTLASS W8A8 GEMM with rowwise/columnwise dequantization.

    Args:
        quantized_input: contiguous INT8 ``[M, K]``.
        activation_scale: contiguous FP32/BF16 scalar or ``[M]`` scales.
        quantized_weight_nk: contiguous INT8 ``[N, K]``. It is interpreted as
            a column-major logical ``[K, N]`` CUTLASS B matrix without a copy.
        weight_scale: contiguous FP32 ``[N]`` per-output-channel scales.
        output_dtype: BF16 or FP16.
    """
    if output_dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("CUTLASS W8A8 output_dtype must be bfloat16 or float16")
    if quantized_input.dtype != torch.int8 or quantized_input.ndim != 2:
        raise TypeError("quantized_input must be a 2D INT8 tensor")
    if quantized_weight_nk.dtype != torch.int8 or quantized_weight_nk.ndim != 2:
        raise TypeError("quantized_weight_nk must be a 2D INT8 tensor")
    if activation_scale.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("activation_scale must be FP32 or BF16")
    if weight_scale.dtype != torch.float32:
        raise TypeError("weight_scale must be FP32")
    if not all(
        t.is_cuda
        for t in (quantized_input, activation_scale, quantized_weight_nk, weight_scale)
    ):
        raise ValueError("all CUTLASS W8A8 inputs must be CUDA tensors")

    M, K = quantized_input.shape
    N, weight_k = quantized_weight_nk.shape
    if weight_k != K:
        raise ValueError(f"weight must have K={K}, got {weight_k}")
    if activation_scale.numel() not in (1, M) or weight_scale.shape != (N,):
        raise ValueError("scale shapes must be scalar/[M] and [N]")
    device = quantized_input.device
    if any(
        t.device != device
        for t in (activation_scale, quantized_weight_nk, weight_scale)
    ):
        raise ValueError("all CUTLASS W8A8 inputs must be on the same device")

    dtype_code = 0 if output_dtype == torch.bfloat16 else 1
    return _extension().w8a8_gemm(
        quantized_input.contiguous(),
        activation_scale.contiguous(),
        quantized_weight_nk.contiguous(),
        weight_scale.contiguous(),
        dtype_code,
    )


def cutlass_affine_w8a8_gemm(
    signed_input: Tensor,
    activation_scale: Tensor,
    input_row_sum: Tensor,
    signed_weight_nk: Tensor,
    weight_scale: Tensor,
    weight_column_sum: Tensor,
) -> Tensor:
    """Centered-unsigned affine W8A8 using signed CUTLASS Tensor Cores.

    Both uint8 operands are encoded as ``signed = uint8 - 128``. For the
    MASQuant zero-point 127, the extension applies the exact correction
    ``dot + row_sum + column_sum + K`` before BF16 dequantization.
    """
    M, K = signed_input.shape
    N, weight_k = signed_weight_nk.shape
    if weight_k != K:
        raise ValueError("affine weight must have shape [N,K]")
    expected = (
        signed_input.dtype == torch.int8
        and signed_weight_nk.dtype == torch.int8
        and activation_scale.dtype == torch.bfloat16
        and weight_scale.dtype == torch.bfloat16
        and input_row_sum.dtype == torch.int32
        and weight_column_sum.dtype == torch.int32
        and activation_scale.shape == (M,)
        and weight_scale.shape == (N,)
        and input_row_sum.shape == (M,)
        and weight_column_sum.shape == (N,)
    )
    if not expected:
        raise TypeError("invalid affine W8A8 dtype or scale/sum shape")
    return _extension().w8a8_affine_gemm(
        signed_input.contiguous(),
        activation_scale.contiguous(),
        input_row_sum.contiguous(),
        signed_weight_nk.contiguous(),
        weight_scale.contiguous(),
        weight_column_sum.contiguous(),
    )


def cutlass_int8_gemm(quantized_input: Tensor, quantized_weight_nk: Tensor) -> Tensor:
    """Run only CUTLASS INT8 GEMM and return the INT32 ``[M,N]`` accumulator."""
    return _extension().int8_gemm(
        quantized_input.contiguous(), quantized_weight_nk.contiguous()
    )


def dequantize_symmetric(
    accumulator: Tensor,
    activation_scale: Tensor,
    weight_scale: Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Apply scalar/per-row and per-column symmetric scales."""
    if output_dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("output_dtype must be bfloat16 or float16")
    dtype_code = 0 if output_dtype == torch.bfloat16 else 1
    return _extension().dequantize_symmetric(
        accumulator.contiguous(),
        activation_scale.contiguous(),
        weight_scale.contiguous(),
        dtype_code,
    )


def dequantize_affine(
    accumulator: Tensor,
    input_row_sum: Tensor,
    weight_column_sum: Tensor,
    activation_scale: Tensor,
    weight_scale: Tensor,
    k: int,
) -> Tensor:
    """Apply MASQuant zero-point correction and row/column scales."""
    return _extension().dequantize_affine(
        accumulator.contiguous(),
        input_row_sum.contiguous(),
        weight_column_sum.contiguous(),
        activation_scale.contiguous(),
        weight_scale.contiguous(),
        k,
    )


def hadamard_1024(input: Tensor) -> Tensor:
    """First MQuant stage: 12 independent normalized 1024-point FHTs."""
    return _extension().hadamard_1024(input.contiguous())


def hadamard_mix12(input: Tensor, had12: Tensor) -> Tensor:
    """Second MQuant stage: mix the 12 FHT groups with a 12x12 Hadamard."""
    return _extension().hadamard_mix12(input.contiguous(), had12.contiguous())


def hadamard_power2(input: Tensor, groups: int) -> Tensor:
    """Apply normalized power-of-two FHTs to ``groups`` contiguous chunks."""
    if not isinstance(groups, int) or groups <= 0:
        raise ValueError("Hadamard group count must be a positive integer")
    return _extension().hadamard_power2(input.contiguous(), groups)


def hadamard_mix(input: Tensor, had_small: Tensor) -> Tensor:
    """Mix grouped FHT results with an exact small INT8 Hadamard matrix."""
    return _extension().hadamard_mix(input.contiguous(), had_small.contiguous())


__all__ = [
    "cutlass_w8a8_gemm",
    "cutlass_affine_w8a8_gemm",
    "cutlass_int8_gemm",
    "dequantize_affine",
    "dequantize_symmetric",
    "hadamard_1024",
    "hadamard_mix",
    "hadamard_mix12",
    "hadamard_power2",
]
