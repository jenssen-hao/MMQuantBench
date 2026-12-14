"""Numerically correct Track 5 centered-affine activation quantization.

The original Track 5 benchmark added the unsigned zero point before converting
the rounded value to an integer.  The shifted values are positive, so the
conversion behaves like floor and biases nearly every negative logical code
down by one.  This kernel rounds the signed value first, then applies the signed
storage offset expected by the unchanged CUTLASS affine epilogue.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice


@triton.jit
def _corrected_affine_per_token_quant_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    row_sum_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    values = tl.load(x_ptr + row * K + offsets, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.max(tl.abs(values), axis=0)
    scale = tl.maximum(absmax / 127.0, 1.0e-8)

    # Match torch.round used by the MBQ/QIG fake-quant reference.  The logical
    # signed code must be materialized before subtracting the storage offset.
    logical = libdevice.rint(values / scale)
    logical = tl.maximum(-127.0, tl.minimum(127.0, logical)).to(tl.int32)
    encoded = (logical - 1).to(tl.int8)

    tl.store(q_ptr + row * K + offsets, encoded, mask=mask)
    tl.store(scale_ptr + row, scale)
    row_sum = tl.sum(tl.where(mask, encoded.to(tl.int32), 0), axis=0)
    tl.store(row_sum_ptr + row, row_sum)


def corrected_affine_per_token_quantize(input: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Quantize CUDA BF16 rows to signed-encoded logical INT8 values."""
    if input.ndim != 2 or not input.is_cuda or input.dtype != torch.bfloat16:
        raise TypeError("input must be a CUDA BF16 [M,K] tensor")
    input = input.contiguous()
    rows, width = input.shape
    output = torch.empty_like(input, dtype=torch.int8)
    scale = torch.empty(rows, device=input.device, dtype=torch.bfloat16)
    row_sum = torch.empty(rows, device=input.device, dtype=torch.int32)
    if rows:
        block_k = triton.next_power_of_2(width)
        _corrected_affine_per_token_quant_kernel[(rows,)](
            input,
            output,
            scale,
            row_sum,
            K=width,
            BLOCK_K=block_k,
            num_warps=8,
        )
    return output, scale, row_sum


__all__ = ["corrected_affine_per_token_quantize"]
