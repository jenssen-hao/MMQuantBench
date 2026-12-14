"""PyTorch-like W8A8 linear layer implemented with Triton.

Quantization scheme:
* activations: dynamic symmetric INT8, one FP32 scale per token/row
* weights: static symmetric INT8, one FP32 scale per output channel
* GEMM: INT8 x INT8 -> INT32, followed by fused dequantization and bias

Example::

    fp = torch.nn.Linear(4096, 6144, device="cuda", dtype=torch.bfloat16)
    linear = W8A8Linear.from_float(fp)
    y = linear(x)

The layer is intended for CUDA inference and does not implement backward.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import triton
import triton.language as tl


@triton.jit
def _quantize_activation_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K

    x = tl.load(x_ptr + row * K + offsets, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(absmax / 127.0, 1.0e-8)

    normalized = x / scale
    rounded = tl.where(normalized >= 0.0, normalized + 0.5, normalized - 0.5)
    rounded = tl.maximum(-127.0, tl.minimum(127.0, rounded))
    q = rounded.to(tl.int8)

    tl.store(q_ptr + row * K + offsets, q, mask=mask)
    tl.store(scale_ptr + row, scale)


_BASELINE_GEMM_CONFIGS = [
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64},
        num_warps=4,
        num_stages=4,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32},
        num_warps=8,
        num_stages=3,
    ),
]

_EXPANDED_GEMM_CONFIGS = [
    # Small M.
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 32},
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 128},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 256, "BLOCK_K": 64},
        num_warps=8,
        num_stages=2,
    ),
    # Medium M.
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64},
        num_warps=4,
        num_stages=4,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 32},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 128},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 256, "BLOCK_K": 64},
        num_warps=8,
        num_stages=2,
    ),
    # Large M.
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64},
        num_warps=8,
        num_stages=3,
    ),
]

_GEMM_CONFIGS = (
    _BASELINE_GEMM_CONFIGS
    if os.environ.get("TRITON_CONFIG_SET") == "baseline"
    else _EXPANDED_GEMM_CONFIGS
)


@triton.autotune(configs=_GEMM_CONFIGS, key=["M", "N", "K"])
@triton.jit
def _w8a8_gemm_kernel(
    a_ptr,
    a_scale_ptr,
    b_ptr,
    b_scale_ptr,
    bias_ptr,
    output_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # Grouped ordering improves L2 reuse between neighboring output tiles.
    GROUP_M: tl.constexpr = 8
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + pid_in_group % group_size_m
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k_start in range(0, K, BLOCK_K):
        current_k = k_start + offs_k
        a = tl.load(
            a_ptr
            + offs_m[:, None] * stride_am
            + current_k[None, :] * stride_ak,
            mask=mask_m[:, None] & (current_k[None, :] < K),
            other=0,
        )
        b = tl.load(
            b_ptr
            + current_k[:, None] * stride_bk
            + offs_n[None, :] * stride_bn,
            mask=(current_k[:, None] < K) & mask_n[None, :],
            other=0,
        )
        accumulator = tl.dot(a, b, accumulator)

    activation_scale = tl.load(
        a_scale_ptr + offs_m, mask=mask_m, other=0.0
    ).to(tl.float32)
    weight_scale = tl.load(
        b_scale_ptr + offs_n, mask=mask_n, other=0.0
    ).to(tl.float32)
    output = (
        accumulator.to(tl.float32)
        * activation_scale[:, None]
        * weight_scale[None, :]
    )

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
        output += bias[None, :]

    output_ptrs = (
        output_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    )
    tl.store(output_ptrs, output, mask=mask_m[:, None] & mask_n[None, :])


def quantize_activation(input: Tensor) -> Tuple[Tensor, Tensor]:
    """Dynamically quantize a CUDA ``[M, K]`` tensor with one scale per row."""
    if not input.is_cuda:
        raise ValueError("activation quantization requires a CUDA tensor")
    if input.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got shape {tuple(input.shape)}")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"expected fp16, bf16, or fp32 input, got {input.dtype}")

    input = input.contiguous()
    M, K = input.shape
    quantized = torch.empty((M, K), dtype=torch.int8, device=input.device)
    scale = torch.empty(M, dtype=torch.float32, device=input.device)
    if M == 0:
        return quantized, scale

    block_k = triton.next_power_of_2(K)
    _quantize_activation_kernel[(M,)](
        input,
        quantized,
        scale,
        K=K,
        BLOCK_K=block_k,
        num_warps=8,
    )
    return quantized, scale


@torch.no_grad()
def quantize_weight(weight: Tensor) -> Tuple[Tensor, Tensor]:
    """Per-output-channel quantize an ``[N, K]`` Linear weight to INT8.

    The returned quantized weight is transposed to the GEMM-friendly ``[K, N]``
    layout. Weight quantization is an offline operation and may run on CPU or GPU.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected a 2D weight, got shape {tuple(weight.shape)}")

    weight_fp32 = weight.float()
    scale = weight_fp32.abs().amax(dim=1).clamp_min(1.0e-8) / 127.0
    quantized = torch.round(weight_fp32 / scale[:, None]).clamp_(-127, 127)
    quantized_kn = quantized.to(torch.int8).t().contiguous()
    return quantized_kn, scale.to(torch.float32).contiguous()


def w8a8_gemm(
    quantized_input: Tensor,
    activation_scale: Tensor,
    quantized_weight: Tensor,
    weight_scale: Tensor,
    bias: Optional[Tensor] = None,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Run W8A8 GEMM on an already per-token-quantized ``[M, K]`` input."""
    if not quantized_input.is_cuda or quantized_input.ndim != 2:
        raise ValueError("quantized_input must be a 2D CUDA tensor")
    if quantized_input.dtype != torch.int8:
        raise TypeError("quantized_input must have dtype torch.int8")
    if quantized_weight.dtype != torch.int8 or quantized_weight.ndim != 2:
        raise TypeError("quantized_weight must be a 2D torch.int8 tensor")
    if activation_scale.dtype != torch.float32 or weight_scale.dtype != torch.float32:
        raise TypeError("activation_scale and weight_scale must be torch.float32")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"unsupported output dtype: {output_dtype}")

    M, K = quantized_input.shape
    if quantized_weight.shape[0] != K:
        raise ValueError("quantized_weight must have shape [K, N]")
    N = quantized_weight.shape[1]
    if activation_scale.shape != (M,):
        raise ValueError(f"activation_scale must have shape {(M,)}")
    if weight_scale.shape != (N,):
        raise ValueError(f"weight_scale must have shape {(N,)}")
    tensors = (quantized_input, activation_scale, quantized_weight, weight_scale)
    if any(t.device != quantized_input.device for t in tensors):
        raise ValueError("all inputs must be on the same CUDA device")
    if bias is not None and (bias.shape != (N,) or bias.device != quantized_input.device):
        raise ValueError(f"bias must be on the input device with shape {(N,)}")

    output = torch.empty((M, N), dtype=output_dtype, device=quantized_input.device)
    if M == 0:
        return output

    q_input = quantized_input.contiguous()
    q_weight = quantized_weight.contiguous()
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
    )
    # Supply a valid dummy pointer when bias is disabled; HAS_BIAS removes loads.
    bias_ptr = bias if bias is not None else output
    _w8a8_gemm_kernel[grid](
        q_input,
        activation_scale,
        q_weight,
        weight_scale,
        bias_ptr,
        output,
        M,
        N=N,
        K=K,
        stride_am=q_input.stride(0),
        stride_ak=q_input.stride(1),
        stride_bk=q_weight.stride(0),
        stride_bn=q_weight.stride(1),
        stride_om=output.stride(0),
        stride_on=output.stride(1),
        HAS_BIAS=bias is not None,
    )
    return output


def w8a8_linear(
    input: Tensor,
    quantized_weight: Tensor,
    weight_scale: Tensor,
    bias: Optional[Tensor] = None,
) -> Tensor:
    """Functional W8A8 operation analogous to ``torch.nn.functional.linear``."""
    if not input.is_cuda or input.ndim < 1:
        raise ValueError("input must be a CUDA tensor with at least one dimension")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"unsupported input dtype: {input.dtype}")

    K = input.shape[-1]
    if quantized_weight.ndim != 2 or quantized_weight.shape[0] != K:
        raise ValueError("quantized_weight must have shape [in_features, out_features]")
    N = quantized_weight.shape[1]
    leading_shape = input.shape[:-1]
    M = math.prod(leading_shape)
    if M == 0:
        return torch.empty((*leading_shape, N), dtype=input.dtype, device=input.device)

    input_2d = input.reshape(M, K).contiguous()
    q_input, activation_scale = quantize_activation(input_2d)
    output = w8a8_gemm(
        q_input,
        activation_scale,
        quantized_weight,
        weight_scale,
        bias,
        output_dtype=input.dtype,
    )
    return output.reshape(*leading_shape, N)


class W8A8Linear(nn.Module):
    """Inference-only W8A8 replacement for ``torch.nn.Linear``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quantized_weight: Tensor,
        weight_scale: Tensor,
        bias: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        if quantized_weight.shape != (in_features, out_features):
            raise ValueError(
                "quantized_weight must have shape "
                f"{(in_features, out_features)}, got {tuple(quantized_weight.shape)}"
            )
        if weight_scale.shape != (out_features,):
            raise ValueError(f"weight_scale must have shape {(out_features,)}")
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("quantized_weight", quantized_weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.no_grad()
    def from_float(cls, module: nn.Linear) -> "W8A8Linear":
        """Quantize and construct from an existing ``torch.nn.Linear``."""
        if not isinstance(module, nn.Linear):
            raise TypeError(f"expected nn.Linear, got {type(module).__name__}")
        quantized_weight, weight_scale = quantize_weight(module.weight.detach())
        bias = module.bias.detach().clone() if module.bias is not None else None
        return cls(
            module.in_features,
            module.out_features,
            quantized_weight,
            weight_scale,
            bias,
        )

    def forward(self, input: Tensor) -> Tensor:
        return w8a8_linear(
            input,
            self.quantized_weight,
            self.weight_scale,
            self.bias,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, activation_quant=per_token, "
            "weight_quant=per_output_channel"
        )


__all__ = [
    "W8A8Linear",
    "quantize_activation",
    "quantize_weight",
    "w8a8_gemm",
    "w8a8_linear",
]
