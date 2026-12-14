"""A small, PyTorch-like W4A8 linear layer implemented with Triton.

Weight format
-------------
* signed symmetric INT4, group-wise along K (the input dimension)
* two consecutive K values are packed into one uint8
* packed_weight has shape [K // 2, N]
* weight_scale has shape [K // group_size, N]

Activations are dynamically quantized to INT8 with one scale per flattened
input row.  The GEMM computes one INT32 tensor-core dot product per weight
group and applies the activation/weight scales while accumulating in FP32.

Typical usage::

    fp = torch.nn.Linear(4096, 6144, bias=False, device="cuda",
                         dtype=torch.float16)
    linear = W4A8Linear.from_float(fp, group_size=128)
    y = linear(x)

This implementation targets NVIDIA GPUs and favors clarity plus reasonable
prefill performance.  Very small-M decoding is better served by a dedicated
GEMV kernel.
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

    # Round half away from zero. Avoiding libdevice keeps this portable across
    # Triton releases; weight quantization happens offline and need not match it.
    normalized = x / scale
    rounded = tl.where(normalized >= 0.0, normalized + 0.5, normalized - 0.5)
    rounded = tl.maximum(-127.0, tl.minimum(127.0, rounded))
    q = rounded.to(tl.int8)

    tl.store(q_ptr + row * K + offsets, q, mask=mask)
    tl.store(scale_ptr + row, scale)


_BASELINE_GEMM_CONFIGS = [
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 128}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=3),
]

_EXPANDED_GEMM_CONFIGS = [
    # Small M: favor narrow M tiles and enough N work per program.
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 128}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 256}, num_warps=8, num_stages=2),
    # Medium M.
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 128}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 128}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 256}, num_warps=8, num_stages=2),
    # Large M: larger M tiles reduce launch and repeated weight-unpack work.
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
]

# The environment switch exists for reproducible before/after benchmarking.
# Normal users should leave it unset and use the expanded search space.
_GEMM_CONFIGS = (
    _BASELINE_GEMM_CONFIGS
    if os.environ.get("TRITON_CONFIG_SET") == "baseline"
    else _EXPANDED_GEMM_CONFIGS
)


@triton.autotune(configs=_GEMM_CONFIGS, key=["M", "N", "K"])
@triton.jit
def _w4a8_gemm_kernel(
    a_ptr,
    a_scale_ptr,
    b_packed_ptr,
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
    stride_sg: tl.constexpr,
    stride_sn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    GROUP_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # Group output tiles along M to improve L2 reuse.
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
    offs_gk = tl.arange(0, GROUP_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    activation_scale = tl.load(
        a_scale_ptr + offs_m, mask=mask_m, other=0.0
    ).to(tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(0, K // GROUP_K):
        offs_k = g * GROUP_K + offs_gk
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=mask_m[:, None],
            other=0,
        )

        packed = tl.load(
            b_packed_ptr
            + (offs_k[:, None] // 2) * stride_bk
            + offs_n[None, :] * stride_bn,
            mask=mask_n[None, :],
            other=0,
        )
        shift = (offs_k[:, None] & 1) * 4
        nibble = (packed >> shift) & 0xF
        b = tl.where(nibble >= 8, nibble.to(tl.int32) - 16, nibble).to(tl.int8)

        partial = tl.dot(a, b)
        weight_scale = tl.load(
            b_scale_ptr + g * stride_sg + offs_n * stride_sn,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        accumulator += (
            partial.to(tl.float32)
            * activation_scale[:, None]
            * weight_scale[None, :]
        )

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
        accumulator += bias[None, :]

    output_ptrs = (
        output_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    )
    tl.store(output_ptrs, accumulator, mask=mask_m[:, None] & mask_n[None, :])


def quantize_activation(x: Tensor) -> Tuple[Tensor, Tensor]:
    """Dynamically quantize a contiguous CUDA matrix to per-row INT8."""
    if not x.is_cuda:
        raise ValueError("W4A8 activation quantization requires a CUDA tensor")
    if x.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got shape {tuple(x.shape)}")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"expected fp16, bf16, or fp32 input, got {x.dtype}")

    x = x.contiguous()
    M, K = x.shape
    q = torch.empty((M, K), dtype=torch.int8, device=x.device)
    scale = torch.empty(M, dtype=torch.float32, device=x.device)
    if M == 0:
        return q, scale

    block_k = triton.next_power_of_2(K)
    _quantize_activation_kernel[(M,)](
        x, q, scale, K=K, BLOCK_K=block_k, num_warps=8
    )
    return q, scale


@torch.no_grad()
def quantize_weight(weight: Tensor, group_size: int = 128) -> Tuple[Tensor, Tensor]:
    """Quantize an ``[out_features, in_features]`` weight to packed INT4."""
    if weight.ndim != 2:
        raise ValueError(f"expected a 2D weight, got shape {tuple(weight.shape)}")
    N, K = weight.shape
    if group_size < 16 or group_size % 16:
        raise ValueError("group_size must be a multiple of 16 and at least 16")
    if K % group_size:
        raise ValueError(f"in_features={K} must be divisible by group_size={group_size}")
    if K % 2:
        raise ValueError("in_features must be even for two-values-per-byte packing")

    grouped = weight.float().reshape(N, K // group_size, group_size)
    scales = grouped.abs().amax(dim=-1).clamp_min(1.0e-8) / 7.0
    q = torch.round(grouped / scales.unsqueeze(-1)).clamp_(-8, 7)
    q_kn = q.to(torch.int8).reshape(N, K).t().contiguous()

    low = q_kn[0::2].to(torch.int16) & 0xF
    high = q_kn[1::2].to(torch.int16) & 0xF
    packed = (low | (high << 4)).to(torch.uint8).contiguous()
    return packed, scales.t().to(torch.float16).contiguous()


def w4a8_linear(
    input: Tensor,
    packed_weight: Tensor,
    weight_scale: Tensor,
    bias: Optional[Tensor] = None,
    *,
    group_size: int = 128,
) -> Tensor:
    """Functional W4A8 linear operation, analogous to ``torch.nn.functional.linear``."""
    if not input.is_cuda:
        raise ValueError("W4A8Linear requires CUDA input")
    if input.ndim < 1:
        raise ValueError("input must have at least one dimension")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"unsupported input dtype: {input.dtype}")
    if packed_weight.dtype != torch.uint8:
        raise TypeError("packed_weight must have dtype torch.uint8")
    if not (input.device == packed_weight.device == weight_scale.device):
        raise ValueError("input, packed_weight, and weight_scale must be on one device")

    K = input.shape[-1]
    if packed_weight.ndim != 2 or packed_weight.shape[0] * 2 != K:
        raise ValueError("packed_weight must have shape [in_features // 2, out_features]")
    N = packed_weight.shape[1]
    if weight_scale.shape != (K // group_size, N):
        raise ValueError(
            f"weight_scale must have shape {(K // group_size, N)}, "
            f"got {tuple(weight_scale.shape)}"
        )
    if bias is not None and (bias.shape != (N,) or bias.device != input.device):
        raise ValueError(f"bias must be on the input device with shape {(N,)}")

    leading_shape = input.shape[:-1]
    M = math.prod(leading_shape)
    if M == 0:
        return torch.empty((*leading_shape, N), dtype=input.dtype, device=input.device)

    input_2d = input.reshape(M, K).contiguous()
    q, activation_scale = quantize_activation(input_2d)
    output = w4a8_gemm(
        q,
        activation_scale,
        packed_weight,
        weight_scale,
        bias,
        group_size=group_size,
        output_dtype=input.dtype,
    )
    return output.reshape(*leading_shape, N)


def w4a8_gemm(
    quantized_input: Tensor,
    activation_scale: Tensor,
    packed_weight: Tensor,
    weight_scale: Tensor,
    bias: Optional[Tensor] = None,
    *,
    group_size: int = 128,
    output_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Run only the GEMM for an already per-token-quantized activation.

    This lower-level entry point is useful when dynamic quantization and GEMM
    need to be scheduled or benchmarked separately. ``quantized_input`` is
    ``[M, K]`` INT8 and ``activation_scale`` contains one FP32 scale per row.
    """
    if not quantized_input.is_cuda or quantized_input.ndim != 2:
        raise ValueError("quantized_input must be a 2D CUDA tensor")
    if quantized_input.dtype != torch.int8:
        raise TypeError("quantized_input must have dtype torch.int8")
    if activation_scale.dtype != torch.float32:
        raise TypeError("activation_scale must have dtype torch.float32")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"unsupported output dtype: {output_dtype}")

    M, K = quantized_input.shape
    if K % group_size:
        raise ValueError(f"K={K} must be divisible by group_size={group_size}")
    if activation_scale.shape != (M,):
        raise ValueError(f"activation_scale must have shape {(M,)}")
    if packed_weight.ndim != 2 or packed_weight.shape[0] * 2 != K:
        raise ValueError("packed_weight must have shape [K // 2, N]")
    N = packed_weight.shape[1]
    if weight_scale.shape != (K // group_size, N):
        raise ValueError(f"weight_scale must have shape {(K // group_size, N)}")
    tensors = (quantized_input, activation_scale, packed_weight, weight_scale)
    if any(t.device != quantized_input.device for t in tensors):
        raise ValueError("all inputs must be on the same CUDA device")
    if bias is not None and (bias.shape != (N,) or bias.device != quantized_input.device):
        raise ValueError(f"bias must be on the input device with shape {(N,)}")

    output = torch.empty((M, N), dtype=output_dtype, device=quantized_input.device)
    if M == 0:
        return output
    q = quantized_input.contiguous()
    output_2d = output

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
    )
    # A valid pointer is still supplied when HAS_BIAS=False; it is never loaded.
    bias_ptr = bias if bias is not None else output_2d
    _w4a8_gemm_kernel[grid](
        q,
        activation_scale,
        packed_weight,
        weight_scale,
        bias_ptr,
        output_2d,
        M,
        N=N,
        K=K,
        stride_am=q.stride(0),
        stride_ak=q.stride(1),
        stride_bk=packed_weight.stride(0),
        stride_bn=packed_weight.stride(1),
        stride_sg=weight_scale.stride(0),
        stride_sn=weight_scale.stride(1),
        stride_om=output_2d.stride(0),
        stride_on=output_2d.stride(1),
        GROUP_K=group_size,
        HAS_BIAS=bias is not None,
    )
    return output_2d


class W4A8Linear(nn.Module):
    """Drop-in-style quantized replacement for ``torch.nn.Linear``.

    Construct it most conveniently with :meth:`from_float`. Packed weights are
    registered as buffers, so ``state_dict()``, ``to(device)`` and serialization
    work like they do for normal PyTorch modules. This is an inference-only layer.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed_weight: Tensor,
        weight_scale: Tensor,
        bias: Optional[Tensor] = None,
        group_size: int = 128,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.no_grad()
    def from_float(cls, module: nn.Linear, group_size: int = 128) -> "W4A8Linear":
        """Create a W4A8 layer from an existing ``torch.nn.Linear``."""
        if not isinstance(module, nn.Linear):
            raise TypeError(f"expected nn.Linear, got {type(module).__name__}")
        packed, scales = quantize_weight(module.weight.detach(), group_size)
        bias = module.bias.detach().clone() if module.bias is not None else None
        return cls(
            module.in_features,
            module.out_features,
            packed,
            scales,
            bias,
            group_size,
        )

    def forward(self, input: Tensor) -> Tensor:
        return w4a8_linear(
            input,
            self.packed_weight,
            self.weight_scale,
            self.bias,
            group_size=self.group_size,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, group_size={self.group_size}"
        )


__all__ = [
    "W4A8Linear",
    "quantize_activation",
    "quantize_weight",
    "w4a8_gemm",
    "w4a8_linear",
]
