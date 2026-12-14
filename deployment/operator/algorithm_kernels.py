"""Runtime preprocessing kernels shared by the algorithm-level benchmarks."""

from __future__ import annotations

import base64
import dataclasses
import functools
from typing import Tuple
import math
import zlib

import torch
from torch import Tensor
import triton
import triton.language as tl


@dataclasses.dataclass(frozen=True)
class MQuantHadamardConfig:
    """MQuant online-Hadamard shape after optional Down input padding."""

    original_k: int
    effective_k: int
    groups: int
    power2_size: int


MQUANT_DOWN_HADAMARD_CONFIGS = {
    # Qwen3-VL-4B: MQuant pads the original intermediate width to 156 * 64.
    9728: MQuantHadamardConfig(9728, 9984, 156, 64),
    # Qwen3-VL-8B: no padding.
    12288: MQuantHadamardConfig(12288, 12288, 12, 1024),
    # Qwen3-VL-32B: MQuant pads 25600 to the smallest supported K * 2^p.
    25600: MQuantHadamardConfig(25600, 26624, 52, 512),
}


# Packed row-major signs from MQuant/QuaRot's exact H12, H52 and H156 matrices.
# H100 is retained as a generic deterministic Paley type-II matrix but is not
# used by the supported Qwen3-VL MQuant configs. Packing keeps the source
# compact while preserving exact INT8 +/-1 matrices for CUDA mixing.
_PACKED_HADAMARD_SIGNS = {
    12: "eNpj3LBD/Pqj6Jru/Iu6O0W3Pw67AwBWZQmj",
    52: "eJwBUgGt/uUpfizTkKA8xc9lEhKVh/i5TEKi8hB/l0FIVD7i6zIImcpHPF0OIVP5iKdLIXQqH/F0IYRP5SOaroTgqX4E05UQPNWPZDoSkqf4kUxHQvIUP5ZpSOjAy5O3X6YdWHn29su0AyvP3naZd0Dl3dsu4w6o/HvTZdwhlXtvuow7pnLvTZdw51TuvekC7p6KvTddwN1TtXemG7h56vbOdAM3T91emX7g5OnbK9M0KySUJweOZoWE8uzA0YyQVJ4dKJoRksq7A0UTQlJ5d7BoQkgq5w4WTQhNZdzBognhqYQ7WTQhPBVwN4skhKcC7maRhPDUwN0skFCeGriaBRLK0wPn7WlW/ChPvR3Nih/lubejGfGrPPdWNCN+lffeimbEp/Lee9GM+FTeey3aEZ/Ke49FP+JTae+z6Ed8Ku19Fv0IT7W9zaIf4am3t1nwozz19jQLfpSnNVKtEA==",
    100: "eNol0l1MU3cYx/EWHKQb1ERkSSsdLpg2nLGIHqCAApJdEMpqpRw7ZGxKVsoQJ3RLnA24EsggsokNXZEKKySsjI4Xu2pNs7ACY9gWTmTTFSEzBBiY8LIAxRWhtd3/+XsuenEuen55Pt9gEB4f/g12clpFY++rFYVEJBm01EtVmn8n2aLlbK/kCkWwPRmz+aZUZzC3WTSeaxekEdGC3azRfJPNtbMvx7jID/KvEq8JX96eNx18+nwqIs9Y8iyWTNA16Mkgbaa4D1+QY9LyQu8t3ncT7507f+UMsd+ltnRLlUc2XOgfj+1KPqeIh0sZLvQRQZCFXn0/JEglop88F44WxF99/GSfxDivx+PKAm0lpqSatt2yBuOjkgcwe79leL2LynTuodmz2QEtTycKV8HsNJe6pVu6fGQDzY4W7kqqqItPlzLQ7IWeYZZB9HW7Hc1Opv1o3EritgPNzhujs8iEdyPJAJqt0rwsDS9dzp5Gs99hezrXe/tTndVo9nhuQBtzNlqgQrPRCdR13T2L/A1Wczo6gXjzL3SC5NECdAI0rrVBn6Uo/IXiKgL6BWl521ZZg26ifv3oCYrYb7Gvm6VKTVDuEI1nz2l5Z4nTns4lypTqqm7RisbFgahiIlqoklQVxNtWKuvQCXrusD4GH7rKlET7j401Gh8lbk/FILlvs7a7qLfk6lmQ+6+Up2uq9wu+BDlDB7pzS1AOcnNaJUVc9nT+DnLVBwyiUbG6AOSuiZEPuikb5G6mYTosp/CXhhs9h30gV9+PTkDFLGE5zY42Rtek9YPcac9XdeiVFsuJ58Sb1OuX90DOttIOWdGvslIHcGmhDHj+wMFF1Op/dHtoHw6OmbRl5dqxHPv4CH9Q5hBu4OBCZh64V2e8IGdjMXy2It7sMA6OKY+VrcX5QK6EP0I/vqhSYDnu8VD65EDrB9N4Nr/r+h33pgvklDOMFKU1PRPkCPahkRT0EcEGzC4JnXGgj4BcvC3hsM9cFAtyRGQ7U2GQTX4BcsYDBs6FZ+VWkOuifhMyxTUD0yCna3oRZr7e505Dct1Szt+M+0orF+Son+IOjWQOyhaQnEGkkjNnG93pICeNn4pI3L5XlIfkyIQ/PTSDlHwIcuFGrp316WIFCs6w3nvGIawVF38EcjG61Zkw840+kKvrRidgeJXJILd5cC3uDWdmP8hxWtEJ0E2tIKd/e6C1LKxNhYLrP3qi170pPhU1DHLycGu6nXlpEYIzLPXKHCm1n3WAXFSHe9UZZr4JchV1d4tiz53y5oMcbZZNkuimENw/U/Pl1pPkiB+Cu8apGWioDLkNwQ0Jvulzb0Ve0EJwOz+gO99nXsLBGVIHZTkptTwI7ry20b3nDLHg4D7x3CtCN02B4DhZpKRvWc/Ewa1VLFYk10RpcHC/iosHmisZOLihuzf63D9HVuHghF70EQvzVXATmf3TOW9qcHCdOCvG/wtncEw=",
    156: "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",
}


@triton.jit
def _static_quant_kernel(x_ptr, scale_ptr, q_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    x = tl.load(x_ptr + row * K + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    normalized = x / scale
    rounded = tl.where(normalized >= 0.0, normalized + 0.5, normalized - 0.5)
    q = tl.maximum(-128.0, tl.minimum(127.0, rounded)).to(tl.int8)
    tl.store(q_ptr + row * K + offsets, q, mask=mask)


@triton.jit
def _static_affine_canonical_quant_kernel(
    x_ptr, scale_ptr, q_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr
):
    """Materialize centered-affine ``q-zp`` directly for signed backends."""
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    x = tl.load(x_ptr + row * K + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    normalized = x / scale
    rounded = tl.where(normalized >= 0.0, normalized + 0.5, normalized - 0.5)
    q_minus_zp = tl.maximum(-127.0, tl.minimum(127.0, rounded)).to(tl.int8)
    tl.store(q_ptr + row * K + offsets, q_minus_zp, mask=mask)


@triton.jit
def _static_affine_quant_kernel(
    x_ptr,
    scale_ptr,
    q_ptr,
    row_sum_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    x = tl.load(x_ptr + row * K + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    normalized = x / scale
    rounded = tl.where(normalized >= 0.0, normalized + 0.5, normalized - 0.5)
    q_unsigned = tl.maximum(0.0, tl.minimum(254.0, rounded + 127.0)).to(tl.int32)
    encoded = (q_unsigned - 128).to(tl.int8)
    tl.store(q_ptr + row * K + offsets, encoded, mask=mask)
    row_sum = tl.sum(tl.where(mask, encoded.to(tl.int32), 0), axis=0)
    tl.store(row_sum_ptr + row, row_sum)


@triton.jit
def _affine_per_token_quant_kernel(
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
    x = tl.load(x_ptr + row * K + offsets, mask=mask, other=0.0).to(tl.float32)
    absmax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(absmax / 127.0, 1.0e-8)
    normalized = x / scale
    rounded = tl.where(normalized >= 0.0, normalized + 0.5, normalized - 0.5)
    # Centered affine: unsigned q in [0,254], zero-point=127. Encode q-128.
    q_unsigned = tl.maximum(0.0, tl.minimum(254.0, rounded + 127.0)).to(tl.int32)
    encoded = (q_unsigned - 128).to(tl.int8)
    tl.store(q_ptr + row * K + offsets, encoded, mask=mask)
    tl.store(scale_ptr + row, scale)
    row_sum = tl.sum(tl.where(mask, encoded.to(tl.int32), 0), axis=0)
    tl.store(row_sum_ptr + row, row_sum)


@triton.jit
def _smooth_slice_kernel(
    x_ptr,
    smooth_ptr,
    output_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    x = tl.load(x_ptr + row * K + offsets, mask=mask, other=0.0).to(tl.float32)
    smooth = tl.load(smooth_ptr + offsets, mask=mask, other=1.0).to(tl.float32)
    tl.store(output_ptr + row * K + offsets, x / smooth, mask=mask)


def static_quantize(input: Tensor, scale: Tensor) -> Tensor:
    """MQuant scalar-static symmetric INT8 quantization."""
    if input.ndim != 2 or not input.is_cuda or input.dtype != torch.bfloat16:
        raise TypeError("input must be a CUDA BF16 [M,K] tensor")
    if scale.numel() != 1 or not scale.is_cuda:
        raise ValueError("static scale must be a CUDA scalar tensor")
    input = input.contiguous()
    M, K = input.shape
    output = torch.empty_like(input, dtype=torch.int8)
    if M:
        block_k = triton.next_power_of_2(K)
        _static_quant_kernel[(M,)](
            input, scale, output, K=K, BLOCK_K=block_k, num_warps=8
        )
    return output


def static_affine_quantize(input: Tensor, scale: Tensor) -> Tuple[Tensor, Tensor]:
    """Fixed-scale UINT8 affine quantization encoded as INT8 plus row sums.

    The mathematical zero-point is 127 and storage is ``q_u8 - 128``.  The
    fused CUTLASS epilogue restores the one-count offset for both operands.
    """
    if input.ndim != 2 or not input.is_cuda or input.dtype != torch.bfloat16:
        raise TypeError("input must be a CUDA BF16 [M,K] tensor")
    if scale.numel() != 1 or not scale.is_cuda or scale.dtype != torch.bfloat16:
        raise ValueError("static affine scale must be a CUDA BF16 scalar tensor")
    input = input.contiguous()
    M, K = input.shape
    output = torch.empty_like(input, dtype=torch.int8)
    row_sum = torch.empty(M, device=input.device, dtype=torch.int32)
    if M:
        block_k = triton.next_power_of_2(K)
        _static_affine_quant_kernel[(M,)](
            input,
            scale,
            output,
            row_sum,
            K=K,
            BLOCK_K=block_k,
            num_warps=8,
        )
    return output, row_sum


def static_affine_canonical_quantize(input: Tensor, scale: Tensor) -> Tensor:
    """Return the exact centered-affine integer ``q-zp`` for signed backends.

    The representable logical range is restricted to ``[-127,127]`` so it can
    be consumed directly by QQQ's INT8 activation operand without correction.
    """
    if input.ndim != 2 or not input.is_cuda or input.dtype != torch.bfloat16:
        raise TypeError("input must be a CUDA BF16 [M,K] tensor")
    if (
        scale.numel() != 1
        or not scale.is_cuda
        or scale.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("static affine scale must be a CUDA FP32/BF16 scalar tensor")
    input = input.contiguous()
    M, K = input.shape
    output = torch.empty_like(input, dtype=torch.int8)
    if M:
        block_k = triton.next_power_of_2(K)
        _static_affine_canonical_quant_kernel[(M,)](
            input, scale, output, K=K, BLOCK_K=block_k, num_warps=8
        )
    return output


def affine_per_token_quantize(input: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """MASQuant UINT8 affine quant, encoded as signed INT8 plus row sums."""
    if input.ndim != 2 or not input.is_cuda or input.dtype != torch.bfloat16:
        raise TypeError("input must be a CUDA BF16 [M,K] tensor")
    input = input.contiguous()
    M, K = input.shape
    output = torch.empty_like(input, dtype=torch.int8)
    scale = torch.empty(M, device=input.device, dtype=torch.bfloat16)
    row_sum = torch.empty(M, device=input.device, dtype=torch.int32)
    if M:
        block_k = triton.next_power_of_2(K)
        _affine_per_token_quant_kernel[(M,)](
            input,
            output,
            scale,
            row_sum,
            K=K,
            BLOCK_K=block_k,
            num_warps=8,
        )
    return output, scale, row_sum


def smooth_slice(input: Tensor, smooth_scale: Tensor) -> Tensor:
    """Apply one modality's smooth scale to a compact contiguous token slice."""
    if input.ndim != 2 or input.dtype != torch.bfloat16 or not input.is_cuda:
        raise TypeError("input must be a CUDA BF16 [M_modality,K] tensor")
    M, K = input.shape
    if smooth_scale.shape != (K,) or smooth_scale.dtype != torch.bfloat16:
        raise ValueError("smooth_scale must be BF16 [K]")
    input = input.contiguous()
    smooth_scale = smooth_scale.contiguous()
    output = torch.empty_like(input)
    if M:
        block_k = triton.next_power_of_2(K)
        _smooth_slice_kernel[(M,)](
            input,
            smooth_scale,
            output,
            K=K,
            BLOCK_K=block_k,
            num_warps=8,
        )
    return output


def modality_sizes(m: int) -> Tuple[int, int, int]:
    """Return contiguous text/vision/audio sizes with an approximately 1:1:1 ratio."""
    return (m + 2) // 3, (m + 1) // 3, m // 3


def aligned_cmc_rank(
    input_features: int,
    output_features: int,
    rank_ratio: float = 0.02,
    alignment: int = 16,
) -> int:
    """Return a Tensor-Core-friendly CMC rank rounded up to ``alignment``."""
    if input_features <= 0 or output_features <= 0:
        raise ValueError("feature dimensions must be positive")
    if not 0.0 < rank_ratio <= 1.0:
        raise ValueError("rank_ratio must be in (0, 1]")
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    raw_rank = rank_ratio * min(input_features, output_features)
    return min(
        min(input_features, output_features),
        math.ceil(raw_rank / alignment) * alignment,
    )


def cmc_compensate(
    smoothed_input: Tensor,
    base_output: Tensor,
    factor_l1: Tensor,
    factor_l2: Tensor,
) -> Tensor:
    """Apply the BF16 runtime CMC branch ``base + (X @ L1) @ L2``."""
    if smoothed_input.ndim != 2 or base_output.ndim != 2:
        raise ValueError("smoothed_input and base_output must be matrices")
    if not smoothed_input.is_cuda or not base_output.is_cuda:
        raise TypeError("CMC inputs must be CUDA tensors")
    tensors = (smoothed_input, base_output, factor_l1, factor_l2)
    if any(value.dtype != torch.bfloat16 for value in tensors):
        raise TypeError("CMC inputs and factors must all be BF16")
    rows, input_features = smoothed_input.shape
    rank = factor_l1.shape[1] if factor_l1.ndim == 2 else -1
    output_features = base_output.shape[1]
    if base_output.shape[0] != rows:
        raise ValueError("base_output row count must match smoothed_input")
    if factor_l1.shape != (input_features, rank) or factor_l2.shape != (
        rank,
        output_features,
    ):
        raise ValueError("CMC factor shapes do not match input/output dimensions")
    if any(value.device != smoothed_input.device for value in tensors[1:]):
        raise ValueError("all CMC tensors must be on the same device")
    return torch.add(base_output, torch.mm(torch.mm(smoothed_input, factor_l1), factor_l2))


def mquant_down_hadamard_config(input_features: int) -> MQuantHadamardConfig:
    """Return the supported Qwen3-VL MQuant Down transform configuration."""
    try:
        return MQUANT_DOWN_HADAMARD_CONFIGS[input_features]
    except KeyError as error:
        supported = ", ".join(str(value) for value in MQUANT_DOWN_HADAMARD_CONFIGS)
        raise ValueError(
            f"unsupported MQuant Down input K={input_features}; supported K: {supported}"
        ) from error


@functools.lru_cache(maxsize=None)
def _hadamard_matrix_cpu(order: int) -> Tensor:
    """Decode one exact small Hadamard matrix into a cached CPU INT8 tensor."""
    try:
        encoded = _PACKED_HADAMARD_SIGNS[order]
    except KeyError as error:
        raise ValueError(f"unsupported small Hadamard order {order}") from error
    packed_bytes = bytearray(zlib.decompress(base64.b64decode(encoded)))
    packed = torch.frombuffer(packed_bytes, dtype=torch.uint8).clone()
    shifts = torch.arange(8, dtype=torch.uint8)
    bits = ((packed[:, None] >> shifts[None, :]) & 1).flatten()[: order * order]
    matrix = (bits.to(torch.int8) * 2 - 1).reshape(order, order).contiguous()
    gram = matrix.to(torch.int32) @ matrix.to(torch.int32).t()
    expected = torch.eye(order, dtype=torch.int32) * order
    if not torch.equal(gram, expected):
        raise RuntimeError(f"packed order-{order} matrix is not Hadamard")
    return matrix


def make_hadamard_matrix(order: int, device: torch.device) -> Tensor:
    """Return an exact CUDA INT8 Hadamard matrix for MQuant group mixing."""
    return _hadamard_matrix_cpu(order).to(device)


def make_hadamard12(device: torch.device) -> Tensor:
    """Backward-compatible order-12 matrix helper."""
    return make_hadamard_matrix(12, device)


__all__ = [
    "MQUANT_DOWN_HADAMARD_CONFIGS",
    "MQuantHadamardConfig",
    "aligned_cmc_rank",
    "affine_per_token_quantize",
    "cmc_compensate",
    "make_hadamard12",
    "make_hadamard_matrix",
    "mquant_down_hadamard_config",
    "modality_sizes",
    "smooth_slice",
    "static_quantize",
]
