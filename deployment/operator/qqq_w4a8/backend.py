"""Usable QQQ W4A8 backend with FP16 and BF16 output epilogues.

This wrapper targets the official QQQ CUDA kernel at commit
``54c5c99037200f3b42b94877dcc932989e458409``.  The upstream source is not
vendored: set ``QQQ_PATH`` to that checkout.  At build time the BF16 variant is
generated in PyTorch's extension cache by changing only the final output
conversion/store; the W4A8 mainloop and reduction remain byte-for-byte upstream.

Preferred centered-affine low-level interface::

    packed, weight_scale = pack_qqq_affine_weight(weight_nk)
    qx, activation_scale = quantize_affine_activation(x_bf16)
    workspace = allocate_qqq_workspace(packed, x.device)
    y = w4a8_qqq_affine_gemm(qx, activation_scale, packed, weight_scale,
                             workspace=workspace, output_dtype=torch.bfloat16)

``QQQW4A8Linear`` owns the packed weights and reusable workspace for callers
that prefer an ``nn.Module`` interface.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.utils.cpp_extension import get_default_build_root, load

from deployment.operator.w8a8_linear import quantize_activation as _quantize_signed_activation


_ROOT = Path(__file__).resolve().parent
BACKEND_NAME = "w4a8_qqq"
_UPSTREAM_COMMIT = "54c5c99037200f3b42b94877dcc932989e458409"
_UPSTREAM_CUDA_SHA256 = "aedb46d9256305ffe022043a3cf67306a182b023e5d948f6061a5f42ccdd4206"
_QQQ_CANDIDATES = (
    Path(os.environ["QQQ_PATH"]) if "QQQ_PATH" in os.environ else None,
    _ROOT / "third_party/QQQ",
    Path("/tmp/qqq-eval"),
)


def _find_qqq_root() -> Path:
    for root in _QQQ_CANDIDATES:
        if root is not None and (root / "csrc/qqq_gemm.cu").is_file():
            return root.resolve()
    raise RuntimeError(
        "QQQ sources were not found. Clone https://github.com/HandH1998/QQQ, "
        f"checkout {_UPSTREAM_COMMIT}, and set QQQ_PATH to that checkout."
    )


def _checked_upstream_source(root: Path) -> str:
    path = root / "csrc/qqq_gemm.cu"
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != _UPSTREAM_CUDA_SHA256:
        raise RuntimeError(
            f"unsupported QQQ qqq_gemm.cu SHA256 {digest}; expected the pinned "
            f"{_UPSTREAM_COMMIT} source ({_UPSTREAM_CUDA_SHA256})"
        )
    return data.decode()


def _bf16_source(root: Path) -> Path:
    """Materialize the pinned upstream kernel with a BF16-only output patch."""
    source = _checked_upstream_source(root)
    include_old = "#include <cuda.h>\n#include <cuda_fp16.h>"
    include_new = "#include <cuda.h>\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>"
    helper_marker = "inline __device__ float int32_to_float(int h) {"
    helper = (
        "inline __device__ __nv_bfloat162 float2_to_bfloat162(float2 f) {\n"
        "  return __floats2bfloat162_rn(f.x, f.y);\n"
        "}\n\n"
    )
    store_old = "((half2*) sh)[idx] = float2_to_half2(deq_res);"
    store_new = "((__nv_bfloat162*) sh)[idx] = float2_to_bfloat162(deq_res);"
    if source.count(include_old) != 1 or source.count(helper_marker) != 1:
        raise RuntimeError("pinned QQQ source does not match the BF16 patch anchors")
    if source.count(store_old) != 1:
        raise RuntimeError("pinned QQQ source has an unexpected FP16 epilogue")
    source = source.replace(include_old, include_new)
    source = source.replace(helper_marker, helper + helper_marker)
    source = source.replace(store_old, store_new)

    generated = Path(get_default_build_root()) / "mmquantbench_qqq_generated"
    generated.mkdir(parents=True, exist_ok=True)
    path = generated / f"qqq_gemm_bf16_{_UPSTREAM_CUDA_SHA256[:12]}.cu"
    if not path.is_file() or path.read_text() != source:
        path.write_text(source)
    return path


@lru_cache(maxsize=2)
def _extension(output_dtype: torch.dtype):
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("QQQ output_dtype must be torch.float16 or torch.bfloat16")
    root = _find_qqq_root()
    upstream = root / "csrc/qqq_gemm.cu"
    _checked_upstream_source(root)
    cuda_source = upstream if output_dtype == torch.float16 else _bf16_source(root)
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    suffix = "fp16" if output_dtype == torch.float16 else "bf16"
    return load(
        name=f"mmquantbench_qqq_w4a8_{suffix}_{_UPSTREAM_CUDA_SHA256[:8]}",
        sources=[str(root / "csrc/pybind.cpp"), str(cuda_source)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=["-static-libstdc++", "-static-libgcc"],
        with_cuda=True,
        verbose=os.environ.get("QQQ_VERBOSE", "0") == "1",
    )


def _packing_permutations(device: torch.device) -> Tuple[Tensor, Tensor]:
    perm = []
    for i in range(32):
        block_perm = []
        column = i // 4
        for block in (0, 1):
            for row in range(4 * (i % 4), 4 * (i % 4) + 4):
                block_perm.append(16 * row + column + 8 * block)
        for j in range(4):
            perm.extend(value + 256 * j for value in block_perm)
    interleave = (4, 0, 5, 1, 6, 2, 7, 3)
    reordered = []
    for offset in range(0, len(perm), 8):
        reordered.extend(perm[offset + index] for index in interleave)

    scale_perm = []
    for i in range(4):
        scale_perm.extend(2 * i + j for j in (0, 1, 8, 9, 16, 17, 24, 25))
    return (
        torch.tensor(reordered, dtype=torch.long, device=device),
        torch.tensor(scale_perm, dtype=torch.long, device=device),
    )


@torch.no_grad()
def pack_qqq_int4(
    quantized_weight_nk: Tensor, weight_scale: Tensor
) -> Tuple[Tensor, Tensor]:
    """Pack signed INT4 values stored in an INT8 ``[N,K]`` tensor.

    This is the preferred boundary for an external QQQ quantizer: values must
    already be in ``[-8,7]`` and ``weight_scale`` is one positive FP32 scale per
    output channel. The result is the QQQ/Marlin-specific runtime layout.
    """
    if quantized_weight_nk.ndim != 2 or not quantized_weight_nk.is_cuda:
        raise ValueError("quantized_weight_nk must be a 2D CUDA tensor")
    if quantized_weight_nk.dtype != torch.int8:
        raise TypeError("quantized_weight_nk must use INT8 storage")
    n, k = quantized_weight_nk.shape
    if k % 128 or n % 128:
        raise ValueError("QQQ per-channel kernel requires K and N divisible by 128")
    if weight_scale.shape not in ((n,), (n, 1)):
        raise ValueError(f"weight_scale must have shape {(n,)} or {(n, 1)}")
    if weight_scale.device != quantized_weight_nk.device:
        raise ValueError("quantized weight and scale must be on the same device")
    if quantized_weight_nk.min().item() < -8 or quantized_weight_nk.max().item() > 7:
        raise ValueError("QQQ per-channel signed INT4 values must be in [-8,7]")
    scale = weight_scale.float().reshape(n, 1)
    if not torch.isfinite(scale).all().item() or (scale <= 0).any().item():
        raise ValueError("weight_scale values must be finite and positive")

    weight_kn = quantized_weight_nk.t().to(torch.int32).contiguous()
    perm, scale_perm = _packing_permutations(quantized_weight_nk.device)
    tiled = (
        weight_kn.reshape(k // 16, 16, n // 16, 16)
        .permute(0, 2, 1, 3)
        .reshape(k // 16, n * 16)
    )
    tiled = tiled.reshape(-1, 1024).index_select(1, perm).reshape_as(tiled)
    packed = torch.zeros(
        (k // 16, n * 2), dtype=torch.int32, device=quantized_weight_nk.device
    )
    for index in range(8):
        packed.bitwise_or_((tiled[:, index::8] & 0xF) << (4 * index))

    # QQQ's per-channel unpack shifts each signed nibble into the high four
    # bits of an INT8 lane; /16 compensates that shift. Scales are permuted to
    # match the kernel's output-fragment layout.
    packed_scale = (
        (scale.t() / 16)
        .reshape(-1, 32)
        .index_select(1, scale_perm)
        .reshape(1, n)
        .contiguous()
    )
    return packed.contiguous(), packed_scale.float()


@torch.no_grad()
def pack_qqq_affine_int4(
    quantized_weight_u4: Tensor,
    weight_scale: Tensor,
    zero_point: int | Tensor = 7,
) -> Tuple[Tensor, Tensor]:
    """Pack affine UINT4 weights after canonicalizing them to ``q - zp``.

    ``quantized_weight_u4`` has shape ``[N,K]`` and values in ``[0,15]``.
    ``zero_point`` may be a scalar or one value per output channel.  QQQ's MMA
    consumes signed nibbles, so the exact affine integer is stored directly;
    this eliminates runtime zero-point correction.  The resulting values must
    fit the signed INT4 execution range ``[-8,7]``.
    """
    if quantized_weight_u4.ndim != 2 or not quantized_weight_u4.is_cuda:
        raise ValueError("quantized_weight_u4 must be a 2D CUDA tensor")
    if quantized_weight_u4.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
    ):
        raise TypeError("quantized_weight_u4 must use an integer dtype")
    q = quantized_weight_u4.to(torch.int16)
    if q.min().item() < 0 or q.max().item() > 15:
        raise ValueError("affine UINT4 values must be in [0,15]")
    n = q.shape[0]
    if isinstance(zero_point, Tensor):
        if zero_point.device != q.device or zero_point.numel() not in (1, n):
            raise ValueError("zero_point must be a CUDA scalar or contain N values")
        if zero_point.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("zero_point tensor must use an integer dtype")
        if zero_point.min().item() < 0 or zero_point.max().item() > 15:
            raise ValueError("UINT4 zero_point values must be in [0,15]")
        zp = zero_point.to(torch.int16).reshape(-1, 1)
    else:
        if not 0 <= zero_point <= 15:
            raise ValueError("UINT4 zero_point must be in [0,15]")
        zp = torch.tensor([[zero_point]], device=q.device, dtype=torch.int16)
    signed = q - zp
    if signed.min().item() < -8 or signed.max().item() > 7:
        raise ValueError("q - zero_point must fit QQQ signed INT4 range [-8,7]")
    return pack_qqq_int4(signed.to(torch.int8), weight_scale)


@torch.no_grad()
def pack_qqq_affine_weight(
    weight_nk: Tensor, weight_scale: Optional[Tensor] = None
) -> Tuple[Tensor, Tensor]:
    """Centered-affine RTN helper with UINT4 zero-point 7.

    With ``scale=absmax/7`` the reachable quantized codes are ``[0,14]``;
    canonicalization therefore produces the exact signed range ``[-7,7]``.
    """
    if weight_nk.ndim != 2 or not weight_nk.is_cuda:
        raise ValueError("weight_nk must be a 2D CUDA tensor")
    if not weight_nk.is_floating_point():
        raise TypeError("weight_nk must be floating point")
    n, _ = weight_nk.shape
    if weight_scale is None:
        scale = weight_nk.float().abs().amax(dim=1, keepdim=True).clamp_min_(1e-8) / 7
    else:
        if weight_scale.shape not in ((n,), (n, 1)):
            raise ValueError(f"weight_scale must have shape {(n,)} or {(n, 1)}")
        if weight_scale.device != weight_nk.device:
            raise ValueError("weight and weight_scale must be on the same device")
        scale = weight_scale.float().reshape(n, 1)
    normalized = weight_nk.float() / scale
    rounded = torch.round(normalized)
    q_unsigned = (rounded + 7.0).clamp_(0.0, 15.0).to(torch.uint8)
    return pack_qqq_affine_int4(q_unsigned, scale, zero_point=7)


def quantize_affine_activation(input: Tensor) -> Tuple[Tensor, Tensor]:
    """Centered-affine UINT8 activation quantization in canonical ``q-zp`` form.

    The semantic zero-point is 127 and scale is ``absmax/127``.  Storing the
    exact affine integer ``q-127`` is mathematically equivalent to unsigned
    storage plus a +1 epilogue correction, while avoiding that runtime work.
    """
    return _quantize_signed_activation(input)


# Backward-compatible name.  The implementation is now documented and tested
# as the canonical execution form of centered affine quantization.
quantize_activation = quantize_affine_activation


@torch.no_grad()
def pack_qqq_weight(
    weight_nk: Tensor, weight_scale: Optional[Tensor] = None
) -> Tuple[Tensor, Tensor]:
    """Quantize and pack a floating ``[N,K]`` weight for per-channel QQQ.

    This is a convenient RTN helper. A calibration/Hessian-based quantizer
    should instead call :func:`pack_qqq_int4` with its finalized INT4 values.
    """
    return pack_qqq_affine_weight(weight_nk, weight_scale)


@dataclass
class QQQWorkspace:
    reduce_buffer: Tensor
    locks: Tensor
    max_parallel: int = 16


def allocate_qqq_workspace(
    packed_weight: Tensor, device: Optional[torch.device] = None, max_parallel: int = 16
) -> QQQWorkspace:
    """Allocate reusable reduction and synchronization buffers for a packed weight."""
    if packed_weight.ndim != 2 or packed_weight.dtype != torch.int32:
        raise TypeError("packed_weight must be the 2D INT32 result of pack_qqq_weight")
    n = packed_weight.shape[1] // 2
    target = packed_weight.device if device is None else torch.device(device)
    return QQQWorkspace(
        reduce_buffer=torch.empty(
            (max_parallel * 64, n), dtype=torch.int32, device=target
        ),
        locks=torch.zeros(n // 128 * max_parallel, dtype=torch.int32, device=target),
        max_parallel=max_parallel,
    )


def w4a8_qqq_gemm(
    quantized_input: Tensor,
    activation_scale: Tensor,
    packed_weight: Tensor,
    packed_weight_scale: Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
    workspace: Optional[QQQWorkspace] = None,
) -> Tensor:
    """QQQ per-channel INT8 x packed-INT4 GEMM with a fused output epilogue.

    ``quantized_input`` is row-major INT8 ``[M,K]`` and ``activation_scale`` is
    FP32 scalar-per-row ``[M]`` or ``[M,1]``. Output is ``[M,N]`` BF16 by
    default; FP16 selects the unmodified upstream epilogue.
    """
    if quantized_input.dtype != torch.int8 or quantized_input.ndim != 2:
        raise TypeError("quantized_input must be a 2D INT8 tensor")
    if activation_scale.dtype != torch.float32:
        raise TypeError("activation_scale must be FP32")
    if packed_weight.dtype != torch.int32 or packed_weight.ndim != 2:
        raise TypeError("packed_weight must be 2D INT32 QQQ-packed storage")
    if packed_weight_scale.dtype != torch.float32:
        raise TypeError("packed_weight_scale must be FP32")
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("output_dtype must be torch.float16 or torch.bfloat16")
    m, k = quantized_input.shape
    packed_k, twice_n = packed_weight.shape
    n = twice_n // 2
    if packed_k * 16 != k or twice_n % 2:
        raise ValueError("packed_weight shape is incompatible with input K")
    if activation_scale.numel() != m:
        raise ValueError(f"activation_scale must contain M={m} values")
    if packed_weight_scale.shape != (1, n):
        raise ValueError(f"packed_weight_scale must have shape {(1, n)}")
    tensors = (quantized_input, activation_scale, packed_weight, packed_weight_scale)
    if not all(t.is_cuda for t in tensors):
        raise ValueError("all QQQ tensors must be CUDA tensors")
    if any(t.device != quantized_input.device for t in tensors):
        raise ValueError("all QQQ tensors must be on the same CUDA device")
    if m == 0:
        return torch.empty((0, n), dtype=output_dtype, device=quantized_input.device)
    if workspace is None:
        workspace = allocate_qqq_workspace(packed_weight)
    if workspace.reduce_buffer.shape[1] != n:
        raise ValueError("workspace reduce_buffer has the wrong N")
    if workspace.reduce_buffer.device != quantized_input.device:
        raise ValueError("workspace and inputs must be on the same device")

    output = torch.empty((m, n), dtype=output_dtype, device=quantized_input.device)
    _extension(output_dtype).qqq_gemm(
        quantized_input.contiguous(),
        packed_weight.contiguous(),
        workspace.reduce_buffer,
        output,
        activation_scale.reshape(m, 1).contiguous(),
        packed_weight_scale.contiguous(),
        torch.empty(0, dtype=torch.float16, device=quantized_input.device),
        workspace.locks,
        -1,
        -1,
        -1,
        workspace.max_parallel,
    )
    return output


def w4a8_qqq_affine_gemm(
    quantized_input_q_minus_zp: Tensor,
    activation_scale: Tensor,
    packed_affine_weight: Tensor,
    packed_weight_scale: Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
    workspace: Optional[QQQWorkspace] = None,
) -> Tensor:
    """Public W4A8 affine GEMM interface.

    The activation and packed weight contain canonical affine integers
    ``q-zp``.  This is the optimized specialization for centered affine
    quantization and produces the same result as explicit zero-point
    correction without row/column-sum traffic.
    """
    return w4a8_qqq_gemm(
        quantized_input_q_minus_zp,
        activation_scale,
        packed_affine_weight,
        packed_weight_scale,
        output_dtype=output_dtype,
        workspace=workspace,
    )


def w4a8_qqq_linear(
    input: Tensor,
    packed_weight: Tensor,
    packed_weight_scale: Tensor,
    *,
    output_dtype: Optional[torch.dtype] = None,
    workspace: Optional[QQQWorkspace] = None,
) -> Tensor:
    """Dynamic affine quantization followed by :func:`w4a8_qqq_affine_gemm`."""
    if input.ndim < 1 or not input.is_cuda:
        raise ValueError("input must be a CUDA tensor with at least one dimension")
    if input.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("QQQ runtime input must be FP16 or BF16")
    k = input.shape[-1]
    leading = input.shape[:-1]
    m = math.prod(leading)
    x = input.reshape(m, k).contiguous()
    quantized, scale = quantize_affine_activation(x)
    dtype = input.dtype if output_dtype is None else output_dtype
    output = w4a8_qqq_affine_gemm(
        quantized,
        scale,
        packed_weight,
        packed_weight_scale,
        output_dtype=dtype,
        workspace=workspace,
    )
    return output.reshape(*leading, output.shape[-1])


class QQQW4A8Linear(nn.Module):
    """Inference-only QQQ W4A8 linear layer with reusable kernel workspace."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed_weight: Tensor,
        packed_weight_scale: Tensor,
        bias: Optional[Tensor] = None,
        output_dtype: torch.dtype = torch.bfloat16,
        max_parallel: int = 16,
    ) -> None:
        super().__init__()
        if output_dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("output_dtype must be FP16 or BF16")
        self.in_features = in_features
        self.out_features = out_features
        self.output_dtype = output_dtype
        self.max_parallel = max_parallel
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("packed_weight_scale", packed_weight_scale)
        self.register_buffer("bias", bias)
        workspace = allocate_qqq_workspace(packed_weight, max_parallel=max_parallel)
        self.register_buffer("reduce_buffer", workspace.reduce_buffer, persistent=False)
        self.register_buffer("locks", workspace.locks, persistent=False)

    @classmethod
    @torch.no_grad()
    def from_float(
        cls,
        module: nn.Linear,
        *,
        output_dtype: torch.dtype = torch.bfloat16,
        max_parallel: int = 16,
    ) -> "QQQW4A8Linear":
        if not isinstance(module, nn.Linear) or not module.weight.is_cuda:
            raise TypeError("module must be a CUDA nn.Linear")
        packed, scale = pack_qqq_weight(module.weight.detach())
        bias = module.bias.detach().clone() if module.bias is not None else None
        return cls(
            module.in_features,
            module.out_features,
            packed,
            scale,
            bias,
            output_dtype,
            max_parallel,
        )

    def forward(self, input: Tensor) -> Tensor:
        workspace = QQQWorkspace(self.reduce_buffer, self.locks, self.max_parallel)
        output = w4a8_qqq_linear(
            input,
            self.packed_weight,
            self.packed_weight_scale,
            output_dtype=self.output_dtype,
            workspace=workspace,
        )
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, output_dtype={self.output_dtype}"
        )


__all__ = [
    "BACKEND_NAME",
    "QQQW4A8Linear",
    "QQQWorkspace",
    "allocate_qqq_workspace",
    "pack_qqq_weight",
    "pack_qqq_affine_weight",
    "pack_qqq_affine_int4",
    "pack_qqq_int4",
    "quantize_affine_activation",
    "quantize_activation",
    "w4a8_qqq_gemm",
    "w4a8_qqq_affine_gemm",
    "w4a8_qqq_linear",
]
