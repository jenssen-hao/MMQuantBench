"""Independent signed MQuant W8A8: original GPTQ codes/FP32 scales and full A8 range."""
import math
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.utils.cpp_extension import load
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .kernels import cutlass_w8a8_gemm, hadamard_mix, hadamard_power2
from .algorithm_checkpoint_v1 import PART_NAMES
from .checkpoint import get_text_layers, model_signature
from .modality_routing import CudaStageAccumulator
from .mquant_w8a8_backend import MQuantOperator, MQuantOperatorStats, MQuantRuntime, apply_model_overrides


@lru_cache(None)
def extension():
    return load(name="qwen3vl_mquant_signed_static_dp4a_sm80",
                sources=[str(Path(__file__).with_name("mquant_signed_kernel.cu"))],
                extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
                extra_ldflags=["-static-libstdc++", "-static-libgcc"], with_cuda=True)


@triton.jit
def _static_signed_quant(X, S, Q, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    values = tl.load(X + row*K + offsets, offsets<K, 0).to(tl.float32)
    scale = tl.load(S).to(tl.float32)
    codes = libdevice.rint(tl.div_rn(values, scale))
    codes = tl.maximum(-128., tl.minimum(127., codes)).to(tl.int8)
    tl.store(Q + row*K + offsets, codes, offsets<K)


def static_signed_quantize(value, scale):
    if value.ndim != 2 or value.dtype != torch.bfloat16 or not value.is_cuda:
        raise TypeError("expected CUDA BF16 [M,K]")
    if scale.dtype != torch.bfloat16 or scale.numel() != 1 or scale.device != value.device:
        raise TypeError("expected original CUDA BF16 static scalar")
    value = value.contiguous()
    codes = torch.empty_like(value, dtype=torch.int8)
    if value.shape[0]:
        _static_signed_quant[(value.shape[0],)](value, scale, codes, value.shape[1],
                                               triton.next_power_of_2(value.shape[1]), num_warps=8)
    return codes


def signed_gemv(value, scale_a, weight, scale_w, bias=None, *, out=None, debug_codes=None):
    if out is None:
        out = value.new_empty((1, weight.shape[0]))
    extension().gemv(value, scale_a, weight, scale_w, bias, out, debug_codes)
    return out


def validate_signed_checkpoint(payload, signature=None):
    expected = {"format": "qwen3vl_mquant_signed_gptq", "version": 2, "method": "mquant",
                "complete": True, "fallback_allowed": False,
                "quantization_scheme": "original_gptq_signed_int8_fp32_weight_scale",
                "rounding_mode": "fp32_divide_nearest_even_signed_int8", "activation_bounds": [-128, 127],
                "layer_count": 36, "static_scales_reused": 252, "recalibrated_static": False,
                "transformed_non_linear_state_equal": True}
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"invalid signed MQuant {key}")
    if signature is not None and payload["model_signature"] != signature:
        raise ValueError("MQuant model signature mismatch")
    if len(payload["layers"]) != 36 or len(payload["gptq_capture_checks"]) != 252:
        raise ValueError("incomplete GPTQ capture")
    if any(record["replay_vs_original_different_weights"] or not record["captured_codes_reconstruct_replay_exactly"]
           for record in payload["gptq_capture_checks"]):
        raise ValueError("GPTQ source reconstruction failed")
    for layer in payload["layers"]:
        if set(layer) != set(PART_NAMES):
            raise ValueError("incomplete operator layer")
        for name, names in PART_NAMES.items():
            record = layer[name]
            if tuple(record["part_names"]) != names or tuple(p["name"] for p in record["parts"]) != names:
                raise ValueError("projection order mismatch")
            for part in record["parts"]:
                linear = part["linear"]
                q, s, a = linear["quantized_weight"], linear["weight_scale"], part["activation_scale"]
                if (q.dtype != torch.int8 or q.shape != (linear["out_features"], linear["in_features"])
                        or s.dtype != torch.float32 or s.shape != (linear["out_features"],)
                        or a.dtype != torch.bfloat16 or a.shape != (1,)
                        or not torch.isfinite(s).all() or not (s>0).all()
                        or not torch.isfinite(a).all() or not (a>0).all()):
                    raise ValueError("invalid original signed GPTQ weight/static scale")
                if part["name"] == "down_proj":
                    order, matrix = part["hadamard_order"], part["hadamard_matrix"]
                    if order <= 1 or matrix.dtype != torch.int8 or matrix.shape != (order, order):
                        raise ValueError("missing full online Down Hadamard")


class PackedSignedWeight(nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.in_features = parts[0]["in_features"]
        if any(p["in_features"] != self.in_features for p in parts):
            raise ValueError("incompatible fused widths")
        self.out_features = sum(p["out_features"] for p in parts)
        for key in ("quantized_weight", "weight_scale"):
            self.register_buffer(key, torch.cat([p[key] for p in parts]).contiguous())
        bias = None if all(p["bias"] is None for p in parts) else torch.cat([
            p["bias"] if p["bias"] is not None else torch.zeros(p["out_features"], dtype=torch.bfloat16)
            for p in parts])
        self.register_buffer("bias", bias)

    def gemm(self, codes, scale):
        output = cutlass_w8a8_gemm(codes, scale, self.quantized_weight, self.weight_scale)
        if self.bias is not None:
            output.add_(self.bias)
        return output


class SignedMQuantOperator(MQuantOperator):
    def __init__(self, name, record, profiler, finite_checks):
        nn.Module.__init__(self)
        self.operator_name, self.part_names = name, tuple(record["part_names"])
        parts = record["parts"]
        if any(not torch.equal(parts[0]["activation_scale"], p["activation_scale"]) for p in parts):
            raise ValueError("cannot fuse distinct original static scales")
        self.register_buffer("activation_scale", parts[0]["activation_scale"])
        self.linear = PackedSignedWeight([p["linear"] for p in parts])
        self.in_features, self.out_features = self.linear.in_features, self.linear.out_features
        self.split_sizes = tuple(p["linear"]["out_features"] for p in parts)
        self.hadamard_groups = int(parts[0].get("hadamard_order", 0))
        self.register_buffer("hadamard_matrix", parts[0].get("hadamard_matrix"))
        self.register_buffer("decode_output", torch.empty((1,self.out_features), dtype=torch.bfloat16), persistent=False)
        self.fused_decode_enabled, self.check_finite = True, False
        self.stats = MQuantOperatorStats(name)
        self.prefill_dispatches = self.decode_dispatches = 0
        object.__setattr__(self, "_profiler", profiler)
        object.__setattr__(self, "_finite_checks", finite_checks)

    def forward_parts(self, input):
        if not input.is_cuda or input.dtype != torch.bfloat16 or input.shape[-1] != self.in_features:
            raise TypeError("signed MQuant requires CUDA BF16 input with the original width")
        rows = math.prod(input.shape[:-1])
        value = input.reshape(rows, self.in_features).contiguous()
        self.stats.calls += 1
        self.stats.rows += rows
        if self.hadamard_matrix is not None:
            value = self._measure("hadamard", lambda: hadamard_mix(
                hadamard_power2(value, self.hadamard_groups), self.hadamard_matrix))
        if rows == 1 and self.fused_decode_enabled:
            self.decode_dispatches += 1
            output = signed_gemv(value, self.activation_scale, self.linear.quantized_weight,
                                self.linear.weight_scale, self.linear.bias, out=self.decode_output)
        else:
            self.prefill_dispatches += 1
            codes = self._measure("static_signed_quant", lambda: static_signed_quantize(value, self.activation_scale))
            output = self._measure("signed_cutlass", lambda: self.linear.gemm(codes, self.activation_scale))
        if self.check_finite:
            self._finite_checks.append(output.isfinite().all())
        return tuple(p.reshape(*input.shape[:-1], p.shape[-1]) for p in output.split(self.split_sizes, -1))


class SignedMQuantRuntime(MQuantRuntime):
    def __init__(self, model, payload):
        validate_signed_checkpoint(payload, model_signature(model))
        self.mode, self.backend, self.fallback = "mquant", "mquant_signed_cutlass_prefill_static_dp4a_m1", False
        self.profiler, self.finite_checks, self.operators = CudaStageAccumulator(), [], []
        apply_model_overrides(model, payload["model_overrides"])
        for index, (layer, record) in enumerate(zip(get_text_layers(model), payload["layers"])):
            operators = {name: SignedMQuantOperator(f"layers.{index}.{name}", record[name], self.profiler, self.finite_checks)
                         for name in PART_NAMES}
            self.operators.extend(operators.values())
            self._install_layer(layer, operators)

    def reset(self, *, enabled, check_finite=False):
        super().reset(enabled=enabled, check_finite=check_finite)
        for operator in self.operators:
            operator.prefill_dispatches = operator.decode_dispatches = 0

    def report(self):
        result = super().report()
        result.update(dequant_output_fused_in_cutlass=False,
                      m1_static_quant_and_dp4a_fused=True,
                      weight_scale_dtype="float32", activation_bounds=[-128, 127])
        return result
