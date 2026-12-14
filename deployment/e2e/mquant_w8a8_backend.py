"""MQuant static-W8A8 runtime using Track 5 Hadamard and CUTLASS kernels."""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from triton.language.extra import libdevice

from .kernels import (
    cutlass_affine_w8a8_gemm,
    hadamard_mix,
    hadamard_power2,
)

from .algorithm_checkpoint_v1 import OPERATOR_NAMES
from .checkpoint import get_text_layers
from .masquant_w8a8_backend import PackedTrack5Weight
from .modality_routing import CudaStageAccumulator


@triton.jit
def _corrected_static_affine_quant_kernel(
    input_ptr,
    scale_ptr,
    output_ptr,
    row_sum_ptr,
    width: tl.constexpr,
    block_width: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, block_width)
    mask = offsets < width
    values = tl.load(
        input_ptr + row * width + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    logical = libdevice.rint(values / scale)
    logical = tl.maximum(-127.0, tl.minimum(127.0, logical)).to(tl.int32)
    encoded = (logical - 1).to(tl.int8)
    tl.store(output_ptr + row * width + offsets, encoded, mask=mask)
    row_sum = tl.sum(tl.where(mask, encoded.to(tl.int32), 0), axis=0)
    tl.store(row_sum_ptr + row, row_sum)


def corrected_static_affine_quantize(
    input: Tensor, activation_scale: Tensor
) -> tuple[Tensor, Tensor]:
    """MQuant scalar-static A8 with corrected Track 5 storage encoding."""
    if input.ndim != 2 or not input.is_cuda or input.dtype != torch.bfloat16:
        raise TypeError("MQuant input must be a CUDA BF16 [M,K] tensor")
    if (
        activation_scale.numel() != 1
        or not activation_scale.is_cuda
        or activation_scale.dtype != torch.bfloat16
    ):
        raise ValueError("MQuant activation scale must be a CUDA BF16 scalar")
    input = input.contiguous()
    rows, width = input.shape
    output = torch.empty_like(input, dtype=torch.int8)
    row_sum = torch.empty(rows, dtype=torch.int32, device=input.device)
    if rows:
        block_width = triton.next_power_of_2(width)
        _corrected_static_affine_quant_kernel[(rows,)](
            input,
            activation_scale,
            output,
            row_sum,
            width=width,
            block_width=block_width,
            num_warps=8,
        )
    return output, row_sum


def _fuse_artifacts(parts: list[Mapping[str, Any]]) -> dict[str, Any]:
    widths = {int(part["in_features"]) for part in parts}
    if len(widths) != 1:
        raise ValueError("MQuant fused artifacts have different input widths")
    biases = [part["bias"] for part in parts]
    if any(value is not None for value in biases):
        bias = torch.cat(
            [
                value
                if value is not None
                else torch.zeros(
                    int(part["out_features"]), dtype=torch.bfloat16
                )
                for part, value in zip(parts, biases)
            ]
        )
    else:
        bias = None
    return {
        "in_features": widths.pop(),
        "out_features": sum(int(part["out_features"]) for part in parts),
        "quantized_weight": torch.cat(
            [part["quantized_weight"] for part in parts], dim=0
        ).contiguous(),
        "weight_scale": torch.cat(
            [part["weight_scale"] for part in parts], dim=0
        ).contiguous(),
        "weight_column_sum": torch.cat(
            [part["weight_column_sum"] for part in parts], dim=0
        ).contiguous(),
        "bias": bias,
    }


@dataclass
class MQuantOperatorStats:
    name: str
    calls: int = 0
    rows: int = 0


class MQuantOperator(nn.Module):
    def __init__(
        self,
        name: str,
        record: Mapping[str, Any],
        profiler: CudaStageAccumulator,
        finite_checks: list[Tensor],
    ) -> None:
        super().__init__()
        self.operator_name = name
        self.part_names = tuple(record["part_names"])
        parts = record["parts"]
        scales = [part["activation_scale"].to(torch.bfloat16) for part in parts]
        if any(not torch.equal(scales[0], scale) for scale in scales[1:]):
            raise ValueError(f"MQuant {name} cannot fuse unequal static activation scales")
        self.register_buffer("activation_scale", scales[0])
        self.linear = PackedTrack5Weight(
            _fuse_artifacts([part["linear"] for part in parts])
        )
        self.split_sizes = tuple(int(part["linear"]["out_features"]) for part in parts)
        self.in_features = self.linear.in_features
        self.out_features = self.linear.out_features
        self.hadamard_groups = 0
        self.register_buffer("hadamard_matrix", None)
        if self.part_names == ("down_proj",):
            self.hadamard_groups = int(parts[0]["hadamard_order"])
            self.hadamard_matrix = parts[0]["hadamard_matrix"].to(torch.int8)
        object.__setattr__(self, "_profiler", profiler)
        object.__setattr__(self, "_finite_checks", finite_checks)
        self.check_finite = False
        self.stats = MQuantOperatorStats(name)

    def _measure(self, stage: str, function):
        return self._profiler.measure(self.operator_name, stage, function)

    def forward_parts(self, input: Tensor) -> tuple[Tensor, ...]:
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("MQuant Track 5 inputs must be CUDA BF16 tensors")
        leading_shape = input.shape[:-1]
        rows = math.prod(leading_shape)
        value = input.reshape(rows, input.shape[-1]).contiguous()
        self.stats.calls += 1
        self.stats.rows += rows
        if self.hadamard_matrix is not None:
            value = self._measure(
                "hadamard",
                lambda: hadamard_mix(
                    hadamard_power2(value, self.hadamard_groups),
                    self.hadamard_matrix,
                ),
            )
        quantized, row_sum = self._measure(
            "static_activation_quant",
            lambda: corrected_static_affine_quantize(value, self.activation_scale),
        )
        row_scale = self.activation_scale.expand(rows).contiguous()
        output = self._measure(
            "gemm_output",
            lambda: self.linear.gemm(quantized, row_scale, row_sum),
        )
        if self.check_finite:
            self._finite_checks.append(torch.isfinite(output).all())
        return tuple(
            part.reshape(*leading_shape, part.shape[-1])
            for part in output.split(self.split_sizes, dim=-1)
        )

    def forward(self, input: Tensor) -> Tensor:
        parts = self.forward_parts(input)
        if len(parts) != 1:
            raise RuntimeError("multi-part MQuant operator requires projection views")
        return parts[0]


class _ProjectionCoordinator(nn.Module):
    def __init__(self, operator: MQuantOperator) -> None:
        super().__init__()
        self.operator = operator
        self._input_id: int | None = None
        self._parts: tuple[Tensor, ...] | None = None
        self._next = 0

    def project(self, input: Tensor, index: int) -> Tensor:
        if self._parts is None or self._input_id != id(input) or index == 0:
            if index != 0:
                raise RuntimeError("MQuant fused projections were called out of order")
            self._parts = self.operator.forward_parts(input)
            self._input_id = id(input)
            self._next = 0
        if index != self._next:
            raise RuntimeError(f"expected projection part {self._next}, received {index}")
        assert self._parts is not None
        result = self._parts[index]
        self._next += 1
        if self._next == len(self._parts):
            self._parts = None
            self._input_id = None
            self._next = 0
        return result


class _ProjectionView(nn.Module):
    def __init__(self, coordinator: _ProjectionCoordinator, index: int) -> None:
        super().__init__()
        object.__setattr__(self, "_coordinator", weakref.ref(coordinator))
        self.index = int(index)
        self.in_features = coordinator.operator.in_features
        self.out_features = coordinator.operator.split_sizes[index]

    def forward(self, input: Tensor) -> Tensor:
        coordinator = self._coordinator()
        if coordinator is None:
            raise RuntimeError("MQuant projection coordinator was released")
        return coordinator.project(input, self.index)


def apply_model_overrides(model: nn.Module, overrides: Mapping[str, Tensor]) -> None:
    """Apply calibrated rotations/fusions while rejecting unknown or missing keys."""
    state = model.state_dict()
    unknown = sorted(set(overrides) - set(state))
    if unknown:
        raise ValueError(f"MQuant model overrides contain unknown keys: {unknown[:8]}")
    target_suffixes = tuple(
        f".{part}.{kind}"
        for part in (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
        for kind in ("weight", "bias")
    )
    expected_overrides = {
        name
        for name in state
        if not (
            name.startswith("model.language_model.layers.")
            and name.endswith(target_suffixes)
        )
    }
    missing = sorted(expected_overrides - set(overrides))
    if missing:
        raise ValueError(f"MQuant model overrides are incomplete: {missing[:8]}")
    mismatched = [
        name
        for name, value in overrides.items()
        if state[name].shape != value.shape or state[name].dtype != value.dtype
    ]
    if mismatched:
        raise ValueError(f"MQuant model override shape/dtype mismatch: {mismatched[:8]}")
    result = model.load_state_dict(dict(overrides), strict=False)
    if result.unexpected_keys:
        raise ValueError(f"unexpected MQuant override keys: {result.unexpected_keys[:8]}")


class MQuantRuntime:
    def __init__(self, model: nn.Module, payload: Mapping[str, Any]) -> None:
        self.mode = "mquant"
        self.backend = str(payload["backend"])
        self.fallback = False
        self.profiler = CudaStageAccumulator()
        self.finite_checks: list[Tensor] = []
        self.operators: list[MQuantOperator] = []
        apply_model_overrides(model, payload["model_overrides"])
        for layer_index, (layer, records) in enumerate(
            zip(get_text_layers(model), payload["layers"])
        ):
            installed = {}
            for operator_name in OPERATOR_NAMES:
                operator = MQuantOperator(
                    f"layers.{layer_index}.{operator_name}",
                    records[operator_name],
                    self.profiler,
                    self.finite_checks,
                )
                installed[operator_name] = operator
                self.operators.append(operator)
            self._install_layer(layer, installed)

    @staticmethod
    def _install_layer(layer: nn.Module, operators: Mapping[str, MQuantOperator]) -> None:
        attention = layer.self_attn
        mlp = layer.mlp
        qkv_coord = _ProjectionCoordinator(operators["qkv"])
        attention.mquant_qkv = qkv_coord
        attention.q_proj = _ProjectionView(qkv_coord, 0)
        attention.k_proj = _ProjectionView(qkv_coord, 1)
        attention.v_proj = _ProjectionView(qkv_coord, 2)
        attention.o_proj = operators["o_proj"]
        gate_coord = _ProjectionCoordinator(operators["gate_up"])
        mlp.mquant_gate_up = gate_coord
        mlp.gate_proj = _ProjectionView(gate_coord, 0)
        mlp.up_proj = _ProjectionView(gate_coord, 1)
        mlp.down_proj = operators["down_proj"]

    def reset(self, *, enabled: bool, check_finite: bool = False) -> None:
        self.profiler.reset(enabled=enabled)
        self.finite_checks.clear()
        for operator in self.operators:
            operator.stats = MQuantOperatorStats(operator.operator_name)
            operator.check_finite = check_finite

    def assert_finite(self) -> None:
        if not self.finite_checks:
            raise AssertionError("MQuant finite validation did not inspect any outputs")
        if not bool(torch.stack(self.finite_checks).all().item()):
            raise FloatingPointError("MQuant produced NaN or Inf in a Linear output")

    def report(self) -> dict[str, Any]:
        if len(self.operators) != 144:
            raise AssertionError(f"expected 144 MQuant operators, found {len(self.operators)}")
        missing = [op.operator_name for op in self.operators if op.stats.calls == 0]
        if missing:
            raise AssertionError(f"MQuant operators were not called: {missing[:8]}")
        stage_ms = self.profiler.totals_ms()
        per_class: dict[str, dict[str, float | int]] = {}
        for operator_name in OPERATOR_NAMES:
            selected = [op for op in self.operators if op.operator_name.endswith(operator_name)]
            per_class[operator_name] = {
                "instances": len(selected),
                "calls": sum(op.stats.calls for op in selected),
                "rows": sum(op.stats.rows for op in selected),
                "elapsed_ms": sum(
                    value
                    for key, value in stage_ms.items()
                    if key.startswith("layers.")
                    and f".{operator_name}." in key
                ),
            }
        return {
            "backend": self.backend,
            "fallback": self.fallback,
            "operator_instances": len(self.operators),
            "operator_calls": sum(op.stats.calls for op in self.operators),
            "operator_rows": sum(op.stats.rows for op in self.operators),
            "stage_ms": stage_ms,
            "operator_classes": per_class,
            "dequant_output_fused_in_cutlass": True,
        }


__all__ = [
    "MQuantOperator",
    "MQuantRuntime",
    "apply_model_overrides",
    "corrected_static_affine_quantize",
]
