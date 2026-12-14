"""Real text/vision MASQuant-Split and text-base MASQuant-CMC runtimes."""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from .kernels import smooth_slice
from .kernels import cutlass_affine_w8a8_gemm

from .algorithm_checkpoint_v1 import OPERATOR_NAMES
from .checkpoint import get_text_layers
from .corrected_affine_quant import corrected_affine_per_token_quantize
from .modality_routing import CudaStageAccumulator, Qwen3VLModalityState


@dataclass
class LogicalOperatorStats:
    name: str
    calls: int = 0
    rows: int = 0
    text_rows: int = 0
    vision_rows: int = 0


class PackedTrack5Weight(nn.Module):
    """Packed INT8 weight consumed only by the unchanged Track 5 CUTLASS GEMM."""

    def __init__(self, artifact: Mapping[str, Any]) -> None:
        super().__init__()
        self.in_features = int(artifact["in_features"])
        self.out_features = int(artifact["out_features"])
        self.register_buffer("quantized_weight", artifact["quantized_weight"].contiguous())
        self.register_buffer("weight_scale", artifact["weight_scale"].contiguous())
        self.register_buffer(
            "weight_column_sum", artifact["weight_column_sum"].contiguous()
        )
        bias = artifact["bias"]
        self.register_buffer("bias", None if bias is None else bias.contiguous())

    def gemm(self, quantized: Tensor, scale: Tensor, row_sum: Tensor) -> Tensor:
        output = cutlass_affine_w8a8_gemm(
            quantized,
            scale,
            row_sum,
            self.quantized_weight,
            self.weight_scale,
            self.weight_column_sum,
        )
        if self.bias is not None:
            output.add_(self.bias)
        return output


class _LogicalMASQuantOperator(nn.Module):
    def __init__(
        self,
        name: str,
        routing: Qwen3VLModalityState,
        profiler: CudaStageAccumulator,
        finite_checks: list[Tensor],
    ) -> None:
        super().__init__()
        self.operator_name = name
        object.__setattr__(self, "_routing", routing)
        object.__setattr__(self, "_profiler", profiler)
        object.__setattr__(self, "_finite_checks", finite_checks)
        self.check_finite = False
        self.stats = LogicalOperatorStats(name)

    def _begin(self, input: Tensor) -> tuple[Tensor, Any]:
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("MASQuant Track 5 inputs must be CUDA BF16 tensors")
        rows = math.prod(input.shape[:-1])
        input_2d = input.reshape(rows, input.shape[-1]).contiguous()
        routing = self._routing.routing_for(input)
        self.stats.calls += 1
        self.stats.rows += rows
        self.stats.text_rows += routing.text_rows
        self.stats.vision_rows += routing.vision_rows
        return input_2d, routing

    def _measure(self, stage: str, function):
        return self._profiler.measure(self.operator_name, stage, function)

    def _record_finite(self, output: Tensor) -> None:
        if self.check_finite:
            self._finite_checks.append(torch.isfinite(output).all())


class MASQuantSplitOperator(_LogicalMASQuantOperator):
    """Gather each real modality, execute its W8A8 weight, and scatter outputs."""

    def __init__(
        self,
        name: str,
        record: Mapping[str, Any],
        routing: Qwen3VLModalityState,
        profiler: CudaStageAccumulator,
        finite_checks: list[Tensor],
    ) -> None:
        super().__init__(name, routing, profiler, finite_checks)
        self.part_names = tuple(record["part_names"])
        self.parts = nn.ModuleList()
        for part in record["parts"]:
            part_module = nn.ModuleDict()
            for modality in ("text", "vision"):
                modality_record = part["modalities"][modality]
                module = PackedTrack5Weight(modality_record["linear"])
                module.register_buffer(
                    "smooth_scale", modality_record["smooth_scale"].to(torch.bfloat16)
                )
                part_module[modality] = module
            self.parts.append(part_module)
        self.in_features = self.parts[0]["text"].in_features
        self.out_features = sum(self.parts[index]["text"].out_features for index in range(len(self.parts)))

    def forward_parts(self, input: Tensor) -> tuple[Tensor, ...]:
        leading_shape = input.shape[:-1]
        input_2d, routing = self._begin(input)
        total_rows = input_2d.shape[0]
        gathered: dict[str, tuple[Tensor | None, Tensor]] = {}
        for modality, indices, row_count in (
            ("text", routing.text_indices, routing.text_rows),
            ("vision", routing.vision_indices, routing.vision_rows),
        ):
            if row_count == 0:
                continue
            if row_count == total_rows:
                gathered[modality] = (None, input_2d)
                continue

            def gather(indices=indices):
                return indices, input_2d.index_select(0, indices)

            gathered[modality] = self._measure("gather", gather)

        outputs = []
        for part_index, part in enumerate(self.parts):
            output: Tensor | None = None
            if len(gathered) > 1:
                output = input_2d.new_empty(
                    (input_2d.shape[0], part["text"].out_features)
                )
            for modality, (indices, selected) in gathered.items():
                weight = part[modality]
                transformed = self._measure(
                    "transform", lambda: smooth_slice(selected, weight.smooth_scale)
                )
                quantized, scale, row_sum = self._measure(
                    "activation_quant",
                    lambda: corrected_affine_per_token_quantize(transformed),
                )
                compact_output = self._measure(
                    "gemm_output",
                    lambda: weight.gemm(quantized, scale, row_sum),
                )
                if indices is None:
                    if output is not None:
                        raise RuntimeError("single-modality output was already initialized")
                    output = compact_output
                else:
                    if output is None:
                        raise RuntimeError("split-modality output was not allocated")
                    self._measure(
                        "scatter",
                        lambda: output.index_copy_(0, indices, compact_output),
                    )
            if output is None:
                raise RuntimeError("MASQuant routing selected no modality rows")
            self._record_finite(output)
            outputs.append(output.reshape(*leading_shape, output.shape[-1]))
        return tuple(outputs)

    def forward(self, input: Tensor) -> Tensor:
        parts = self.forward_parts(input)
        if len(parts) != 1:
            raise RuntimeError("multi-part MASQuant operator requires projection views")
        return parts[0]


class MASQuantCMCOperator(_LogicalMASQuantOperator):
    """One text-base W8A8 backbone plus floating-point vision CMC correction."""

    def __init__(
        self,
        name: str,
        record: Mapping[str, Any],
        routing: Qwen3VLModalityState,
        profiler: CudaStageAccumulator,
        finite_checks: list[Tensor],
    ) -> None:
        super().__init__(name, routing, profiler, finite_checks)
        self.part_names = tuple(record["part_names"])
        self.parts = nn.ModuleList()
        for part in record["parts"]:
            module = PackedTrack5Weight(part["linear"])
            module.register_buffer("text_scale", part["text_scale"].to(torch.bfloat16))
            module.register_buffer("vision_scale", part["vision_scale"].to(torch.bfloat16))
            module.register_buffer(
                "vision_l",
                None if part["vision_l"] is None else part["vision_l"].to(torch.bfloat16),
            )
            module.register_buffer(
                "vision_r",
                None if part["vision_r"] is None else part["vision_r"].to(torch.bfloat16),
            )
            self.parts.append(module)
        self.in_features = self.parts[0].in_features
        self.out_features = sum(part.out_features for part in self.parts)

    def forward_parts(self, input: Tensor) -> tuple[Tensor, ...]:
        leading_shape = input.shape[:-1]
        input_2d, routing = self._begin(input)
        vision_column = routing.vision_mask[:, None]
        outputs = []
        for part in self.parts:
            transformed = self._measure(
                "backbone_transform",
                lambda: torch.where(
                    vision_column,
                    input_2d / part.vision_scale,
                    input_2d / part.text_scale,
                ),
            )
            quantized, scale, row_sum = self._measure(
                "backbone_quant",
                lambda: corrected_affine_per_token_quantize(transformed),
            )
            output = self._measure(
                "backbone_gemm_output",
                lambda: part.gemm(quantized, scale, row_sum),
            )
            if part.vision_l is not None and routing.vision_rows:
                indices, vision_input = self._measure(
                    "vision_gather",
                    lambda: (
                        routing.vision_indices,
                        transformed.index_select(0, routing.vision_indices),
                    ),
                )
                correction = self._measure(
                    "low_rank_correction",
                    lambda: torch.mm(torch.mm(vision_input, part.vision_l), part.vision_r),
                )
                self._measure(
                    "scatter_add",
                    lambda: output.index_add_(0, indices, correction),
                )
            self._record_finite(output)
            outputs.append(output.reshape(*leading_shape, output.shape[-1]))
        return tuple(outputs)

    def forward(self, input: Tensor) -> Tensor:
        parts = self.forward_parts(input)
        if len(parts) != 1:
            raise RuntimeError("multi-part MASQuant operator requires projection views")
        return parts[0]


class _ProjectionCoordinator(nn.Module):
    def __init__(self, operator: _LogicalMASQuantOperator, part_count: int) -> None:
        super().__init__()
        self.operator = operator
        self.part_count = int(part_count)
        self._input_id: int | None = None
        self._parts: tuple[Tensor, ...] | None = None
        self._next = 0

    def project(self, input: Tensor, index: int) -> Tensor:
        if self._parts is None or self._input_id != id(input) or index == 0:
            if index != 0:
                raise RuntimeError("MASQuant fused projections were called out of order")
            self._parts = self.operator.forward_parts(input)
            self._input_id = id(input)
            self._next = 0
        if index != self._next:
            raise RuntimeError(f"expected projection part {self._next}, received {index}")
        assert self._parts is not None
        result = self._parts[index]
        self._next += 1
        if self._next == self.part_count:
            self._parts = None
            self._input_id = None
            self._next = 0
        return result


class _ProjectionView(nn.Module):
    def __init__(self, coordinator: _ProjectionCoordinator, index: int, output_size: int) -> None:
        super().__init__()
        object.__setattr__(self, "_coordinator", weakref.ref(coordinator))
        self.index = int(index)
        self.in_features = coordinator.operator.in_features
        self.out_features = int(output_size)

    def forward(self, input: Tensor) -> Tensor:
        coordinator = self._coordinator()
        if coordinator is None:
            raise RuntimeError("MASQuant projection coordinator was released")
        return coordinator.project(input, self.index)


class MASQuantRuntime:
    def __init__(self, model: nn.Module, payload: Mapping[str, Any], image_token_id: int) -> None:
        self.mode = str(payload["method"])
        self.backend = str(payload["backend"])
        self.fallback = False
        self.routing = Qwen3VLModalityState(image_token_id)
        self.profiler = CudaStageAccumulator()
        self.finite_checks: list[Tensor] = []
        self.operators: list[_LogicalMASQuantOperator] = []
        self.routing.install(model)
        operator_class = (
            MASQuantSplitOperator
            if self.mode == "masquant_split"
            else MASQuantCMCOperator
        )
        for layer_index, (layer, records) in enumerate(
            zip(get_text_layers(model), payload["layers"])
        ):
            installed = {}
            for operator_name in OPERATOR_NAMES:
                logical_name = f"layers.{layer_index}.{operator_name}"
                operator = operator_class(
                    logical_name,
                    records[operator_name],
                    self.routing,
                    self.profiler,
                    self.finite_checks,
                )
                installed[operator_name] = operator
                self.operators.append(operator)
            self._install_layer(layer, installed)

    @staticmethod
    def _install_layer(layer: nn.Module, operators: Mapping[str, Any]) -> None:
        attention = layer.self_attn
        mlp = layer.mlp
        qkv = operators["qkv"]
        qkv_coord = _ProjectionCoordinator(qkv, 3)
        attention.masquant_qkv = qkv_coord
        qkv_sizes = [part["text"].out_features for part in qkv.parts] if isinstance(qkv, MASQuantSplitOperator) else [part.out_features for part in qkv.parts]
        attention.q_proj = _ProjectionView(qkv_coord, 0, qkv_sizes[0])
        attention.k_proj = _ProjectionView(qkv_coord, 1, qkv_sizes[1])
        attention.v_proj = _ProjectionView(qkv_coord, 2, qkv_sizes[2])
        attention.o_proj = operators["o_proj"]

        gate_up = operators["gate_up"]
        gate_coord = _ProjectionCoordinator(gate_up, 2)
        mlp.masquant_gate_up = gate_coord
        gate_sizes = [part["text"].out_features for part in gate_up.parts] if isinstance(gate_up, MASQuantSplitOperator) else [part.out_features for part in gate_up.parts]
        mlp.gate_proj = _ProjectionView(gate_coord, 0, gate_sizes[0])
        mlp.up_proj = _ProjectionView(gate_coord, 1, gate_sizes[1])
        mlp.down_proj = operators["down_proj"]

    def reset(self, *, enabled: bool, check_finite: bool = False) -> None:
        self.profiler.reset(enabled=enabled)
        self.finite_checks.clear()
        for operator in self.operators:
            operator.stats = LogicalOperatorStats(operator.operator_name)
            operator.check_finite = check_finite

    def assert_finite(self) -> None:
        if not self.finite_checks:
            raise AssertionError("MASQuant finite validation did not inspect any outputs")
        if not bool(torch.stack(self.finite_checks).all().item()):
            raise FloatingPointError("MASQuant produced NaN or Inf in a Linear output")

    def report(self) -> dict[str, Any]:
        if len(self.operators) != 144:
            raise AssertionError(f"expected 144 MASQuant operators, found {len(self.operators)}")
        missing = [op.operator_name for op in self.operators if op.stats.calls == 0]
        if missing:
            raise AssertionError(f"MASQuant operators were not called: {missing[:8]}")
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
        canonical = self.operators[0].stats
        return {
            "backend": self.backend,
            "fallback": self.fallback,
            "operator_instances": len(self.operators),
            "operator_calls": sum(op.stats.calls for op in self.operators),
            "operator_rows": sum(op.stats.rows for op in self.operators),
            "text_tokens": canonical.text_rows,
            "vision_tokens": canonical.vision_rows,
            "stage_ms": stage_ms,
            "operator_classes": per_class,
            "dequant_output_fused_in_cutlass": True,
        }


__all__ = [
    "MASQuantCMCOperator",
    "MASQuantRuntime",
    "MASQuantSplitOperator",
    "PackedTrack5Weight",
]
