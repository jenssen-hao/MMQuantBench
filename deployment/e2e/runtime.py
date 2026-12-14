"""Install fused QKV/GateUp and Track 5 CUTLASS kernel modules into Qwen3-VL."""

from __future__ import annotations

import weakref
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .checkpoint import BACKEND_NAME, get_text_layers
from .track5_backend import Track5AffineW8A8Linear


class DenseInferenceLinear(nn.Module):
    """Inference-only dense Linear used by the fused BF16 baseline."""

    def __init__(self, weight: Tensor, bias: Tensor | None = None) -> None:
        super().__init__()
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        self.register_buffer("weight", weight.detach().clone().contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().clone().contiguous())

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight, self.bias)


class TrackedLinear(nn.Module):
    def __init__(self, operator_name: str, inner: nn.Module) -> None:
        super().__init__()
        self.operator_name = operator_name
        self.inner = inner
        self.tracking_enabled = False
        self.call_count = 0
        self.row_count = 0
        self.in_features = inner.in_features
        self.out_features = inner.out_features

    def forward(self, input: Tensor) -> Tensor:
        if self.tracking_enabled:
            self.call_count += 1
            self.row_count += int(input.numel() // input.shape[-1])
        return self.inner(input)


class FusedProjectionCoordinator(nn.Module):
    """Run one fused Linear while preserving the Transformers projection API."""

    def __init__(self, linear: TrackedLinear, split_sizes: tuple[int, ...]) -> None:
        super().__init__()
        if sum(split_sizes) != linear.out_features:
            raise ValueError("projection split sizes do not match fused output features")
        self.linear = linear
        self.split_sizes = split_sizes
        self._cache_input_id: int | None = None
        self._cache_parts: tuple[Tensor, ...] | None = None
        self._next_index = 0

    def project(self, input: Tensor, index: int) -> Tensor:
        input_id = id(input)
        if self._cache_parts is None or self._cache_input_id != input_id or index == 0:
            if index != 0:
                raise RuntimeError("fused projection was called out of order")
            fused = self.linear(input)
            self._cache_input_id = input_id
            self._cache_parts = fused.split(self.split_sizes, dim=-1)
            self._next_index = 0
        if index != self._next_index:
            raise RuntimeError(
                f"expected fused projection part {self._next_index}, received {index}"
            )
        assert self._cache_parts is not None
        result = self._cache_parts[index]
        self._next_index += 1
        if self._next_index == len(self.split_sizes):
            self._cache_input_id = None
            self._cache_parts = None
            self._next_index = 0
        return result


class ProjectionView(nn.Module):
    def __init__(
        self,
        coordinator: FusedProjectionCoordinator,
        index: int,
        in_features: int,
        out_features: int,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_coordinator_ref", weakref.ref(coordinator))
        self.index = index
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, input: Tensor) -> Tensor:
        coordinator = self._coordinator_ref()
        if coordinator is None:
            raise RuntimeError("fused projection coordinator no longer exists")
        return coordinator.project(input, self.index)


def _combined_bias(modules: list[nn.Linear]) -> Tensor | None:
    if all(module.bias is None for module in modules):
        return None
    return torch.cat(
        [
            module.bias.detach()
            if module.bias is not None
            else torch.zeros(module.out_features, device=module.weight.device, dtype=module.weight.dtype)
            for module in modules
        ]
    )


def _dense_fused(modules: list[nn.Linear]) -> tuple[DenseInferenceLinear, tuple[int, ...]]:
    for module in modules:
        if not isinstance(module, nn.Linear):
            raise TypeError("fused BF16 installation requires an unpatched nn.Linear model")
    weight = torch.cat([module.weight.detach() for module in modules], dim=0)
    return DenseInferenceLinear(weight, _combined_bias(modules)), tuple(
        module.out_features for module in modules
    )


def _w8_from_artifact(artifact: dict[str, Any]) -> Track5AffineW8A8Linear:
    return Track5AffineW8A8Linear.from_artifact(artifact)


def _install_layer(
    layer: nn.Module,
    layer_index: int,
    operators: dict[str, nn.Module],
    split_sizes: dict[str, tuple[int, ...]],
) -> None:
    attention = layer.self_attn
    mlp = layer.mlp

    qkv = TrackedLinear(f"layers.{layer_index}.qkv", operators["qkv"])
    qkv_coordinator = FusedProjectionCoordinator(qkv, split_sizes["qkv"])
    attention.fused_qkv = qkv_coordinator
    qkv_in = qkv.in_features
    attention.q_proj = ProjectionView(qkv_coordinator, 0, qkv_in, split_sizes["qkv"][0])
    attention.k_proj = ProjectionView(qkv_coordinator, 1, qkv_in, split_sizes["qkv"][1])
    attention.v_proj = ProjectionView(qkv_coordinator, 2, qkv_in, split_sizes["qkv"][2])

    attention.o_proj = TrackedLinear(f"layers.{layer_index}.o_proj", operators["o_proj"])

    gate_up = TrackedLinear(f"layers.{layer_index}.gate_up", operators["gate_up"])
    gate_up_coordinator = FusedProjectionCoordinator(gate_up, split_sizes["gate_up"])
    mlp.fused_gate_up = gate_up_coordinator
    gate_in = gate_up.in_features
    mlp.gate_proj = ProjectionView(gate_up_coordinator, 0, gate_in, split_sizes["gate_up"][0])
    mlp.up_proj = ProjectionView(gate_up_coordinator, 1, gate_in, split_sizes["gate_up"][1])
    mlp.down_proj = TrackedLinear(f"layers.{layer_index}.down_proj", operators["down_proj"])


@torch.no_grad()
def install_fused_bf16_runtime(model: nn.Module) -> None:
    for layer_index, layer in enumerate(get_text_layers(model)):
        attention = layer.self_attn
        mlp = layer.mlp
        qkv, qkv_splits = _dense_fused(
            [attention.q_proj, attention.k_proj, attention.v_proj]
        )
        gate_up, gate_up_splits = _dense_fused([mlp.gate_proj, mlp.up_proj])
        operators = {
            "qkv": qkv,
            "o_proj": DenseInferenceLinear(attention.o_proj.weight, attention.o_proj.bias),
            "gate_up": gate_up,
            "down_proj": DenseInferenceLinear(mlp.down_proj.weight, mlp.down_proj.bias),
        }
        _install_layer(
            layer,
            layer_index,
            operators,
            {"qkv": qkv_splits, "gate_up": gate_up_splits},
        )


@torch.no_grad()
def install_quantized_runtime(model: nn.Module, payload: dict[str, Any]) -> None:
    if payload.get("backend") != BACKEND_NAME:
        raise ValueError(f"unsupported runtime backend: {payload.get('backend')}")
    layers = get_text_layers(model)
    if len(payload["layers"]) != len(layers):
        raise ValueError("packed checkpoint layer count does not match model")
    for layer_index, (layer, artifacts) in enumerate(zip(layers, payload["layers"])):
        operators = {name: _w8_from_artifact(artifacts[name]) for name in artifacts}
        _install_layer(
            layer,
            layer_index,
            operators,
            {
                "qkv": tuple(artifacts["qkv"]["split_sizes"]),
                "gate_up": tuple(artifacts["gate_up"]["split_sizes"]),
            },
        )


def _tracked_modules(model: nn.Module) -> list[TrackedLinear]:
    return [module for module in model.modules() if isinstance(module, TrackedLinear)]


def reset_runtime_stats(model: nn.Module, *, enabled: bool) -> None:
    for module in _tracked_modules(model):
        module.call_count = 0
        module.row_count = 0
        module.tracking_enabled = enabled


def runtime_stats(model: nn.Module) -> list[dict[str, int | str]]:
    return [
        {
            "operator": module.operator_name,
            "calls": module.call_count,
            "rows": module.row_count,
        }
        for module in _tracked_modules(model)
    ]


def validate_runtime_coverage(model: nn.Module, *, require_calls: bool = False) -> None:
    layer_count = len(get_text_layers(model))
    stats = runtime_stats(model)
    if len(stats) != layer_count * 4:
        raise AssertionError(
            f"expected {layer_count * 4} installed runtime operators, found {len(stats)}"
        )
    if require_calls:
        missing = [item["operator"] for item in stats if item["calls"] == 0]
        if missing:
            raise AssertionError(f"installed runtime operators were not called: {missing[:8]}")
