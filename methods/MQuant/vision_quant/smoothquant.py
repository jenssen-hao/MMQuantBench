"""SmoothQuant fake-quantization support for the Qwen3-VL vision encoder.

The upstream SmoothQuant code in this repository targets decoder-only language
models.  Qwen3-VL uses pre-norm vision transformer blocks, so its two valid
SmoothQuant migrations are::

    norm1 -> attn.qkv
    norm2 -> mlp.linear_fc1

The attention output projection and the second MLP projection are quantized as
well, but are not smoothed because there is no normalization immediately in
front of them.  Patch embedding and visual mergers intentionally remain in the
model dtype (normally BF16); they are first/last interface layers rather than
the ViT transformer blocks measured by the experiment.

This module implements simulated (fake) quantization for accuracy evaluation.
It does not provide integer GEMM speedups.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


SCHEMA_VERSION = 1
_LINEAR_PATHS = (
    "attn.qkv",
    "attn.proj",
    "mlp.linear_fc1",
    "mlp.linear_fc2",
)
_SMOOTH_PATHS = (
    ("norm1", "attn.qkv"),
    ("norm2", "mlp.linear_fc1"),
)


class _VisionForwardComplete(Exception):
    """Stop a calibration sample after the complete vision forward pass."""


def _resolve_child(module: nn.Module, path: str) -> nn.Module:
    child = module
    for part in path.split("."):
        child = getattr(child, part)
    return child


def _replace_child(module: nn.Module, path: str, replacement: nn.Module) -> None:
    parts = path.split(".")
    parent = module
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def _vision_signature(vision_model: nn.Module) -> dict:
    blocks = getattr(vision_model, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise TypeError("Expected a Qwen3-VL vision model with non-empty .blocks.")
    hidden_size = _resolve_child(blocks[0], "attn.qkv").in_features
    return {
        "architecture": vision_model.__class__.__name__,
        "num_blocks": len(blocks),
        "hidden_size": hidden_size,
    }


def expected_scale_names(vision_model: nn.Module) -> list[str]:
    """Return every calibrated linear-input name in deterministic order."""
    return [
        f"blocks.{block_idx}.{linear_path}"
        for block_idx in range(len(vision_model.blocks))
        for linear_path in _LINEAR_PATHS
    ]


@torch.no_grad()
def collect_qwen3vl_vision_scales(
    vision_model: nn.Module,
    run_samples: Iterable[Callable[[], None]],
    num_samples: int,
) -> dict:
    """Collect per-channel input absmax values from real multimodal forwards.

    ``run_samples`` yields zero-argument callbacks.  Each callback must run one
    Qwen3-VL multimodal sample through ``vision_model``.  A hook aborts execution
    after the vision encoder has finished, so the LLM does not generate tokens.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    vision_model.eval()
    scales: Dict[str, torch.Tensor] = {}
    handles = []

    def update_scale(name: str, _module: nn.Module, inputs, _output) -> None:
        tensor = inputs[0] if isinstance(inputs, tuple) else inputs
        if not torch.is_tensor(tensor):
            raise TypeError(f"Expected tensor input for {name}, got {type(tensor)!r}.")
        hidden_size = tensor.shape[-1]
        current = tensor.detach().reshape(-1, hidden_size).abs().amax(dim=0).float().cpu()
        scales[name] = current if name not in scales else torch.maximum(scales[name], current)

    for name in expected_scale_names(vision_model):
        relative_name = name.split(".", 2)[2]
        block_idx = int(name.split(".", 2)[1])
        linear = _resolve_child(vision_model.blocks[block_idx], relative_name)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{name} must be nn.Linear before SmoothQuant calibration.")
        handles.append(linear.register_forward_hook(functools.partial(update_scale, name)))

    def stop_after_vision(_module, _inputs, _output) -> None:
        raise _VisionForwardComplete

    handles.append(vision_model.register_forward_hook(stop_after_vision))
    collected = 0
    try:
        for run_sample in run_samples:
            if collected >= num_samples:
                break
            try:
                run_sample()
            except _VisionForwardComplete:
                collected += 1
    finally:
        for handle in handles:
            handle.remove()

    expected = set(expected_scale_names(vision_model))
    missing = sorted(expected.difference(scales))
    if collected == 0 or missing:
        details = f" Missing hooks: {missing[:8]}." if missing else ""
        raise RuntimeError(
            "No complete Qwen3-VL vision calibration was obtained."
            if collected == 0
            else f"Calibration did not cover all vision block linears.{details}"
        )

    if collected != num_samples:
        raise RuntimeError(f"Requested {num_samples} vision calibration samples, collected {collected}")

    return {
        "schema_version": SCHEMA_VERSION,
        "model": _vision_signature(vision_model),
        "num_samples": collected,
        "scales": scales,
    }


def save_scale_artifact(artifact: Mapping, output_path: str) -> None:
    torch.save(dict(artifact), output_path)


def load_scale_artifact(path: str) -> dict:
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(artifact, dict) or artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported SmoothQuant scale artifact: {path}")
    if not isinstance(artifact.get("scales"), dict):
        raise ValueError(f"SmoothQuant artifact has no scale dictionary: {path}")
    return artifact


@torch.no_grad()
def smooth_layer_norm_linear(
    layer_norm: nn.LayerNorm,
    linear: nn.Linear,
    act_scales: torch.Tensor,
    alpha: float,
) -> None:
    """Apply the mathematically equivalent SmoothQuant channel migration."""
    if not isinstance(layer_norm, nn.LayerNorm) or not isinstance(linear, nn.Linear):
        raise TypeError("Qwen3-VL SmoothQuant expects LayerNorm -> Linear pairs.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("SmoothQuant alpha must be in [0, 1].")
    if layer_norm.weight.numel() != linear.in_features or act_scales.numel() != linear.in_features:
        raise ValueError("Activation scales, LayerNorm, and Linear input dimensions do not match.")

    device, dtype = linear.weight.device, linear.weight.dtype
    activation = act_scales.to(device=device, dtype=torch.float32).clamp(min=1e-5)
    weight = linear.weight.detach().float().abs().amax(dim=0).clamp(min=1e-5)
    migration = (activation.pow(alpha) / weight.pow(1.0 - alpha)).clamp(min=1e-5)

    norm_scale = migration.to(device=layer_norm.weight.device, dtype=layer_norm.weight.dtype)
    layer_norm.weight.div_(norm_scale)
    if layer_norm.bias is not None:
        layer_norm.bias.div_(norm_scale)
    linear.weight.mul_(migration.to(device=device, dtype=dtype).view(1, -1))


def _fake_quantize_activation(tensor: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = tensor.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / qmax
    return (tensor / scale).round().clamp(-qmax, qmax) * scale


@torch.no_grad()
def _fake_quantize_weight(weight: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = weight.detach().float().abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / qmax
    quantized = (weight.float() / scale).round().clamp(-qmax, qmax) * scale
    return quantized.to(dtype=weight.dtype)


class WnAnLinear(nn.Module):
    """Linear layer with per-channel fake-quant weights and per-token inputs."""

    def __init__(self, linear: nn.Linear, weight_bits: int, activation_bits: int):
        super().__init__()
        if not 2 <= weight_bits <= 8 or not 2 <= activation_bits <= 8:
            raise ValueError("Fake-quant weight/activation bits must be between 2 and 8.")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        self.register_buffer("weight", _fake_quantize_weight(linear.weight.detach(), weight_bits))
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        self.register_buffer("bias", bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        quantized_inputs = _fake_quantize_activation(inputs, self.activation_bits)
        return F.linear(quantized_inputs, self.weight, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"W{self.weight_bits}A{self.activation_bits}, bias={self.bias is not None}"
        )


@dataclass(frozen=True)
class QuantizationSummary:
    num_blocks: int
    num_smoothed_pairs: int
    num_quantized_linears: int
    weight_bits: int
    activation_bits: int
    alpha: float


@torch.no_grad()
def apply_qwen3vl_vision_smoothquant(
    vision_model: nn.Module,
    artifact: Mapping,
    weight_bits: int = 8,
    activation_bits: int = 8,
    alpha: float = 0.5,
) -> QuantizationSummary:
    """Smooth and fake-quantize only Qwen3-VL vision transformer blocks."""
    signature = _vision_signature(vision_model)
    saved_signature = artifact.get("model", {})
    for key in ("num_blocks", "hidden_size"):
        if saved_signature.get(key) != signature[key]:
            raise ValueError(
                f"SmoothQuant calibration/model mismatch for {key}: "
                f"artifact={saved_signature.get(key)!r}, model={signature[key]!r}."
            )

    scales = artifact.get("scales", {})
    expected = set(expected_scale_names(vision_model))
    missing = sorted(expected.difference(scales))
    if missing:
        raise ValueError(f"SmoothQuant artifact is missing {len(missing)} scales: {missing[:8]}")

    smoothed = 0
    quantized = 0
    for block_idx, block in enumerate(vision_model.blocks):
        for norm_path, linear_path in _SMOOTH_PATHS:
            norm = _resolve_child(block, norm_path)
            linear = _resolve_child(block, linear_path)
            scale_name = f"blocks.{block_idx}.{linear_path}"
            smooth_layer_norm_linear(norm, linear, scales[scale_name], alpha)
            smoothed += 1

        for linear_path in _LINEAR_PATHS:
            linear = _resolve_child(block, linear_path)
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"blocks.{block_idx}.{linear_path} was already replaced.")
            _replace_child(block, linear_path, WnAnLinear(linear, weight_bits, activation_bits))
            quantized += 1

    return QuantizationSummary(
        num_blocks=len(vision_model.blocks),
        num_smoothed_pairs=smoothed,
        num_quantized_linears=quantized,
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        alpha=alpha,
    )
