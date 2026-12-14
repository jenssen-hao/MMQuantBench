"""NoisyQuant fake-quantization support for the Qwen3-VL vision encoder.

The original NoisyQuant implementation in ``NoisyQuant/fast_quant.py`` patches
every ``nn.Linear`` in a timm ViT and calibrates the activation clipping/noisy
bias during the first validation forwards.  For Qwen3-VL experiments we keep
the same quantization idea, but scope it to the vision transformer blocks and
store calibration as an offline artifact, matching the SmoothQuant workflow.

Patch embedding and visual mergers intentionally remain in the model dtype.
When LLM MQuant is enabled, the MQuant rotation path rotates merger outputs
into the LLM hidden space after this ViT-only replacement.
"""

from __future__ import annotations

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


def expected_noisyquant_names(vision_model: nn.Module) -> list[str]:
    """Return every Qwen3-VL vision block linear name in deterministic order."""
    return [
        f"blocks.{block_idx}.{linear_path}"
        for block_idx in range(len(vision_model.blocks))
        for linear_path in _LINEAR_PATHS
    ]


def _validate_bits(weight_bits: int, activation_bits: int) -> None:
    if not 2 <= weight_bits <= 8 or not 2 <= activation_bits <= 8:
        raise ValueError("NoisyQuant fake-quant bits must be between 2 and 8.")


def _quant_activation(x: torch.Tensor, bits: int, act_scale: torch.Tensor) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = act_scale.to(device=x.device, dtype=torch.float32).clamp(min=1e-5)
    x_float = x.to(torch.float32)
    q = (x_float / scale).round().clamp(-qmax - 1, qmax)
    return q * scale


@torch.no_grad()
def _fake_quantize_weight(weight: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = (
        weight.detach().float().abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
        / qmax
    )
    quantized = (weight.float() / scale).round().clamp(-qmax - 1, qmax) * scale
    return quantized.to(dtype=weight.dtype)


def _sample_output_projection(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    max_output_channels: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if max_output_channels <= 0 or weight.shape[0] <= max_output_channels:
        return weight, bias
    indices = torch.linspace(
        0,
        weight.shape[0] - 1,
        steps=max_output_channels,
        device=weight.device,
    ).round().long()
    sampled_bias = bias.index_select(0, indices) if bias is not None else None
    return weight.index_select(0, indices), sampled_bias


@torch.no_grad()
def _linear_mse(
    x: torch.Tensor,
    xq: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    max_output_channels: int,
) -> torch.Tensor:
    search_weight, search_bias = _sample_output_projection(
        weight, bias, max_output_channels
    )
    reference = F.linear(x.to(search_weight.dtype), search_weight, search_bias).float()
    candidate = F.linear(xq.to(search_weight.dtype), search_weight, search_bias).float()
    return (candidate - reference).pow(2).mean()


@torch.no_grad()
def _search_activation_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    bits: int,
    search_steps: int,
    max_output_channels: int,
) -> torch.Tensor:
    absmax = x.detach().abs().max().float().clamp(min=1e-5)
    if search_steps <= 1:
        return absmax / (2 ** (bits - 1) - 1)

    best_loss = None
    best_scale = absmax / (2 ** (bits - 1) - 1)
    for step in range(search_steps, 0, -1):
        clip_value = absmax / search_steps * step
        scale = clip_value / (2 ** (bits - 1) - 1)
        x_clipped = x.clamp(-clip_value, clip_value)
        xq = _quant_activation(x_clipped, bits, scale)
        loss = _linear_mse(x, xq, weight, bias, max_output_channels)
        if best_loss is None or loss < best_loss:
            best_loss = loss
            best_scale = scale.detach()
    return best_scale


@torch.no_grad()
def _search_noisy_bias(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    act_scale: torch.Tensor,
    bits: int,
    search_mean: bool,
    search_noisy: bool,
    mean_search_steps: int,
    noise_search_steps: int,
    max_output_channels: int,
    seed: int,
) -> tuple[torch.Tensor, bool]:
    device = x.device
    best_bias = torch.zeros(x.shape[-1], device=device, dtype=torch.float32)
    best_mean = torch.zeros(1, device=device, dtype=torch.float32)

    if search_mean and mean_search_steps > 0:
        best_loss = None
        for step in range(-mean_search_steps, mean_search_steps + 1):
            candidate = act_scale.float() * step / mean_search_steps
            xq = _quant_activation(x + candidate, bits, act_scale) - candidate
            loss = _linear_mse(x, xq, weight, bias, max_output_channels)
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_mean = candidate.detach().reshape(1)
        best_bias = best_mean.expand_as(best_bias).clone()

    if search_noisy and noise_search_steps > 0:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        noise = (
            torch.rand((x.shape[-1],), device=device, generator=generator) * 2.0
            - 1.0
        )
        noise = noise * act_scale.float()

        best_loss = None
        best_candidate = best_bias
        for step in range(0, noise_search_steps * 2 + 1):
            candidate = best_mean + noise * step / noise_search_steps
            xq = _quant_activation(x + candidate, bits, act_scale) - candidate
            loss = _linear_mse(x, xq, weight, bias, max_output_channels)
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_candidate = candidate.detach().clone()
        best_bias = best_candidate

    return best_bias, bool(search_mean or search_noisy)


class NoisyQuantLinear(nn.Module):
    """Linear layer with NoisyQuant fake-quant weights and activations."""

    def __init__(
        self,
        linear: nn.Linear,
        weight_bits: int,
        activation_bits: int,
        act_scale: torch.Tensor,
        noisy_bias: torch.Tensor | None = None,
        add_noise: bool = False,
        quantized_weight: torch.Tensor | None = None,
        quantized_bias: torch.Tensor | None = None,
    ):
        super().__init__()
        _validate_bits(weight_bits, activation_bits)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        weight = (
            quantized_weight.detach().clone()
            if quantized_weight is not None
            else _fake_quantize_weight(linear.weight.detach(), weight_bits)
        )
        self.register_buffer(
            "weight", weight.to(device=linear.weight.device, dtype=linear.weight.dtype)
        )
        if quantized_bias is not None:
            bias = quantized_bias.detach().clone().to(
                device=linear.weight.device, dtype=linear.weight.dtype
            )
        else:
            bias = linear.bias.detach().clone() if linear.bias is not None else None
        self.register_buffer("bias", bias)
        self.register_buffer(
            "act_scale", act_scale.detach().reshape(1).float().to(linear.weight.device)
        )
        if noisy_bias is None:
            noisy_bias = torch.zeros(linear.in_features, dtype=torch.float32)
        self.register_buffer(
            "noisy_bias", noisy_bias.detach().reshape(-1).float().to(linear.weight.device)
        )
        self.add_noise = bool(add_noise)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        input_dtype = inputs.dtype
        x = inputs.float()
        if self.add_noise:
            view_shape = [1] * (x.ndim - 1) + [self.noisy_bias.numel()]
            noisy_bias = self.noisy_bias.to(device=x.device, dtype=torch.float32).view(
                view_shape
            )
            x = x + noisy_bias
        x = _quant_activation(x, self.activation_bits, self.act_scale)
        if self.add_noise:
            x = x - noisy_bias
        return F.linear(x.to(dtype=self.weight.dtype), self.weight, self.bias).to(input_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"W{self.weight_bits}A{self.activation_bits}, add_noise={self.add_noise}, "
            f"bias={self.bias is not None}"
        )


@dataclass(frozen=True)
class QuantizationSummary:
    num_blocks: int
    num_quantized_linears: int
    weight_bits: int
    activation_bits: int
    add_noise_linears: int


def _append_calibration_tokens(
    buffers: Dict[str, list[torch.Tensor]],
    counts: Dict[str, int],
    name: str,
    tensor: torch.Tensor,
    max_tokens_per_linear: int,
) -> None:
    flat = tensor.detach().reshape(-1, tensor.shape[-1])
    if max_tokens_per_linear > 0:
        room = max_tokens_per_linear - counts[name]
        if room <= 0:
            return
        if flat.shape[0] > room:
            indices = torch.linspace(0, flat.shape[0] - 1, steps=room, device=flat.device)
            flat = flat.index_select(0, indices.round().long())
    buffers[name].append(flat.float().cpu())
    counts[name] += flat.shape[0]


@torch.no_grad()
def collect_qwen3vl_vision_noisyquant(
    vision_model: nn.Module,
    run_samples: Iterable[Callable[[], None]],
    num_samples: int,
    weight_bits: int = 4,
    activation_bits: int = 8,
    percentile: bool = True,
    search_mean: bool = True,
    search_noisy: bool = True,
    clip_search_steps: int = 64,
    mean_search_steps: int = 40,
    noise_search_steps: int = 80,
    max_tokens_per_linear: int = 512,
    max_output_channels: int = 256,
    seed: int = 42,
) -> dict:
    """Collect calibration inputs and build a reusable NoisyQuant artifact."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    _validate_bits(weight_bits, activation_bits)

    vision_model.eval()
    names = expected_noisyquant_names(vision_model)
    buffers: Dict[str, list[torch.Tensor]] = {name: [] for name in names}
    counts: Dict[str, int] = {name: 0 for name in names}
    linears: Dict[str, nn.Linear] = {}
    handles = []

    for name in names:
        relative_name = name.split(".", 2)[2]
        block_idx = int(name.split(".", 2)[1])
        linear = _resolve_child(vision_model.blocks[block_idx], relative_name)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{name} must be nn.Linear before NoisyQuant calibration.")
        linears[name] = linear

        def update_input(_module, inputs, _output, name=name) -> None:
            tensor = inputs[0] if isinstance(inputs, tuple) else inputs
            if not torch.is_tensor(tensor):
                raise TypeError(f"Expected tensor input for {name}, got {type(tensor)!r}.")
            _append_calibration_tokens(buffers, counts, name, tensor, max_tokens_per_linear)

        handles.append(linear.register_forward_hook(update_input))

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

    missing = [name for name in names if counts[name] == 0]
    if collected == 0 or missing:
        details = f" Missing hooks: {missing[:8]}." if missing else ""
        raise RuntimeError(
            "No complete Qwen3-VL vision calibration was obtained."
            if collected == 0
            else f"Calibration did not cover all vision block linears.{details}"
        )

    quantized_linears = {}
    for idx, name in enumerate(names):
        linear = linears[name]
        device = linear.weight.device
        x = torch.cat(buffers[name], dim=0).to(device=device, dtype=torch.float32)
        quantized_weight = _fake_quantize_weight(linear.weight.detach(), weight_bits)
        weight_for_search = quantized_weight.to(device=device, dtype=torch.float32)
        bias_for_search = (
            linear.bias.detach().to(device=device, dtype=torch.float32)
            if linear.bias is not None
            else None
        )
        if percentile:
            act_scale = _search_activation_scale(
                x,
                weight_for_search,
                bias_for_search,
                activation_bits,
                clip_search_steps,
                max_output_channels,
            )
        else:
            act_scale = x.detach().abs().max().float().clamp(min=1e-5) / (
                2 ** (activation_bits - 1) - 1
            )
        noisy_bias, add_noise = _search_noisy_bias(
            x,
            weight_for_search,
            bias_for_search,
            act_scale,
            activation_bits,
            search_mean,
            search_noisy,
            mean_search_steps,
            noise_search_steps,
            max_output_channels,
            seed + idx,
        )
        quantized_linears[name] = {
            "weight": quantized_weight.detach().cpu(),
            "bias": linear.bias.detach().cpu() if linear.bias is not None else None,
            "act_scale": act_scale.detach().reshape(1).cpu(),
            "noisy_bias": noisy_bias.detach().cpu(),
            "add_noise": add_noise,
            "calibration_tokens": counts[name],
        }

    if collected != num_samples:
        raise RuntimeError(f"Requested {num_samples} vision calibration samples, collected {collected}")

    return {
        "schema_version": SCHEMA_VERSION,
        "model": _vision_signature(vision_model),
        "num_samples": collected,
        "weight_bits": weight_bits,
        "activation_bits": activation_bits,
        "settings": {
            "percentile": percentile,
            "search_mean": search_mean,
            "search_noisy": search_noisy,
            "clip_search_steps": clip_search_steps,
            "mean_search_steps": mean_search_steps,
            "noise_search_steps": noise_search_steps,
            "max_tokens_per_linear": max_tokens_per_linear,
            "max_output_channels": max_output_channels,
            "seed": seed,
        },
        "linears": quantized_linears,
    }


def save_noisyquant_artifact(artifact: Mapping, output_path: str) -> None:
    torch.save(dict(artifact), output_path)


def load_noisyquant_artifact(path: str) -> dict:
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(artifact, dict) or artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported NoisyQuant artifact: {path}")
    if not isinstance(artifact.get("linears"), dict):
        raise ValueError(f"NoisyQuant artifact has no linears dictionary: {path}")
    return artifact


@torch.no_grad()
def apply_qwen3vl_vision_noisyquant(
    vision_model: nn.Module,
    artifact: Mapping,
    weight_bits: int = 4,
    activation_bits: int = 8,
) -> QuantizationSummary:
    """Fake-quantize only Qwen3-VL vision transformer blocks with NoisyQuant."""
    _validate_bits(weight_bits, activation_bits)
    saved_weight_bits = artifact.get("weight_bits")
    saved_activation_bits = artifact.get("activation_bits")
    if saved_weight_bits != weight_bits or saved_activation_bits != activation_bits:
        raise ValueError(
            "NoisyQuant artifact bit-width mismatch: "
            f"artifact=W{saved_weight_bits}A{saved_activation_bits}, "
            f"requested=W{weight_bits}A{activation_bits}."
        )

    signature = _vision_signature(vision_model)
    saved_signature = artifact.get("model", {})
    for key in ("num_blocks", "hidden_size"):
        if saved_signature.get(key) != signature[key]:
            raise ValueError(
                f"NoisyQuant calibration/model mismatch for {key}: "
                f"artifact={saved_signature.get(key)!r}, model={signature[key]!r}."
            )

    linears = artifact.get("linears", {})
    expected = set(expected_noisyquant_names(vision_model))
    missing = sorted(expected.difference(linears))
    if missing:
        raise ValueError(f"NoisyQuant artifact is missing {len(missing)} linears: {missing[:8]}")

    quantized = 0
    add_noise = 0
    for block_idx, block in enumerate(vision_model.blocks):
        for linear_path in _LINEAR_PATHS:
            linear = _resolve_child(block, linear_path)
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"blocks.{block_idx}.{linear_path} was already replaced.")
            name = f"blocks.{block_idx}.{linear_path}"
            params = linears[name]
            module = NoisyQuantLinear(
                linear,
                weight_bits=weight_bits,
                activation_bits=activation_bits,
                act_scale=params["act_scale"],
                noisy_bias=params.get("noisy_bias"),
                add_noise=bool(params.get("add_noise", False)),
                quantized_weight=params.get("weight"),
                quantized_bias=params.get("bias"),
            )
            _replace_child(block, linear_path, module)
            quantized += 1
            add_noise += int(module.add_noise)

    return QuantizationSummary(
        num_blocks=len(vision_model.blocks),
        num_quantized_linears=quantized,
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        add_noise_linears=add_noise,
    )
