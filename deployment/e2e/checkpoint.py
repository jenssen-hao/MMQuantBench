"""Packed checkpoint creation and validation for Qwen3-VL LLM linears."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


CHECKPOINT_VERSION = 3
BACKEND_NAME = "cutlass_affine_w8a8"
QUANTIZATION_SCHEME = "symmetric_w8_signed_encoded"
ROUNDING_MODE = "nearest_even_before_storage_offset"
SUPPORTED_BACKENDS = (BACKEND_NAME,)
OPERATOR_NAMES = ("qkv", "o_proj", "gate_up", "down_proj")


def get_text_layers(model: nn.Module) -> nn.ModuleList:
    base = getattr(model, "model", model)
    language_model = getattr(base, "language_model", None)
    if language_model is None and hasattr(base, "model"):
        language_model = getattr(base.model, "language_model", None)
    if language_model is None or not hasattr(language_model, "layers"):
        raise TypeError("expected a Qwen3-VL model with model.language_model.layers")
    return language_model.layers


def model_signature(model: nn.Module) -> dict[str, Any]:
    config = getattr(model.config, "text_config", model.config)
    return {
        "model_type": getattr(model.config, "model_type", None),
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)),
    }


def _cat_bias(linears: list[nn.Linear]) -> Tensor | None:
    if all(module.bias is None for module in linears):
        return None
    pieces = []
    for module in linears:
        if module.bias is None:
            pieces.append(torch.zeros(module.out_features, dtype=module.weight.dtype))
        else:
            pieces.append(module.bias.detach().cpu())
    return torch.cat(pieces).contiguous()


def _operator_weights(layer: nn.Module) -> dict[str, tuple[Tensor, Tensor | None, tuple[int, ...]]]:
    attention = layer.self_attn
    mlp = layer.mlp
    qkv_modules = [attention.q_proj, attention.k_proj, attention.v_proj]
    gate_up_modules = [mlp.gate_proj, mlp.up_proj]
    for module in [*qkv_modules, attention.o_proj, *gate_up_modules, mlp.down_proj]:
        if not isinstance(module, nn.Linear):
            raise TypeError(
                "checkpoint export requires an unpatched model containing torch.nn.Linear modules"
            )
    return {
        "qkv": (
            torch.cat([module.weight.detach() for module in qkv_modules], dim=0).contiguous(),
            _cat_bias(qkv_modules),
            tuple(module.out_features for module in qkv_modules),
        ),
        "o_proj": (
            attention.o_proj.weight.detach(),
            attention.o_proj.bias.detach().cpu() if attention.o_proj.bias is not None else None,
            (attention.o_proj.out_features,),
        ),
        "gate_up": (
            torch.cat([module.weight.detach() for module in gate_up_modules], dim=0).contiguous(),
            _cat_bias(gate_up_modules),
            tuple(module.out_features for module in gate_up_modules),
        ),
        "down_proj": (
            mlp.down_proj.weight.detach(),
            mlp.down_proj.bias.detach().cpu() if mlp.down_proj.bias is not None else None,
            (mlp.down_proj.out_features,),
        ),
    }


@torch.no_grad()
def quantize_affine_w8_weight(weight_nk: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Match Track 5's offline centered-affine packing for a BF16 ``[N,K]`` weight."""
    if weight_nk.ndim != 2:
        raise ValueError("affine W8 weight must have shape [N,K]")
    weight_fp32 = weight_nk.float()
    scale = (weight_fp32.abs().amax(dim=1).clamp_min_(1.0e-8) / 127.0).to(
        torch.bfloat16
    )
    normalized = weight_fp32 / scale.float()[:, None]
    logical = torch.round(normalized).clamp_(-127.0, 127.0).to(torch.int16)
    encoded = (logical - 1).to(torch.int8).contiguous()
    column_sum = encoded.to(torch.int32).sum(dim=1).to(torch.int32)
    return encoded, scale.contiguous(), column_sum.contiguous()


@torch.no_grad()
def _pack_affine_w8(
    weight: Tensor, bias: Tensor | None, split_sizes: tuple[int, ...]
) -> dict[str, Any]:
    quantized_weight, weight_scale, weight_column_sum = quantize_affine_w8_weight(
        weight.detach().cpu().contiguous()
    )
    return {
        "in_features": int(weight.shape[1]),
        "out_features": int(weight.shape[0]),
        "split_sizes": split_sizes,
        "quantized_weight": quantized_weight.cpu(),
        "weight_scale": weight_scale.cpu(),
        "weight_column_sum": weight_column_sum.cpu(),
        "bias": bias,
    }


@torch.no_grad()
def build_packed_checkpoint(
    model: nn.Module,
    *,
    method: str,
    backend: str,
    scale_fingerprint: str,
    layer_limit: int | None = None,
) -> dict[str, Any]:
    if method not in ("mbq", "qig"):
        raise ValueError("packed checkpoints currently support method=mbq or method=qig")
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"backend must be one of {SUPPORTED_BACKENDS}")
    layers = get_text_layers(model)
    count = len(layers) if layer_limit is None else min(layer_limit, len(layers))
    packed_layers = []
    for layer_index in range(count):
        print(f"Packing layer {layer_index + 1}/{count}", flush=True)
        operators = _operator_weights(layers[layer_index])
        packed = {}
        for name, (weight, bias, split_sizes) in operators.items():
            packed[name] = _pack_affine_w8(weight, bias, split_sizes)
        packed_layers.append(packed)
    return {
        "format": "qwen3vl_track5_packed_linears",
        "version": CHECKPOINT_VERSION,
        "method": method,
        "backend": backend,
        "quantization_scheme": QUANTIZATION_SCHEME,
        "rounding_mode": ROUNDING_MODE,
        "scale_fingerprint": scale_fingerprint,
        "model_signature": model_signature(model),
        "complete": count == len(layers),
        "layers": packed_layers,
    }


def save_packed_checkpoint(payload: dict[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, output)
    return output


def load_packed_checkpoint(path: str | Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("packed checkpoint must contain a dictionary")
    if payload.get("format") != "qwen3vl_track5_packed_linears":
        raise ValueError("not a Qwen3-VL Track 5 packed checkpoint")
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"unsupported checkpoint version {payload.get('version')}; expected {CHECKPOINT_VERSION}"
        )
    return payload


def validate_packed_checkpoint(
    payload: dict[str, Any],
    model: nn.Module,
    *,
    method: str,
    scale_fingerprint: str,
) -> None:
    if payload.get("method") != method:
        raise ValueError(f"checkpoint method is {payload.get('method')}, requested {method}")
    if payload.get("backend") not in SUPPORTED_BACKENDS:
        raise ValueError(f"unsupported checkpoint backend: {payload.get('backend')}")
    if payload.get("quantization_scheme") != QUANTIZATION_SCHEME:
        raise ValueError("checkpoint uses an incompatible W8 quantization scheme")
    if payload.get("rounding_mode") != ROUNDING_MODE:
        raise ValueError("checkpoint uses the biased pre-v3 rounding implementation")
    if payload.get("scale_fingerprint") != scale_fingerprint:
        raise ValueError("checkpoint was created from a different MBQ/QIG scale cache")
    expected = model_signature(model)
    if payload.get("model_signature") != expected:
        raise ValueError(
            f"checkpoint/model signature mismatch: {payload.get('model_signature')} != {expected}"
        )
    if not payload.get("complete", False):
        raise ValueError("partial developer checkpoint cannot be used for end-to-end benchmarking")
    if len(payload.get("layers", [])) != expected["num_hidden_layers"]:
        raise ValueError("checkpoint does not contain every language-model layer")
    for layer_index, artifacts in enumerate(payload["layers"]):
        if set(artifacts) != set(OPERATOR_NAMES):
            raise ValueError(f"layer {layer_index} does not contain the four Track 5 operators")
        for operator_name, artifact in artifacts.items():
            in_features = int(artifact["in_features"])
            out_features = int(artifact["out_features"])
            quantized_weight = artifact.get("quantized_weight")
            weight_scale = artifact.get("weight_scale")
            weight_column_sum = artifact.get("weight_column_sum")
            if not isinstance(quantized_weight, Tensor) or (
                quantized_weight.dtype != torch.int8
                or quantized_weight.shape != (out_features, in_features)
            ):
                raise ValueError(
                    f"layer {layer_index} {operator_name} has invalid affine INT8 weight"
                )
            if not isinstance(weight_scale, Tensor) or (
                weight_scale.dtype != torch.bfloat16
                or weight_scale.shape != (out_features,)
            ):
                raise ValueError(
                    f"layer {layer_index} {operator_name} has invalid BF16 weight scale"
                )
            if not isinstance(weight_column_sum, Tensor) or (
                weight_column_sum.dtype != torch.int32
                or weight_column_sum.shape != (out_features,)
            ):
                raise ValueError(
                    f"layer {layer_index} {operator_name} has invalid INT32 column sum"
                )
