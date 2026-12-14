"""Independent checkpoint contract for MASQuant and MQuant Track 5 runtimes."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch import Tensor


FORMAT_NAME = "qwen3vl_masquant_mquant_track5"
FORMAT_VERSION = 1
BACKEND_NAME = "track5_cutlass_affine_w8a8"
QUANTIZATION_SCHEME = "w8a8_symmetric_logical_signed_encoded_affine"
ROUNDING_MODE = "nearest_even_before_storage_offset"
SUPPORTED_MODES = ("masquant_split", "masquant_cmc", "mquant")
OPERATOR_NAMES = ("qkv", "o_proj", "gate_up", "down_proj")
PART_NAMES = {
    "qkv": ("q_proj", "k_proj", "v_proj"),
    "o_proj": ("o_proj",),
    "gate_up": ("gate_proj", "up_proj"),
    "down_proj": ("down_proj",),
}


def file_fingerprint(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_fingerprint(items: Iterable[tuple[str, Tensor]]) -> str:
    """Hash named tensors without depending on torch serialization details."""
    digest = hashlib.sha256()
    for name, tensor in sorted(items, key=lambda item: item[0]):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def make_metadata(
    *,
    mode: str,
    model_signature: Mapping[str, Any],
    layer_count: int,
    scale_fingerprint: str,
    source_fingerprints: Mapping[str, str],
    complete: bool,
) -> dict[str, Any]:
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"unsupported mode {mode!r}")
    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "method": mode,
        "backend": BACKEND_NAME,
        "quantization_scheme": QUANTIZATION_SCHEME,
        "rounding_mode": ROUNDING_MODE,
        "scale_fingerprint": scale_fingerprint,
        "source_fingerprints": dict(source_fingerprints),
        "model_signature": dict(model_signature),
        "layer_count": int(layer_count),
        "complete": bool(complete),
        "fallback_allowed": False,
    }


def save_checkpoint(payload: dict[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, output)
    return output


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("algorithm checkpoint must contain a dictionary")
    return payload


def validate_linear_artifact(
    artifact: Mapping[str, Any], *, in_features: int | None = None
) -> None:
    required = {
        "in_features",
        "out_features",
        "quantized_weight",
        "weight_scale",
        "weight_column_sum",
        "bias",
    }
    if set(artifact) != required:
        raise ValueError(
            f"linear artifact keys are {sorted(artifact)}, expected {sorted(required)}"
        )
    width = int(artifact["in_features"])
    outputs = int(artifact["out_features"])
    if in_features is not None and width != in_features:
        raise ValueError(f"linear artifact input width {width} != expected {in_features}")
    weight = artifact["quantized_weight"]
    scale = artifact["weight_scale"]
    column_sum = artifact["weight_column_sum"]
    bias = artifact["bias"]
    if not isinstance(weight, Tensor) or weight.dtype != torch.int8:
        raise TypeError("quantized_weight must be an INT8 tensor")
    if tuple(weight.shape) != (outputs, width):
        raise ValueError("quantized_weight shape does not match artifact dimensions")
    if not isinstance(scale, Tensor) or scale.dtype != torch.bfloat16:
        raise TypeError("weight_scale must be a BF16 tensor")
    if tuple(scale.shape) != (outputs,):
        raise ValueError("weight_scale must have shape [out_features]")
    if not isinstance(column_sum, Tensor) or column_sum.dtype != torch.int32:
        raise TypeError("weight_column_sum must be an INT32 tensor")
    if tuple(column_sum.shape) != (outputs,):
        raise ValueError("weight_column_sum must have shape [out_features]")
    if bias is not None and (
        not isinstance(bias, Tensor) or tuple(bias.shape) != (outputs,)
    ):
        raise ValueError("bias must be None or have shape [out_features]")


def _validate_part(part: Mapping[str, Any], mode: str) -> None:
    expected_keys = {"name", "activation_scale", "linear"}
    if mode == "masquant_split":
        expected_keys = {"name", "modalities"}
    elif mode == "masquant_cmc":
        expected_keys = {
            "name",
            "text_scale",
            "vision_scale",
            "linear",
            "vision_l",
            "vision_r",
        }
    elif mode == "mquant" and part.get("name") == "down_proj":
        expected_keys = {
            "name",
            "activation_scale",
            "linear",
            "hadamard_order",
            "hadamard_matrix",
        }
    if set(part) != expected_keys:
        raise ValueError(
            f"{mode} part {part.get('name')!r} has keys {sorted(part)}, "
            f"expected {sorted(expected_keys)}"
        )
    if mode == "masquant_split":
        modalities = part["modalities"]
        if set(modalities) != {"text", "vision"}:
            raise ValueError("MASQuant-Split requires exactly text and vision artifacts")
        width = None
        for modality, record in modalities.items():
            if set(record) != {"smooth_scale", "linear"}:
                raise ValueError(f"invalid {modality} modality record")
            smooth = record["smooth_scale"]
            if not isinstance(smooth, Tensor) or smooth.ndim != 1:
                raise TypeError("MASQuant smooth scales must be vectors")
            validate_linear_artifact(record["linear"], in_features=smooth.numel())
            width = smooth.numel() if width is None else width
            if smooth.numel() != width:
                raise ValueError("text and vision smooth widths differ")
        return
    if mode == "masquant_cmc":
        text_scale = part["text_scale"]
        vision_scale = part["vision_scale"]
        if not isinstance(text_scale, Tensor) or not isinstance(vision_scale, Tensor):
            raise TypeError("MASQuant-CMC smooth scales must be tensors")
        if text_scale.ndim != 1 or text_scale.shape != vision_scale.shape:
            raise ValueError("MASQuant-CMC text/vision scales must have equal vector shapes")
        validate_linear_artifact(part["linear"], in_features=text_scale.numel())
        left = part["vision_l"]
        right = part["vision_r"]
        if (left is None) != (right is None):
            raise ValueError("MASQuant-CMC adapter factors must both be present or absent")
        if left is not None:
            if not isinstance(left, Tensor) or not isinstance(right, Tensor):
                raise TypeError("MASQuant-CMC adapter factors must be tensors")
            outputs = int(part["linear"]["out_features"])
            if left.ndim != 2 or right.ndim != 2:
                raise ValueError("MASQuant-CMC adapter factors must be matrices")
            if left.shape[0] != text_scale.numel() or left.shape[1] != right.shape[0]:
                raise ValueError("MASQuant-CMC adapter inner dimensions are invalid")
            if right.shape[1] != outputs:
                raise ValueError("MASQuant-CMC adapter output width is invalid")
            if not left.is_floating_point() or not right.is_floating_point():
                raise TypeError("quant_cmc=0 requires floating-point adapter factors")
        return
    activation_scale = part["activation_scale"]
    if not isinstance(activation_scale, Tensor) or activation_scale.numel() != 1:
        raise ValueError("MQuant activation scale must be a scalar tensor")
    validate_linear_artifact(part["linear"])
    if part.get("name") == "down_proj":
        order = int(part["hadamard_order"])
        matrix = part["hadamard_matrix"]
        if order <= 0 or not isinstance(matrix, Tensor):
            raise ValueError("MQuant Down requires a valid Hadamard matrix")
        if tuple(matrix.shape) != (order, order):
            raise ValueError("MQuant Hadamard matrix shape does not match its order")


def validate_checkpoint(
    payload: Mapping[str, Any],
    *,
    mode: str,
    model_signature: Mapping[str, Any],
    scale_fingerprint: str | None = None,
) -> None:
    expected_metadata = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "method": mode,
        "backend": BACKEND_NAME,
        "quantization_scheme": QUANTIZATION_SCHEME,
        "rounding_mode": ROUNDING_MODE,
        "fallback_allowed": False,
    }
    for name, expected in expected_metadata.items():
        if payload.get(name) != expected:
            raise ValueError(
                f"checkpoint {name} is {payload.get(name)!r}, expected {expected!r}"
            )
    if payload.get("model_signature") != dict(model_signature):
        raise ValueError("checkpoint/model signature mismatch")
    if scale_fingerprint is not None and payload.get("scale_fingerprint") != scale_fingerprint:
        raise ValueError("checkpoint scale fingerprint mismatch")
    if not payload.get("complete", False):
        raise ValueError("incomplete checkpoints cannot be used for end-to-end inference")
    layers = payload.get("layers")
    expected_layers = int(payload.get("layer_count", -1))
    if not isinstance(layers, list) or len(layers) != expected_layers:
        raise ValueError("checkpoint layer count is incomplete")
    if expected_layers != int(model_signature["num_hidden_layers"]):
        raise ValueError("checkpoint layer count does not match the model")
    if mode == "mquant" and not isinstance(payload.get("model_overrides"), dict):
        raise ValueError("MQuant checkpoint is missing transformed model overrides")
    if mode == "mquant":
        calibration = payload.get("calibration_metadata")
        required_calibration = {
            "dataset": "TextVQA_VAL",
            "nsamples": 128,
            "calib_num": 256,
            "seed": 42,
            "weight_bits": 8,
            "activation_bits": 8,
            "rotate_mode": "hadamard",
            "gptq": True,
            "llm_weight_clip": True,
            "act_order": True,
            "layernorm_fusion": True,
            "percdamp": 0.01,
            "online_llm_hadamard": True,
            "static_activation": True,
        }
        if not isinstance(calibration, dict):
            raise ValueError("MQuant checkpoint is missing calibration metadata")
        for name, expected in required_calibration.items():
            if calibration.get(name) != expected:
                raise ValueError(
                    f"MQuant calibration {name} is {calibration.get(name)!r}, "
                    f"expected {expected!r}"
                )
    if mode == "masquant_cmc":
        adapter_metadata = payload.get("adapter_metadata")
        if not isinstance(adapter_metadata, dict):
            raise ValueError("MASQuant-CMC checkpoint is missing adapter metadata")
        if adapter_metadata.get("rank_ratio") != 0.05:
            raise ValueError("MASQuant-CMC rank_ratio must be 0.05")
        if adapter_metadata.get("quant_cmc") != 0:
            raise ValueError("MASQuant-CMC requires floating-point compensation")
        if adapter_metadata.get("whitening") != "coco_vision":
            raise ValueError("MASQuant-CMC requires COCO/vision whitening")
    for layer_index, layer in enumerate(layers):
        if not isinstance(layer, dict) or set(layer) != set(OPERATOR_NAMES):
            raise ValueError(f"layer {layer_index} does not contain four operators")
        for operator_name, operator in layer.items():
            if set(operator) != {"part_names", "parts"}:
                raise ValueError(f"invalid operator record for {operator_name}")
            expected_parts = PART_NAMES[operator_name]
            if tuple(operator["part_names"]) != expected_parts:
                raise ValueError(f"invalid part names for {operator_name}")
            parts = operator["parts"]
            if not isinstance(parts, list) or len(parts) != len(expected_parts):
                raise ValueError(f"invalid part count for {operator_name}")
            for part_name, part in zip(expected_parts, parts):
                if part.get("name") != part_name:
                    raise ValueError(f"part order mismatch for {operator_name}")
                _validate_part(part, mode)


__all__ = [
    "BACKEND_NAME",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "OPERATOR_NAMES",
    "PART_NAMES",
    "QUANTIZATION_SCHEME",
    "ROUNDING_MODE",
    "SUPPORTED_MODES",
    "file_fingerprint",
    "load_checkpoint",
    "make_metadata",
    "save_checkpoint",
    "tensor_fingerprint",
    "validate_checkpoint",
    "validate_linear_artifact",
]
