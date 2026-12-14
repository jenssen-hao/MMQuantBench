"""Prepare independent MASQuant/MQuant W8A8 Track 5 checkpoints."""

from __future__ import annotations

import os

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from .algorithm_checkpoint_v1 import (
    PART_NAMES,
    file_fingerprint,
    make_metadata,
    save_checkpoint,
    tensor_fingerprint,
    validate_checkpoint,
)
from .checkpoint import (
    get_text_layers,
    model_signature,
    quantize_affine_w8_weight,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path(os.getenv("MMQUANT_MODEL_PATH", "models/Qwen3-VL-8B-Instruct"))
DEFAULT_MAS_ACTIVATIONS = (
    WORKSPACE_ROOT
    / "methods/MASQuant/act_scales/Qwen3-VL-8B-Instruct/W8A8/"
    "Qwen3-VL-8B-Instruct-text-vision-128.pt"
)
DEFAULT_MAS_PARAMETERS = (
    WORKSPACE_ROOT
    / "methods/MASQuant/outputs/Qwen3-VL-8B-Instruct/W8A8/"
    "text-vision-128-2epochs-parameters.pth"
)


def _load_hf_model(path: Path) -> nn.Module:
    from transformers import Qwen3VLForConditionalGeneration

    return Qwen3VLForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()


def _pack_linear(weight: Tensor, bias: Tensor | None) -> dict[str, Any]:
    quantized, scale, column_sum = quantize_affine_w8_weight(
        weight.detach().cpu().contiguous()
    )
    return {
        "in_features": int(weight.shape[1]),
        "out_features": int(weight.shape[0]),
        "quantized_weight": quantized,
        "weight_scale": scale,
        "weight_column_sum": column_sum,
        "bias": None if bias is None else bias.detach().cpu().contiguous(),
    }


def _layer_linears(layer: nn.Module) -> dict[str, nn.Linear]:
    result = {
        "q_proj": layer.self_attn.q_proj,
        "k_proj": layer.self_attn.k_proj,
        "v_proj": layer.self_attn.v_proj,
        "o_proj": layer.self_attn.o_proj,
        "gate_proj": layer.mlp.gate_proj,
        "up_proj": layer.mlp.up_proj,
        "down_proj": layer.mlp.down_proj,
    }
    if any(not isinstance(value, nn.Linear) for value in result.values()):
        raise TypeError("MASQuant export requires an unmodified HF Linear model")
    return result


def _load_masquant_inputs(
    activation_path: Path, parameter_path: Path, expected_layers: int
) -> tuple[Mapping[str, Tensor], Mapping[int, Mapping[str, Tensor]]]:
    activations = torch.load(activation_path, map_location="cpu", weights_only=False)
    parameters = torch.load(parameter_path, map_location="cpu", weights_only=False)
    if not isinstance(activations, dict) or not isinstance(parameters, dict):
        raise TypeError("MASQuant activation and parameter caches must be dictionaries")
    normalized = {int(key): value for key, value in parameters.items()}
    if set(normalized) != set(range(expected_layers)):
        raise ValueError("MASQuant parameter cache does not contain all model layers")
    expected_activation_records = expected_layers * 7 * 4
    if len(activations) != expected_activation_records:
        raise ValueError(
            f"MASQuant activation cache has {len(activations)} records, "
            f"expected {expected_activation_records}"
        )
    return activations, normalized


def _mas_scale(
    state: Mapping[str, Tensor], part_name: str, modality: str, width: int
) -> Tensor:
    if part_name == "down_proj":
        return torch.ones(width, dtype=torch.bfloat16)
    prefix = "self_attn" if part_name.endswith("_proj") and part_name in {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    } else "mlp"
    key = f"{prefix}.{part_name}.{modality}_smooth_scale"
    scale = state.get(key)
    if not isinstance(scale, Tensor) or tuple(scale.shape) != (width,):
        raise ValueError(f"missing or invalid MASQuant scale {key}")
    if not torch.isfinite(scale).all() or bool((scale == 0).any()):
        raise ValueError(f"MASQuant scale {key} contains zero or non-finite values")
    return scale.detach().cpu().to(torch.bfloat16).contiguous()


def _mas_operator_parts(
    layer: nn.Module,
    state: Mapping[str, Tensor],
    operator_name: str,
    mode: str,
    adapters: Mapping[str, Any] | None,
    layer_index: int,
) -> dict[str, Any]:
    linears = _layer_linears(layer)
    parts = []
    for part_name in PART_NAMES[operator_name]:
        linear = linears[part_name]
        text_scale = _mas_scale(state, part_name, "text", linear.in_features)
        vision_scale = _mas_scale(state, part_name, "vision", linear.in_features)
        if mode == "masquant_split":
            modalities = {}
            for modality, scale in (
                ("text", text_scale),
                ("vision", vision_scale),
            ):
                transformed_weight = linear.weight.detach().cpu() * scale[None, :]
                modalities[modality] = {
                    "smooth_scale": scale,
                    "linear": _pack_linear(transformed_weight, linear.bias),
                }
            parts.append({"name": part_name, "modalities": modalities})
            continue

        transformed_weight = linear.weight.detach().cpu() * text_scale[None, :]
        full_name = (
            f"model.language_model.layers.{layer_index}."
            + ("self_attn." if part_name in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp.")
            + part_name
        )
        adapter = None if adapters is None else adapters.get(full_name)
        if part_name != "down_proj" and adapter is None:
            raise ValueError(f"MASQuant-CMC adapter is missing {full_name}")
        if adapter is None:
            left = right = None
        else:
            if set(adapter) != {"L", "R", "rank"}:
                raise ValueError(f"invalid MASQuant-CMC adapter for {full_name}")
            left = adapter["L"].detach().cpu().contiguous()
            right = adapter["R"].detach().cpu().contiguous()
        parts.append(
            {
                "name": part_name,
                "text_scale": text_scale,
                "vision_scale": vision_scale,
                "linear": _pack_linear(transformed_weight, linear.bias),
                "vision_l": left,
                "vision_r": right,
            }
        )
    return {"part_names": PART_NAMES[operator_name], "parts": parts}


def export_masquant(args: argparse.Namespace) -> dict[str, Any]:
    model = _load_hf_model(args.model)
    layers = get_text_layers(model)
    activations, parameters = _load_masquant_inputs(
        args.mas_activation_scales, args.mas_parameters, len(layers)
    )
    adapters = None
    adapter_sources: dict[str, str] = {}
    if args.action == "masquant-cmc":
        if args.cmc_adapters is None or args.cmc_white_matrix is None:
            raise ValueError("MASQuant-CMC requires --cmc-adapters and --cmc-white-matrix")
        adapter_payload = torch.load(
            args.cmc_adapters, map_location="cpu", weights_only=False
        )
        if not isinstance(adapter_payload, dict) or set(adapter_payload) != {"vision"}:
            raise ValueError("CMC adapter cache must contain only the vision branch")
        adapters = adapter_payload["vision"]
        white_payload = torch.load(
            args.cmc_white_matrix, map_location="cpu", weights_only=False
        )
        if not isinstance(white_payload, dict) or set(white_payload) != {"vision"}:
            raise ValueError("CMC whitening cache must contain only the vision branch")
        expected_cmc_names = {
            f"model.language_model.layers.{layer_index}.{branch}.{part_name}"
            for layer_index in range(len(layers))
            for branch, part_names in (
                ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                ("mlp", ("gate_proj", "up_proj")),
            )
            for part_name in part_names
        }
        if not isinstance(adapters, dict) or set(adapters) != expected_cmc_names:
            raise ValueError("CMC adapter cache does not cover all 216 target linears")
        if not isinstance(white_payload["vision"], dict) or set(
            white_payload["vision"]
        ) != expected_cmc_names:
            raise ValueError("CMC whitening cache does not cover all 216 target linears")
        adapter_sources = {
            "cmc_adapters": file_fingerprint(args.cmc_adapters),
            "cmc_white_matrix": file_fingerprint(args.cmc_white_matrix),
        }
    mode = args.action.replace("-", "_")
    source_fingerprints = {
        "activation_scales": file_fingerprint(args.mas_activation_scales),
        "smooth_parameters": file_fingerprint(args.mas_parameters),
        **adapter_sources,
    }
    scale_fingerprint = tensor_fingerprint(
        (
            f"layers.{layer_index}.{name}",
            value,
        )
        for layer_index, state in parameters.items()
        for name, value in state.items()
        if isinstance(value, Tensor)
        and ("text_smooth_scale" in name or "vision_smooth_scale" in name)
    )
    payload = make_metadata(
        mode=mode,
        model_signature=model_signature(model),
        layer_count=len(layers),
        scale_fingerprint=scale_fingerprint,
        source_fingerprints=source_fingerprints,
        complete=True,
    )
    payload["layers"] = []
    for layer_index, layer in enumerate(layers):
        print(f"Packing {mode} layer {layer_index + 1}/{len(layers)}", flush=True)
        payload["layers"].append(
            {
                operator_name: _mas_operator_parts(
                    layer,
                    parameters[layer_index],
                    operator_name,
                    mode,
                    adapters,
                    layer_index,
                )
                for operator_name in PART_NAMES
            }
        )
    if mode == "masquant_cmc":
        payload["adapter_metadata"] = {
            "rank_ratio": 0.05,
            "quant_cmc": 0,
            "whitening": "coco_vision",
            "precision": "floating_bf16_runtime",
        }
    validate_checkpoint(
        payload,
        mode=mode,
        model_signature=model_signature(model),
        scale_fingerprint=scale_fingerprint,
    )
    del model
    gc.collect()
    return payload


def _target_weight_key(name: str) -> bool:
    if not name.startswith("model.language_model.layers."):
        return False
    suffixes = tuple(f".{part}.weight" for part in {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    })
    bias_suffixes = tuple(value.replace(".weight", ".bias") for value in suffixes)
    return name.endswith(suffixes + bias_suffixes)


def _calibrated_linear(layer: nn.Module, part_name: str) -> nn.Module:
    if part_name in {"q_proj", "k_proj", "v_proj", "o_proj"}:
        return getattr(layer.self_attn, part_name)
    return getattr(layer.mlp, part_name)


def _mquant_operator_parts(
    layer: nn.Module, operator_name: str
) -> dict[str, Any]:
    parts = []
    for part_name in PART_NAMES[operator_name]:
        wrapper = _calibrated_linear(layer, part_name)
        linear = getattr(wrapper, "module", None)
        quantizer = getattr(getattr(wrapper, "quantizer", None), "quantizer", None)
        activation_scale = getattr(quantizer, "scale", None)
        if not isinstance(linear, nn.Linear) or not isinstance(activation_scale, Tensor):
            raise TypeError(f"calibrated MQuant module {part_name} is incomplete")
        part = {
            "name": part_name,
            "activation_scale": activation_scale.detach().cpu().to(torch.bfloat16).reshape(1),
            "linear": _pack_linear(linear.weight, linear.bias),
        }
        if part_name == "down_proj":
            order = int(getattr(wrapper, "K", 0))
            matrix = getattr(wrapper, "had_K", None)
            if order <= 1 or not isinstance(matrix, Tensor):
                raise ValueError("MQuant Down is missing its online Hadamard configuration")
            part["hadamard_order"] = order
            part["hadamard_matrix"] = matrix.detach().cpu().to(torch.int8).contiguous()
        parts.append(part)
    scales = [part["activation_scale"] for part in parts]
    if any(not torch.equal(scales[0], value) for value in scales[1:]):
        raise ValueError(f"MQuant {operator_name} activation scales cannot be fused")
    return {"part_names": PART_NAMES[operator_name], "parts": parts}


def export_mquant(args: argparse.Namespace) -> dict[str, Any]:
    if args.mquant_static_model is None:
        raise ValueError("MQuant export requires --mquant-static-model")
    for path in args.mquant_python_path:
        sys.path.insert(0, str(path.resolve()))
    calibrated = torch.load(
        args.mquant_static_model,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    ).eval()
    raw_model = _load_hf_model(args.model)
    raw_layers = get_text_layers(raw_model)
    calibrated_layers = get_text_layers(calibrated)
    if len(raw_layers) != len(calibrated_layers):
        raise ValueError("MQuant calibrated model layer count mismatch")
    scale_items = []
    packed_layers = []
    for layer_index, layer in enumerate(calibrated_layers):
        print(f"Extracting MQuant layer {layer_index + 1}/{len(calibrated_layers)}", flush=True)
        record = {
            operator_name: _mquant_operator_parts(layer, operator_name)
            for operator_name in PART_NAMES
        }
        packed_layers.append(record)
        for operator_name, operator in record.items():
            for part in operator["parts"]:
                scale_items.append(
                    (
                        f"layers.{layer_index}.{operator_name}.{part['name']}",
                        part["activation_scale"],
                    )
                )
    raw_state = raw_model.state_dict()
    calibrated_state = calibrated.state_dict()
    overrides = {}
    for name, raw_value in raw_state.items():
        if _target_weight_key(name):
            continue
        value = calibrated_state.get(name)
        if value is None:
            raise ValueError(f"calibrated MQuant model is missing state {name}")
        if value.shape != raw_value.shape or value.dtype != raw_value.dtype:
            raise ValueError(f"calibrated MQuant state mismatch for {name}")
        overrides[name] = value.detach().cpu().contiguous()
    payload = make_metadata(
        mode="mquant",
        model_signature=model_signature(raw_model),
        layer_count=len(raw_layers),
        scale_fingerprint=tensor_fingerprint(scale_items),
        source_fingerprints={
            "calibrated_w8a8_model": file_fingerprint(args.mquant_static_model)
        },
        complete=True,
    )
    payload["calibration_metadata"] = {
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
        "weight_groupsize": -1,
        "weight_asymmetric": False,
        "activation_groupsize": -1,
        "activation_asymmetric": False,
        "activation_clip_ratio": 1.0,
        "activation_observer": "minmax",
        "calibration_mode": "v2",
        "online_llm_hadamard": True,
        "static_activation": True,
        "attention_implementation_for_e2e": "sdpa",
    }
    payload["layers"] = packed_layers
    payload["model_overrides"] = overrides
    validate_checkpoint(
        payload,
        mode="mquant",
        model_signature=model_signature(raw_model),
        scale_fingerprint=payload["scale_fingerprint"],
    )
    del raw_model, calibrated, raw_state, calibrated_state
    gc.collect()
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action",
        choices=("masquant-split", "masquant-cmc", "mquant"),
        required=True,
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mas-activation-scales", type=Path, default=DEFAULT_MAS_ACTIVATIONS
    )
    parser.add_argument("--mas-parameters", type=Path, default=DEFAULT_MAS_PARAMETERS)
    parser.add_argument("--cmc-adapters", type=Path)
    parser.add_argument("--cmc-white-matrix", type=Path)
    parser.add_argument("--mquant-static-model", type=Path)
    parser.add_argument(
        "--mquant-python-path",
        type=Path,
        action="append",
        default=[WORKSPACE_ROOT / "methods/MQuant", WORKSPACE_ROOT / "methods/MQuant/third/VLMEvalKit"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.is_dir():
        raise FileNotFoundError(args.model)
    required = [args.mas_activation_scales, args.mas_parameters]
    if args.action == "mquant":
        required = [args.mquant_static_model]
    for path in required:
        if path is None or not path.is_file():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    payload = export_mquant(args) if args.action == "mquant" else export_masquant(args)
    output = save_checkpoint(payload, args.output)
    print(
        json.dumps(
            {
                "output": str(output),
                "size_bytes": output.stat().st_size,
                "method": payload["method"],
                "backend": payload["backend"],
                "layers": len(payload["layers"]),
                "complete": payload["complete"],
                "scale_fingerprint": payload["scale_fingerprint"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
