"""Generate Qwen3-VL MASQuant-CMC COCO whitening and rank-0.05 adapters."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from .algorithm_checkpoint_v1 import file_fingerprint
from .checkpoint import quantize_affine_w8_weight


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path(os.getenv("MMQUANT_MODEL_PATH", "models/Qwen3-VL-8B-Instruct"))
DEFAULT_PARAMETERS = (
    WORKSPACE_ROOT
    / "methods/MASQuant/outputs/Qwen3-VL-8B-Instruct/W8A8/"
    "text-vision-128-2epochs-parameters.pth"
)
DEFAULT_ACTIVATION_SCALES = (
    WORKSPACE_ROOT
    / "methods/MASQuant/act_scales/Qwen3-VL-8B-Instruct/W8A8/"
    "Qwen3-VL-8B-Instruct-text-vision-128.pt"
)
DEFAULT_VISION_JSON = (
    WORKSPACE_ROOT
    / "configs/masquant_coco_128.json"
)
DEFAULT_IMAGE_ROOT = Path(os.getenv("MMQUANT_DATA_ROOT", "data"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument(
        "--activation-scales", type=Path, default=DEFAULT_ACTIVATION_SCALES
    )
    parser.add_argument("--vision-json", type=Path, default=DEFAULT_VISION_JSON)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--rank", type=float, default=0.05)
    parser.add_argument("--quant-cmc", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--white-output", type=Path, required=True)
    parser.add_argument("--adapter-output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def _validate(args: argparse.Namespace) -> None:
    if args.device != "cuda:0":
        raise ValueError("CMC calibration is pinned to physical cuda:0")
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be unset")
    if args.samples != 128 or args.rank != 0.05 or args.quant_cmc != 0:
        raise ValueError("required CMC config is samples=128, rank=0.05, quant_cmc=0")
    for path in (
        args.model,
        args.parameters,
        args.activation_scales,
        args.vision_json,
        args.image_root,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    for path in (args.white_output, args.adapter_output, args.metadata_output):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")


def _load_scales(path: Path) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or set(int(key) for key in payload) != set(range(36)):
        raise ValueError("MASQuant parameter cache must contain exactly 36 layers")
    text: dict[str, Tensor] = {}
    vision: dict[str, Tensor] = {}
    for layer_index in range(36):
        state = payload[layer_index] if layer_index in payload else payload[str(layer_index)]
        for part in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"):
            branch = "self_attn" if part in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
            name = f"model.language_model.layers.{layer_index}.{branch}.{part}"
            for modality, target in (("text", text), ("vision", vision)):
                key = f"{branch}.{part}.{modality}_smooth_scale"
                scale = state.get(key)
                if not isinstance(scale, Tensor) or scale.ndim != 1:
                    raise ValueError(f"invalid learned smooth scale {layer_index}:{key}")
                if not bool(torch.isfinite(scale).all()) or bool((scale == 0).any()):
                    raise ValueError(f"non-finite or zero learned smooth scale {layer_index}:{key}")
                target[name] = scale.detach().to(torch.bfloat16).contiguous()
    return text, vision


def _target_linears(model: nn.Module) -> dict[str, nn.Linear]:
    result = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and name.startswith("model.language_model.layers.")
        and any(
            name.endswith(suffix)
            for suffix in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")
        )
    }
    if len(result) != 36 * 6:
        raise ValueError(f"expected 216 CMC target linears, found {len(result)}")
    return result


def _prepare_calibration_inputs(
    processor: AutoProcessor,
    args: argparse.Namespace,
) -> list[dict[str, Tensor]]:
    masquant_root = WORKSPACE_ROOT / "methods/MASQuant"
    sys.path.insert(0, str(masquant_root))
    os.environ["MASQUANT_VISION_JSON"] = str(args.vision_json.resolve())
    os.environ["MASQUANT_IMAGE_ROOT"] = str(args.image_root.resolve())
    from custom_dataset import prepare_dataset, prepare_dataset_before_quant

    conversations = prepare_dataset(n_sample=args.samples, data_type="vision-only")
    return prepare_dataset_before_quant(
        processor,
        conversations,
        batch_size=1,
        is_qwen3_vl=True,
    )


@torch.inference_mode()
def _collect_covariances(
    model: nn.Module,
    inputs: list[dict[str, Tensor]],
    vision_scales: dict[str, Tensor],
    image_token_id: int,
    device: torch.device,
) -> dict[str, Tensor]:
    linears = _target_linears(model)
    covariances: dict[str, Tensor] = {}
    scales_on_device = {
        name: scale.to(device=device, dtype=torch.float32)
        for name, scale in vision_scales.items()
    }
    state: dict[str, Tensor | None] = {"mask": None}
    handles = []

    def hook(_module: nn.Module, values: tuple[Tensor, ...], _output: Tensor, name: str) -> None:
        value = values[0].reshape(-1, values[0].shape[-1]).to(torch.float32)
        mask = state["mask"]
        if mask is None or mask.numel() != value.shape[0]:
            raise RuntimeError(f"vision mask does not match CMC input rows for {name}")
        selected = value[mask] / scales_on_device[name]
        addition = selected.t().matmul(selected)
        covariances[name] = addition if name not in covariances else covariances[name].add_(addition)

    for name, module in linears.items():
        handles.append(module.register_forward_hook(lambda m, x, y, name=name: hook(m, x, y, name)))
    try:
        for index, cpu_batch in enumerate(inputs):
            batch = {name: value.to(device) for name, value in cpu_batch.items()}
            state["mask"] = batch["input_ids"].eq(image_token_id).reshape(-1)
            if not bool(state["mask"].any()):
                raise RuntimeError(f"calibration sample {index} contains no image tokens")
            model(**batch, use_cache=False)
            print(f"CMC covariance sample {index + 1}/{len(inputs)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if set(covariances) != set(linears):
        missing = sorted(set(linears) - set(covariances))
        raise RuntimeError(f"CMC covariance hooks missed modules: {missing[:8]}")
    return covariances


@torch.inference_mode()
def _decompose(
    model: nn.Module,
    covariances: dict[str, Tensor],
    text_scales: dict[str, Tensor],
    vision_scales: dict[str, Tensor],
    rank_ratio: float,
) -> tuple[dict[str, Tensor], dict[str, dict[str, Any]]]:
    white: dict[str, Tensor] = {}
    adapters: dict[str, dict[str, Any]] = {}
    linears = _target_linears(model)
    for index, (name, module) in enumerate(linears.items()):
        covariance = covariances.pop(name).to(torch.float64)
        u_cov, singular_cov, _ = torch.linalg.svd(covariance, full_matrices=False)
        transform = (u_cov * singular_cov.sqrt()).t().contiguous()
        text_scale = text_scales[name].to(module.weight.device, dtype=torch.bfloat16)
        vision_scale = vision_scales[name].to(module.weight.device, dtype=torch.bfloat16)
        text_weight = module.weight.to(torch.bfloat16) * text_scale[None, :]
        encoded, weight_scale, _ = quantize_affine_w8_weight(text_weight)
        decoded_text_weight = (
            (encoded.to(torch.int16) + 1).to(torch.float32)
            * weight_scale.to(torch.float32)[:, None]
        )
        vision_weight = (
            module.weight.to(torch.bfloat16) * vision_scale[None, :]
        ).to(torch.float32)
        residual_t = (vision_weight - decoded_text_weight).t().to(torch.float64)
        u, singular, vh = torch.linalg.svd(transform.matmul(residual_t), full_matrices=False)
        rank = max(32, int(singular.numel() * rank_ratio))
        left = torch.linalg.inv(transform).matmul(u[:, :rank])
        right = torch.diag(singular[:rank]).matmul(vh[:rank])
        white[name] = transform.cpu()
        adapters[name] = {
            "L": left.clamp(-65500, 65500).cpu(),
            "R": right.clamp(-65500, 65500).cpu(),
            "rank": rank,
        }
        print(
            f"CMC SVD {index + 1}/{len(linears)} {name}: rank={rank}",
            flush=True,
        )
    return white, adapters


def main() -> None:
    args = parse_args()
    _validate(args)
    plan = {
        "model": str(args.model.resolve()),
        "parameters": str(args.parameters.resolve()),
        "activation_scales": str(args.activation_scales.resolve()),
        "vision_json": str(args.vision_json.resolve()),
        "image_root": str(args.image_root.resolve()),
        "samples": args.samples,
        "seed": args.seed,
        "weight_bits": 8,
        "activation_bits": 8,
        "rank_ratio": args.rank,
        "quant_cmc": args.quant_cmc,
        "whitening": "coco_vision",
        "device": args.device,
        "white_output": str(args.white_output.resolve()),
        "adapter_output": str(args.adapter_output.resolve()),
        "metadata_output": str(args.metadata_output.resolve()),
        "overwrite": False,
        "execute": args.execute,
    }
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        print("Dry run only; pass --execute after calibration approval.", flush=True)
        return
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=args.device,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    text_scales, vision_scales = _load_scales(args.parameters)
    calibration_inputs = _prepare_calibration_inputs(processor, args)
    image_token_id = int(model.config.image_token_id)
    covariances = _collect_covariances(
        model, calibration_inputs, vision_scales, image_token_id, device
    )
    white, adapters = _decompose(
        model, covariances, text_scales, vision_scales, args.rank
    )
    for path in (args.white_output, args.adapter_output, args.metadata_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"vision": white}, args.white_output)
    torch.save({"vision": adapters}, args.adapter_output)
    metadata = {
        **plan,
        "execute": True,
        "parameter_sha256": file_fingerprint(args.parameters),
        "activation_scale_sha256": file_fingerprint(args.activation_scales),
        "vision_json_sha256": file_fingerprint(args.vision_json),
        "white_sha256": file_fingerprint(args.white_output),
        "adapter_sha256": file_fingerprint(args.adapter_output),
        "module_count": len(adapters),
        "complete": len(adapters) == 36 * 6,
    }
    args.metadata_output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
