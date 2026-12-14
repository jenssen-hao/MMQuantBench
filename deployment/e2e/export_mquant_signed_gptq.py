"""Replay GPTQ scales and capture or uniquely recover original signed codes.

No upstream source is edited. Original static scales are reused only after all
252 exported weights reconstruct the source BF16 weights exactly and transformed
non-Linear state matches. Raw replay differences and injective-grid recoveries
are recorded explicitly; no new absmax RTN weight scale is introduced.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

from .algorithm_checkpoint_v1 import PART_NAMES, file_fingerprint, tensor_fingerprint
from .checkpoint import get_text_layers
from .prepare_masquant_mquant_checkpoint import _calibrated_linear


ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--static-model", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--launch-blocking", action="store_true")
    parser.add_argument("--resume-capture", type=Path)
    args = parser.parse_args()
    static, reference = args.static_model, args.reference_checkpoint
    if args.launch_blocking:
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be unset")
    if args.output.exists() or args.capture_dir.exists():
        raise FileExistsError("outputs must be new")
    args.capture_dir.mkdir(parents=True)

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mquant-signed-export-mpl")
    for path in (ROOT / "methods/MQuant", ROOT / "methods/MQuant/third/VLMEvalKit"):
        sys.path.insert(0, str(path))
    import eval_general
    from fake_quant import gptq, quant_utils
    from fake_quant.gptq.gptq_utils import GPTQ

    from .benchmark_masquant_mquant import _gpu_precheck
    _gpu_precheck(1095)
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    source = torch.load(static, map_location="cpu", weights_only=False, mmap=True).eval()
    legacy = torch.load(reference, map_location="cpu", weights_only=False, mmap=True)
    source_layers = get_text_layers(source)
    targets, records, checks = {}, {}, []
    original_fasterquant = GPTQ.fasterquant
    original_driver = gptq.qwen3vl_rtn_gptq_fwrd_plus
    original_sym_quant = quant_utils.sym_quant
    context = {"active": None}

    # model_static.pt retains the rotated embedding, so its diagonal signs can
    # be recovered without changing weights or calibrating anything. Replaying
    # the advertised seed is not sufficient if RNG consumption has changed.
    from fake_quant import qwen3vl_rotation as rotation
    from fake_quant.hadamard_utils import matmul_hadU
    original_rotation = rotation.rotate_qwen3vl_model
    original_orthogonal = rotation.get_orthogonal_matrix

    def source_rotation(model, config):
        original_embedding = model.model.embed_tokens.weight[:128].detach().cpu().double()
        rotated_embedding = source.model.embed_tokens.weight[:128].detach().cpu().double()
        unrotated = matmul_hadU(rotated_embedding)
        scores = (unrotated * original_embedding).sum(0)
        signs = torch.sign(scores)
        if (signs == 0).any():
            raise AssertionError("ambiguous source Hadamard diagonal")
        source_q = matmul_hadU(torch.diag(signs))

        def matching_rotation(size, mode, device="cuda:0"):
            if size == signs.numel() and mode == "hadamard":
                seeded = original_orthogonal(size, mode, device)
                print(json.dumps({"source_rotation_matches_seed": torch.equal(seeded.cpu(), source_q),
                                  "source_rotation_sha256": tensor_fingerprint([("Q", source_q)])}), flush=True)
                return source_q.to(device)
            return original_orthogonal(size, mode, device)

        rotation.get_orthogonal_matrix = matching_rotation
        try:
            result = original_rotation(model, config)
            expected_e = (original_embedding @ source_q).bfloat16()
            actual_e = model.model.embed_tokens.weight[:128].detach().cpu()
            print(json.dumps({"rotation_embedding_actual_vs_formula": int((actual_e != expected_e).sum()),
                              "rotation_embedding_source_vs_formula": int((rotated_embedding.bfloat16() != expected_e).sum()),
                              "model_device_map": str(getattr(model, "hf_device_map", None))}), flush=True)
            return result
        finally:
            rotation.get_orthogonal_matrix = original_orthogonal

    rotation.rotate_qwen3vl_model = source_rotation

    def observe_signed_codes(x, scale, maxq):
        result = original_sym_quant(x, scale, maxq)
        capture = context["active"]
        if capture is not None:
            codes, actual_scale = result
            if codes.ndim != 2 or codes.shape[1] != 1:
                raise RuntimeError("strict GPTQ export rejects RTN/fallback matrix quantization")
            capture["codes"][:, capture["column"]].copy_(codes[:, 0].to(torch.int8))
            capture["column"] += 1
            if capture["scale"] is None:
                capture["scale"] = actual_scale.detach().clone()
        return result

    def capture_fasterquant(instance, *positional, **kwargs):
        if positional or kwargs.get("groupsize", -1) != -1 or kwargs.get("static_groups", False):
            raise ValueError("strict export supports the original per-channel groupsize=-1 recipe")
        key = targets[id(instance.layer)]
        quantizer = instance.quantizer
        if quantizer.bits != 8 or not quantizer.sym:
            raise ValueError("signed W8 GPTQ required")
        index, name = key
        cached_path = None if args.resume_capture is None else args.resume_capture / f"layer{index:02d}_{name}.pt"
        if cached_path is not None and cached_path.exists():
            cached = torch.load(cached_path, map_location="cpu", weights_only=True)
            old = _calibrated_linear(source_layers[index], name).module.weight
            reconstructed = (cached["quantized_weight"].float() * cached["weight_scale"][:, None]).to(old.dtype)
            if not torch.equal(reconstructed, old):
                raise AssertionError(f"invalid resumed GPTQ capture: {key}")
            instance.layer.weight.copy_(old.to(instance.layer.weight.device))
            quantizer.scale = cached["weight_scale"].to(instance.layer.weight.device).reshape(-1, 1)
            quantizer.zero = torch.zeros_like(quantizer.scale)
            checks.append({"layer": index, "part": name, "elements": old.numel(),
                           "replay_vs_original_different_weights": 0,
                           "captured_codes_reconstruct_replay_exactly": True,
                           "resumed_capture": file_fingerprint(cached_path)})
            path = args.capture_dir / cached_path.name
            with path.open("xb") as handle:
                torch.save(cached, handle)
            records[key] = path
            print(json.dumps({"resumed": f"{index}.{name}", "completed": len(records)}), flush=True)
            return
        diagonal = instance.H.diag().clone()
        diagonal[diagonal == 0] = 1
        inverse = torch.argsort(torch.argsort(diagonal, descending=True)) if kwargs.get("actorder") else None
        capture = {"codes": torch.empty_like(instance.layer.weight, dtype=torch.int8),
                   "column": 0, "scale": None}
        original_quantize = quantizer.quantize

        def observe_quantize(x):
            context["active"] = capture
            try:
                return original_quantize(x)
            finally:
                context["active"] = None

        quantizer.quantize = observe_quantize
        try:
            original_fasterquant(instance, **kwargs)
        finally:
            delattr(quantizer, "quantize")
        if capture["column"] != instance.columns or capture["scale"] is None:
            raise RuntimeError(f"incomplete GPTQ capture: {key}")
        codes = capture["codes"]
        if inverse is not None:
            codes = codes[:, inverse]
        scale = capture["scale"].reshape(-1)
        if scale.dtype != torch.float32 or torch.count_nonzero(quantizer.zero).item():
            raise ValueError("original FP32 symmetric weight scale required")
        reconstructed = (codes.float() * scale[:, None]).to(instance.layer.weight.dtype)
        if not torch.equal(reconstructed, instance.layer.weight):
            raise AssertionError(f"captured codes do not reconstruct GPTQ weight: {key}")
        index, name = key
        old = _calibrated_linear(source_layers[index], name).module.weight
        cpu_weight = instance.layer.weight.detach().cpu()
        different = (cpu_weight != old).sum().item()
        raw_different = different
        recovery = None
        if different:
            # GPTQ's Hessian solve can choose different boundary codes across
            # runs. Its per-channel scale is chosen from the unchanged rotated
            # pre-GPTQ weight, before the Hessian solve. Recover the original
            # codes on that grid only if BF16 reconstruction is exact and the
            # entire signed grid is injective for every channel.
            cpu_scale = scale.cpu()
            grid = (torch.arange(-128, 128).float()[None, :] * cpu_scale[:, None]).bfloat16()
            if not (grid[:, 1:] > grid[:, :-1]).all():
                raise AssertionError(f"ambiguous BF16 signed grid: {key}")
            recovered = torch.round(old.float() / cpu_scale[:, None]).clamp(-128, 127).to(torch.int8)
            recovered_weight = (recovered.float() * cpu_scale[:, None]).to(old.dtype)
            recovered_different = (recovered_weight != old).sum().item()
            recovery = {"raw_replay_different_weights": raw_different,
                        "original_on_replayed_scale_grid_different_weights": recovered_different,
                        "grid_injective_all_channels": True,
                        "raw_replay_relative_rmse": ((cpu_weight.float()-old.float()).norm()/old.float().norm()).item()}
            (args.capture_dir / f"layer{index:02d}_{name}_recovery.json").write_text(json.dumps(recovery, indent=2))
            if recovered_different == 0:
                codes = recovered.to(instance.layer.weight.device)
                instance.layer.weight.copy_(old.to(instance.layer.weight.device))
                different = 0
        check = {"layer": index, "part": name, "elements": old.numel(),
                 "replay_vs_original_different_weights": different,
                 "captured_codes_reconstruct_replay_exactly": True}
        if recovery is not None:
            check["source_grid_recovery"] = recovery
        checks.append(check)
        (args.capture_dir / "weight_checks.json").write_text(json.dumps(checks, indent=2))
        if different:
            raise AssertionError(f"GPTQ replay differs from source; static scales cannot be reused: {check}")
        record = {"in_features": instance.columns, "out_features": instance.rows,
                  "quantized_weight": codes.cpu().contiguous(), "weight_scale": scale.cpu().contiguous(),
                  "bias": None if instance.layer.bias is None else instance.layer.bias.detach().cpu().clone(),
                  "gptq_scale_provenance": "original_find_params_on_replayed_pre_gptq_weight",
                  "code_provenance": "captured_column_quantization" if recovery is None else "unique_source_bf16_grid_recovery",
                  "source_grid_recovery": recovery}
        path = args.capture_dir / f"layer{index:02d}_{name}.pt"
        with path.open("xb") as handle:
            torch.save(record, handle)
        records[key] = path
        print(json.dumps({"captured": f"{index}.{name}", "exact_source_weight": True,
                          "completed": len(records)}), flush=True)

    def capture_driver(model, dataset, device, dataset_name, config):
        state = model.model.state_dict()
        override_checks = []
        for name, expected in legacy["model_overrides"].items():
            actual = state[name].detach().cpu()
            different = (actual != expected).sum().item()
            override_checks.append({"name": name, "different": different, "elements": actual.numel(),
                                    "actual_first": actual.flatten()[:8].float().tolist(),
                                    "source_first": expected.flatten()[:8].float().tolist()})
        (args.capture_dir / "rotation_checks.json").write_text(json.dumps(override_checks, indent=2))
        if any(c["different"] for c in override_checks):
            raise AssertionError(f"pre-GPTQ rotated state changed: {[c for c in override_checks if c['different']][:3]}")
        for index, layer in enumerate(get_text_layers(model.model)):
            for names in PART_NAMES.values():
                for name in names:
                    targets[id(_calibrated_linear(layer, name).module)] = (index, name)
        result = original_driver(model, dataset, device, dataset_name, config)
        state = model.model.state_dict()
        for name, expected in legacy["model_overrides"].items():
            if not torch.equal(state[name].detach().cpu(), expected):
                raise AssertionError(f"rotated/fused non-Linear source changed: {name}")
        return result

    def reuse_static(model, config, dataset, count):
        if len(records) != 252:
            raise AssertionError("all 252 GPTQ weights must match before static scale reuse")
        for index, layer in enumerate(get_text_layers(model.model)):
            for names in PART_NAMES.values():
                for name in names:
                    target = _calibrated_linear(layer, name).quantizer
                    original = _calibrated_linear(source_layers[index], name).quantizer
                    target.quantizer.scale = original.quantizer.scale.to("cuda:0").clone()
                    target.quantizer.zero_point = original.quantizer.zero_point.to("cuda:0").clone()
                    target.calibrate, target.last_calibrate, target.quant = False, False, True
        print("Reused all 252 original static scales; no static recalibration.", flush=True)

    GPTQ.fasterquant = capture_fasterquant
    quant_utils.sym_quant = observe_signed_codes
    gptq.qwen3vl_rtn_gptq_fwrd_plus = capture_driver
    quant_utils.calib_qwen2vl_plus = reuse_static
    sys.argv = ["mquant-signed-gptq-export", "--model", "qwen3_vl", "--model_args",
                f"pretrained={args.model.resolve()},device_map=cuda:0", "--device", "cuda:0",
                "--batch_size", "1", "--method", "mquant", "--quant", "--quant_llm",
                "--rotate", "--rotate_llm", "--rotate_mode", "hadamard", "--no_fuse_visual_clip",
                "--no_fuse_visual_cross_attn", "--llm_w_bits", "8", "--llm_a_bits", "8",
                "--visual_w_bits", "16", "--visual_a_bits", "16", "--llm_w_clip", "--act_order",
                "--online_llm_hadamard", "--llm_static", "--dataset_name", "TextVQA_VAL",
                "--nsamples", "128", "--calib_num", "256", "--calib_mode", "v2",
                "--mquant_seed", "42", "--percdamp", "0.01",
                "--mquant_calibrate_only", "--attn_implementation", "sdpa", "--verbosity", "DEBUG"]
    eval_general.cli_evaluate(eval_general.parse_eval_args())
    if len(records) != 252:
        raise AssertionError("incomplete export")
    layers = []
    for index, layer in enumerate(source_layers):
        operators = {}
        for operator, names in PART_NAMES.items():
            parts = []
            for name in names:
                wrapper = _calibrated_linear(layer, name)
                uniform = wrapper.quantizer.quantizer
                if uniform.zero_point.item() != 0:
                    raise AssertionError("nonzero original activation zero point")
                part = {"name": name, "activation_scale": uniform.scale.detach().cpu().reshape(1).clone(),
                        "linear": torch.load(records[(index, name)], weights_only=True)}
                if name == "down_proj":
                    part.update(hadamard_order=int(wrapper.K), hadamard_matrix=wrapper.had_K.cpu().to(torch.int8))
                parts.append(part)
            operators[operator] = {"part_names": names, "parts": parts}
        layers.append(operators)
    payload = {"format": "qwen3vl_mquant_signed_gptq", "version": 2, "method": "mquant",
               "backend": "mquant_signed_cutlass_static_a8", "complete": True, "fallback_allowed": False,
               "quantization_scheme": "original_gptq_signed_int8_fp32_weight_scale",
               "rounding_mode": "fp32_divide_nearest_even_signed_int8", "activation_bounds": [-128, 127],
               "model_signature": legacy["model_signature"], "layer_count": 36,
               "layers": layers, "model_overrides": legacy["model_overrides"],
               "source_fingerprints": {"original_static_model": file_fingerprint(static),
                                       "export_script": file_fingerprint(__file__)},
               "scale_fingerprint": tensor_fingerprint((f"{i}.{op}.{p['name']}", p["activation_scale"])
                    for i, layer in enumerate(layers) for op, record in layer.items() for p in record["parts"]),
               "gptq_capture_checks": checks, "calibration_metadata": legacy["calibration_metadata"],
               "static_scales_reused": 252, "recalibrated_static": False,
               "transformed_non_linear_state_equal": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        torch.save(payload, handle)
    print(json.dumps({"checkpoint": str(args.output), "weights": len(records), "source_weights_exact": True}), flush=True)


if __name__ == "__main__":
    main()
