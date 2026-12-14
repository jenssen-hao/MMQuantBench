"""Validate v2 against the actual original model, then measure real-shape M=1."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from .algorithm_checkpoint_v1 import PART_NAMES, file_fingerprint
from .checkpoint import get_text_layers
from .mquant_activation_reference import capture_forward_codes
from .mquant_signed_backend import (validate_signed_checkpoint, SignedMQuantRuntime,
    signed_gemv, static_signed_quantize)
from .prepare_masquant_mquant_checkpoint import _calibrated_linear
from .benchmark_signed_unified import SIGNED_CHECKPOINT, load_signed
from .benchmark_decode_optimization import ROOT, FORMAL_SELECTION
from . import benchmark as base
from . import benchmark_masquant_mquant as mq
from .datasets import load_manifest_samples


def elapsed(function, iterations=50):
    for _ in range(10):
        function()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(iterations):
        function()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iterations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() or "CUDA_VISIBLE_DEVICES" in os.environ:
        raise ValueError("new output directory and physical GPU required")
    mq._gpu_precheck(1095)
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True)
    for path in (ROOT.parents[1] / "methods/MQuant", ROOT.parents[1] / "methods/MQuant/third/VLMEvalKit"):
        sys.path.insert(0, str(path))
    from fake_quant.hadamard_utils import matmul_hadU_cuda
    from .kernels import cutlass_w8a8_gemm, hadamard_mix, hadamard_power2
    from transformers import AutoProcessor
    source_path = args.static_model
    source = torch.load(source_path, map_location="cpu", weights_only=False, mmap=True).eval()
    layers = get_text_layers(source)
    payload = torch.load(SIGNED_CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    validate_signed_checkpoint(payload)
    weights, numerics, micro = [], [], []
    generator = torch.Generator().manual_seed(731)
    for index, layer in enumerate(payload["layers"]):
        print(json.dumps({"checking_weight_layer": index}), flush=True)
        for operator, record in layer.items():
            for part in record["parts"]:
                wrapper = _calibrated_linear(layers[index], part["name"])
                linear = part["linear"]
                reconstructed = (linear["quantized_weight"].float() * linear["weight_scale"][:, None]).bfloat16()
                assert torch.equal(reconstructed, wrapper.module.weight)
                assert torch.equal(part["activation_scale"], wrapper.quantizer.quantizer.scale.reshape(1))
                weights.append(dict(layer=index, part=part["name"], elements=reconstructed.numel(),
                                    changed_weight_elements=0, static_scale_equal=True))
                if index not in (0, 35):
                    continue
                width, outputs = linear["in_features"], linear["out_features"]
                value = (torch.randn(1, width, generator=generator) * part["activation_scale"].float() * 60).bfloat16().cuda()
                scale = part["activation_scale"].cuda()
                wrapper.quantizer.to("cuda:0")
                uniform = wrapper.quantizer.quantizer
                # Upstream UniformQuantizer stores these as plain attributes,
                # so nn.Module.to() does not migrate a CPU-mapped checkpoint.
                uniform.scale = uniform.scale.cuda()
                uniform.zero_point = uniform.zero_point.cuda()
                # This calls BaseQuantizer.forward, including inputs.float().
                codes, dequant, dtype = capture_forward_codes(wrapper.quantizer, wrapper.quantizer.quantizer, value)
                actual_codes = static_signed_quantize(value, scale)
                assert torch.equal(actual_codes, codes.to(torch.int8)) and dtype == "torch.float32"
                w, sw = linear["quantized_weight"].cuda(), linear["weight_scale"].cuda()
                bias = None if linear["bias"] is None else linear["bias"].cuda()
                debug = torch.empty_like(value, dtype=torch.int8)
                actual = signed_gemv(value, scale, w, sw, bias, debug_codes=debug)
                reference = cutlass_w8a8_gemm(actual_codes, scale, w, sw)
                if bias is not None:
                    reference.add_(bias)
                assert torch.equal(debug, actual_codes) and torch.equal(actual, reference)
                fake = F.linear(dequant, wrapper.module.weight.cuda(), bias)
                relative = ((actual.float() - fake.float()).norm() / fake.float().norm()).item()
                assert torch.isfinite(actual).all() and relative < .01
                check = dict(layer=index, part=part["name"], codes_equal=True, signed_cutlass_bitwise_equal=True,
                             bf16_fakequant_relative_rmse=relative)
                if part["name"] == "down_proj":
                    had = part["hadamard_matrix"].cuda()
                    groups = part["hadamard_order"]
                    upstream_had = matmul_hadU_cuda(value, had, groups)
                    current_had = hadamard_mix(hadamard_power2(value, groups), had)
                    check["hadamard_different_elements"] = int((upstream_had != current_had).sum())
                    check["hadamard_max_abs_error"] = (upstream_had.float() - current_had.float()).abs().max().item()
                    # Report exactness honestly; the full required transform
                    # must be present even when floating reduction orders differ.
                    torch.testing.assert_close(current_had, upstream_had, rtol=.03, atol=float(scale)*.1)
                numerics.append(check)
                if index == 0:
                    def unfused():
                        output = cutlass_w8a8_gemm(static_signed_quantize(value, scale), scale, w, sw)
                        return output if bias is None else output.add_(bias)
                    out = torch.empty_like(actual)
                    unfused_us = elapsed(unfused)
                    fused_us = elapsed(lambda: signed_gemv(value, scale, w, sw, bias, out=out))
                    micro.append(dict(part=part["name"], shape=[1, outputs, width],
                                      signed_quant_plus_cutlass_us=unfused_us, signed_fused_m1_us=fused_us))
                wrapper.quantizer.cpu()
                uniform.scale = uniform.scale.cpu()
                uniform.zero_point = uniform.zero_point.cpu()
    torch.cuda.empty_cache()
    model, runtime, metadata = load_signed()
    processor = AutoProcessor.from_pretrained(base.DEFAULT_MODEL, local_files_only=True)
    source = source.to("cuda:0")
    for layer in layers:
        for names in PART_NAMES.values():
            for name in names:
                uniform = _calibrated_linear(layer, name).quantizer.quantizer
                uniform.scale = uniform.scale.cuda()
                uniform.zero_point = uniform.zero_point.cuda()
    quality = []
    for sample in load_manifest_samples(FORMAL_SELECTION):
        cpu, _ = base._prepare_inputs(processor, sample)
        inputs, _ = base._move_inputs(cpu, torch.device("cuda:0"))
        runtime.reset(enabled=False, check_finite=True)
        source.generation_config.cache_implementation = "dynamic"
        reference = mq._generate_sequences(source, inputs, 16)
        model.generation_config.cache_implementation = "dynamic"
        actual = mq._generate_sequences(model, inputs, 16)
        runtime.assert_finite()
        text = mq._decode(processor, actual, inputs["input_ids"].shape[-1])
        original_text = mq._decode(processor, reference, inputs["input_ids"].shape[-1])
        assert not mq._text_diagnostics(text) and "\ufffd" not in text
        ids = actual[0, inputs["input_ids"].shape[-1]:].tolist()
        original_ids = reference[0, inputs["input_ids"].shape[-1]:].tolist()
        quality.append(dict(sample_id=sample.sample_id, output=text, original_fakequant_output=original_text,
                            ids_equal=ids == original_ids, output_ids=ids, original_output_ids=original_ids))
        print(json.dumps(quality[-1]), flush=True)
    result = dict(checkpoint=file_fingerprint(SIGNED_CHECKPOINT), weights=weights, numerics=numerics,
                  microbenchmark=micro, quality=quality, backend=metadata,
                  gptq_capture_checks=payload["gptq_capture_checks"],
                  quality_scope="8 fixed captions only; not task accuracy or bitwise fakequant Linear equivalence")
    (args.output_dir / "audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"weight_matrices": len(weights), "changed_weights": 0,
                      "numerical_projections": len(numerics), "quality_samples": len(quality),
                      "exact_caption_matches": sum(q["ids_equal"] for q in quality)}), flush=True)


if __name__ == "__main__":
    main()
