"""Fresh six-model protocol: signed MQuant, optimized QIG/MBQ and both MASQuant."""
import argparse
import gc
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
from transformers import AutoProcessor

from . import benchmark as base
from . import benchmark_masquant_mquant as mq
from .benchmark_decode_optimization import (
    ROOT, FORMAL_SELECTION, SELECTION_SHA, METRICS, CHECKPOINTS, load_model, measure, reset, distribution)
from .checkpoint import get_text_layers
from .datasets import load_manifest_samples
from .fused_decode_runtime import install_fused_decode, FusedDynamicLinear
from .fused_masquant_decode_runtime import install_capture_routing
from .graph_decode_runner import install_graph_decode, set_graph_variant
from .masquant_optimized_runtime import install_masquant_optimization, set_masquant_optimized
from .mquant_signed_backend import SignedMQuantRuntime, extension
from .runtime import TrackedLinear


SIGNED_CHECKPOINT = Path(os.getenv("MMQUANT_CHECKPOINT_DIR", str(ROOT / "checkpoints"))) / "qwen3vl8b_mquant_signed_gptq_w8a8_v2.pt"
BACKENDS = {"bf16": "torch_native_bf16_sdpa", "qig": "corrected_v3_dynamic_fused_dp4a_m1",
            "mbq": "corrected_v3_dynamic_fused_dp4a_m1",
            "mquant": "signed_gptq_v2_signed_cutlass_prefill_static_dp4a_m1",
            "masquant_split": "masquant_indexed_prefill_fused_quant_dp4a_m1",
            "masquant_cmc": "masquant_indexed_prefill_indexed_dp4a_m1"}


def load_signed():
    args = argparse.Namespace(model=base.DEFAULT_MODEL, local_files_only=True,
                              attention_implementation="sdpa")
    model = mq._new_model(args)
    payload = torch.load(SIGNED_CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    runtime = SignedMQuantRuntime(model, payload)
    model = model.to("cuda:0").eval()
    extension()
    return model, runtime, {"checkpoint": str(SIGNED_CHECKPOINT), "backend": runtime.backend,
                            "weight_quantization": payload["quantization_scheme"],
                            "activation_bounds": payload["activation_bounds"],
                            "static_scales_reused": payload["static_scales_reused"]}


def dispatch_proof(model, runtime, method):
    if method == "bf16":
        return {"target_quantized_operators": 0, "fallback": False}
    targets = [module for layer in get_text_layers(model) for module in layer.modules()
               if isinstance(module, torch.nn.Linear)]
    # CMC residuals use explicit BF16 mm; target projection modules must all be
    # replaced, and none may survive as an nn.Linear.
    if targets:
        raise AssertionError(f"unexpected BF16 nn.Linear in decoder: {method}")
    operators = ([m for m in model.modules() if isinstance(m, FusedDynamicLinear)]
                 if runtime is None else runtime.operators)
    assert len(operators) == 144
    if method in ("qig", "mbq"):
        weights = [op.quantized_weight for op in operators]
    elif method == "mquant":
        weights = [op.linear.quantized_weight for op in operators]
    else:
        weights = [(p["text"] if method.endswith("split") else p).quantized_weight
                   for op in operators for p in op.parts]
    assert all(w.dtype == torch.int8 and w.is_cuda for w in weights)
    return {"target_quantized_operators": len(operators), "int8_weight_buffers": len(weights),
            "bf16_decoder_linear_modules": len(targets), "fallback": False}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, choices=(1, 8), default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if "CUDA_VISIBLE_DEVICES" in os.environ or args.output_dir.exists() or args.repeats < 1:
        raise ValueError("unset CUDA_VISIBLE_DEVICES, positive repeats, new result directory required")
    precheck = mq._gpu_precheck(1095)
    assert precheck["index"] == 0 and precheck["sm_clock_mhz"] == 1095
    assert hashlib.sha256(FORMAL_SELECTION.read_bytes()).hexdigest() == SELECTION_SHA
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "selection.jsonl").write_bytes(FORMAL_SELECTION.read_bytes())
    samples = load_manifest_samples(FORMAL_SELECTION)[:args.samples]
    processor = AutoProcessor.from_pretrained(base.DEFAULT_MODEL, local_files_only=True)
    image_token = int(getattr(processor, "image_token_id", 151655))
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    gc.disable()
    models, resident, metadata, proofs = {}, {}, {}, {}
    variants = list(BACKENDS)
    for method in variants:
        before = torch.cuda.memory_allocated()
        model, runtime, meta = load_signed() if method == "mquant" else load_model(method, image_token)
        if method not in ("bf16", "mquant"):
            install_fused_decode(model, runtime)
        if method.startswith("masquant"):
            install_masquant_optimization(runtime, cmc_decode="indexed_dp4a")
            set_masquant_optimized(runtime, True)
            install_capture_routing(runtime, torch.device("cuda:0"))
        install_graph_decode(model)
        resident[method] = torch.cuda.memory_allocated() - before
        models[method] = model, runtime
        metadata[method] = meta
        proofs[method] = dispatch_proof(model, runtime, method)
        print(json.dumps({"loaded": method, "dispatch": proofs[method]}), flush=True)

    def activate(method):
        model, runtime = models[method]
        if method.startswith("masquant"):
            set_masquant_optimized(runtime, True)
        set_graph_variant(model, method)
        return model, runtime, sum(n for key, n in resident.items() if key != method)

    cpu, _ = base._prepare_inputs(processor, samples[0])
    inputs, _ = base._move_inputs(cpu, torch.device("cuda:0"))
    setup = []
    for method in variants:
        model, runtime, _ = activate(method)
        before = torch.cuda.memory_allocated()
        reset(model, runtime)
        tracked = [m for m in model.modules() if isinstance(m, TrackedLinear)]
        if method in ("qig", "mbq"):
            for module in tracked:
                module.tracking_enabled = True
        model.decode_graph.enabled = False
        reference = mq._generate_sequences(model, inputs, 16)
        if runtime is not None:
            proof = runtime.report()
            assert proof["operator_instances"] == 144
            assert all(op.stats.calls == 16 for op in runtime.operators)
            proofs[method]["eager_operator_calls"] = proof["operator_calls"]
            proofs[method]["every_operator_called_16_times"] = True
        elif method in ("qig", "mbq"):
            assert len(tracked) == 144 and all(m.call_count == 16 for m in tracked)
            proofs[method].update(eager_operator_calls=sum(m.call_count for m in tracked),
                                  every_operator_called_16_times=True)
            for module in tracked:
                module.tracking_enabled = False
        ids = reference[0, inputs["input_ids"].shape[-1]:].tolist()
        model.decode_graph.enabled = True
        model.decode_graph.allow_capture = True
        output = mq._generate_sequences(model, inputs, 16)
        torch.cuda.synchronize()
        assert output[0, inputs["input_ids"].shape[-1]:].tolist() == ids, method
        model.decode_graph.allow_capture = False
        setup.append({"variant": method, "eager_static_equals_graph": True, "output_ids": ids})
        del output, reference
        resident[method] += torch.cuda.memory_allocated() - before
    del cpu, inputs
    records, validations, comparisons, clocks = [], [], [], []
    for sample in samples:
        cpu, _ = base._prepare_inputs(processor, sample)
        inputs, _ = base._move_inputs(cpu, torch.device("cuda:0"))
        expected = {}
        for method in variants:
            model, runtime, dormant = activate(method)
            before = torch.cuda.memory_allocated()
            result = measure(model, runtime, processor, inputs, dormant, validate=True)
            if method.startswith("masquant"):
                assert sum(op.optimized_prefill_calls for op in runtime.operators) == 144
            if method == "mquant":
                assert sum(op.prefill_dispatches for op in runtime.operators) == 144
            validations.append(dict(variant=method, sample_id=sample.sample_id, **result))
            expected[method] = result["output_ids"]
            reset(model, runtime)
            resident[method] += torch.cuda.memory_allocated() - before
        for repeat in range(args.repeats):
            gc.collect()
            clock = int(subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=clocks.sm",
                                        "--format=csv,noheader,nounits"], check=True,
                                       capture_output=True, text=True).stdout.strip())
            assert clock == 1095
            clocks.append(dict(sample_id=sample.sample_id, repeat=repeat, sm_mhz=clock))
            order = variants if repeat % 2 == 0 else list(reversed(variants))
            for index, method in enumerate(order):
                model, runtime, dormant = activate(method)
                result = measure(model, runtime, processor, inputs, dormant)
                assert result["output_ids"] == expected[method]
                result.update(variant=method, sample_id=sample.sample_id, repeat=repeat,
                              order_index=index, backend=BACKENDS[method], runner="graph",
                              input_tokens=inputs["input_ids"].shape[-1], dispatch_proof=proofs[method])
                records.append(result)
                with (args.output_dir / "runs.jsonl").open("a") as handle:
                    handle.write(json.dumps(result) + "\n")
            print(json.dumps({"sample": sample.sample_id, "pair": repeat,
                              "tpot": {r["variant"]: r["tpot_ms"] for r in records[-6:]}}), flush=True)
        for method in variants:
            model, runtime, _ = activate(method)
            model.decode_graph.enabled = False
            for cache in ("static", "dynamic"):
                reset(model, runtime)
                model.generation_config.cache_implementation = cache
                output = mq._generate_sequences(model, inputs, 16)
                ids = output[0, inputs["input_ids"].shape[-1]:].tolist()
                text = mq._decode(processor, output, inputs["input_ids"].shape[-1])
                assert not mq._text_diagnostics(text) and "\ufffd" not in text
                assert cache != "static" or ids == expected[method], method
                comparisons.append(dict(variant=method, sample_id=sample.sample_id, cache_type=cache,
                                        tokens_equal_to_graph=ids == expected[method], output_ids=ids, output=text))
                del output
            model.generation_config.cache_implementation = "static"
            model.decode_graph.enabled = True
        del inputs, cpu
    summary = {v: {metric: distribution([r[metric] for r in records if r["variant"] == v])
                   for metric in METRICS} for v in variants}
    reference = {(r["sample_id"], r["repeat"]): r for r in records if r["variant"] == "bf16"}
    paired = {v: {metric: distribution([r[metric] - reference[(r["sample_id"], r["repeat"])][metric]
                                       for r in records if r["variant"] == v]) for metric in METRICS}
              for v in variants[1:]}
    sources = list(ROOT.glob("*signed*.*")) + [ROOT / name for name in (
        "graph_decode_runner.py", "benchmark_decode_optimization.py", "fused_decode_runtime.py",
        "fused_decode_kernel.cu", "masquant_prefill_kernels.py", "masquant_optimized_runtime.py")]
    payload = dict(protocol=dict(selection_sha256=SELECTION_SHA, gpu_precheck=precheck, runner="graph",
                                 samples=args.samples, repeats=args.repeats, warmup=1, max_new_tokens=16,
                                 cache_capacity=335, use_cache=True, attention="sdpa",
                                 tpot="(generation_gpu_ms - ttft_ms) / 15",
                                 python_gc="disabled for all six; collect before each paired block"),
                   model_metadata=metadata, model_resident_bytes=resident, validations=validations,
                   setup_validation=setup, cache_comparisons=comparisons, clock_checks=clocks,
                   dispatch_proofs=proofs,
                   source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                   summary=dict(variants=summary, paired=paired))
    (args.output_dir / "results.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({v: {m: d["median"] for m, d in data.items()} for v, data in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
