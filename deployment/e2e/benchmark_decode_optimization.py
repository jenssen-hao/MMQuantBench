"""Common, low-instrumentation generate runner for native BF16 and W8A8.

Original and optimized operators share one quantized model. Native BF16 stays
resident for interleaved comparisons; reported active-model memory subtracts
the exact persistent allocation of the other model. No per-layer CUDA events
are used. Nsight capture, when requested, is a separate untimed generation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoProcessor

from . import benchmark as base
from . import benchmark_masquant_mquant as mq
from .datasets import load_manifest_samples, save_selection
from .runtime import TrackedLinear

ROOT = Path(__file__).resolve().parent
FORMAL_SELECTION = ROOT.parents[1] / "configs/e2e_samples.jsonl"
SELECTION_SHA = "3cb8b58da7607118f305055d2de757d7eea31babef7259f24f684a511a2664d9"
CHECKPOINTS = {
    "qig": Path(os.getenv("MMQUANT_CHECKPOINT_DIR", str(ROOT / "checkpoints"))) / "qwen3vl8b_qig_cutlass_affine_w8a8_v3.pt",
    "mbq": Path(os.getenv("MMQUANT_CHECKPOINT_DIR", str(ROOT / "checkpoints"))) / "qwen3vl8b_mbq_cutlass_affine_w8a8_v3.pt",
    "mquant": Path(os.getenv("MMQUANT_CHECKPOINT_DIR", str(ROOT / "checkpoints"))) / "qwen3vl8b_mquant_w8a8_v1.pt",
    "masquant_cmc": Path(os.getenv("MMQUANT_CHECKPOINT_DIR", str(ROOT / "checkpoints"))) / "qwen3vl8b_masquant_cmc_w8a8_v1.pt",
    "masquant_split": Path(os.getenv("MMQUANT_CHECKPOINT_DIR", str(ROOT / "checkpoints"))) / "qwen3vl8b_masquant_split_w8a8_v1.pt",
}
METRICS = ("prefill_forward_ms", "ttft_ms", "tpot_ms", "decode_tokens_per_second",
           "generation_gpu_ms", "generation_wall_ms", "peak_allocated_bytes")


def distribution(values):
    return {"median": statistics.median(values), "mean": statistics.fmean(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values), "samples": values}


def summarize(records):
    variants = list(dict.fromkeys(r["variant"] for r in records))
    summary = {v: {k: distribution([float(r[k]) for r in records if r["variant"] == v])
                   for k in METRICS} for v in variants}
    paired = {}
    for variant in variants:
        if variant == "bf16":
            continue
        for control in ("bf16", variant.rsplit("_", 1)[0] + "_original"):
            if variant == control or control not in variants:
                continue
            deltas = []
            for record in records:
                if record["variant"] != variant:
                    continue
                reference = next(r for r in records if r["variant"] == control
                                 and r["sample_id"] == record["sample_id"]
                                 and r["repeat"] == record["repeat"]
                                 and r["comparison"] == record["comparison"])
                deltas.append(record["tpot_ms"] - reference["tpot_ms"])
            paired[f"{variant}_minus_{control}_tpot_ms"] = distribution(deltas)
    return {"variants": summary, "paired": paired}


class FirstPrefill:
    def __init__(self):
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.calls = 0

    def pre(self, module, args):
        if self.calls == 0:
            self.start.record()

    def post(self, module, args, output):
        if self.calls == 0:
            self.end.record()
        self.calls += 1


def reset(model, runtime, *, check_finite=False):
    if runtime is not None:
        runtime.reset(enabled=False, check_finite=check_finite)
    else:
        base.reset_runtime_stats(model, enabled=False)


@torch.inference_mode()
def measure(model, runtime, processor, inputs, dormant_bytes, *, validate=False):
    reset(model, runtime, check_finite=validate)
    graph = getattr(model, "decode_graph", None)
    replay_before = graph.replays if graph is not None else 0
    capture_before = graph.captures if graph is not None else 0
    first = mq.FirstTokenRecorder()
    prefill = FirstPrefill()
    handles = [model.register_forward_pre_hook(prefill.pre),
               model.register_forward_hook(prefill.post)]
    # Validation is a separate warmup pass, never per-layer timing.
    checks, cache_records = [], []
    if validate:
        def finite(module, args, output):
            if isinstance(output, torch.Tensor):
                checks.append(output.isfinite().all())
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, TrackedLinear)):
                handles.append(module.register_forward_hook(finite))
        def finite_logits(module, args, output):
            checks.append(output.logits.isfinite().all())
        handles.append(model.register_forward_hook(finite_logits))
        def cache_check(module, args, kwargs):
            token_input = kwargs.get("input_ids")
            cache = kwargs.get("past_key_values")
            cache_records.append({"length": int(token_input.shape[-1]),
                                  "cache_type": type(cache).__name__,
                                  "seen": int(cache.get_seq_length()) if cache is not None else 0})
        handles.append(model.register_forward_pre_hook(cache_check, with_kwargs=True))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    wall = time.perf_counter()
    start.record()
    try:
        sequences = mq._generate_sequences(model, inputs, 16, first)
    finally:
        end.record()
        end.synchronize()
        for handle in handles:
            handle.remove()
    wall_ms = (time.perf_counter() - wall) * 1000
    if prefill.calls != 16 or sequences.shape[-1] - inputs["input_ids"].shape[-1] != 16:
        raise AssertionError("expected one prefill, 15 cached decode steps, 16 output tokens")
    if graph is not None and (graph.replays-replay_before != 15 or graph.captures != capture_before):
        raise AssertionError("expected exactly 15 replays and no graph capture during a run")
    if validate:
        if runtime is not None:
            runtime.assert_finite()
        if checks and not torch.stack(checks).all().item():
            raise FloatingPointError("non-finite Linear output")
        if any(r["length"] != 1 or r["seen"] <= 0 for r in cache_records[1:]):
            raise AssertionError(f"not real M=1 KV decode: {cache_records}")
    text = mq._decode(processor, sequences, inputs["input_ids"].shape[-1])
    diagnostics = mq._text_diagnostics(text)
    if diagnostics or "\ufffd" in text:
        raise RuntimeError(f"suspect output {diagnostics}: {text}")
    gpu_ms = start.elapsed_time(end)
    ttft = start.elapsed_time(first.event)
    tpot = (gpu_ms - ttft) / 15
    return {"prefill_forward_ms": prefill.start.elapsed_time(prefill.end),
            "ttft_ms": ttft, "generation_gpu_ms": gpu_ms, "generation_wall_ms": wall_ms,
            "tpot_ms": tpot, "decode_tokens_per_second": 1000 / tpot,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() - dormant_bytes,
            "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "dormant_model_bytes_subtracted": dormant_bytes,
            "output_tokens": 16, "model_forward_calls": prefill.calls,
            "graph_replay_calls": graph.replays-replay_before if graph is not None else 0,
            "graph_capture_calls": graph.captures-capture_before if graph is not None else 0,
            "output": text, "output_ids": sequences[0, inputs["input_ids"].shape[-1]:].tolist(),
            "fallback": False, "cache_validation": cache_records}


def load_model(method, image_token):
    args = argparse.Namespace(model=base.DEFAULT_MODEL, mode=method, device="cuda:0",
                              local_files_only=True, attention_implementation="sdpa",
                              packed_checkpoint=CHECKPOINTS.get(method), scale_path=None,
                              checkpoint=CHECKPOINTS.get(method))
    if method in ("mquant", "masquant_cmc", "masquant_split"):
        return mq._load_quantized_model(args, image_token)
    model, metadata = base._load_model(args)
    return model, None, metadata


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=("bf16", *CHECKPOINTS),
                        default=["qig", "mbq", "mquant"])
    parser.add_argument("--variants", nargs="+", choices=("original", "fused"), default=["original", "fused"])
    parser.add_argument("--samples", type=int, choices=(1, 8), default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--runner", choices=("eager", "graph"), default="eager")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be unset; use physical GPU 0")
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    precheck = mq._gpu_precheck(1095)
    if precheck["sm_clock_mhz"] != 1095 or precheck["index"] != 0:
        raise RuntimeError("formal runner requires physical GPU 0 at exactly 1095 MHz")
    if hashlib.sha256(FORMAL_SELECTION.read_bytes()).hexdigest() != SELECTION_SHA:
        raise AssertionError("formal selection SHA changed")
    samples = load_manifest_samples(FORMAL_SELECTION)
    args.output_dir.mkdir(parents=True)
    save_selection(samples, args.output_dir / "selection.jsonl")
    # Retain the byte-identical canonical manifest, including its original path spelling.
    (args.output_dir / "selection.jsonl").write_bytes(FORMAL_SELECTION.read_bytes())
    processor = AutoProcessor.from_pretrained(base.DEFAULT_MODEL, local_files_only=True)
    image_token = int(getattr(processor, "image_token_id", 151655))
    torch.manual_seed(2026)
    torch.cuda.set_device(0)
    models, metadata, resident = {}, {}, {}
    records, validations, clock_checks, cache_comparisons = [], [], [], []
    for method in dict.fromkeys(["bf16"] + args.methods):
        before = torch.cuda.memory_allocated()
        model, runtime, meta = load_model(method, image_token)
        resident[method] = torch.cuda.memory_allocated() - before
        models[method] = (model, runtime)
        metadata[method] = meta
        if method != "bf16" and "fused" in args.variants:
            from .fused_decode_runtime import install_fused_decode
            before = torch.cuda.memory_allocated()
            install_fused_decode(model, runtime)
            resident[method] += torch.cuda.memory_allocated() - before
        if args.runner == "graph":
            from .graph_decode_runner import install_graph_decode
            if method.startswith("masquant_"):
                from .fused_masquant_decode_runtime import install_capture_routing
                before = torch.cuda.memory_allocated()
                install_capture_routing(runtime, torch.device("cuda:0"))
                resident[method] += torch.cuda.memory_allocated() - before
            install_graph_decode(model)
    variants = ["bf16"] + [f"{m}_{v}" for m in args.methods if m != "bf16" for v in args.variants]

    def activate(variant):
        active = "bf16" if variant == "bf16" else variant.rsplit("_", 1)[0]
        selected, rt = models[active]
        if active != "bf16" and "fused" in args.variants:
            from .fused_decode_runtime import set_fused_decode
            set_fused_decode(selected, variant.endswith("_fused"))
        backend = "torch_native_bf16_sdpa" if active == "bf16" else (
            "track5_cutlass_prefill_fused_quant_dp4a_m1" if variant.endswith("_fused")
            else "track5_cutlass_affine_w8a8")
        if rt is not None:
            rt.backend = backend
        if args.runner == "graph":
            from .graph_decode_runner import set_graph_variant
            set_graph_variant(selected, variant)
        return selected, rt, sum(value for key, value in resident.items() if key != active), backend

    setup_validation = []
    if args.runner == "graph":
        # Capture once before per-image warmup. Buffers and capacity are reused
        # across all images, including images with different mRoPE deltas.
        setup_cpu, _ = base._prepare_inputs(processor, samples[0])
        setup_inputs, _ = base._move_inputs(setup_cpu, torch.device("cuda:0"))
        for variant in variants:
            selected, rt, _, _ = activate(variant)
            before = torch.cuda.memory_allocated()
            reset(selected, rt)
            selected.decode_graph.enabled = False
            reference = mq._generate_sequences(selected, setup_inputs, 16)
            reference_ids = reference[0,setup_inputs["input_ids"].shape[-1]:].tolist()
            del reference
            selected.decode_graph.enabled = True
            selected.decode_graph.allow_capture = True
            output = mq._generate_sequences(selected, setup_inputs, 16)
            torch.cuda.synchronize()
            if output[0,setup_inputs["input_ids"].shape[-1]:].tolist() != reference_ids:
                raise AssertionError(f"{variant}: graph/eager static tokens differ at setup")
            setup_validation.append({"variant":variant,"output_ids":reference_ids})
            del output
            selected.decode_graph.allow_capture = False
            resident[variant.rsplit("_", 1)[0]] += torch.cuda.memory_allocated() - before
        del setup_inputs, setup_cpu

    for sample in samples[:args.samples]:
        cpu_inputs, _ = base._prepare_inputs(processor, sample)
        inputs, _ = base._move_inputs(cpu_inputs, torch.device("cuda:0"))
        expected = {}
        for variant in variants:
            selected, rt, dormant, backend = activate(variant)
            before = torch.cuda.memory_allocated()
            validation = measure(selected, rt, processor, inputs, dormant, validate=True)
            expected[variant] = validation["output_ids"]
            validations.append({"variant": variant, "sample_id": sample.sample_id, **validation})
            reset(selected, rt)
            active = variant.rsplit("_", 1)[0]
            resident[active] += torch.cuda.memory_allocated() - before
        for method in args.methods:
            if method != "bf16" and len(args.variants) == 2:
                if expected[f"{method}_original"] != expected[f"{method}_fused"]:
                    raise AssertionError(f"{method} fused/original tokens differ")
        for repeat in range(args.repeats):
            clock = subprocess.run(["nvidia-smi","-i","0","--query-gpu=clocks.sm",
                                    "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True)
            if int(clock.stdout.strip()) != 1095:
                raise RuntimeError("SM clock changed from 1095 MHz")
            clock_checks.append({"sample_id":sample.sample_id,"repeat":repeat,"sm_mhz":1095})
            order = variants if repeat % 2 == 0 else list(reversed(variants))
            for order_index, variant in enumerate(order):
                selected, rt, dormant, backend = activate(variant)
                result = measure(selected, rt, processor, inputs, dormant)
                if result["output_ids"] != expected[variant]:
                    raise AssertionError("unstable generation")
                result.update(variant=variant, sample_id=sample.sample_id, repeat=repeat,
                              comparison="unified",
                              order_index=order_index, backend=backend, runner=args.runner,
                              input_tokens=int(inputs["input_ids"].shape[-1]))
                records.append(result)
                with (args.output_dir / "runs.jsonl").open("a") as out:
                    out.write(json.dumps(result) + "\n")
            print(json.dumps({"sample": sample.sample_id, "pair": repeat,
                              "tpot_ms": {r["variant"]: round(r["tpot_ms"], 3)
                                          for r in records[-len(variants):]}}), flush=True)
        if args.profile:
            for variant in variants:
                selected, rt, _, _ = activate(variant)
                reset(selected, rt)
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                torch.cuda.nvtx.range_push(variant)
                output = mq._generate_sequences(selected, inputs, 16)
                torch.cuda.nvtx.range_pop()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                del output
        if args.runner == "graph":
            # Independent quality check after measurements; this is not warmup.
            # Verify graph, eager-static and original dynamic-cache generation
            # on every image, rather than trusting only the setup image.
            for variant in variants:
                selected, rt, _, _ = activate(variant)
                reset(selected, rt)
                selected.decode_graph.enabled = False
                for cache_type in ("static", "dynamic"):
                    selected.generation_config.cache_implementation = cache_type
                    output = mq._generate_sequences(selected, inputs, 16)
                    ids = output[0,inputs["input_ids"].shape[-1]:].tolist()
                    text = mq._decode(processor,output,inputs["input_ids"].shape[-1])
                    diagnostics = mq._text_diagnostics(text)
                    cache_comparisons.append({"variant":variant,"sample_id":sample.sample_id,
                        "cache_type":cache_type,"tokens_equal_to_graph":ids==expected[variant],
                        "output_ids":ids,"output":text,"diagnostics":diagnostics})
                    if diagnostics or "\ufffd" in text:
                        raise RuntimeError(f"suspect eager-{cache_type} caption: {text}")
                    if ids != expected[variant] and cache_type == "static":
                        raise AssertionError(f"{variant}: graph/eager-{cache_type} tokens differ on {sample.sample_id}")
                    del output
                selected.generation_config.cache_implementation = "static"
                selected.decode_graph.enabled = True
        del inputs
    payload = {"protocol": {"selection_sha256": SELECTION_SHA, "gpu_precheck": precheck,
                            "runner": args.runner, "max_new_tokens": 16, "warmup": 1,
                            "samples": args.samples, "repeats": args.repeats,
                            "tpot": "(generation_gpu_ms - ttft_ms) / 15",
                            "graph_setup": "once before per-image warmup, excluded from timing",
                            "cache_capacity": 335 if args.runner == "graph" else None,
                            "quality_validation": "after measured repeats: graph == eager-static tokens; independent dynamic-cache captions and equality recorded",
                            "use_cache": True, "attention": "sdpa"},
               "model_metadata": metadata, "validations": validations, "setup_validation": setup_validation,
               "clock_checks": clock_checks,
               "cache_comparisons": cache_comparisons,
               "source_sha256": {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  [Path(__file__),ROOT/"fused_decode_kernel.cu",ROOT/"fused_decode_runtime.py",
                                   ROOT/"fused_decode.py",ROOT/"graph_decode_runner.py",
                                   ROOT/"fused_masquant_decode_runtime.py",
                                   ROOT/"masquant_w8a8_backend.py",ROOT/"modality_routing.py"]},
               "model_resident_bytes": resident,
               "graphs": {m:{"captures": model.decode_graph.captures,
                             "replays": model.decode_graph.replays}
                          for m,(model,_) in models.items() if hasattr(model,"decode_graph")},
               "summary": summarize(records)}
    (args.output_dir / "results.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({v:{k:round(d["median"],3) for k,d in vals.items()}
                      for v,vals in payload["summary"]["variants"].items()}), flush=True)


if __name__ == "__main__":
    main()
