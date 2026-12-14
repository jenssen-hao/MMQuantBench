"""Validate all six deployment paths with one model resident per subprocess."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch
from transformers import AutoProcessor

from . import benchmark as base
from . import benchmark_masquant_mquant as mq
from .benchmark_decode_optimization import (
    FORMAL_SELECTION, SELECTION_SHA, METRICS, CHECKPOINTS, load_model, measure, reset, distribution,
)
from .benchmark_signed_unified import BACKENDS, SIGNED_CHECKPOINT, dispatch_proof, load_signed
from .datasets import load_manifest_samples
from .fused_decode_runtime import install_fused_decode
from .fused_masquant_decode_runtime import install_capture_routing
from .graph_decode_runner import install_graph_decode, set_graph_variant
from .masquant_optimized_runtime import install_masquant_optimization, set_masquant_optimized
from .runtime import TrackedLinear


@torch.inference_mode()
def run_variant(args):
    method = args.variant
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    processor = AutoProcessor.from_pretrained(base.DEFAULT_MODEL, local_files_only=True)
    image_token = int(getattr(processor, "image_token_id", 151655))
    model, runtime, metadata = load_signed() if method == "mquant" else load_model(method, image_token)
    if method not in ("bf16", "mquant"):
        install_fused_decode(model, runtime)
    if method.startswith("masquant"):
        install_masquant_optimization(runtime, cmc_decode="indexed_dp4a")
        set_masquant_optimized(runtime, True)
        install_capture_routing(runtime, torch.device("cuda:0"))
    install_graph_decode(model)
    set_graph_variant(model, method)
    proof = dispatch_proof(model, runtime, method)
    print(json.dumps({"loaded": method, "dispatch": proof}), flush=True)

    samples = load_manifest_samples(FORMAL_SELECTION)[:args.samples]
    cpu, _ = base._prepare_inputs(processor, samples[0])
    inputs, _ = base._move_inputs(cpu, torch.device("cuda:0"))
    reset(model, runtime)
    tracked = [m for m in model.modules() if isinstance(m, TrackedLinear)]
    for module in tracked:
        module.tracking_enabled = True
    model.decode_graph.enabled = False
    reference = mq._generate_sequences(model, inputs, 16)
    if runtime is not None:
        assert runtime.report()["operator_instances"] == 144
        assert all(op.stats.calls == 16 for op in runtime.operators)
        proof["eager_operator_calls"] = runtime.report()["operator_calls"]
        proof["every_operator_called_16_times"] = True
    elif method in ("qig", "mbq"):
        assert len(tracked) == 144 and all(m.call_count == 16 for m in tracked)
        proof.update(eager_operator_calls=sum(m.call_count for m in tracked),
                     every_operator_called_16_times=True)
    for module in tracked:
        module.tracking_enabled = False
    reference_ids = reference[0, inputs["input_ids"].shape[-1]:].tolist()
    model.decode_graph.enabled = True
    model.decode_graph.allow_capture = True
    output = mq._generate_sequences(model, inputs, 16)
    torch.cuda.synchronize()
    assert output[0, inputs["input_ids"].shape[-1]:].tolist() == reference_ids, method
    model.decode_graph.allow_capture = False
    del reference, output, inputs, cpu

    records, validations, comparisons = [], [], []
    for sample in samples:
        cpu, _ = base._prepare_inputs(processor, sample)
        inputs, _ = base._move_inputs(cpu, torch.device("cuda:0"))
        if method.startswith("masquant"):
            set_masquant_optimized(runtime, True)
        validation = measure(model, runtime, processor, inputs, 0, validate=True)
        if method.startswith("masquant"):
            assert sum(op.optimized_prefill_calls for op in runtime.operators) == 144
        if method == "mquant":
            assert sum(op.prefill_dispatches for op in runtime.operators) == 144
        validations.append(dict(variant=method, sample_id=sample.sample_id, **validation))
        for repeat in range(args.repeats):
            if method.startswith("masquant"):
                set_masquant_optimized(runtime, True)
            result = measure(model, runtime, processor, inputs, 0)
            assert result["output_ids"] == validation["output_ids"], method
            assert all(math.isfinite(result[key]) and result[key] > 0 for key in METRICS)
            result.update(variant=method, sample_id=sample.sample_id, repeat=repeat,
                          backend=BACKENDS[method], runner="graph", purpose="functional_smoke",
                          input_tokens=inputs["input_ids"].shape[-1], dispatch_proof=proof)
            records.append(result)
            with (args.output_dir / "runs.jsonl").open("a") as handle:
                handle.write(json.dumps(result) + "\n")
        model.decode_graph.enabled = False
        for cache in ("static", "dynamic"):
            reset(model, runtime)
            model.generation_config.cache_implementation = cache
            output = mq._generate_sequences(model, inputs, 16)
            ids = output[0, inputs["input_ids"].shape[-1]:].tolist()
            text = mq._decode(processor, output, inputs["input_ids"].shape[-1])
            assert not mq._text_diagnostics(text) and "\ufffd" not in text
            assert cache != "static" or ids == validation["output_ids"], method
            comparisons.append(dict(variant=method, sample_id=sample.sample_id, cache_type=cache,
                                    tokens_equal_to_graph=ids == validation["output_ids"],
                                    output_ids=ids, output=text))
            del output
        model.generation_config.cache_implementation = "static"
        model.decode_graph.enabled = True
        print(json.dumps({"passed": method, "sample": sample.sample_id,
                          "output": validation["output"]}), flush=True)
        del inputs, cpu
    payload = dict(status="passed", model_metadata=metadata, dispatch_proof=proof,
                   setup_validation=dict(eager_static_equals_graph=True, output_ids=reference_ids),
                   validations=validations, cache_comparisons=comparisons,
                   summary={key: distribution([r[key] for r in records]) for key in METRICS})
    (args.output_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, choices=(1, 8), default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0, help="physical GPU index")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=list(BACKENDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or args.gpu < 0:
        parser.error("positive repeats and a nonnegative GPU index required")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    assert hashlib.sha256(FORMAL_SELECTION.read_bytes()).hexdigest() == SELECTION_SHA
    # Resolve every image before allocating model memory.
    load_manifest_samples(FORMAL_SELECTION)
    if not args.variant:
        required = [base.DEFAULT_MODEL / "config.json", *base.DEFAULT_SCALES.values(),
                    SIGNED_CHECKPOINT, *(path for key, path in CHECKPOINTS.items() if key != "mquant")]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True)
    if args.variant:
        run_variant(args)
        return
    query = subprocess.run(
        ["nvidia-smi", "-i", str(args.gpu),
         "--query-gpu=index,uuid,name,memory.free,utilization.gpu,clocks.sm",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True,
    ).stdout.strip()
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=query.split(",")[1].strip())
    variants = {}
    for method in BACKENDS:
        command = [sys.executable, "-m", "deployment.e2e.smoke_signed_unified",
                   "--variant", method, "--samples", str(args.samples),
                   "--repeats", str(args.repeats), "--output-dir", str(args.output_dir / method)]
        print(json.dumps({"start": method, "physical_gpu": args.gpu}), flush=True)
        subprocess.run(command, env=env, check=True)
        variants[method] = json.loads((args.output_dir / method / "results.json").read_text())
        with (args.output_dir / "runs.jsonl").open("a") as handle:
            handle.write((args.output_dir / method / "runs.jsonl").read_text())
    payload = dict(status="passed", protocol=dict(purpose="functional_smoke", runner="graph",
                   model_residency="one model per subprocess", physical_gpu=args.gpu,
                   gpu_snapshot=query, clock_locked=False, selection_sha256=SELECTION_SHA,
                   samples=args.samples, repeats=args.repeats, max_new_tokens=16), variants=variants)
    (args.output_dir / "selection.jsonl").write_bytes(FORMAL_SELECTION.read_bytes())
    (args.output_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("PASS: all six deployment paths", flush=True)


if __name__ == "__main__":
    main()
