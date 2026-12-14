"""Independent end-to-end benchmark for MASQuant and MQuant W8A8 modes."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, StoppingCriteria

from .algorithm_checkpoint_v1 import load_checkpoint, validate_checkpoint
from .checkpoint import model_signature
from .datasets import (
    DEFAULT_PROMPT,
    BenchmarkSample,
    load_coco_samples,
    load_manifest_samples,
    save_selection,
)
from .masquant_w8a8_backend import MASQuantRuntime
from .mquant_w8a8_backend import MQuantRuntime


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path(os.getenv("MMQUANT_MODEL_PATH", "models/Qwen3-VL-8B-Instruct"))
DEFAULT_COCO = WORKSPACE_ROOT / "data/coco/train2017"
DEFAULT_EXCLUSION = (
    WORKSPACE_ROOT
    / "configs/mbq_qig_coco_128.json"
)
MODES = ("masquant_split", "masquant_cmc", "mquant")
SUMMARY_METRICS = (
    "preprocess_ms",
    "h2d_ms",
    "prefill_forward_ms",
    "ttft_ms",
    "decode_model_ms",
    "generation_gpu_ms",
    "generation_wall_ms",
    "total_sample_ms",
    "tpot_ms",
    "output_tokens_per_second",
    "decode_tokens_per_second",
    "peak_allocated_bytes",
    "peak_increment_bytes",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=("coco", "manifest"), default="coco")
    parser.add_argument("--coco-dir", type=Path, default=DEFAULT_COCO)
    parser.add_argument("--exclude-manifest", type=Path, default=DEFAULT_EXCLUSION)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--attention-implementation",
        choices=("sdpa",),
        default="sdpa",
    )
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1095)
    parser.add_argument("--skip-gpu-precheck", action="store_true")
    parser.add_argument("--bf16-reference-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--fail-on-suspect", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.device != "cuda:0":
        raise ValueError("this protocol requires physical cuda:0")
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be unset for the physical-GPU protocol")
    if args.samples <= 0 or args.repeats <= 0 or args.max_new_tokens <= 0:
        raise ValueError("samples, repeats, and max-new-tokens must be positive")
    if args.warmup < 0:
        raise ValueError("warmup must be nonnegative")
    if args.dataset == "manifest" and args.manifest is None:
        raise ValueError("--manifest is required for --dataset=manifest")
    for path in (args.model, args.checkpoint):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {args.output_dir}")


def _gpu_precheck(expected_clock: int) -> dict[str, Any]:
    query = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=index,name,pstate,clocks.sm,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    fields = [value.strip() for value in query.split(",")]
    if len(fields) != 6:
        raise RuntimeError(f"unexpected nvidia-smi output: {query}")
    clock = int(fields[3])
    if abs(clock - expected_clock) > 15:
        raise RuntimeError(f"GPU 0 SM clock is {clock} MHz, expected {expected_clock} MHz")
    processes = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if processes:
        raise RuntimeError(f"physical GPU 0 is occupied:\n{processes}")
    return {
        "raw": query,
        "index": int(fields[0]),
        "name": fields[1],
        "pstate": fields[2],
        "sm_clock_mhz": clock,
        "memory_used_mib": int(fields[4]),
        "utilization_percent": int(fields[5]),
    }


def _load_samples(args: argparse.Namespace) -> list[BenchmarkSample]:
    if args.dataset == "coco":
        return load_coco_samples(
            args.coco_dir,
            count=args.samples,
            seed=args.seed,
            prompt=args.prompt,
            exclude_manifest=args.exclude_manifest,
        )
    assert args.manifest is not None
    return load_manifest_samples(
        args.manifest,
        count=args.samples,
        seed=args.seed,
        default_prompt=args.prompt,
    )


def _new_model(args: argparse.Namespace) -> torch.nn.Module:
    return Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=args.local_files_only,
        attn_implementation="sdpa",
    ).eval()


def _load_quantized_model(
    args: argparse.Namespace, image_token_id: int
) -> tuple[torch.nn.Module, MASQuantRuntime | MQuantRuntime, dict[str, Any]]:
    started = time.perf_counter()
    model = _new_model(args)
    payload = load_checkpoint(args.checkpoint)
    signature = model_signature(model)
    validate_checkpoint(payload, mode=args.mode, model_signature=signature)
    if args.mode == "mquant":
        runtime: MASQuantRuntime | MQuantRuntime = MQuantRuntime(model, payload)
    else:
        runtime = MASQuantRuntime(model, payload, image_token_id)
    checkpoint_metadata = {
        name: payload[name]
        for name in (
            "format",
            "version",
            "method",
            "backend",
            "quantization_scheme",
            "rounding_mode",
            "scale_fingerprint",
            "source_fingerprints",
            "model_signature",
            "layer_count",
            "complete",
            "fallback_allowed",
        )
    }
    del payload
    gc.collect()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    model.to(device).eval()
    torch.cuda.synchronize(device)
    metadata = {
        "model_load_seconds": time.perf_counter() - started,
        "resident_allocated_bytes": torch.cuda.memory_allocated(device),
        "resident_reserved_bytes": torch.cuda.memory_reserved(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_metadata": checkpoint_metadata,
        "backend": runtime.backend,
        "fallback": runtime.fallback,
    }
    return model, runtime, metadata


def _prepare_inputs(
    processor: AutoProcessor, sample: BenchmarkSample
) -> tuple[dict[str, Tensor], float]:
    started = time.perf_counter()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(sample.image_path)},
                {"type": "text", "text": sample.prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with Image.open(sample.image_path) as source:
        batch = processor(
            text=[text],
            images=[source.convert("RGB")],
            padding=True,
            return_tensors="pt",
        )
    values = {name: value for name, value in batch.items() if isinstance(value, torch.Tensor)}
    return values, (time.perf_counter() - started) * 1000.0


def _move_inputs(
    inputs: Mapping[str, torch.Tensor], device: torch.device
) -> tuple[dict[str, torch.Tensor], float]:
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    moved = {name: value.to(device) for name, value in inputs.items()}
    torch.cuda.synchronize(device)
    return moved, (time.perf_counter() - started) * 1000.0


class FirstTokenRecorder(StoppingCriteria):
    def __init__(self) -> None:
        self.event: torch.cuda.Event | None = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.event is None:
            self.event = torch.cuda.Event(enable_timing=True)
            self.event.record()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


@dataclass
class ForwardEvents:
    starts: list[torch.cuda.Event]
    ends: list[torch.cuda.Event]

    def __init__(self) -> None:
        self.starts = []
        self.ends = []

    def pre(self, _module, _inputs) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.starts.append(event)

    def post(self, _module, _inputs, _output) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.ends.append(event)

    def durations_ms(self) -> list[float]:
        if len(self.starts) != len(self.ends):
            raise RuntimeError("unbalanced model forward timing hooks")
        return [start.elapsed_time(end) for start, end in zip(self.starts, self.ends)]


def _decode(processor: AutoProcessor, sequences: torch.Tensor, input_tokens: int) -> str:
    return processor.batch_decode(
        sequences[:, input_tokens:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def _text_diagnostics(text: str) -> list[str]:
    reasons = []
    if not text.strip():
        reasons.append("empty")
    if text and sum(character.isalpha() for character in text) < 3:
        reasons.append("too_few_letters")
    words = [word.strip(".,!?;:'\"").lower() for word in text.split()]
    words = [word for word in words if word]
    if len(words) >= 6 and max(words.count(word) for word in set(words)) / len(words) > 0.6:
        reasons.append("excessive_word_repetition")
    for width in (2, 3, 4):
        grams = [tuple(words[index : index + width]) for index in range(len(words) - width + 1)]
        if len(grams) >= 4 and len(set(grams)) <= len(grams) // 3:
            reasons.append(f"repeated_{width}gram")
            break
    return reasons


def _generate_sequences(
    model: torch.nn.Module,
    inputs: Mapping[str, torch.Tensor],
    max_new_tokens: int,
    first_token: FirstTokenRecorder | None = None,
) -> torch.Tensor:
    criteria = [] if first_token is None else [first_token]
    return model.generate(
        **inputs,
        do_sample=False,
        use_cache=True,
        min_new_tokens=max_new_tokens,
        max_new_tokens=max_new_tokens,
        stopping_criteria=criteria,
    )


@torch.inference_mode()
def _sanity_and_warmup(
    model: torch.nn.Module,
    runtime: MASQuantRuntime | MQuantRuntime,
    processor: AutoProcessor,
    sample: BenchmarkSample,
    device: torch.device,
    max_new_tokens: int,
    warmup: int,
) -> str:
    passes = max(warmup, 1)
    preview = ""
    for index in range(passes):
        cpu_inputs, _ = _prepare_inputs(processor, sample)
        inputs, _ = _move_inputs(cpu_inputs, device)
        runtime.reset(enabled=False, check_finite=index == 0)
        sequences = _generate_sequences(model, inputs, max_new_tokens)
        torch.cuda.synchronize(device)
        if index == 0:
            runtime.assert_finite()
        preview = _decode(processor, sequences, int(inputs["input_ids"].shape[-1]))
    runtime.reset(enabled=False)
    return preview


@torch.inference_mode()
def _timed_generation(
    model: torch.nn.Module,
    runtime: MASQuantRuntime | MQuantRuntime,
    processor: AutoProcessor,
    sample: BenchmarkSample,
    device: torch.device,
    image_token_id: int,
    max_new_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cpu_inputs, preprocess_ms = _prepare_inputs(processor, sample)
    inputs, h2d_ms = _move_inputs(cpu_inputs, device)
    input_tokens = int(inputs["input_ids"].shape[-1])
    vision_tokens = int(inputs["input_ids"].eq(image_token_id).sum().item())
    first_token = FirstTokenRecorder()
    forwards = ForwardEvents()
    pre_handle = model.register_forward_pre_hook(forwards.pre)
    post_handle = model.register_forward_hook(forwards.post)
    runtime.reset(enabled=False)
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = torch.cuda.memory_allocated(device)
    torch.cuda.synchronize(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    wall_started = time.perf_counter()
    start_event.record()
    try:
        sequences = _generate_sequences(model, inputs, max_new_tokens, first_token)
    finally:
        end_event.record()
        torch.cuda.synchronize(device)
        pre_handle.remove()
        post_handle.remove()
    wall_ms = (time.perf_counter() - wall_started) * 1000.0
    if first_token.event is None:
        raise RuntimeError("generation produced no first token")
    output_tokens = int(sequences.shape[-1] - input_tokens)
    forward_ms = forwards.durations_ms()
    gpu_ms = float(start_event.elapsed_time(end_event))
    ttft_ms = float(start_event.elapsed_time(first_token.event))
    decode_tokens = max(output_tokens - 1, 0)
    decode_elapsed_ms = max(gpu_ms - ttft_ms, 0.0)
    runtime_report = runtime.report()
    text = _decode(processor, sequences, input_tokens)
    result = {
        "sample_id": sample.sample_id,
        "source": sample.source,
        "image_path": str(sample.image_path.resolve()),
        "prompt": sample.prompt,
        "input_tokens": input_tokens,
        "input_text_tokens": input_tokens - vision_tokens,
        "input_vision_tokens": vision_tokens,
        "output_tokens": output_tokens,
        "model_forward_calls": len(forward_ms),
        "preprocess_ms": preprocess_ms,
        "h2d_ms": h2d_ms,
        "prefill_forward_ms": forward_ms[0],
        "decode_model_ms": sum(forward_ms[1:]),
        "ttft_ms": ttft_ms,
        "generation_gpu_ms": gpu_ms,
        "generation_wall_ms": wall_ms,
        "total_sample_ms": preprocess_ms + h2d_ms + wall_ms,
        "tpot_ms": decode_elapsed_ms / decode_tokens if decode_tokens else None,
        "output_tokens_per_second": output_tokens / (gpu_ms / 1000.0),
        "decode_tokens_per_second": (
            decode_tokens / (decode_elapsed_ms / 1000.0) if decode_tokens else None
        ),
        "allocated_before_generation_bytes": allocated_before,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_increment_bytes": max(
            torch.cuda.max_memory_allocated(device) - allocated_before, 0
        ),
        "quantized_output": text,
        "output_diagnostics": _text_diagnostics(text),
        "backend": runtime_report["backend"],
        "fallback": runtime_report["fallback"],
        "runtime_operator_instances": runtime_report["operator_instances"],
        "runtime_operator_calls": runtime_report["operator_calls"],
        "runtime_operator_rows": runtime_report["operator_rows"],
    }
    for name in ("text_tokens", "vision_tokens"):
        if name in runtime_report:
            result[f"routed_{name}"] = runtime_report[name]
    return result, runtime_report


@torch.inference_mode()
def _profile_generation(
    model: torch.nn.Module,
    runtime: MASQuantRuntime | MQuantRuntime,
    processor: AutoProcessor,
    sample: BenchmarkSample,
    device: torch.device,
    max_new_tokens: int,
) -> dict[str, Any]:
    cpu_inputs, _ = _prepare_inputs(processor, sample)
    inputs, _ = _move_inputs(cpu_inputs, device)
    runtime.reset(enabled=True)
    _generate_sequences(model, inputs, max_new_tokens)
    torch.cuda.synchronize(device)
    report = runtime.report()
    runtime.reset(enabled=False)
    return report


def _flatten_profile(report: Mapping[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for stage, value in report["stage_ms"].items():
        if not stage.startswith("layers."):
            flat[f"stage_ms.{stage}"] = value
    for operator, record in report["operator_classes"].items():
        for metric, value in record.items():
            flat[f"operator.{operator}.{metric}"] = value
    flat["dequant_output_fused_in_cutlass"] = report[
        "dequant_output_fused_in_cutlass"
    ]
    return flat


@torch.inference_mode()
def _generate_bf16_references(
    args: argparse.Namespace,
    processor: AutoProcessor,
    samples: list[BenchmarkSample],
    device: torch.device,
) -> dict[str, str]:
    if args.bf16_reference_jsonl is not None:
        references = {}
        with args.bf16_reference_jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                references[str(record["sample_id"])] = str(
                    record.get("bf16_output", record.get("output_preview", ""))
                )
        missing = [sample.sample_id for sample in samples if sample.sample_id not in references]
        if missing:
            raise ValueError(f"BF16 reference file is missing samples: {missing}")
        return references
    model = _new_model(args).to(device).eval()
    references = {}
    for sample in samples:
        cpu_inputs, _ = _prepare_inputs(processor, sample)
        inputs, _ = _move_inputs(cpu_inputs, device)
        sequences = _generate_sequences(model, inputs, args.max_new_tokens)
        torch.cuda.synchronize(device)
        references[sample.sample_id] = _decode(
            processor, sequences, int(inputs["input_ids"].shape[-1])
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    return references


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"runs": len(results), "metrics": {}}
    numeric_names = set(SUMMARY_METRICS)
    numeric_names.update(
        name
        for result in results
        for name, value in result.items()
        if (name.startswith("stage_ms.") or name.startswith("operator."))
        and isinstance(value, (int, float))
    )
    for name in sorted(numeric_names):
        values = [float(result[name]) for result in results if result.get(name) is not None]
        if values:
            summary["metrics"][name] = {
                "mean": statistics.fmean(values),
                "median": statistics.median(values),
                "p95": _percentile(values, 0.95),
                "min": min(values),
                "max": max(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
    summary["tokens"] = {
        "input_total": sum(int(result["input_tokens"]) for result in results),
        "vision_input_total": sum(int(result["input_vision_tokens"]) for result in results),
        "text_input_total": sum(int(result["input_text_tokens"]) for result in results),
        "output_total": sum(int(result["output_tokens"]) for result in results),
    }
    summary["suspect_outputs"] = sum(bool(result["output_diagnostics"]) for result in results)
    return summary


def _environment(device: torch.device) -> dict[str, Any]:
    import transformers
    import triton

    sources = {
        "benchmark": Path(__file__),
        "masquant_backend": Path(__file__).with_name("masquant_w8a8_backend.py"),
        "mquant_backend": Path(__file__).with_name("mquant_w8a8_backend.py"),
        "corrected_quant": Path(__file__).with_name("corrected_affine_quant.py"),
        "track5_algorithm": WORKSPACE_ROOT / "deployment/operator/algorithm_kernels.py",
        "track5_cutlass": WORKSPACE_ROOT / "deployment/operator/cutlass_w8a8.py",
        "track5_cuda": WORKSPACE_ROOT / "deployment/operator/cutlass_w8a8_kernel.cu",
    }
    properties = torch.cuda.get_device_properties(device)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": properties.name,
        "gpu_total_memory_bytes": properties.total_memory,
        "device": str(device),
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in sources.items()
        },
    }


def _write_outputs(
    output_dir: Path,
    results: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    summary: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    with (output_dir / "runs.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=True) + "\n")
    fieldnames = list(results[0])
    with (output_dir / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {
                name: json.dumps(value, ensure_ascii=True)
                if isinstance(value, (list, dict))
                else value
                for name, value in result.items()
            }
            writer.writerow(row)
    with (output_dir / "comparisons.jsonl").open("w", encoding="utf-8") as handle:
        for record in comparisons:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "summary": summary}, handle, indent=2)


def main() -> None:
    args = parse_args()
    _validate_args(args)
    precheck = None if args.skip_gpu_precheck else _gpu_precheck(args.expected_sm_clock_mhz)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(args)
    save_selection(samples, args.output_dir / "selection.jsonl")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    image_token_id = int(
        getattr(processor, "image_token_id", getattr(processor.tokenizer, "image_token_id", 151655))
    )
    references = _generate_bf16_references(args, processor, samples, device)
    for sample in samples:
        reasons = _text_diagnostics(references[sample.sample_id])
        if reasons and args.fail_on_suspect:
            raise RuntimeError(f"suspect BF16 output for {sample.sample_id}: {reasons}")
    model, runtime, model_metadata = _load_quantized_model(args, image_token_id)
    results: list[dict[str, Any]] = []
    comparisons = []
    for sample_index, sample in enumerate(samples):
        sanity = _sanity_and_warmup(
            model,
            runtime,
            processor,
            sample,
            device,
            args.max_new_tokens,
            args.warmup,
        )
        sanity_reasons = _text_diagnostics(sanity)
        if sanity_reasons and args.fail_on_suspect:
            raise RuntimeError(f"suspect quantized output for {sample.sample_id}: {sanity_reasons}")
        sample_results = []
        for repeat in range(args.repeats):
            result, _ = _timed_generation(
                model,
                runtime,
                processor,
                sample,
                device,
                image_token_id,
                args.max_new_tokens,
            )
            result.update(
                {
                    "sample_index": sample_index,
                    "repeat": repeat,
                    "mode": args.mode,
                    "bf16_output": references[sample.sample_id],
                }
            )
            if result["output_diagnostics"] and args.fail_on_suspect:
                raise RuntimeError(
                    f"suspect quantized output for {sample.sample_id}: "
                    f"{result['output_diagnostics']}"
                )
            sample_results.append(result)
        profile = _profile_generation(
            model,
            runtime,
            processor,
            sample,
            device,
            args.max_new_tokens,
        )
        profile_flat = _flatten_profile(profile)
        for result in sample_results:
            result.update(profile_flat)
            results.append(result)
        comparisons.append(
            {
                "sample_id": sample.sample_id,
                "image_path": str(sample.image_path.resolve()),
                "prompt": sample.prompt,
                "bf16_output": references[sample.sample_id],
                "quantized_output": sample_results[0]["quantized_output"],
                "quantized_diagnostics": sample_results[0]["output_diagnostics"],
            }
        )
        print(
            f"[{sample_index + 1}/{len(samples)}] {sample.sample_id}: "
            f"TTFT={statistics.fmean(r['ttft_ms'] for r in sample_results):.2f} ms, "
            f"generation={statistics.fmean(r['generation_gpu_ms'] for r in sample_results):.2f} ms",
            flush=True,
        )
    summary = _summarize(results)
    metadata = {
        "mode": args.mode,
        "model": str(args.model.resolve()),
        "dataset": args.dataset,
        "samples": len(samples),
        "warmup_per_sample": args.warmup,
        "repeats": args.repeats,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "attention_implementation": "sdpa",
        "gpu_precheck": precheck,
        "stage_profile_protocol": "one separate integrated generation per sample",
        "bf16_reference_source": (
            "generated_in_process"
            if args.bf16_reference_jsonl is None
            else str(args.bf16_reference_jsonl.resolve())
        ),
        **_environment(device),
        **model_metadata,
    }
    _write_outputs(args.output_dir, results, comparisons, summary, metadata)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Results written to {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
