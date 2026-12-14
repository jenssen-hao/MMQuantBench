"""End-to-end Qwen3-VL benchmark for BF16, MBQ, and QIG runtimes."""

from __future__ import annotations

import os

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import statistics
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    StoppingCriteria,
)

from .checkpoint import load_packed_checkpoint, validate_packed_checkpoint
from .datasets import (
    DEFAULT_PROMPT,
    BenchmarkSample,
    load_coco_samples,
    load_manifest_samples,
    save_selection,
)
from .methods import apply_method_scales, scale_file_fingerprint
from .runtime import (
    install_fused_bf16_runtime,
    install_quantized_runtime,
    reset_runtime_stats,
    runtime_stats,
    validate_runtime_coverage,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path(os.getenv("MMQUANT_MODEL_PATH", "models/Qwen3-VL-8B-Instruct"))
DEFAULT_COCO = WORKSPACE_ROOT / "data/coco/train2017"
DEFAULT_EXCLUSION = (
    WORKSPACE_ROOT
    / "configs/mbq_qig_coco_128.json"
)
DEFAULT_SCALES = {
    "mbq": Path(os.getenv("MMQUANT_MBQ_SCALE", str(
        WORKSPACE_ROOT / "methods/MBQ/scale_cache/mbq/qwen3vl_8B_w8a8.pt"))),
    "qig": Path(os.getenv("MMQUANT_QIG_SCALE", str(
        WORKSPACE_ROOT / "methods/QIG/scale_cache/qig/Qwen3-VL-8B-Instruct_w8a8_coco128.pt"))),
}
MODES = ("bf16", "bf16_fused", "mbq", "qig")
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
    parser = argparse.ArgumentParser(
        description="Benchmark real Qwen3-VL image inference with Track 5 kernels."
    )
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--packed-checkpoint", type=Path)
    parser.add_argument("--scale-path", type=Path)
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
        choices=("sdpa", "eager", "flash_attention_2"),
        default="sdpa",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


class FirstTokenRecorder(StoppingCriteria):
    """Record a CUDA event after the first generated token is selected."""

    def __init__(self) -> None:
        self.event: torch.cuda.Event | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any):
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

    def pre_hook(self, _module: torch.nn.Module, _inputs: tuple[Any, ...]) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.starts.append(event)

    def post_hook(
        self, _module: torch.nn.Module, _inputs: tuple[Any, ...], _output: Any
    ) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.ends.append(event)

    def durations_ms(self) -> list[float]:
        if len(self.starts) != len(self.ends):
            raise RuntimeError("unbalanced model forward timing hooks")
        return [start.elapsed_time(end) for start, end in zip(self.starts, self.ends)]


def _validate_args(args: argparse.Namespace) -> None:
    if args.samples <= 0 or args.repeats <= 0:
        raise ValueError("--samples and --repeats must be positive")
    if args.warmup < 0 or args.max_new_tokens <= 0:
        raise ValueError("--warmup must be nonnegative and --max-new-tokens must be positive")
    if not args.device.startswith("cuda"):
        raise ValueError("the Track 5 kernels require a CUDA device")
    if args.dataset == "manifest" and args.manifest is None:
        raise ValueError("--manifest is required when --dataset=manifest")
    if args.mode in ("mbq", "qig") and args.packed_checkpoint is None:
        raise ValueError(f"--packed-checkpoint is required for --mode={args.mode}")
    if not args.model.exists():
        raise FileNotFoundError(f"model path does not exist: {args.model}")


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


def _load_model(args: argparse.Namespace) -> tuple[torch.nn.Module, dict[str, Any]]:
    started = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=args.local_files_only,
        attn_implementation=args.attention_implementation,
    )
    model.eval()
    method_metadata: dict[str, Any] = {}
    if args.mode == "bf16_fused":
        install_fused_bf16_runtime(model)
        validate_runtime_coverage(model)
    elif args.mode in ("mbq", "qig"):
        scale_path = args.scale_path or DEFAULT_SCALES[args.mode]
        if not scale_path.exists():
            raise FileNotFoundError(f"scale cache does not exist: {scale_path}")
        assert args.packed_checkpoint is not None
        fingerprint = scale_file_fingerprint(scale_path)
        record_count = apply_method_scales(model, args.mode, scale_path)
        payload = load_packed_checkpoint(args.packed_checkpoint)
        validate_packed_checkpoint(
            payload,
            model,
            method=args.mode,
            scale_fingerprint=fingerprint,
        )
        install_quantized_runtime(model, payload)
        validate_runtime_coverage(model)
        method_metadata = {
            "scale_path": str(scale_path.resolve()),
            "scale_fingerprint": fingerprint,
            "scale_record_count": record_count,
            "packed_checkpoint": str(args.packed_checkpoint.resolve()),
            "kernel_backend": payload["backend"],
        }
        del payload
    gc.collect()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model.to(device)
    model.eval()
    torch.cuda.synchronize(device)
    method_metadata["model_load_seconds"] = time.perf_counter() - started
    method_metadata["resident_allocated_bytes"] = torch.cuda.memory_allocated(device)
    method_metadata["resident_reserved_bytes"] = torch.cuda.memory_reserved(device)
    return model, method_metadata


def _prepare_inputs(
    processor: AutoProcessor,
    sample: BenchmarkSample,
) -> tuple[dict[str, torch.Tensor], float]:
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
        image = source.convert("RGB")
        batch = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    inputs = {key: value for key, value in batch.items() if isinstance(value, torch.Tensor)}
    return inputs, (time.perf_counter() - started) * 1000.0


def _move_inputs(
    inputs: dict[str, torch.Tensor], device: torch.device
) -> tuple[dict[str, torch.Tensor], float]:
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    moved = {key: value.to(device) for key, value in inputs.items()}
    torch.cuda.synchronize(device)
    return moved, (time.perf_counter() - started) * 1000.0


@torch.inference_mode()
def _generate_once(
    model: torch.nn.Module,
    processor: AutoProcessor,
    sample: BenchmarkSample,
    *,
    device: torch.device,
    max_new_tokens: int,
    measure: bool,
) -> dict[str, Any]:
    cpu_inputs, preprocess_ms = _prepare_inputs(processor, sample)
    inputs, h2d_ms = _move_inputs(cpu_inputs, device)
    input_tokens = int(inputs["input_ids"].shape[-1])
    image_token_id = int(getattr(processor, "image_token_id", 151655))
    visual_tokens = int((inputs["input_ids"] == image_token_id).sum().item())

    first_token = FirstTokenRecorder()
    forwards = ForwardEvents()
    pre_handle = model.register_forward_pre_hook(forwards.pre_hook) if measure else nullcontext()
    post_handle = model.register_forward_hook(forwards.post_hook) if measure else nullcontext()
    if measure:
        reset_runtime_stats(model, enabled=True)
        torch.cuda.reset_peak_memory_stats(device)
    allocated_before = torch.cuda.memory_allocated(device)
    torch.cuda.synchronize(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    wall_started = time.perf_counter()
    start_event.record()
    try:
        sequences = model.generate(
            **inputs,
            do_sample=False,
            use_cache=True,
            min_new_tokens=max_new_tokens,
            max_new_tokens=max_new_tokens,
            stopping_criteria=[first_token],
        )
    finally:
        end_event.record()
        torch.cuda.synchronize(device)
        if measure:
            pre_handle.remove()
            post_handle.remove()
    generation_wall_ms = (time.perf_counter() - wall_started) * 1000.0

    output_tokens = int(sequences.shape[-1] - input_tokens)
    if output_tokens <= 0 or first_token.event is None:
        raise RuntimeError("generation produced no output token")
    if not measure:
        reset_runtime_stats(model, enabled=False)
        return {}

    forward_ms = forwards.durations_ms()
    if not forward_ms:
        raise RuntimeError("model.generate did not invoke model.forward")
    generation_gpu_ms = float(start_event.elapsed_time(end_event))
    ttft_ms = float(start_event.elapsed_time(first_token.event))
    decode_elapsed_ms = max(generation_gpu_ms - ttft_ms, 0.0)
    decode_tokens = max(output_tokens - 1, 0)
    stats = runtime_stats(model)
    if stats:
        validate_runtime_coverage(model, require_calls=True)
    reset_runtime_stats(model, enabled=False)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    preview = processor.batch_decode(
        sequences[:, input_tokens:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    result = {
        "sample_id": sample.sample_id,
        "source": sample.source,
        "image_path": str(sample.image_path.resolve()),
        "prompt": sample.prompt,
        "input_tokens": input_tokens,
        "visual_tokens": visual_tokens,
        "output_tokens": output_tokens,
        "model_forward_calls": len(forward_ms),
        "preprocess_ms": preprocess_ms,
        "h2d_ms": h2d_ms,
        "prefill_forward_ms": forward_ms[0],
        "decode_model_ms": sum(forward_ms[1:]),
        "ttft_ms": ttft_ms,
        "generation_gpu_ms": generation_gpu_ms,
        "generation_wall_ms": generation_wall_ms,
        "total_sample_ms": preprocess_ms + h2d_ms + generation_wall_ms,
        "tpot_ms": decode_elapsed_ms / decode_tokens if decode_tokens else None,
        "output_tokens_per_second": output_tokens / (generation_gpu_ms / 1000.0),
        "decode_tokens_per_second": (
            decode_tokens / (decode_elapsed_ms / 1000.0) if decode_tokens else None
        ),
        "allocated_before_generation_bytes": allocated_before,
        "peak_allocated_bytes": peak_allocated,
        "peak_increment_bytes": max(peak_allocated - allocated_before, 0),
        "runtime_operator_instances": len(stats),
        "runtime_operator_calls": sum(int(item["calls"]) for item in stats),
        "runtime_rows": sum(int(item["rows"]) for item in stats),
        "output_preview": preview[:300],
    }
    return result


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"runs": len(results), "metrics": {}}
    for name in SUMMARY_METRICS:
        values = [float(item[name]) for item in results if item.get(name) is not None]
        if not values:
            continue
        summary["metrics"][name] = {
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "p95": _percentile(values, 0.95),
            "min": min(values),
            "max": max(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    summary["tokens"] = {
        "input_total": sum(int(item["input_tokens"]) for item in results),
        "visual_total": sum(int(item["visual_tokens"]) for item in results),
        "output_total": sum(int(item["output_tokens"]) for item in results),
    }
    return summary


def _environment(device: torch.device) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    try:
        import triton

        triton_version = triton.__version__
    except ImportError:
        triton_version = None
    import transformers

    kernel_sources = {
        "activation_quantization": WORKSPACE_ROOT
        / "deployment/e2e/corrected_affine_quant.py",
        "track5_activation_reference": WORKSPACE_ROOT
        / "deployment/operator/algorithm_kernels.py",
        "cutlass_wrapper": WORKSPACE_ROOT / "deployment/operator/cutlass_w8a8.py",
        "cutlass_kernel": WORKSPACE_ROOT
        / "deployment/operator/cutlass_w8a8_kernel.cu",
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "triton": triton_version,
        "cuda_runtime": torch.version.cuda,
        "gpu": properties.name,
        "gpu_total_memory_bytes": properties.total_memory,
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
        "device": str(device),
        "kernel_sources": {
            name: {
                "path": str(source.resolve()),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
            for name, source in kernel_sources.items()
        },
    }


def _write_outputs(
    output_dir: Path,
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "runs.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=True) + "\n")
    fieldnames = list(results[0])
    with (output_dir / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "summary": summary}, handle, indent=2)


def main() -> None:
    args = parse_args()
    _validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this process")
    device = torch.device(args.device)
    samples = _load_samples(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_selection(samples, args.output_dir / "selection.jsonl")
    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    model, model_metadata = _load_model(args)
    print(
        f"Loaded {args.mode} on {torch.cuda.get_device_name(device)}; "
        f"benchmarking {len(samples)} samples x {args.repeats} repeats",
        flush=True,
    )

    results = []
    for sample_index, sample in enumerate(samples, start=1):
        for warmup_index in range(args.warmup):
            print(
                f"Warmup {warmup_index + 1}/{args.warmup} for sample "
                f"{sample_index}/{len(samples)} ({sample.sample_id})",
                flush=True,
            )
            _generate_once(
                model,
                processor,
                sample,
                device=device,
                max_new_tokens=args.max_new_tokens,
                measure=False,
            )
        for repeat in range(args.repeats):
            result = _generate_once(
                model,
                processor,
                sample,
                device=device,
                max_new_tokens=args.max_new_tokens,
                measure=True,
            )
            result["sample_index"] = sample_index - 1
            result["repeat"] = repeat
            result["mode"] = args.mode
            results.append(result)
            print(
                f"[{sample_index}/{len(samples)} repeat {repeat + 1}/{args.repeats}] "
                f"TTFT={result['ttft_ms']:.2f} ms, "
                f"generation={result['generation_gpu_ms']:.2f} ms, "
                f"peak={result['peak_allocated_bytes'] / 2**30:.2f} GiB",
                flush=True,
            )

    summary = summarize_results(results)
    metadata = {
        "mode": args.mode,
        "model": str(args.model.resolve()),
        "dataset": args.dataset,
        "samples": len(samples),
        "warmup_per_sample": args.warmup,
        "repeats": args.repeats,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "attention_implementation": args.attention_implementation,
        **_environment(device),
        **model_metadata,
    }
    _write_outputs(args.output_dir, results, summary, metadata)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Results written to {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
