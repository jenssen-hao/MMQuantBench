"""Export MBQ/QIG transformed Qwen3-VL weights for the Track 5 runtime."""

from __future__ import annotations

import os

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from .checkpoint import (
    SUPPORTED_BACKENDS,
    build_packed_checkpoint,
    save_packed_checkpoint,
)
from .methods import SUPPORTED_METHODS, apply_method_scales, scale_file_fingerprint


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path(os.getenv("MMQUANT_MODEL_PATH", "models/Qwen3-VL-8B-Instruct"))
DEFAULT_SCALES = {
    "mbq": WORKSPACE_ROOT / "methods/MBQ/scale_cache/mbq/qwen3vl_8B_w8a8.pt",
    "qig": WORKSPACE_ROOT
    / "methods/QIG/scale_cache/qig/Qwen3-VL-8B-Instruct_w8a8_coco128.pt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare offline packed weights for Qwen3-VL end-to-end benchmarking."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--method", choices=SUPPORTED_METHODS, required=True)
    parser.add_argument(
        "--scale-path",
        type=Path,
        help="methods/MBQ/QIG scale cache; defaults to the repository W8A8 cache for the method.",
    )
    parser.add_argument(
        "--backend", choices=SUPPORTED_BACKENDS, default=SUPPORTED_BACKENDS[0]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--layer-limit",
        type=int,
        help="Developer-only partial export. Partial files are rejected by benchmark.py.",
    )
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scale_path = args.scale_path or DEFAULT_SCALES[args.method]
    if not args.model.exists():
        raise FileNotFoundError(f"model path does not exist: {args.model}")
    if not scale_path.exists():
        raise FileNotFoundError(f"scale cache does not exist: {scale_path}")
    if args.layer_limit is not None and args.layer_limit <= 0:
        raise ValueError("--layer-limit must be positive")

    from transformers import Qwen3VLForConditionalGeneration

    started = time.perf_counter()
    print(f"Loading BF16 model on CPU from {args.model}", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=args.local_files_only,
    )
    model.eval()
    record_count = apply_method_scales(model, args.method, scale_path)
    fingerprint = scale_file_fingerprint(scale_path)
    print(f"Applied {record_count} {args.method.upper()} scale records", flush=True)
    payload = build_packed_checkpoint(
        model,
        method=args.method,
        backend=args.backend,
        scale_fingerprint=fingerprint,
        layer_limit=args.layer_limit,
    )
    output = save_packed_checkpoint(payload, args.output)
    size_bytes = output.stat().st_size
    elapsed = time.perf_counter() - started
    metadata = {
        "output": str(output.resolve()),
        "size_bytes": size_bytes,
        "elapsed_seconds": elapsed,
        "method": args.method,
        "backend": args.backend,
        "scale_path": str(scale_path.resolve()),
        "scale_fingerprint": fingerprint,
        "complete": payload["complete"],
        "layers": len(payload["layers"]),
    }
    print(json.dumps(metadata, indent=2), flush=True)
    del model, payload
    gc.collect()


if __name__ == "__main__":
    main()
