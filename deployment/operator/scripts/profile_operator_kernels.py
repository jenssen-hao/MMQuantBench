"""Run isolated operator kernels inside a CUDA profiler capture range.

This is intentionally separate from ``benchmark_all.py``: Nsight Compute
replays and instruments kernels, so its durations must not be mixed with the
CUDA-event latency CSVs produced by the benchmark.

Examples:
    ncu --profile-from-start off --set full \
      --export results/ncu_quant_m4096_k4096 \
      python -m scripts.profile_operator_kernels \
        --target quant --m 4096 --k 4096 --device cuda:1

    ncu --profile-from-start off --set full \
      --export results/ncu_hadamard_m4096_k9728 \
      python -m scripts.profile_operator_kernels \
        --target hadamard --m 4096 --k 9728 --device cuda:1

Hadamard ``--k`` is the original Down Projection input width.  Supported
Qwen3-VL values are 9728 (4B, padded to 9984), 12288 (8B), and 25600 (32B).
Nsight Compute writes ``<--export value>.ncu-rep``; this script never writes a
benchmark CSV.
"""

from __future__ import annotations

# Support both repository-root module commands and direct script execution.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import argparse

import torch
import torch.nn.functional as torch_functional

from deployment.operator.algorithm_kernels import (
    affine_per_token_quantize,
    make_hadamard_matrix,
    mquant_down_hadamard_config,
    static_affine_quantize,
)
from deployment.operator.cutlass_w8a8 import hadamard_mix, hadamard_power2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("quant", "hadamard"), required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument(
        "--profile-iters",
        type=int,
        default=1,
        help="captured launches per operator (normally keep at 1 for NCU)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.m <= 0 or args.k <= 0:
        raise ValueError("--m and --k must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.profile_iters <= 0:
        raise ValueError("--profile-iters must be positive")
    if args.target == "hadamard":
        mquant_down_hadamard_config(args.k)


def nvtx_call(name: str, fn):
    torch.cuda.nvtx.range_push(name)
    try:
        return fn()
    finally:
        torch.cuda.nvtx.range_pop()


@torch.inference_mode()
def profile_quant(args: argparse.Namespace, x: torch.Tensor) -> None:
    static_scale = torch.tensor(
        [0.015], device=x.device, dtype=torch.bfloat16
    )

    for _ in range(args.warmup):
        affine_per_token_quantize(x)
        static_affine_quantize(x, static_scale)
    torch.cuda.synchronize()

    captured = []
    torch.cuda.profiler.start()
    try:
        for _ in range(args.profile_iters):
            captured.append(
                nvtx_call(
                    "dynamic_per_token_quant",
                    lambda: affine_per_token_quantize(x),
                )
            )
            captured.append(
                nvtx_call(
                    "static_per_tensor_quant",
                    lambda: static_affine_quantize(x, static_scale),
                )
            )
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


@torch.inference_mode()
def profile_hadamard(args: argparse.Namespace, x: torch.Tensor) -> None:
    config = mquant_down_hadamard_config(args.k)
    had_small = make_hadamard_matrix(config.groups, x.device)

    def pad_input():
        if config.effective_k == config.original_k:
            return x
        return torch_functional.pad(
            x, (0, config.effective_k - config.original_k)
        )

    def transform():
        value = pad_input()
        return hadamard_mix(
            hadamard_power2(value, config.groups), had_small
        )

    for _ in range(args.warmup):
        transform()
    torch.cuda.synchronize()

    captured = []
    torch.cuda.profiler.start()
    try:
        for _ in range(args.profile_iters):
            padded = (
                nvtx_call("mquant_down_pad", pad_input)
                if config.effective_k != config.original_k
                else x
            )
            intermediate = nvtx_call(
                "hadamard_power2_stage",
                lambda padded=padded: hadamard_power2(padded, config.groups),
            )
            captured.append(intermediate)
            captured.append(
                nvtx_call(
                    "hadamard_group_mix_stage",
                    lambda intermediate=intermediate: hadamard_mix(
                        intermediate, had_small
                    ),
                )
            )
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


def main() -> None:
    args = parse_args()
    validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    x = torch.randn((args.m, args.k), device=device, dtype=torch.bfloat16)

    print(
        f"Profiling target={args.target} M={args.m} K={args.k} "
        f"device={device}; warmup={args.warmup}, captured iters={args.profile_iters}"
    )
    if args.target == "quant":
        profile_quant(args, x)
    else:
        config = mquant_down_hadamard_config(args.k)
        print(
            f"MQuant Down Hadamard: original K={config.original_k}, "
            f"effective K={config.effective_k}, groups={config.groups}, "
            f"power2={config.power2_size}"
        )
        profile_hadamard(args, x)
    print("Profiler capture completed; no benchmark CSV was written.")


if __name__ == "__main__":
    main()
