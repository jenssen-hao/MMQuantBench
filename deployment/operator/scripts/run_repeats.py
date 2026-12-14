"""Run isolated locked-clock W8A8/QQQ algorithm benchmark repeats."""

from __future__ import annotations

# Support both repository-root module commands and direct script execution.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from deployment.operator.qwen3vl_linear_shapes import (
    ALL_LINEAR_SHAPES,
    LEGACY_8B_LINEAR_KEYS,
    QWEN3VL_LINEAR_KEYS,
)

LAYERS = LEGACY_8B_LINEAR_KEYS
MODEL_LAYERS = QWEN3VL_LINEAR_KEYS
MQUANT_DOWN_HADAMARD_SHAPES = {
    "down": (12288, 12, 1024),
    "down4b": (9984, 156, 64),
    "down8b": (12288, 12, 1024),
    "down32b": (26624, 52, 512),
}
TARGETS = (
    "bf16",
    "mbq_qig",
    "masquant",
    "masquant_cmc",
    "mquant",
    "mbq_qig_w4a8_qqq",
    "masquant_w4a8_qqq",
    "masquant_cmc_w4a8_qqq",
    "mquant_w4a8_qqq",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def shape_directory_name(layer: str, m: int) -> str:
    shape = ALL_LINEAR_SHAPES[layer]
    return (
        f"{shape.model_slug}_{shape.linear_type}_"
        f"m{m}_k{shape.k}_n{shape.n}"
    )


def validated_fragment_row(fragment: Path, layer: str, m: int) -> dict[str, str]:
    shape = ALL_LINEAR_SHAPES[layer]
    fragment_rows = read_csv(fragment)
    if len(fragment_rows) != 1:
        raise RuntimeError(f"expected one row in {fragment}")
    row = fragment_rows[0]
    actual_shape = (int(row["M"]), int(row["K"]), int(row["N"]))
    expected_shape = (m, shape.k, shape.n)
    if actual_shape != expected_shape:
        raise RuntimeError(
            f"shape metadata mismatch in {fragment}: expected "
            f"M/K/N={expected_shape}, got {actual_shape}"
        )
    actual_metadata = (row["model"], row["linear_type"], row["layer"])
    expected_metadata = (shape.model, shape.linear_type, shape.name)
    if actual_metadata != expected_metadata:
        raise RuntimeError(
            f"model/Linear metadata mismatch in {fragment}: expected "
            f"{expected_metadata}, got {actual_metadata}"
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--layers",
        nargs="+",
        choices=(*LAYERS, *MODEL_LAYERS),
        default=list(LAYERS),
        help=(
            "fused layer shapes to run; defaults to the original four 8B "
            "aliases, while qkv4b/.../down32b select model-specific shapes"
        ),
    )
    parser.add_argument("--m", nargs="+", type=int, default=[1, 16, 128, 512, 711, 4096])
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--cooldown-ms", type=float, default=100.0)
    parser.add_argument("--min-warmup-ms", type=float, default=100.0)
    parser.add_argument("--cmc-pair-repeats", type=int, default=7)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expected-sm-clock-mhz", type=int, default=1095)
    parser.add_argument("--expected-memory-clock-mhz", type=int, default=1512)
    parser.add_argument("--clock-tolerance-mhz", type=int, default=15)
    parser.add_argument("--reference-sm-clock-mhz", type=int, default=1410)
    parser.add_argument("--reference-bf16-peak-tflops", type=float, default=312.0)
    parser.add_argument("--reference-int8-peak-tops", type=float, default=624.0)
    parser.add_argument("--skip-clock-check", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "reuse existing validated per-shape run_N.csv fragments and run only "
            "missing points; experiment settings must still match exactly"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help=(
            "experiment directory; keep generated measurements outside the "
            "anonymous source package"
        ),
    )
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    if len(set(args.layers)) != len(args.layers):
        raise ValueError("--layers must not contain duplicates")
    selected_identities = [
        (
            ALL_LINEAR_SHAPES[layer].model,
            ALL_LINEAR_SHAPES[layer].linear_type,
            ALL_LINEAR_SHAPES[layer].k,
            ALL_LINEAR_SHAPES[layer].n,
        )
        for layer in args.layers
    ]
    if len(set(selected_identities)) != len(selected_identities):
        raise ValueError(
            "--layers contains aliases for the same model Linear shape; "
            "choose either legacy 8B names or model-specific 8B names"
        )
    root = Path(__file__).resolve().parents[1]
    exp_name = os.environ.get("EXP_NAME", "").strip()
    requested_output_dir = args.output_dir
    output_dir = (root / requested_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    experiment_config = {
        "exp_name": exp_name or output_dir.name,
        "linear_convention": "fused_qkv_and_gateup",
        "layers": args.layers,
        "m": args.m,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "iters": args.iters,
        "cooldown_ms": args.cooldown_ms,
        "min_warmup_ms": args.min_warmup_ms,
        "cmc_pair_repeats": args.cmc_pair_repeats,
        "device": args.device,
        "expected_sm_clock_mhz": args.expected_sm_clock_mhz,
        "expected_memory_clock_mhz": args.expected_memory_clock_mhz,
        "clock_tolerance_mhz": args.clock_tolerance_mhz,
        "reference_sm_clock_mhz": args.reference_sm_clock_mhz,
        "reference_bf16_peak_tflops": args.reference_bf16_peak_tflops,
        "reference_int8_peak_tops": args.reference_int8_peak_tops,
        "skip_clock_check": args.skip_clock_check,
        "targets": list(TARGETS),
        "shape_directories": {
            shape_directory_name(layer, m): {
                "layer_key": layer,
                "layer": ALL_LINEAR_SHAPES[layer].name,
                "model": ALL_LINEAR_SHAPES[layer].model,
                "linear_type": ALL_LINEAR_SHAPES[layer].linear_type,
                "M": m,
                "K": ALL_LINEAR_SHAPES[layer].k,
                "N": ALL_LINEAR_SHAPES[layer].n,
                "mquant_hadamard_effective_k": MQUANT_DOWN_HADAMARD_SHAPES.get(
                    layer, (ALL_LINEAR_SHAPES[layer].k, 0, 0)
                )[0],
                "mquant_hadamard_groups": MQUANT_DOWN_HADAMARD_SHAPES.get(
                    layer, (ALL_LINEAR_SHAPES[layer].k, 0, 0)
                )[1],
                "mquant_hadamard_power2_size": MQUANT_DOWN_HADAMARD_SHAPES.get(
                    layer, (ALL_LINEAR_SHAPES[layer].k, 0, 0)
                )[2],
            }
            for layer in args.layers
            for m in args.m
        },
    }
    config_path = output_dir / "experiment_config.json"
    if config_path.exists():
        with config_path.open(encoding="utf-8") as file:
            existing_config = json.load(file)
        if existing_config != experiment_config:
            raise ValueError(
                f"experiment settings differ from {config_path}; choose a new "
                "EXP_NAME/--output-dir to avoid mixing result sets"
            )
    else:
        with config_path.open("w", encoding="utf-8") as file:
            json.dump(experiment_config, file, indent=2, ensure_ascii=False)
            file.write("\n")

    for repeat in range(1, args.repeats + 1):
        log_path = output_dir / f"run_{repeat}.log"
        rows: list[dict[str, str]] = []
        fieldnames: list[str] | None = None
        log_mode = "a" if args.resume else "w"
        with log_path.open(log_mode, encoding="utf-8") as log:
            if args.resume:
                log.write("\n=== resume: reusing validated fragments ===\n")
            for layer in args.layers:
                for m in args.m:
                    shape = ALL_LINEAR_SHAPES[layer]
                    shape_dir = output_dir / shape_directory_name(layer, m)
                    shape_dir.mkdir(parents=True, exist_ok=True)
                    fragment = shape_dir / f"run_{repeat}.csv"
                    if args.resume and fragment.exists():
                        row = validated_fragment_row(fragment, layer, m)
                        print(
                            f"repeat {repeat}/{args.repeats}: reuse {layer} M={m}",
                            flush=True,
                        )
                        if fieldnames is None:
                            fieldnames = list(row)
                        elif list(row) != fieldnames:
                            raise RuntimeError(f"CSV schema mismatch in {fragment}")
                        rows.append(row)
                        continue
                    command = [
                        sys.executable,
                        "-u",
                        "-m", "deployment.operator.benchmark_all",
                        "--targets",
                        *TARGETS,
                        "--layer",
                        layer,
                        "--m",
                        str(m),
                        "--warmup",
                        str(args.warmup),
                        "--iters",
                        str(args.iters),
                        "--cooldown-ms",
                        str(args.cooldown_ms),
                        "--min-warmup-ms",
                        str(args.min_warmup_ms),
                        "--cmc-pair-repeats",
                        str(args.cmc_pair_repeats),
                        "--device",
                        args.device,
                        "--expected-sm-clock-mhz",
                        str(args.expected_sm_clock_mhz),
                        "--expected-memory-clock-mhz",
                        str(args.expected_memory_clock_mhz),
                        "--clock-tolerance-mhz",
                        str(args.clock_tolerance_mhz),
                        "--reference-sm-clock-mhz",
                        str(args.reference_sm_clock_mhz),
                        "--reference-bf16-peak-tflops",
                        str(args.reference_bf16_peak_tflops),
                        "--reference-int8-peak-tops",
                        str(args.reference_int8_peak_tops),
                        "--csv",
                        str(fragment),
                    ]
                    if args.skip_clock_check:
                        command.append("--skip-clock-check")
                    print(
                        f"repeat {repeat}/{args.repeats}: {layer} M={m}",
                        flush=True,
                    )
                    # A non-resume run intentionally replaces any old fragment.
                    # Removing it before launch also prevents a failed child from
                    # leaving stale data that looks reusable.
                    if fragment.exists():
                        fragment.unlink()
                    result = subprocess.run(
                        command,
                        cwd=root.parents[1],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    log.flush()
                    if result.returncode:
                        # Older benchmark_all versions wrote the CSV before their
                        # end-clock validation. Never retain such a failed point.
                        if fragment.exists():
                            fragment.unlink()
                        raise RuntimeError(
                            f"benchmark failed for repeat={repeat}, layer={layer}, M={m}; "
                            f"see {log_path}"
                        )
                    row = validated_fragment_row(fragment, layer, m)
                    if fieldnames is None:
                        fieldnames = list(row)
                    elif list(row) != fieldnames:
                        raise RuntimeError(f"CSV schema mismatch in {fragment}")
                    rows.append(row)

        output_csv = output_dir / f"run_{repeat}.csv"
        if fieldnames is None:
            raise RuntimeError(f"no benchmark rows collected for repeat={repeat}")
        with output_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {len(rows)} rows to {output_csv}", flush=True)


if __name__ == "__main__":
    main()
