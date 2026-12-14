"""Aggregate repeated algorithm benchmark CSVs with per-shape medians."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path


IDENTITY = ("layer", "M", "K", "N")
TEXT_FIELDS = {
    "model",
    "linear_type",
    "layer",
    "targets",
    "gpu",
    "device",
    "masquant_mode",
    "masquant_token_sizes",
    "masquant_cmc_mode",
    "w4a8_qqq_backend",
    "w4a8_qqq_weight_scheme",
    "w4a8_qqq_activation_scheme",
    "masquant_w4a8_qqq_mode",
    "masquant_w4a8_qqq_token_sizes",
    "masquant_cmc_w4a8_qqq_mode",
}
INTEGER_FIELDS = {
    "M",
    "K",
    "N",
    "group_size",
    "warmup",
    "iters",
    "seed",
    "masquant_active_branches",
    "masquant_cmc_rank_alignment",
    "masquant_cmc_rank",
    "masquant_cmc_vision_tokens",
    "masquant_cmc_audio_tokens",
    "masquant_cmc_active_branches",
    "masquant_cmc_pair_repeats",
    "masquant_cmc_inversion_detected",
    "locked_sm_clock_mhz",
    "locked_memory_clock_mhz",
    "reference_sm_clock_mhz",
    "w4a8_qqq_fused_dequant",
    "masquant_w4a8_qqq_active_branches",
    "masquant_cmc_w4a8_qqq_rank_alignment",
    "masquant_cmc_w4a8_qqq_rank",
    "masquant_cmc_w4a8_qqq_vision_tokens",
    "masquant_cmc_w4a8_qqq_audio_tokens",
    "masquant_cmc_w4a8_qqq_active_branches",
    "masquant_cmc_w4a8_qqq_pair_repeats",
    "masquant_cmc_w4a8_qqq_inversion_detected",
    "mquant_hadamard_original_k",
    "mquant_hadamard_effective_k",
    "mquant_hadamard_groups",
    "mquant_hadamard_power2_size",
    "mquant_w4a8_qqq_hadamard_original_k",
    "mquant_w4a8_qqq_hadamard_effective_k",
    "mquant_w4a8_qqq_hadamard_groups",
    "mquant_w4a8_qqq_hadamard_power2_size",
}

QQQ_PREFIXES = (
    "mbq_qig_w4a8_qqq",
    "masquant_w4a8_qqq",
    "masquant_cmc_w4a8_qqq",
    "mquant_w4a8_qqq",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def relative_range(values: list[float]) -> float:
    median = statistics.median(values)
    return 100.0 * (max(values) - min(values)) / median if median else 0.0


def resolve_inputs_and_output(
    inputs: list[Path], output: Path | None
) -> tuple[list[Path], Path]:
    if len(inputs) == 1 and inputs[0].is_dir():
        experiment_dir = inputs[0]
        indexed_runs: list[tuple[int, Path]] = []
        for path in experiment_dir.glob("run_*.csv"):
            match = re.fullmatch(r"run_(\d+)\.csv", path.name)
            if match:
                indexed_runs.append((int(match.group(1)), path))
        indexed_runs.sort(key=lambda item: item[0])
        run_paths = [path for _, path in indexed_runs]
        if len(run_paths) < 2:
            raise ValueError(
                f"{experiment_dir} must contain at least two root run_N.csv files"
            )
        resolved_output = output or (
            experiment_dir / f"{experiment_dir.name}_median.csv"
        )
        return run_paths, resolved_output

    if any(path.is_dir() for path in inputs):
        raise ValueError("pass either one experiment directory or explicit CSV files")
    if output is None:
        raise ValueError("--output is required when passing explicit CSV files")
    return inputs, output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "output CSV path; optional for a single experiment directory, which "
            "defaults to <directory>/<directory-name>_median.csv"
        ),
    )
    args = parser.parse_args()

    input_paths, output_path = resolve_inputs_and_output(args.inputs, args.output)

    runs = [read_csv(path) for path in input_paths]
    if len(runs) < 2:
        raise ValueError("at least two repeat CSVs are required")
    identities = [[tuple(row[key] for key in IDENTITY) for row in run] for run in runs]
    if any(ids != identities[0] for ids in identities[1:]):
        raise ValueError("repeat CSVs do not contain identical ordered shapes")
    fieldnames = list(runs[0][0])
    if any(list(run[0]) != fieldnames for run in runs[1:]):
        raise ValueError("repeat CSV schemas differ")

    range_fields = [
        "bf16_ms_range_pct",
        "mbq_qig_e2e_range_pct",
        "masquant_e2e_range_pct",
        "masquant_cmc_e2e_range_pct",
        "mquant_e2e_range_pct",
        *(f"{prefix}_e2e_range_pct" for prefix in QQQ_PREFIXES),
        "masquant_cmc_additive_e2e_range_pct",
        "masquant_cmc_w4a8_qqq_additive_e2e_range_pct",
    ]
    output_rows: list[dict[str, object]] = []
    for row_index in range(len(runs[0])):
        source_rows = [run[row_index] for run in runs]
        output: dict[str, object] = {}
        for field in fieldnames:
            values = [row[field] for row in source_rows]
            if field in TEXT_FIELDS:
                if len(set(values)) != 1:
                    raise ValueError(f"metadata mismatch for {field}")
                output[field] = values[0]
            elif field in INTEGER_FIELDS:
                output[field] = int(values[0])
            elif all(value == "" for value in values):
                output[field] = ""
            else:
                output[field] = statistics.median(float(value) for value in values)

        # Ratios and throughput must be derived from the median latencies, not
        # obtained by taking a median of already-derived ratios.
        operations = 2.0 * int(output["M"]) * int(output["K"]) * int(output["N"])
        bf16_ms = float(output["bf16_ms"])
        output["bf16_tops"] = operations / (bf16_ms * 1.0e9)
        for target in ("mbq_qig", "masquant", "masquant_cmc", "mquant"):
            e2e_ms = float(output[f"{target}_e2e_ms"])
            output[f"{target}_speedup_vs_bf16"] = bf16_ms / e2e_ms
            stages = ["transform", "quant", "gemm", "dequant"]
            if target == "masquant_cmc":
                stages.append("cmc")
            stages.append("output")
            breakdown_fields = [
                f"{target}_breakdown_{stage}_ms" for stage in stages
            ]
            breakdown_sum = sum(float(output[field]) for field in breakdown_fields)
            if breakdown_sum:
                for field in breakdown_fields:
                    output[field] = float(output[field]) / breakdown_sum * e2e_ms
        output["mbq_qig_e2e_tops"] = operations / (
            float(output["mbq_qig_e2e_ms"]) * 1.0e9
        )
        output["masquant_useful_e2e_tops"] = operations / (
            float(output["masquant_e2e_ms"]) * 1.0e9
        )
        output["masquant_executed_gemm_tops"] = operations / (
            float(output["masquant_gemm_ms"]) * 1.0e9
        )
        output["masquant_cmc_overhead_ms"] = float(
            output["masquant_cmc_e2e_ms"]
        ) - float(output["masquant_e2e_ms"])
        output["masquant_cmc_overhead_pct"] = (
            100.0
            * float(output["masquant_cmc_overhead_ms"])
            / float(output["masquant_e2e_ms"])
        )
        output["mquant_e2e_tops"] = operations / (
            float(output["mquant_e2e_ms"]) * 1.0e9
        )
        w8_additive_e2e = float(output["masquant_e2e_ms"]) + float(
            output["masquant_cmc_isolated_ms"]
        )
        output["masquant_cmc_additive_e2e_ms"] = w8_additive_e2e
        output["masquant_cmc_additive_speedup_vs_bf16"] = (
            bf16_ms / w8_additive_e2e
        )

        for prefix in QQQ_PREFIXES:
            e2e_ms = float(output[f"{prefix}_e2e_ms"])
            output[f"{prefix}_speedup_vs_bf16"] = bf16_ms / e2e_ms
            output[f"{prefix}_e2e_tops"] = operations / (e2e_ms * 1.0e9)
            stages = ["transform", "quant", "gemm", "dequant", "output"]
            if prefix == "masquant_cmc_w4a8_qqq":
                stages.insert(-1, "cmc")
            breakdown_fields = [
                f"{prefix}_breakdown_{stage}_ms" for stage in stages
            ]
            breakdown_sum = sum(float(output[field]) for field in breakdown_fields)
            if breakdown_sum:
                for field in breakdown_fields:
                    output[field] = float(output[field]) / breakdown_sum * e2e_ms

        qqq_cmc = "masquant_cmc_w4a8_qqq"
        additive_e2e = float(output["masquant_w4a8_qqq_e2e_ms"]) + float(
            output[f"{qqq_cmc}_isolated_ms"]
        )
        output[f"{qqq_cmc}_additive_e2e_ms"] = additive_e2e
        output[f"{qqq_cmc}_additive_speedup_vs_bf16"] = bf16_ms / additive_e2e

        output["repeat_count"] = len(runs)
        for metric, range_field in zip(
            (
                "bf16_ms",
                "mbq_qig_e2e_ms",
                "masquant_e2e_ms",
                "masquant_cmc_e2e_ms",
                "mquant_e2e_ms",
            ),
            range_fields,
        ):
            output[range_field] = relative_range(
                [float(row[metric]) for row in source_rows]
            )
        for prefix in QQQ_PREFIXES:
            output[f"{prefix}_e2e_range_pct"] = relative_range(
                [float(row[f"{prefix}_e2e_ms"]) for row in source_rows]
            )
        output["masquant_cmc_additive_e2e_range_pct"] = relative_range(
            [
                float(row["masquant_e2e_ms"])
                + float(row["masquant_cmc_isolated_ms"])
                for row in source_rows
            ]
        )
        output["masquant_cmc_w4a8_qqq_additive_e2e_range_pct"] = relative_range(
            [
                float(row["masquant_w4a8_qqq_e2e_ms"])
                + float(row["masquant_cmc_w4a8_qqq_isolated_ms"])
                for row in source_rows
            ]
        )
        output_rows.append(output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    derived_fields = [f"{prefix}_e2e_tops" for prefix in QQQ_PREFIXES] + [
        "masquant_cmc_additive_e2e_ms",
        "masquant_cmc_additive_speedup_vs_bf16",
        "masquant_cmc_w4a8_qqq_additive_e2e_ms",
        "masquant_cmc_w4a8_qqq_additive_speedup_vs_bf16",
    ]
    output_fields = list(
        dict.fromkeys([*fieldnames, *derived_fields, "repeat_count", *range_fields])
    )
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {len(output_rows)} median rows from {len(runs)} runs to {output_path}")


if __name__ == "__main__":
    main()
