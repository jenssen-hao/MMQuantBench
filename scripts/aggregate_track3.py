#!/usr/bin/env python3
"""Reproduce the six-dataset Track 3 results.

Run from the repository root with ``python scripts/analyze_track3.py``.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "paper_results/source_tables/track3"
ARTIFACT_DIR = ROOT / "outputs/aggregate/track3"

METHODS = ["GPTQ", "MQuant", "NoisyQuant", "SmoothQuant"]
DATASETS = ["TextVQA", "ChartQA", "MMBench-EN-Dev", "GQA", "MME Total", "VideoMME"]
CAPABILITIES = {
    "Text-centric": ["TextVQA", "ChartQA"],
    "Visual reasoning": ["MMBench-EN-Dev", "GQA", "MME Total"],
    "Video-temporal": ["VideoMME"],
}


def parse_number(value):
    if isinstance(value, (int, float)):
        return float(value)
    if value is None:
        return None
    match = re.match(r"[+-]?\d+(?:\.\d+)?", str(value).strip())
    return float(match.group()) if match else None


def read_book(path: Path):
    ws = load_workbook(path, data_only=True, read_only=True).active
    headers = [str(cell.value).strip() if cell.value is not None else "" for cell in ws[1]]
    rows = []
    for values in ws.iter_rows(min_row=2, values_only=True):
        record = dict(zip(headers, values))
        rows.append({
            "vision": record["Vision Encoder"],
            "llm": record["LLM"],
            **{dataset: parse_number(record.get(dataset)) for dataset in DATASETS},
        })
    return rows


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def capability_retention(values):
    groups = {
        capability: mean(values[dataset] for dataset in datasets)
        for capability, datasets in CAPABILITIES.items()
    }
    return groups, mean(groups.values())


def main():
    global ARTIFACT_DIR, RESULT_DIR
    import argparse
    p = argparse.ArgumentParser(description="Aggregate the six-dataset Track 3 results")
    p.add_argument("--source-dir", type=Path, default=RESULT_DIR)
    p.add_argument("--output-dir", type=Path, default=ARTIFACT_DIR)
    a = p.parse_args()
    RESULT_DIR, ARTIFACT_DIR = a.source_dir, a.output_dir
    books = {method: read_book(RESULT_DIR / f"{method}.xlsx") for method in METHODS}

    # All workbooks should reuse exactly the same BF16 and LLM-only baselines.
    for row_idx in range(3):
        reference = books[METHODS[0]][row_idx]
        for method in METHODS[1:]:
            assert books[method][row_idx] == reference, (
                f"Shared baseline row {row_idx + 2} differs in {method}.xlsx"
            )

    baseline = books["GPTQ"][0]

    def retention(row):
        return {dataset: 100.0 * row[dataset] / baseline[dataset] for dataset in DATASETS}

    # Keep shared rows once, then Vision-only W8A8/W4A8 and Joint W4A8 per method.
    configurations = books["GPTQ"][:3]
    for method in METHODS:
        configurations.extend(books[method][3:])

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with (ARTIFACT_DIR / "track3_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "vision_encoder", "llm", *DATASETS, "6_dataset_average",
            *CAPABILITIES, "3_group_macro_average",
        ])
        for row in configurations:
            values = retention(row)
            groups, group_macro = capability_retention(values)
            writer.writerow([
                row["vision"], row["llm"],
                *(f"{values[dataset]:.6f}" for dataset in DATASETS),
                f"{mean(values.values()):.6f}",
                *(f"{groups[capability]:.6f}" for capability in CAPABILITIES),
                f"{group_macro:.6f}",
            ])

    llm_only = retention(books["GPTQ"][2])
    with (ARTIFACT_DIR / "track3_interaction.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "vision_quantizer", *DATASETS, "6_dataset_average_interaction",
            *CAPABILITIES, "3_group_macro_interaction",
            "extra_drop_over_llm_only_group_macro",
        ])
        _, llm_only_macro = capability_retention(llm_only)
        for method in METHODS:
            vision_only = retention(books[method][4])
            joint = retention(books[method][5])
            interaction = {
                dataset: (100.0 - joint[dataset])
                - (100.0 - llm_only[dataset])
                - (100.0 - vision_only[dataset])
                for dataset in DATASETS
            }
            interaction_groups, interaction_macro = capability_retention(interaction)
            _, joint_macro = capability_retention(joint)
            extra = llm_only_macro - joint_macro
            writer.writerow([
                method, *(f"{interaction[dataset]:.6f}" for dataset in DATASETS),
                f"{mean(interaction.values()):.6f}",
                *(f"{interaction_groups[capability]:.6f}" for capability in CAPABILITIES),
                f"{interaction_macro:.6f}", f"{extra:.6f}",
            ])

    print(f"Track 3 uses six datasets: {', '.join(DATASETS)}")
    print(f"Wrote Track 3 summaries to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
