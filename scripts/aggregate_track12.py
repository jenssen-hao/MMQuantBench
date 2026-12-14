#!/usr/bin/env python3
"""Reproduce the Track 1/2 statistics, tables, and figures from the Excel files.

The script deliberately depends only on openpyxl and Pillow, which are already
available in the project environment.  Run it from the repository root:

    python scripts/analyze_track12.py

Generated LaTeX is written to ``tables/``; CSV summaries to ``artifacts/``;
and camera-ready PNG figures to ``Figures/``.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "paper_results/source_tables"
TABLE_DIR = ROOT / "tables"
ARTIFACT_DIR = ROOT / "outputs/aggregate/track12"
FIGURE_DIR = ROOT / "Figures"

FILES = {
    ("MBQ", "W8A8"): "MBQW8A8.xlsx",
    ("MBQ", "W4A8"): "MBQW4A8.xlsx",
    ("MASQuant", "W8A8"): "MasQuantW8A8.xlsx",
    ("MASQuant", "W4A8"): "MasQuantW4A8.xlsx",
    ("MQuant", "W8A8"): "MQuantW8A8.xlsx",
    ("MQuant", "W4A8"): "MQuant_W4A8.xlsx",
    ("QIG", "W8A8"): "QIGW8A8.xlsx",
    ("QIG", "W4A8"): "QIGW4A8.xlsx",
}

METHODS = ["MBQ", "MASQuant", "MQuant", "QIG"]
BITS = ["W8A8", "W4A8"]
MODELS = [
    "Qwen3-VL-4B",
    "Qwen3-VL-8B",
    "Qwen3-VL-32B",
    "InternVL3.5-4B",
    "InternVL3.5-8B",
    "InternVL3.5-14B",
]

DATASETS = [
    "coco_karpathy_test",
    "nocaps_val",
    "textvqa_val",
    "docvqa_val",
    "chartqa",
    "gqa",
    "mmbench_en_dev",
    "mme",
    "mvbench",
    "videomme",
    "activitynetqa",
]

DATASET_LABELS = {
    "coco_karpathy_test": "COCO",
    "nocaps_val": "NoCaps",
    "textvqa_val": "TextVQA",
    "docvqa_val": "DocVQA",
    "chartqa": "ChartQA",
    "gqa": "GQA",
    "mmbench_en_dev": "MMBench",
    "mme": "MME",
    "mvbench": "MVBench",
    "videomme": "VideoMME",
    "activitynetqa": "ActivityNetQA",
}

CAPABILITIES = {
    "Description": ["coco_karpathy_test", "nocaps_val"],
    "Text-centric": ["textvqa_val", "docvqa_val", "chartqa"],
    "Visual reasoning": ["gqa", "mmbench_en_dev", "mme"],
    "Video-temporal": ["mvbench", "videomme", "activitynetqa"],
}


def normalize_model(name: str) -> str:
    compact = name.replace("_", "-").replace("vl", "-VL")
    compact = compact.replace("Qwen3VL", "Qwen3-VL")
    compact = compact.replace("Qwen3--VL", "Qwen3-VL")
    return compact


def mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else None


def parse_workbook(path: Path):
    """Return keyed raw scores, retaining only MME Total (the first MME row)."""
    ws = load_workbook(path, data_only=True, read_only=True).active
    records = {}
    current_model = None
    seen_mme = defaultdict(int)
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is not None:
            current_model = normalize_model(str(row[0]))
        if current_model is None or row[2] is None:
            continue
        dataset = str(row[2]).lower()
        if dataset == "mme":
            seen_mme[current_model] += 1
            if seen_mme[current_model] > 1:
                continue
        records[(current_model, dataset)] = {"fp": row[4], "score": row[5]}
    return records


def build_results():
    raw = {key: parse_workbook(RESULT_DIR / filename) for key, filename in FILES.items()}
    retention = {}
    missing = []
    for (method, bit), records in raw.items():
        for model in MODELS:
            for dataset in DATASETS:
                item = records.get((model, dataset))
                value = None
                if item and item["fp"] not in (None, 0) and item["score"] is not None:
                    value = 100.0 * float(item["score"]) / float(item["fp"])
                if value is None:
                    missing.append((method, bit, model, dataset))
                retention[(method, bit, model, dataset)] = value
    return raw, retention, missing


def aggregate(retention):
    dataset = {}
    capability = {}
    overall = {}
    gap = {}
    family = {}
    model_summary = {}
    coverage = {}
    for method in METHODS:
        for bit in BITS:
            for d in DATASETS:
                values = [retention[(method, bit, m, d)] for m in MODELS]
                dataset[(method, bit, d)] = mean(values)
                coverage[(method, bit, d)] = sum(v is not None for v in values)
            for cap, ds in CAPABILITIES.items():
                values = [retention[(method, bit, m, d)] for m in MODELS for d in ds]
                capability[(method, bit, cap)] = mean(values)
                coverage[(method, bit, cap)] = sum(v is not None for v in values)
            cap_values = [capability[(method, bit, cap)] for cap in CAPABILITIES]
            overall[(method, bit)] = mean(cap_values)
            gap[(method, bit)] = max(cap_values) - min(cap_values)
            for model in MODELS:
                model_caps = [
                    mean(retention[(method, bit, model, d)] for d in ds)
                    for ds in CAPABILITIES.values()
                ]
                model_summary[(method, bit, model)] = mean(model_caps)
            for family_name, family_models in {
                "Qwen3-VL": MODELS[:3], "InternVL3.5": MODELS[3:]
            }.items():
                family_caps = []
                for ds in CAPABILITIES.values():
                    family_caps.append(mean(
                        retention[(method, bit, m, d)] for m in family_models for d in ds
                    ))
                family[(method, bit, family_name)] = mean(family_caps)
    return dataset, capability, overall, gap, family, model_summary, coverage


def write_csvs(dataset, capability, overall, gap, family, model_summary, coverage, missing):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with (ARTIFACT_DIR / "track12_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "bit_width", *CAPABILITIES, "overall", "gap"])
        for bit in BITS:
            for method in METHODS:
                writer.writerow([
                    method, bit,
                    *(f"{capability[(method, bit, cap)]:.6f}" for cap in CAPABILITIES),
                    f"{overall[(method, bit)]:.6f}", f"{gap[(method, bit)]:.6f}",
                ])
    with (ARTIFACT_DIR / "track12_dataset_retention.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "bit_width", *DATASETS])
        for bit in BITS:
            for method in METHODS:
                writer.writerow([method, bit, *(f"{dataset[(method, bit, d)]:.6f}" for d in DATASETS)])
    with (ARTIFACT_DIR / "track12_family_model_retention.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "bit_width", "scope", "retention"])
        for bit in BITS:
            for method in METHODS:
                for fam in ["Qwen3-VL", "InternVL3.5"]:
                    writer.writerow([method, bit, fam, f"{family[(method, bit, fam)]:.6f}"])
                for model in MODELS:
                    writer.writerow([method, bit, model, f"{model_summary[(method, bit, model)]:.6f}"])
    with (ARTIFACT_DIR / "track12_missing.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "bit_width", "model", "dataset"])
        writer.writerows(missing)


def rank_map(values):
    order = sorted(values, key=values.get, reverse=True)
    return {key: index + 1 for index, key in enumerate(order)}


def write_rank_diagnostics(dataset, capability, overall, model_summary, coverage):
    overall_ranks = {
        bit: rank_map({method: overall[(method, bit)] for method in METHODS})
        for bit in BITS
    }
    capability_ranks = {
        (bit, cap): rank_map({method: capability[(method, bit, cap)] for method in METHODS})
        for bit in BITS for cap in CAPABILITIES
    }
    ARTIFACT_DIR.mkdir(parents=True,exist_ok=True)
    with (ARTIFACT_DIR / "track12_rank_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "bit_width", *CAPABILITIES, "rank_range", "rank_variance", "top1", "top2"])
        for bit in BITS:
            for method in METHODS:
                vector = [capability_ranks[(bit, cap)][method] for cap in CAPABILITIES]
                average = mean(vector)
                variance = mean((value - average) ** 2 for value in vector)
                writer.writerow([method, bit, *vector, max(vector) - min(vector), f"{variance:.6f}", vector.count(1), sum(value <= 2 for value in vector)])

    with (ARTIFACT_DIR / "track12_worst_dataset.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "bit_width", "capability", "worst_dataset", "retention"])
        for bit in BITS:
            for method in METHODS:
                for cap, datasets in CAPABILITIES.items():
                    worst = min(datasets, key=lambda name: dataset[(method, bit, name)])
                    writer.writerow([method, bit, cap, DATASET_LABELS[worst], f"{dataset[(method, bit, worst)]:.6f}"])

    with (ARTIFACT_DIR / "track12_degradation_full.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "scope", "item", "w8a8", "w4a8", "drop"])
        for method in METHODS:
            for name in DATASETS:
                writer.writerow([method, "dataset", DATASET_LABELS[name], f"{dataset[(method, 'W8A8', name)]:.6f}", f"{dataset[(method, 'W4A8', name)]:.6f}", f"{dataset[(method, 'W8A8', name)] - dataset[(method, 'W4A8', name)]:.6f}"])
            for model in MODELS:
                writer.writerow([method, "model", model, f"{model_summary[(method, 'W8A8', model)]:.6f}", f"{model_summary[(method, 'W4A8', model)]:.6f}", f"{model_summary[(method, 'W8A8', model)] - model_summary[(method, 'W4A8', model)]:.6f}"])


def write_scale_comparisons(retention):
    columns=["method","bit_width","family","smaller_model","larger_model","scope","smaller_retention","larger_retention","difference_pp"]
    with (ARTIFACT_DIR / "track4_scale_comparisons.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(columns)
        for bit in BITS:
            for method in METHODS:
                for family,models in (("Qwen3-VL",MODELS[:3]),("InternVL3.5",MODELS[3:])):
                    for i,smaller in enumerate(models):
                        for larger in models[i+1:]:
                            small={cap:mean(retention[(method,bit,smaller,d)] for d in ds) for cap,ds in CAPABILITIES.items()}
                            large={cap:mean(retention[(method,bit,larger,d)] for d in ds) for cap,ds in CAPABILITIES.items()}
                            small["overall"]=mean(small.values());large["overall"]=mean(large.values())
                            for scope in small:
                                writer.writerow([method,bit,family,smaller,larger,scope,small[scope],large[scope],large[scope]-small[scope]])
    with (ARTIFACT_DIR / "track12_aggregation_weights.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["method","bit_width","group_equal_retention","dataset_equal_retention"])
        for bit in BITS:
            for method in METHODS:
                caps=[mean(retention[(method,bit,m,d)] for m in MODELS for d in ds) for ds in CAPABILITIES.values()]
                datasets=[retention[(method,bit,m,d)] for m in MODELS for d in DATASETS]
                writer.writerow([method,bit,mean(caps),mean(datasets)])


def main():
    global ARTIFACT_DIR, RESULT_DIR
    parser = argparse.ArgumentParser(description="Aggregate the 11-dataset Track 1/2 results")
    parser.add_argument("--source-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()
    ARTIFACT_DIR, RESULT_DIR = args.output_dir, args.source_dir
    raw, retention, missing = build_results()
    if missing:
        raise ValueError(f"Missing results: {missing}")
    outputs = aggregate(retention)
    write_csvs(*outputs, missing)
    write_rank_diagnostics(outputs[0],outputs[1],outputs[2],outputs[5],outputs[6])
    write_scale_comparisons(retention)
    with (ARTIFACT_DIR / "raw_scores.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method","bit_width","model","dataset","bf16_score","score","retention_pct","source_workbook"])
        for (method, bit), rows in raw.items():
            for (model, dataset), row in rows.items():
                writer.writerow([method,bit,model,dataset,row["fp"],row["score"],retention[(method,bit,model,dataset)],FILES[(method,bit)]])
    print(f"Wrote {sum(len(x) for x in raw.values())} raw results to {ARTIFACT_DIR}")

if __name__ == "__main__":
    main()
