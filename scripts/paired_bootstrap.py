#!/usr/bin/env python3
"""Paired bootstrap for the Track 3 GPTQ-on-ViT added-loss result.

The analysis compares three Qwen3-VL-8B configurations on the exact samples
used by Track 3:

* BF16 ViT + BF16 LLM (the retention denominator),
* BF16 ViT + MQuant W4A8 LLM, and
* GPTQ W4A8 ViT + MQuant W4A8 LLM.

Sampling is paired across configurations. MMBench circular variants, MME
question pairs, and VideoMME questions from the same video are kept together.
"""

from __future__ import annotations

import argparse
import json
import math
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

CONFIGS = ("bf16", "llm_only", "joint")

SAMPLE_PATHS = {}

# Dataset-level retention values reported in the Track 3 appendix. Reproducing
# these values is a prerequisite for reporting bootstrap intervals.
EXPECTED_RETENTION = {
    "llm_only": {
        "textvqa": 97.33,
        "chartqa": 95.89,
        "mmbench": 94.31,
        "gqa": 97.34,
        "mme": 92.01,
        "videomme": 96.82,
    },
    "joint": {
        "textvqa": 98.00,
        "chartqa": 96.17,
        "mmbench": 94.21,
        "gqa": 96.38,
        "mme": 93.61,
        "videomme": 95.03,
    },
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def align_records(
    records_by_config: Mapping[str, Sequence[dict]],
    key_fn: Callable[[dict], object],
) -> tuple[list[object], dict[str, list[dict]]]:
    indexed: dict[str, dict[object, dict]] = {}
    for config in CONFIGS:
        rows = records_by_config[config]
        mapping = {key_fn(row): row for row in rows}
        if len(mapping) != len(rows):
            raise ValueError(f"duplicate sample key in {config}")
        indexed[config] = mapping
    keys = sorted(indexed["bf16"], key=str)
    expected = set(keys)
    for config in CONFIGS[1:]:
        actual = set(indexed[config])
        if actual != expected:
            raise ValueError(
                f"sample mismatch for {config}: "
                f"missing={len(expected - actual)}, extra={len(actual - expected)}"
            )
    return keys, {
        config: [indexed[config][key] for key in keys] for config in CONFIGS
    }


@dataclass
class BootstrapMetric:
    name: str

    def point(self) -> np.ndarray:
        raise NotImplementedError

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        """Return scores shaped [3 configurations, count replicates]."""
        raise NotImplementedError


@dataclass
class MeanMetric(BootstrapMetric):
    values: np.ndarray
    scale: float = 1.0

    def point(self) -> np.ndarray:
        return self.values.mean(axis=1) * self.scale

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        n = self.values.shape[1]
        indices = rng.integers(0, n, size=(count, n))
        return np.stack(
            [values[indices].mean(axis=1) * self.scale for values in self.values]
        )


@dataclass
class WeightedClusterMetric(BootstrapMetric):
    correct: np.ndarray
    totals: np.ndarray
    scale: float = 100.0

    def point(self) -> np.ndarray:
        return self.correct.sum(axis=1) / self.totals.sum() * self.scale

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        n = self.correct.shape[1]
        indices = rng.integers(0, n, size=(count, n))
        denominators = self.totals[indices].sum(axis=1)
        return np.stack(
            [values[indices].sum(axis=1) / denominators * self.scale for values in self.correct]
        )


@dataclass
class StratifiedMeanSumMetric(BootstrapMetric):
    strata: tuple[np.ndarray, ...]

    def point(self) -> np.ndarray:
        total = np.zeros(len(CONFIGS), dtype=np.float64)
        for values in self.strata:
            total += values.mean(axis=1)
        return total

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        total = np.zeros((len(CONFIGS), count), dtype=np.float64)
        for values in self.strata:
            n = values.shape[1]
            indices = rng.integers(0, n, size=(count, n))
            for config_index, config_values in enumerate(values):
                total[config_index] += config_values[indices].mean(axis=1)
        return total


def load_simple_metric(name: str, field: str) -> MeanMetric:
    records = {
        config: read_jsonl(SAMPLE_PATHS[name][config]) for config in CONFIGS
    }
    _, aligned = align_records(records, lambda row: int(row["doc_id"]))
    values = np.asarray(
        [[float(row[field]) for row in aligned[config]] for config in CONFIGS],
        dtype=np.float64,
    )
    return MeanMetric(name=name, values=values)


def mmbench_can_infer_option(answer: str, num_choices: int = 5) -> str | None:
    choices = string.ascii_uppercase[:num_choices]
    if "Failed to obtain answer via API" in answer:
        return None

    def count(splits: Sequence[str], prefix: str = "", suffix: str = "") -> int:
        return sum(prefix + choice + suffix in splits for choice in choices)

    splits = [part.strip() for part in answer.split()]
    if count(splits) == 1:
        for choice in choices:
            if "A" in splits and len(splits) > 3:
                break
            if choice in splits:
                return choice
    wrappers = (
        ("", "."), ("", ","), ("", ":"), ("", ")"), ("", ")."),
        ("(", ")"), ("(", ")."), (":", ""), (":", ","), (":", "."),
        (":", ")"), (":", ")."),
    )
    for prefix, suffix in wrappers:
        if count(splits, prefix, suffix) == 1:
            for choice in choices:
                if prefix + choice + suffix in splits:
                    return choice
    return None


def mmbench_can_infer_text(answer: str, choices: Mapping[str, object]) -> str | None:
    lowered = answer.lower()
    candidates = []
    for key in "ABCD":
        value = choices.get(key)
        if value is None or str(value).lower() == "nan":
            continue
        if str(value).lower() in lowered:
            candidates.append(key)
    return candidates[0] if len(candidates) == 1 else None


def mmbench_infer(item: Mapping[str, object]) -> str | None:
    prediction = str(item["prediction"])
    inferred = mmbench_can_infer_option(prediction)
    if inferred is not None:
        return inferred
    return mmbench_can_infer_text(prediction, item)


def load_mmbench_metric() -> MeanMetric:
    records = {
        config: read_jsonl(SAMPLE_PATHS["mmbench"][config])
        for config in CONFIGS
    }
    processed: dict[str, dict[int, dict]] = {}
    for config, rows in records.items():
        items = [row["gpt_eval_score"] for row in rows]
        by_index = {int(item["index"]): item for item in items}
        if len(by_index) != len(items):
            raise ValueError(f"duplicate MMBench index in {config}")
        processed[config] = by_index

    base_indices = sorted(index for index in processed["bf16"] if index < 1_000_000)
    values = np.empty((len(CONFIGS), len(base_indices)), dtype=np.float64)
    unresolved: dict[str, int] = {config: 0 for config in CONFIGS}
    for config_index, config in enumerate(CONFIGS):
        by_index = processed[config]
        if set(by_index) != set(processed["bf16"]):
            raise ValueError(f"MMBench index mismatch for {config}")
        for base_position, base_index in enumerate(base_indices):
            variants = [
                item for index, item in by_index.items()
                if index % 1_000_000 == base_index
            ]
            hits = []
            for item in variants:
                inferred = mmbench_infer(item)
                if inferred is None:
                    unresolved[config] += 1
                    hits.append(False)
                else:
                    hits.append(inferred == str(item["answer"]))
            values[config_index, base_position] = float(all(hits))

    metric = MeanMetric(name="mmbench", values=values, scale=100.0)
    metric.unresolved = unresolved  # type: ignore[attr-defined]
    return metric


def mme_payload(row: Mapping[str, object]) -> Mapping[str, object]:
    for field in ("mme_perception_score", "mme_cognition_score"):
        if field in row:
            return row[field]  # type: ignore[return-value]
    raise KeyError("MME row has neither perception nor cognition score")


def load_mme_metric() -> StratifiedMeanSumMetric:
    records = {config: read_jsonl(SAMPLE_PATHS["mme"][config]) for config in CONFIGS}
    payloads: dict[str, dict[tuple[str, str, int], Mapping[str, object]]] = {}
    for config, rows in records.items():
        mapping = {}
        occurrence: dict[tuple[str, str], int] = {}
        for row in rows:
            payload = mme_payload(row)
            pair_key = (str(payload["category"]), str(payload["question_id"]))
            position = occurrence.get(pair_key, 0)
            occurrence[pair_key] = position + 1
            mapping[(pair_key[0], pair_key[1], position)] = payload
        payloads[config] = mapping

    reference_keys = set(payloads["bf16"])
    for config in CONFIGS[1:]:
        if set(payloads[config]) != reference_keys:
            raise ValueError(f"MME sample mismatch for {config}")

    categories = sorted({key[0] for key in reference_keys})
    strata = []
    for category in categories:
        question_ids = sorted({key[1] for key in reference_keys if key[0] == category})
        values = np.empty((len(CONFIGS), len(question_ids)), dtype=np.float64)
        for question_position, question_id in enumerate(question_ids):
            pair_keys = sorted(
                key for key in reference_keys
                if key[0] == category and key[1] == question_id
            )
            if len(pair_keys) != 2:
                raise ValueError(
                    f"MME expected two questions for {category}/{question_id}, "
                    f"found {len(pair_keys)}"
                )
            for config_index, config in enumerate(CONFIGS):
                scores = [float(payloads[config][key]["score"]) for key in pair_keys]
                values[config_index, question_position] = (
                    sum(scores) / 2.0 * 100.0 + float(sum(scores) == 2.0) * 100.0
                )
        strata.append(values)
    return StratifiedMeanSumMetric(name="mme", strata=tuple(strata))


def load_videomme_metric() -> WeightedClusterMetric:
    records = {
        config: read_jsonl(SAMPLE_PATHS["videomme"][config])
        for config in CONFIGS
    }
    payloads: dict[str, dict[str, Mapping[str, object]]] = {}
    for config, rows in records.items():
        mapping = {
            str(row["videomme_perception_score"]["question_id"]):
                row["videomme_perception_score"]
            for row in rows
        }
        if len(mapping) != len(rows):
            raise ValueError(f"duplicate VideoMME question ID in {config}")
        payloads[config] = mapping
    question_ids = sorted(payloads["bf16"])
    expected = set(question_ids)
    for config in CONFIGS[1:]:
        if set(payloads[config]) != expected:
            raise ValueError(f"VideoMME sample mismatch for {config}")

    video_ids = sorted(
        {str(payloads["bf16"][question_id]["videoID"]) for question_id in question_ids}
    )
    by_video = {
        video_id: [
            question_id for question_id in question_ids
            if str(payloads["bf16"][question_id]["videoID"]) == video_id
        ]
        for video_id in video_ids
    }
    totals = np.asarray([len(by_video[video_id]) for video_id in video_ids], dtype=np.float64)
    correct = np.empty((len(CONFIGS), len(video_ids)), dtype=np.float64)
    for config_index, config in enumerate(CONFIGS):
        for video_position, video_id in enumerate(video_ids):
            correct[config_index, video_position] = sum(
                float(payloads[config][question_id]["score"])
                for question_id in by_video[video_id]
            )
    return WeightedClusterMetric(
        name="videomme", correct=correct, totals=totals, scale=100.0
    )


def build_metrics() -> dict[str, BootstrapMetric]:
    return {
        "textvqa": load_simple_metric("textvqa", "exact_match"),
        "chartqa": load_simple_metric("chartqa", "relaxed_overall"),
        "mmbench": load_mmbench_metric(),
        "gqa": load_simple_metric("gqa", "exact_match"),
        "mme": load_mme_metric(),
        "videomme": load_videomme_metric(),
    }


def macro_retention(scores: Mapping[str, np.ndarray], config_index: int) -> np.ndarray:
    retention = {
        task: task_scores[config_index] / task_scores[0] * 100.0
        for task, task_scores in scores.items()
    }
    text = (retention["textvqa"] + retention["chartqa"]) / 2.0
    reasoning = (
        retention["mmbench"] + retention["gqa"] + retention["mme"]
    ) / 3.0
    video = retention["videomme"]
    return (text + reasoning + video) / 3.0


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def validate_point_estimates(
    point_scores: Mapping[str, np.ndarray],
) -> tuple[float, float, float]:
    for config_index, config in enumerate(("llm_only", "joint"), start=1):
        for task, expected in EXPECTED_RETENTION[config].items():
            actual = point_scores[task][config_index] / point_scores[task][0] * 100.0
            if not math.isclose(actual, expected, abs_tol=0.015):
                raise RuntimeError(
                    f"{config}/{task} retention mismatch: "
                    f"computed={actual:.4f}, expected={expected:.2f}"
                )
    llm_only = float(macro_retention(point_scores, 1))
    joint = float(macro_retention(point_scores, 2))
    added_loss = llm_only - joint
    if not math.isclose(llm_only, 96.00, abs_tol=0.015):
        raise RuntimeError(f"LLM-only macro mismatch: {llm_only:.4f}")
    if not math.isclose(joint, 95.62, abs_tol=0.015):
        raise RuntimeError(f"joint macro mismatch: {joint:.4f}")
    if not math.isclose(added_loss, 0.38, abs_tol=0.025):
        raise RuntimeError(f"added-loss mismatch: {added_loss:.4f}")
    return llm_only, joint, added_loss


def run_bootstrap(
    metrics: Mapping[str, BootstrapMetric],
    replicates: int,
    seed: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    added_loss_chunks = []
    task_delta_chunks = {task: [] for task in metrics}
    completed = 0
    while completed < replicates:
        count = min(chunk_size, replicates - completed)
        scores = {task: metric.sample(rng, count) for task, metric in metrics.items()}
        llm_only = macro_retention(scores, 1)
        joint = macro_retention(scores, 2)
        added_loss_chunks.append(llm_only - joint)
        for task, task_scores in scores.items():
            llm_retention = task_scores[1] / task_scores[0] * 100.0
            joint_retention = task_scores[2] / task_scores[0] * 100.0
            task_delta_chunks[task].append(llm_retention - joint_retention)
        completed += count
    return (
        np.concatenate(added_loss_chunks),
        {task: np.concatenate(chunks) for task, chunks in task_delta_chunks.items()},
    )


def write_outputs(
    output_prefix: Path,
    replicates: int,
    seed: int,
    point_scores: Mapping[str, np.ndarray],
    point_macro: tuple[float, float, float],
    added_loss_samples: np.ndarray,
    task_delta_samples: Mapping[str, np.ndarray],
    unresolved_mmbench: Mapping[str, int],
) -> None:
    llm_only, joint, added_loss = point_macro
    interval = percentile_interval(added_loss_samples)
    task_results = {}
    for task, scores in point_scores.items():
        llm_retention = float(scores[1] / scores[0] * 100.0)
        joint_retention = float(scores[2] / scores[0] * 100.0)
        task_delta = llm_retention - joint_retention
        task_results[task] = {
            "bf16_score": float(scores[0]),
            "llm_only_score": float(scores[1]),
            "joint_score": float(scores[2]),
            "llm_only_retention": llm_retention,
            "joint_retention": joint_retention,
            "added_loss_pp": task_delta,
            "added_loss_ci95_pp": list(percentile_interval(task_delta_samples[task])),
        }
    payload = {
        "replicates": replicates,
        "seed": seed,
        "sampling": {
            "textvqa_chartqa_gqa": "paired examples within each dataset",
            "mmbench": "paired base questions with all circular variants kept together",
            "mme": "paired question-ID pairs, resampled within category",
            "videomme": "paired video clusters",
        },
        "point_estimate": {
            "llm_only_macro_retention": llm_only,
            "joint_macro_retention": joint,
            "added_loss_pp": added_loss,
        },
        "bootstrap": {
            "added_loss_mean_pp": float(added_loss_samples.mean()),
            "added_loss_median_pp": float(np.median(added_loss_samples)),
            "added_loss_ci95_pp": list(interval),
            "probability_added_loss_le_0": float(np.mean(added_loss_samples <= 0.0)),
            "probability_added_loss_lt_1pp": float(np.mean(added_loss_samples < 1.0)),
        },
        "tasks": task_results,
        "mmbench_unresolved_predictions_scored_incorrect": dict(unresolved_mmbench),
        "inputs": {
            task: {config: str(path.relative_to(ROOT)) for config, path in paths.items()}
            for task, paths in SAMPLE_PATHS.items()
        },
    }

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_prefix.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload["point_estimate"], indent=2))
    print(json.dumps(payload["bootstrap"], indent=2))
    print(f"wrote {json_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/bootstrap_samples.json")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=ROOT / "outputs/bootstrap/track3",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global SAMPLE_PATHS
    data = json.loads(args.manifest.read_text())
    SAMPLE_PATHS = {task:{config:ROOT/path for config,path in rows.items()} for task,rows in data.items()}
    if args.replicates <= 0 or args.chunk_size <= 0:
        raise ValueError("replicates and chunk-size must be positive")
    metrics = build_metrics()
    point_scores = {task: metric.point() for task, metric in metrics.items()}
    point_macro = validate_point_estimates(point_scores)
    mmbench_metric = metrics["mmbench"]
    unresolved = getattr(mmbench_metric, "unresolved", {})
    added_loss_samples, task_delta_samples = run_bootstrap(
        metrics,
        replicates=args.replicates,
        seed=args.seed,
        chunk_size=args.chunk_size,
    )
    write_outputs(
        args.output_prefix,
        args.replicates,
        args.seed,
        point_scores,
        point_macro,
        added_loss_samples,
        task_delta_samples,
        unresolved,
    )


if __name__ == "__main__":
    main()
