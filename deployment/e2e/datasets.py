"""Deterministic real-image sources for the end-to-end benchmark."""

from __future__ import annotations

import os

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_PROMPT = "Describe this image in one concise English sentence."
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    image_path: Path
    prompt: str
    source: str

    def to_json(self) -> dict[str, str]:
        payload = asdict(self)
        payload["image_path"] = str(self.image_path.resolve())
        return payload


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def calibration_ids(path: str | Path | None) -> set[str]:
    if path is None:
        return set()
    payload = _load_json(Path(path))
    if not isinstance(payload, list):
        raise ValueError("calibration manifest must be a JSON list")
    identifiers = set()
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise TypeError(f"calibration manifest item {index} is not an object")
        value = item.get("id")
        if value is None:
            image = item.get("image")
            if image is None:
                raise ValueError(f"calibration manifest item {index} has no id or image")
            value = Path(str(image)).stem
        identifiers.add(str(value).zfill(12))
    return identifiers


def _select(items: list[BenchmarkSample], count: int, seed: int) -> list[BenchmarkSample]:
    if count <= 0:
        raise ValueError("sample count must be positive")
    if len(items) < count:
        raise ValueError(f"requested {count} samples, but only {len(items)} are available")
    rng = random.Random(seed)
    return rng.sample(items, count)


def load_coco_samples(
    image_dir: str | Path,
    *,
    count: int,
    seed: int,
    prompt: str = DEFAULT_PROMPT,
    exclude_manifest: str | Path | None = None,
) -> list[BenchmarkSample]:
    directory = Path(image_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"COCO image directory does not exist: {directory}")
    excluded = calibration_ids(exclude_manifest)
    images = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path.stem not in excluded
    )
    candidates = [
        BenchmarkSample(
            sample_id=path.stem,
            image_path=path,
            prompt=prompt,
            source="coco2017",
        )
        for path in images
    ]
    return _select(candidates, count, seed)


def _read_manifest_records(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line.strip():
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise TypeError(f"manifest line {line_number} is not an object")
                    yield record
        return
    payload = _load_json(path)
    if not isinstance(payload, list):
        raise ValueError("JSON manifest must contain a list")
    for index, record in enumerate(payload):
        if not isinstance(record, dict):
            raise TypeError(f"manifest item {index} is not an object")
        yield record


def load_manifest_samples(
    manifest: str | Path,
    *,
    count: int | None = None,
    seed: int = 0,
    default_prompt: str = DEFAULT_PROMPT,
) -> list[BenchmarkSample]:
    path = Path(manifest)
    base = Path(os.environ["MMQUANT_DATA_ROOT"]) if "MMQUANT_DATA_ROOT" in os.environ else path.resolve().parent
    samples = []
    for index, record in enumerate(_read_manifest_records(path)):
        image_value = record.get("image_path", record.get("image"))
        if image_value is None:
            raise ValueError(f"manifest item {index} has no image/image_path")
        image_path = Path(str(image_value))
        if not image_path.is_absolute():
            image_path = base / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"manifest image does not exist: {image_path}")
        samples.append(
            BenchmarkSample(
                sample_id=str(record.get("sample_id", record.get("id", image_path.stem))),
                image_path=image_path,
                prompt=str(record.get("prompt", default_prompt)),
                source=str(record.get("source", path.stem)),
            )
        )
    if count is None:
        return samples
    return _select(samples, count, seed)


def save_selection(samples: Iterable[BenchmarkSample], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_json(), ensure_ascii=True) + "\n")
    return output
