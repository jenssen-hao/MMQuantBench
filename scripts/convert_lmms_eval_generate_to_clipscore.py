#!/usr/bin/env python3
"""Convert lmms-eval caption submissions to official CLIPScore JSON."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tiff", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a list of lmms-eval image-caption predictions into the "
            "CLIPScore mapping {image_filename_stem: caption}."
        )
    )
    parser.add_argument(
        "--input_json",
        "--input-json",
        dest="input_json",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--output_json",
        "--output-json",
        dest="output_json",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--image_dir",
        "--image-dir",
        dest="image_dir",
        type=Path,
        help=(
            "Optional image directory. When supplied, numeric lmms-eval IDs "
            "are matched to the actual image filename stems."
        ),
    )
    return parser.parse_args()


def normalize_scalar(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    if isinstance(value, dict):
        for key in ("value", "text", "caption", "pred"):
            if key in value:
                return normalize_scalar(value[key])
    return str(value).strip()


def prediction_id(item: dict[str, Any]) -> str:
    for key in ("image_id", "image", "id", "doc_id"):
        if key in item:
            value = normalize_scalar(item[key])
            if key == "image":
                return Path(value).stem
            return value
    raise ValueError(f"prediction has no image identifier: {item}")


def prediction_caption(item: dict[str, Any]) -> str:
    for key in ("caption", "pred", "prediction", "text", "filtered_resps"):
        if key in item:
            caption = normalize_scalar(item[key])
            if caption:
                return caption
    raise ValueError(f"prediction has no non-empty caption: {item}")


def numeric_tail(value: str) -> int | None:
    match = re.search(r"(\d+)$", Path(value).stem)
    return int(match.group(1)) if match else None


def image_stems(image_dir: Path) -> list[str]:
    if not image_dir.is_dir():
        raise ValueError(f"image directory does not exist: {image_dir}")
    return sorted(
        path.stem
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def build_stem_lookup(stems: list[str]) -> tuple[set[str], dict[int, list[str]]]:
    exact = set(stems)
    numeric: dict[int, list[str]] = {}
    for stem in stems:
        tail = numeric_tail(stem)
        if tail is not None:
            numeric.setdefault(tail, []).append(stem)
    return exact, numeric


def resolve_image_stem(
    raw_id: str,
    exact_stems: set[str],
    numeric_stems: dict[int, list[str]],
) -> str:
    raw_stem = Path(raw_id).stem
    if raw_stem in exact_stems:
        return raw_stem

    tail = numeric_tail(raw_stem)
    candidates = numeric_stems.get(tail, []) if tail is not None else []
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"no image filename matches prediction ID {raw_id!r}")
    raise ValueError(
        f"prediction ID {raw_id!r} matches multiple image stems: {candidates}"
    )


def load_predictions(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        if not all(isinstance(item, dict) for item in payload):
            raise ValueError("input list must contain JSON objects")
        return payload

    if isinstance(payload, dict):
        if all(isinstance(value, str) for value in payload.values()):
            return [
                {"image_id": image_id, "caption": caption}
                for image_id, caption in payload.items()
            ]
        for key in ("results", "predictions", "samples"):
            value = payload.get(key)
            if isinstance(value, list):
                return value

    raise ValueError("unsupported input JSON structure")


def main() -> None:
    args = parse_args()
    predictions = load_predictions(args.input_json)

    exact_stems: set[str] = set()
    numeric_stems: dict[int, list[str]] = {}
    if args.image_dir is not None:
        exact_stems, numeric_stems = build_stem_lookup(image_stems(args.image_dir))

    converted: dict[str, str] = {}
    for item in predictions:
        raw_id = prediction_id(item)
        output_id = (
            resolve_image_stem(raw_id, exact_stems, numeric_stems)
            if args.image_dir is not None
            else Path(raw_id).stem
        )
        caption = prediction_caption(item)
        if output_id in converted and converted[output_id] != caption:
            raise ValueError(f"conflicting captions for image ID {output_id!r}")
        converted[output_id] = caption

    if not converted:
        raise ValueError("input JSON contains no predictions")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(converted, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"Converted {len(converted)} captions: {args.output_json}")


if __name__ == "__main__":
    main()
