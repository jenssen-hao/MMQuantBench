"""Ordered image-text calibration records shared with MBQ/QIG."""

import json
from pathlib import Path

import pandas as pd


class CocoCalibrationDataset:
    def __init__(self, json_path, image_root):
        self.json_path = Path(json_path).expanduser().resolve()
        self.image_root = Path(image_root).expanduser().resolve()
        with self.json_path.open(encoding="utf-8") as handle:
            records = json.load(handle)
        if not isinstance(records, list) or not records:
            raise ValueError("Calibration JSON must contain a nonempty list")

        validated = []
        seen_ids = set()
        for position, record in enumerate(records):
            sample_id = str(record["id"])
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate calibration ID: {sample_id}")
            seen_ids.add(sample_id)

            image = Path(record["image"])
            image_path = (self.image_root / image).resolve()
            if image.is_absolute() or not image_path.is_relative_to(self.image_root):
                raise ValueError(f"Image path escapes calibration root: {image}")
            if not image_path.is_file():
                raise FileNotFoundError(f"Calibration image missing: {image_path}")

            conversations = record["conversations"]
            if not conversations or conversations[0]["from"] != "human":
                raise ValueError(f"Calibration record {position} has no human prompt")
            prompt = conversations[0]["value"]
            if prompt.count("<image>") != 1:
                raise ValueError(f"Calibration record {position} needs one <image> marker")
            validated.append({"id": sample_id, "image_path": str(image_path), "prompt": prompt})

        self.data = pd.DataFrame(validated)

    def build_prompt(self, line):
        before, after = line["prompt"].split("<image>")
        message = []
        if before:
            message.append({"type": "text", "value": before})
        message.append({"type": "image", "value": line["image_path"]})
        if after:
            message.append({"type": "text", "value": after})
        return message
