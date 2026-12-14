import hashlib
import json
import os
from pathlib import Path

import torch


CACHE_META_VERSION = 1


def _json_dumps(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _file_signature(path, content_hash=False):
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}

    stat = path.stat()
    signature = {
        "path": str(path.resolve()),
        "exists": True,
        "size": stat.st_size,
    }
    if content_hash:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        signature["sha256"] = digest.hexdigest()
    else:
        signature["mtime_ns"] = stat.st_mtime_ns
    return signature


def _object_signature(obj):
    if obj is None:
        return None
    return {
        "class": f"{obj.__class__.__module__}.{obj.__class__.__name__}",
        "name_or_path": getattr(obj, "name_or_path", None) or getattr(obj, "_name_or_path", None),
    }


def _processor_signature(processor):
    if processor is None:
        return None
    return {
        "processor": _object_signature(processor),
        "tokenizer": _object_signature(getattr(processor, "tokenizer", None)),
        "image_processor": _object_signature(getattr(processor, "image_processor", None)),
        "feature_extractor": _object_signature(getattr(processor, "feature_extractor", None)),
    }


def _package_versions():
    versions = {}
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except Exception:
        versions["transformers"] = None
    try:
        import datasets

        versions["datasets"] = datasets.__version__
    except Exception:
        versions["datasets"] = None
    return versions


def _dataset_source_signature(dataset_type):
    repo_root = Path(__file__).resolve().parent
    dataset_json = None
    image_root = None

    if dataset_type in {"vision-only", "text-vision"}:
        dataset_json = os.environ.get(
            "MASQUANT_VISION_JSON",
            str(repo_root / "dataset" / "sharegpt4v_instruct_gpt4-vision_cap100k_filtered_coco_image.json"),
        )
        image_root = os.environ.get("MASQUANT_IMAGE_ROOT", "/path/to/calibration-data")
    elif dataset_type == "audio-only":
        dataset_json = os.environ.get(
            "MASQUANT_AUDIO_JSON", "/path/to/audio-dataset.jsonl"
        )
        image_root = os.environ.get(
            "MASQUANT_AUDIO_ROOT", "/path/to/audio-data"
        )
    elif dataset_type == "text-audio":
        dataset_json = os.environ.get(
            "MASQUANT_AUDIO_JSON", "/path/to/audio-dataset.jsonl"
        )
        image_root = os.environ.get(
            "MASQUANT_AUDIO_ROOT", "/path/to/audio-data"
        )
    elif dataset_type == "text-audio-vision":
        dataset_json = str(repo_root / "data" / "jsonls" / "omnibench.jsonl")
    elif dataset_type == "mas_mix_dataset":
        dataset_json = str(repo_root / "data" / "jsonls" / "mas_mix_dataset.jsonl")

    return {
        "dataset_type": dataset_type,
        "dataset_json": _file_signature(dataset_json),
        "image_root": str(Path(image_root).resolve()) if image_root and not str(image_root).startswith(("http://", "https://", "file://")) else image_root,
        "masquant_vision_json_env": os.environ.get("MASQUANT_VISION_JSON"),
        "masquant_image_root_env": os.environ.get("MASQUANT_IMAGE_ROOT"),
    }


def build_dataloader_cache_metadata(args, processor=None, seqlen=None):
    repo_root = Path(__file__).resolve().parent
    model_path = Path(getattr(args, "model", "") or "")
    model_config = model_path / "config.json" if model_path.exists() else None

    payload = {
        "args": {
            "model": getattr(args, "model", None),
            "net": getattr(args, "net", None),
            "model_family": getattr(args, "model_family", None),
            "calib_dataset": getattr(args, "calib_dataset", None),
            "dataset_type": getattr(args, "dataset_type", None),
            "nsamples": getattr(args, "nsamples", None),
            "batch_size": getattr(args, "batch_size", None),
            "seed": getattr(args, "seed", None),
            "seqlen": seqlen,
        },
        "dataset_source": _dataset_source_signature(getattr(args, "dataset_type", None)),
        "processor": _processor_signature(processor),
        "source_files": {
            "custom_dataset.py": _file_signature(repo_root / "custom_dataset.py", content_hash=True),
            "datautils.py": _file_signature(repo_root / "datautils.py", content_hash=True),
            "model_config": _file_signature(model_config, content_hash=True),
        },
        "package_versions": _package_versions(),
    }
    fingerprint = hashlib.sha256(_json_dumps(payload).encode("utf-8")).hexdigest()
    return {
        "version": CACHE_META_VERSION,
        "fingerprint": fingerprint,
        "payload": payload,
    }


def _meta_path(cache_path):
    return Path(str(cache_path) + ".meta.json")


def _write_cache_metadata(cache_path, metadata):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with _meta_path(cache_path).open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, sort_keys=True, indent=2)


def dataloader_cache_path(base_cache_path, metadata, hash_len=10):
    base_cache_path = Path(base_cache_path)
    suffix = base_cache_path.suffix or ".cache"
    fingerprint = metadata["fingerprint"][:hash_len]
    return base_cache_path.with_name(f"{base_cache_path.stem}_{fingerprint}{suffix}")


def _changed_paths(old, new, prefix=""):
    if type(old) is not type(new):
        return [prefix or "<root>"]
    if isinstance(old, dict):
        paths = []
        for key in sorted(set(old) | set(new)):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            if key not in old or key not in new:
                paths.append(child_prefix)
            else:
                paths.extend(_changed_paths(old[key], new[key], child_prefix))
        return paths
    if isinstance(old, list):
        if len(old) != len(new):
            return [prefix or "<root>"]
        paths = []
        for index, (old_item, new_item) in enumerate(zip(old, new)):
            child_prefix = f"{prefix}[{index}]"
            paths.extend(_changed_paths(old_item, new_item, child_prefix))
        return paths
    return [] if old == new else [prefix or "<root>"]


def _load_dataloader_cache_file(cache_path, expected_metadata, allow_missing_metadata=False):
    cache_path = Path(cache_path)
    meta_path = _meta_path(cache_path)
    if not cache_path.exists():
        return False, None
    if not meta_path.exists():
        if allow_missing_metadata:
            try:
                dataloader = torch.load(cache_path, weights_only=False)
            except Exception as exc:
                print(f"legacy cache load failed, rebuild calibration cache: {cache_path} ({exc})")
                return True, None
            print(f"load legacy calibration cache without metadata from {cache_path}")
            return True, dataloader
        print(f"cache metadata missing, rebuild calibration cache: {cache_path}")
        return True, None

    try:
        with meta_path.open("r", encoding="utf-8") as handle:
            cached_metadata = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cache metadata invalid, rebuild calibration cache: {cache_path} ({exc})")
        return True, None

    if cached_metadata.get("fingerprint") != expected_metadata.get("fingerprint"):
        print(f"cache metadata changed, rebuild calibration cache: {cache_path}")
        changed = _changed_paths(cached_metadata.get("payload", {}), expected_metadata.get("payload", {}))
        if changed:
            print(f"changed cache metadata fields: {', '.join(changed[:8])}")
        return True, None

    try:
        dataloader = torch.load(cache_path, weights_only=False)
    except Exception as exc:
        print(f"cache load failed, rebuild calibration cache: {cache_path} ({exc})")
        return True, None

    print(f"load calibration from {cache_path}")
    return True, dataloader


def load_dataloader_cache(cache_path, expected_metadata, legacy_cache_path=None):
    found, dataloader = _load_dataloader_cache_file(cache_path, expected_metadata)
    if dataloader is not None or found:
        return dataloader

    if legacy_cache_path is None or Path(legacy_cache_path) == Path(cache_path):
        return None

    found, dataloader = _load_dataloader_cache_file(
        legacy_cache_path,
        expected_metadata,
        allow_missing_metadata=True,
    )
    if dataloader is not None:
        _write_cache_metadata(legacy_cache_path, expected_metadata)
        save_dataloader_cache(cache_path, dataloader, expected_metadata)
        return dataloader
    return None


def save_dataloader_cache(cache_path, dataloader, metadata):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataloader, cache_path)
    _write_cache_metadata(cache_path, metadata)
