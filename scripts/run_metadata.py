"""Record a run's command, artifacts and exit status."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone


def run(command, cwd, env, output, options):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, value in vars(options).items():
        if isinstance(value, Path) and value.is_file():
            artifacts[name] = {"path":str(value.resolve()),"sha256":hashlib.sha256(value.read_bytes()).hexdigest()}
    model_path = getattr(options,"model_path",None)
    if model_path is not None and (model_path / "config.json").is_file():
        config_path=model_path / "config.json"
        artifacts["model_config"]={"path":str(config_path.resolve()),"sha256":hashlib.sha256(config_path.read_bytes()).hexdigest()}
    if model_path is not None:
        revision_file = model_path / ".cache/huggingface/download/config.json.metadata"
        if revision_file.is_file():
            artifacts["model_revision"] = {"commit":revision_file.read_text().splitlines()[0]}
    source_manifest = Path(__file__).resolve().parents[1] / "configs/code_manifest.json"
    artifacts["source_manifest"]={"sha256":hashlib.sha256(source_manifest.read_bytes()).hexdigest()}
    packages = {}
    for name in ("torch","transformers","accelerate","lmms_eval"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    config = env.get("MMQUANT_EXPERIMENT_CONFIG")
    if config:
        path = Path(config)
        artifacts["experiment_config"]={"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    metadata = {"command":command,"cwd":str(cwd),"options":vars(options),
                "packages":packages,"artifacts":artifacts,
                "cuda_visible_devices":env.get("CUDA_VISIBLE_DEVICES"),
                "started_at":datetime.now(timezone.utc).isoformat(),"status":"running"}
    target = output / ("run_metadata_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    def save():
        target.write_text(json.dumps(metadata, indent=2, default=str)+"\n")
    save()
    try:
        probe = """import importlib.metadata as m
import json
packages = {}
for name in ("torch", "transformers", "accelerate", "lmms_eval"):
    try:
        packages[name] = m.version(name)
    except m.PackageNotFoundError:
        pass
print(json.dumps(packages))
"""
        metadata["packages"] = json.loads(subprocess.check_output([command[0],"-c",probe],env=env,text=True))
        save()
        subprocess.run(command, cwd=cwd, env=env, check=True)
    except BaseException as exc:
        metadata.update(status="failed",error=type(exc).__name__)
        raise
    else:
        metadata["status"] = "complete"
    finally:
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        save()
