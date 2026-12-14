#!/usr/bin/env python3
"""Launch a checked-in experiment configuration."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--task-set", choices=("image", "caption", "video"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=float)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    if config["entry"] not in ("run_benchmark.py", "prepare_quantization.py"):
        raise ValueError("entry must be a unified benchmark/preparation script")
    command = [sys.executable, str(ROOT/"scripts"/config["entry"])]
    for value in config["args"]:
        for name in re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}",value):
            if name not in os.environ:
                raise ValueError(f"Set environment variable {name}")
        command.append(os.path.expandvars(value))
    if a.task_set:
        if config["entry"] != "run_benchmark.py":
            raise ValueError("task-set applies to evaluation configurations")
        preset=json.loads((ROOT/"configs/tasks.json").read_text())[a.task_set]
        model=command[command.index("--model")+1]
        def replace_option(option,value):
            if option in command:
                command[command.index(option)+1]=value
            else:
                command.extend([option,value])
        replace_option("--tasks",preset["tasks"])
        replace_option("--model-args-extra",preset["model_args_extra"][model])
        if "--output-dir" in command:
            index=command.index("--output-dir")+1
            command[index]=str(Path(command[index])/a.task_set)
    if a.dry_run:
        command.append("--dry-run")
    if a.limit is not None:
        command.extend(["--limit", str(a.limit)])
    print(shlex.join(command),flush=True)
    subprocess.run(command,cwd=ROOT,env={**os.environ,"MMQUANT_EXPERIMENT_CONFIG":str(a.config.resolve())},check=True)

if __name__ == "__main__":
    main()
