#!/usr/bin/env python3
"""Prepare and benchmark the six Qwen3-VL-8B W8A8 deployment paths."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def preparation(a):
    ckpt, calib = a.checkpoint_dir, a.calibration_dir
    commands = []
    for method, scale in (("mbq",a.mbq_scale),("qig",a.qig_scale)):
        if scale is None:
            raise ValueError(f"--{method}-scale is required for prepare")
        commands.append([a.python,"-m","deployment.e2e.prepare_checkpoint",
            "--model",str(a.model),"--method",method,"--scale-path",str(scale),
            "--output",str(ckpt/f"qwen3vl8b_{method}_cutlass_affine_w8a8_v3.pt")])
    if a.mas_params is None or a.mas_act_scales is None or a.image_root is None:
        raise ValueError("--mas-params, --mas-act-scales and --image-root are required for prepare")
    common = ["--model",str(a.model),"--mas-parameters",str(a.mas_params),"--mas-activation-scales",str(a.mas_act_scales)]
    commands.append([a.python,"-m","deployment.e2e.export_masquant_split_checkpoint",*common,
        "--output",str(ckpt/"qwen3vl8b_masquant_split_w8a8_v1.pt")])
    commands.append([a.python,"-m","deployment.e2e.calibrate_masquant_cmc",
        "--model",str(a.model),"--parameters",str(a.mas_params),"--activation-scales",str(a.mas_act_scales),
        "--vision-json",str(ROOT/"configs/masquant_coco_128.json"),"--image-root",str(a.image_root),
        "--samples","128","--seed","2","--rank","0.05","--quant-cmc","0",
        "--white-output",str(calib/"cmc_white.pt"),"--adapter-output",str(calib/"cmc_adapters.pt"),
        "--metadata-output",str(calib/"cmc.json"),"--execute"])
    commands.append([a.python,"-m","deployment.e2e.pack_calibrated_checkpoint",
        "--action","masquant-cmc",*common,"--cmc-adapters",str(calib/"cmc_adapters.pt"),
        "--cmc-white-matrix",str(calib/"cmc_white.pt"),"--output",str(ckpt/"qwen3vl8b_masquant_cmc_w8a8_v1.pt")])
    static = a.mquant_static or calib/"model_static.pt"
    if a.mquant_static is None:
        commands.append([a.python,str(ROOT/"scripts/run_benchmark.py"),
            "--method","mquant","--model","qwen3_vl","--model-path",str(a.model),
            "--w-bits","8","--a-bits","8","--calibration-samples","128","--calib-num","256",
            "--attention","sdpa","--gpu","0","--calibrate-only","--dump-static",str(static),
            "--output-dir",str(calib/"mquant")])
    reference = calib/"mquant_reference.pt"
    commands.append([a.python,"-m","deployment.e2e.pack_calibrated_checkpoint",
        "--action","mquant","--model",str(a.model),"--mquant-static-model",str(static),"--output",str(reference)])
    commands.append([a.python,"-m","deployment.e2e.export_mquant_signed_gptq",
        "--model",str(a.model),"--static-model",str(static),"--reference-checkpoint",str(reference),
        "--capture-dir",str(calib/"signed_capture"),"--output",str(ckpt/"qwen3vl8b_mquant_signed_gptq_w8a8_v2.pt")])
    return commands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("prepare","run"),required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--image-root", type=Path)
    p.add_argument("--checkpoint-dir",type=Path,default=ROOT/"artifacts/e2e/checkpoints")
    p.add_argument("--calibration-dir",type=Path,default=ROOT/"artifacts/e2e/calibration")
    p.add_argument("--mbq-scale",type=Path)
    p.add_argument("--qig-scale",type=Path)
    p.add_argument("--mas-params",type=Path)
    p.add_argument("--mas-act-scales",type=Path)
    p.add_argument("--mquant-static",type=Path)
    p.add_argument("--python",default=sys.executable)
    p.add_argument("--samples",type=int,choices=(1,8),default=8)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--output-dir",type=Path,default=ROOT/"outputs/e2e")
    p.add_argument("--smoke-test",action="store_true",
                   help="validate all six paths sequentially, one model per process")
    p.add_argument("--gpu",type=int,help="physical GPU index for --smoke-test (default: 0)")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,value.expanduser().resolve())
    if a.repeats < 1:p.error("repeats must be positive")
    if a.stage == "run" and a.image_root is None:p.error("--image-root is required for run")
    if a.smoke_test and a.stage != "run":p.error("--smoke-test requires --stage run")
    if a.gpu is not None and (not a.smoke_test or a.gpu < 0):
        p.error("--gpu requires --smoke-test and a nonnegative physical GPU index")
    env=os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES",None)
    env.update(MMQUANT_MODEL_PATH=str(a.model),MMQUANT_CHECKPOINT_DIR=str(a.checkpoint_dir))
    if a.image_root:env["MMQUANT_DATA_ROOT"]=str(a.image_root)
    for method in ("mbq", "qig"):
        scale = getattr(a, f"{method}_scale")
        if scale is not None:env[f"MMQUANT_{method.upper()}_SCALE"]=str(scale)
    paths=[str(ROOT),str(ROOT/"model-eval"),str(ROOT/"methods/MQuant"),str(ROOT/"methods/MQuant/third/VLMEvalKit")]
    if env.get("QUANT_SHAPE_PROBE", "0").strip().lower() in {"1", "true", "yes", "on"}:
        paths.insert(0, str(ROOT / "scripts/diagnostics"))
    if env.get("PYTHONPATH"):paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"]=os.pathsep.join(paths)
    module = "deployment.e2e.smoke_signed_unified" if a.smoke_test else "deployment.e2e.benchmark_signed_unified"
    commands=preparation(a) if a.stage=="prepare" else [[a.python,"-m",module,
        "--samples",str(a.samples),"--repeats",str(a.repeats),"--output-dir",str(a.output_dir)]]
    if a.smoke_test:commands[0].extend(["--gpu",str(a.gpu if a.gpu is not None else 0)])
    if not a.dry_run and a.stage=="prepare":
        a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
        a.calibration_dir.mkdir(parents=True,exist_ok=True)
    for command in commands:
        print(shlex.join(command),flush=True)
        if not a.dry_run:subprocess.run(command,cwd=ROOT,env=env,check=True)

if __name__=="__main__":
    main()
