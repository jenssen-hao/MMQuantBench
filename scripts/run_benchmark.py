#!/usr/bin/env python3
"""Run the model-eval baseline or one of the four quantization methods."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METHOD_DIRS = {
    "mbq": ROOT / "methods" / "MBQ",
    "qig": ROOT / "methods" / "QIG",
    "masquant": ROOT / "methods" / "MASQuant",
    "mquant": ROOT / "methods" / "MQuant",
}
DEFAULT_TASKS = "gqa,textvqa_val,docvqa_val,chartqa,mme,mmbench_en_dev"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified entry point for model-eval, MBQ, QIG, MASQuant, and MQuant."
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=("model-eval", "mbq", "qig", "masquant", "mquant"),
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=("qwen3_vl", "internvl3_5"),
        help="model-eval backend name",
    )
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--tasks", default=DEFAULT_TASKS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--python", default=os.environ.get("BENCHMARK_PYTHON", sys.executable))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--a-bits", type=int, default=8)
    parser.add_argument("--visual-w-bits", type=int, default=16)
    parser.add_argument("--visual-a-bits", type=int, default=16)
    parser.add_argument("--scale-path", type=Path, help="required by MBQ and QIG")
    parser.add_argument("--mas-params", type=Path, help="required by MASQuant")
    parser.add_argument("--vit-calibration-tsv", type=Path)
    parser.add_argument("--vit-checkpoint", type=Path, default=ROOT / "artifacts/gptq_vit_w4a8.pt")
    parser.add_argument("--vit-method", choices=("bf16", "gptq", "smoothquant", "noisyquant", "mquant"), default="bf16")
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--dump-static", type=Path)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--calibration-dataset", default="TextVQA_VAL")
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument("--calib-num", type=int, default=256)
    parser.add_argument("--qig-group-size", type=int, default=128)
    parser.add_argument(
        "--attention",
        default="flash_attention_2",
        choices=("flash_attention_2", "sdpa", "eager"),
    )
    parser.add_argument(
        "--verbosity",
        default="DEBUG",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="DEBUG is the safe default because the vendored evaluators then propagate failures.",
    )
    parser.add_argument(
        "--model-args-extra",
        default="",
        help="comma-separated values appended to --model_args",
    )
    parser.add_argument("--limit", type=float)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def require_artifact(path: Path | None, option: str, dry_run: bool) -> Path:
    if path is None:
        raise SystemExit(f"{option} is required for this method")
    resolved = path.expanduser().resolve()
    if not dry_run and not resolved.is_file():
        raise SystemExit(f"{option} does not exist: {resolved}")
    return resolved


def common_eval_args(args: argparse.Namespace, output_dir: Path) -> list[str]:
    model_args = f"pretrained={args.model_path.expanduser().resolve()},device_map=auto"
    if args.model == "qwen3_vl":
        model_args = f"{model_args},attn_implementation={args.attention}"
    else:
        use_flash_attn = args.attention == "flash_attention_2"
        model_args = f"{model_args},use_flash_attn={use_flash_attn}"
    if args.model_args_extra:
        model_args = f"{model_args},{args.model_args_extra.lstrip(',')}"
    log_suffix = (
        f"{args.model}_bf16"
        if args.method == "model-eval"
        else f"{args.model}_{args.method}_w{args.w_bits}a{args.a_bits}"
    )
    if args.vit_method != "bf16":
        log_suffix += f"_vit_{args.vit_method}_w{args.visual_w_bits}a{args.visual_a_bits}"
    command = [
        "--model",
        args.model,
        "--model_args",
        model_args,
        "--tasks",
        args.tasks,
        "--batch_size",
        "1",
        "--log_samples",
        "--log_samples_suffix",
        log_suffix,
        "--output_path",
        str(output_dir),
        "--verbosity",
        args.verbosity,
    ]
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    return command


def build_command(
    args: argparse.Namespace,
) -> tuple[list[str], Path, dict[str, str]]:
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else ROOT / "outputs" / args.method
    ).expanduser().resolve()
    if not args.dry_run:
        if not args.model_path.expanduser().is_dir():
            raise SystemExit(f"--model-path does not exist: {args.model_path}")
        if not (args.model_path.expanduser() / "config.json").is_file():
            raise SystemExit(f"--model-path has no config.json: {args.model_path}")
        output_dir.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = args.gpu
    environment.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")
    environment.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    environment.setdefault("ACTIVITYNETQA_JUDGE_CACHE", str(output_dir / "judge_cache"))

    if args.method == "model-eval" and args.vit_method == "bf16":
        workdir = ROOT / "model-eval"
        command = [
            args.python,
            "-m",
            "lmms_eval",
            *common_eval_args(args, output_dir),
        ]
        python_paths = [ROOT / "model-eval"]
    elif args.method == "mbq":
        workdir = METHOD_DIRS["mbq"]
        scale_path = require_artifact(args.scale_path, "--scale-path", args.dry_run)
        command = [
            args.python,
            "eval_general.py",
            *common_eval_args(args, output_dir),
            "--method",
            "mbq",
            "--pseudo_quant",
            "--w_bit",
            str(args.w_bits),
            "--a_bit",
            str(args.a_bits),
            "--scale_path",
            str(scale_path),
        ]
        python_paths = [workdir, ROOT / "model-eval"]
    elif args.method == "qig":
        workdir = METHOD_DIRS["qig"]
        scale_path = require_artifact(args.scale_path, "--scale-path", args.dry_run)
        command = [
            args.python,
            "main.py",
            *common_eval_args(args, output_dir),
            "--method",
            "qig",
            "--pseudo_quant",
            "--w_bit",
            str(args.w_bits),
            "--a_bit",
            str(args.a_bits),
            "--w_group",
            str(args.qig_group_size),
            "--scale_path",
            str(scale_path),
        ]
        python_paths = [workdir, ROOT / "model-eval"]
    elif args.method == "masquant":
        workdir = METHOD_DIRS["masquant"]
        mas_params = require_artifact(args.mas_params, "--mas-params", args.dry_run)
        command = [
            args.python,
            "eval_general.py",
            *common_eval_args(args, output_dir),
            "--method",
            "masquant",
            "--resume",
            str(mas_params),
            "--w_bit",
            str(args.w_bits),
            "--a_bit",
            str(args.a_bits),
            "--symmetric",
            "--group_size",
            "0",
            "--inference_mode",
            "split_scales",
        ]
        environment["inference_mode"] = "split_scales"
        python_paths = [workdir, ROOT / "model-eval"]
    else:
        workdir = METHOD_DIRS["mquant"]
        command = [
            args.python,
            "evaluate_components.py",
            "--vit-method", args.vit_method,
            "--llm-method", "mquant" if args.method == "mquant" else "bf16",
            "--vit-samples", str(args.calibration_samples),
            *common_eval_args(args, output_dir),
            "--method",
            "mquant",
            "--quant",
            "--quant_llm",
            "--rotate",
            "--rotate_llm",
            "--no_fuse_visual_clip",
            "--no_fuse_visual_cross_attn",
            "--llm_w_bits",
            str(args.w_bits),
            "--llm_a_bits",
            str(args.a_bits),
            "--visual_w_bits",
            str(args.visual_w_bits),
            "--visual_a_bits",
            str(args.visual_a_bits),
            "--llm_w_clip",
            "--act_order",
            "--online_llm_hadamard",
            "--llm_static",
            "--dataset_name",
            args.calibration_dataset,
            "--nsamples",
            str(args.calibration_samples),
            "--calib_num",
            str(args.calib_num),
        ]
        python_paths = [
            workdir,
            workdir / "third" / "VLMEvalKit",
            ROOT / "model-eval",
        ]

    if args.method in ("mbq", "qig") and args.vit_method != "bf16":
        if args.vit_method != "gptq" or (args.w_bits,args.a_bits,args.visual_w_bits,args.visual_a_bits) != (4,8,4,8):
            raise SystemExit("MBQ/QIG components support GPTQ ViT W4A8 + LLM W4A8")
        if not args.vit_calibration_tsv:
            raise SystemExit("--vit-calibration-tsv is required")
        command = [args.python, str(ROOT / "methods/vision_joint/eval_joint.py"),
                   "--llm-method",args.method,"--vit-mode","gptq",
                   "--vit-calib-tsv",str(args.vit_calibration_tsv.resolve()),
                   "--vit-checkpoint",str(args.vit_checkpoint.resolve()),
                   "--vit-calib-num",str(args.calibration_samples),
                   "--model-path",str(args.model_path.resolve()), *common_eval_args(args,output_dir),
                   "--method","mbq","--pseudo_quant","--w_bit","4","--a_bit","8",
                   "--scale_path",str(scale_path)]
        if args.method == "qig":
            command.extend(["--w_group",str(args.qig_group_size)])
        python_paths += [ROOT / "methods/MQuant", ROOT / "methods/MQuant/third/VLMEvalKit"]

    if args.method in ("model-eval", "mquant") and (args.method == "mquant" or args.vit_method != "bf16"):
        if args.method == "model-eval":
            for flag in ("--quant_llm","--rotate_llm","--online_llm_hadamard","--llm_static"):
                command.remove(flag)
            for flag in ("--llm_w_bits","--llm_a_bits"):
                command[command.index(flag)+1] = "16"
        if args.vit_method == "mquant":
            command.remove("--no_fuse_visual_clip")
            command.extend(["--quant_visual_clip","--rotate_visual_clip","--online_visual_hadamard","--visual_static","--visual_w_clip"])
        if args.calibration_json:
            if not args.image_root:
                raise SystemExit("--image-root is required with --calibration-json")
            command.extend(["--calibration_json",str(args.calibration_json.resolve()),"--calibration_image_root",str(args.image_root.resolve())])
        if args.dump_static:
            command.extend(["--dump_mquant_static",str(args.dump_static.resolve())])
        if args.calibrate_only:
            command.append("--mquant_calibrate_only")

    if environment.get("QUANT_SHAPE_PROBE", "0").strip().lower() in {"1", "true", "yes", "on"}:
        python_paths.insert(0, ROOT / "scripts/diagnostics")

    existing_pythonpath = environment.get("PYTHONPATH")
    path_values = [str(path) for path in python_paths]
    if existing_pythonpath:
        path_values.append(existing_pythonpath)
    environment["PYTHONPATH"] = os.pathsep.join(path_values)
    return command, workdir, environment


def main() -> None:
    args = parse_args()
    if args.w_bits <= 0 or args.a_bits <= 0:
        raise SystemExit("bit widths must be positive")
    if args.visual_w_bits <= 0 or args.visual_a_bits <= 0:
        raise SystemExit("visual bit widths must be positive")
    if args.calibration_samples <= 0 or args.calib_num <= 0:
        raise SystemExit("calibration sample counts must be positive")
    if args.vit_method != "bf16" and args.model != "qwen3_vl":
        raise SystemExit("--vit-method currently supports qwen3_vl")
    if args.vit_method != "bf16" and args.method in ("masquant",):
        raise SystemExit("MASQuant component combinations are not configured")
    if args.vit_method != "bf16" and min(args.visual_w_bits,args.visual_a_bits) >= 16:
        raise SystemExit("Set --visual-w-bits and --visual-a-bits for ViT quantization")
    if args.vit_method == "bf16" and (args.visual_w_bits,args.visual_a_bits) != (16,16):
        raise SystemExit("Select --vit-method when setting visual bits")
    command, workdir, environment = build_command(args)
    print(f"workdir: {workdir}")
    print(f"CUDA_VISIBLE_DEVICES={environment['CUDA_VISIBLE_DEVICES']}")
    print(shlex.join(command))
    if not args.dry_run:
        from run_metadata import run
        run(command, workdir, environment, args.output_dir or ROOT / "outputs" / args.method, args)


if __name__ == "__main__":
    main()
