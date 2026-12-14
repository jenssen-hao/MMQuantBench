#!/usr/bin/env python3
"""Generate the reusable calibration artifacts for MBQ, QIG, and MASQuant."""

from __future__ import annotations

import argparse
import json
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
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MBQ/QIG scales or MASQuant scaling factors and parameters."
    )
    parser.add_argument("--method", required=True, choices=tuple(METHOD_DIRS))
    parser.add_argument("--model", required=True, choices=("qwen3_vl", "internvl3_5"))
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--calibration-json", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="MBQ/QIG scale .pt or final MASQuant parameter .pth",
    )
    parser.add_argument("--act-scales", type=Path, help="MASQuant activation scaling-factor .pt")
    parser.add_argument("--python", default=os.environ.get("BENCHMARK_PYTHON", sys.executable))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--a-bits", type=int, default=8)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--qig-group-size", type=int, default=128)
    parser.add_argument("--qig-micro-batch-size", type=int, default=1)
    parser.add_argument(
        "--attention",
        default="flash_attention_2",
        choices=("flash_attention_2", "sdpa", "eager"),
    )
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "calibration")
    parser.add_argument(
        "--force",
        action="store_true",
        help="regenerate MASQuant activation scaling factors instead of reusing them",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path.expanduser().resolve()


def model_args(args: argparse.Namespace) -> str:
    value = f"pretrained={resolve(args.model_path)},device_map=auto"
    if args.model == "qwen3_vl":
        return f"{value},attn_implementation={args.attention}"
    return f"{value},use_flash_attn={args.attention == 'flash_attention_2'}"


def validate(args: argparse.Namespace) -> None:
    if min(args.w_bits, args.a_bits, args.samples, args.epochs) <= 0:
        raise SystemExit("bit widths, samples, and epochs must be positive")
    if args.qig_group_size <= 0 or args.qig_micro_batch_size <= 0:
        raise SystemExit("QIG group and micro-batch sizes must be positive")
    if args.dry_run:
        return
    required = {
        "--model-path": resolve(args.model_path) / "config.json",
        "--calibration-json": resolve(args.calibration_json),
        "--image-root": resolve(args.image_root),
    }
    for option, path in required.items():
        if option == "--image-root":
            exists = path.is_dir()
        else:
            exists = path.is_file()
        if not exists:
            raise SystemExit(f"{option} is missing or invalid: {path}")

    calibration_json = resolve(args.calibration_json)
    try:
        with calibration_json.open("r", encoding="utf-8") as handle:
            records = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read calibration JSON {calibration_json}: {exc}") from exc
    if not isinstance(records, list) or len(records) < args.samples:
        count = len(records) if isinstance(records, list) else "not a list"
        raise SystemExit(
            f"calibration JSON needs at least {args.samples} records; found {count}"
        )

    image_root = resolve(args.image_root)
    missing_images: list[str] = []
    for record in records[: args.samples]:
        if not isinstance(record, dict):
            raise SystemExit("calibration JSON records must be objects")
        images = record.get("image")
        if isinstance(images, str):
            images = [images]
        if not isinstance(images, list) or not images:
            raise SystemExit("each calibration record must contain an image path")
        for image in images:
            if not isinstance(image, str) or not (image_root / image).is_file():
                missing_images.append(str(image))
                if len(missing_images) == 5:
                    break
        if len(missing_images) == 5:
            break
    if missing_images:
        raise SystemExit(
            "calibration images are missing below --image-root; first: "
            + ", ".join(missing_images)
        )


def common_environment(args: argparse.Namespace, workdir: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = args.gpu
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")
    environment.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    python_paths = [str(workdir), str(ROOT / "model-eval")]
    if environment.get("QUANT_SHAPE_PROBE", "0").strip().lower() in {"1", "true", "yes", "on"}:
        python_paths.insert(0, str(ROOT / "scripts/diagnostics"))
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    return environment


def mbq_or_qig_command(args: argparse.Namespace) -> tuple[list[str], Path, dict[str, str]]:
    workdir = METHOD_DIRS[args.method]
    entry = "main_quant.py"
    command = [
        args.python,
        entry,
        "--model",
        args.model,
        "--model_args",
        model_args(args),
        "--calib_data",
        "coco",
        "--data_path",
        str(resolve(args.calibration_json)),
        "--image_folder",
        str(resolve(args.image_root)),
        "--n_samples",
        str(args.samples),
        "--no_calib_shuffle",
        "--method",
        args.method,
        "--run_process",
        "--w_bit",
        str(args.w_bits),
        "--a_bit",
        str(args.a_bits),
        "--reweight",
        "--distort",
        "--loss_mode",
        "mae",
        "--scale_path",
        str(resolve(args.output)),
    ]
    if args.method == "qig":
        command.extend(
            [
                "--w_group",
                str(args.qig_group_size),
                "--micro_batch_size",
                str(args.qig_micro_batch_size),
            ]
        )
    return command, workdir, common_environment(args, workdir)


def masquant_commands(
    args: argparse.Namespace,
) -> tuple[list[list[str]], Path, dict[str, str], Path, Path]:
    workdir = METHOD_DIRS["masquant"]
    model_name = resolve(args.model_path).name
    quant_name = f"W{args.w_bits}A{args.a_bits}"
    if args.act_scales is None:
        act_scales = (
            workdir
            / "act_scales"
            / model_name
            / quant_name
            / f"{model_name}-text-vision-{args.samples}.pt"
        )
    else:
        act_scales = resolve(args.act_scales)
    scales_dir = act_scales.parent
    generated_act_scales = scales_dir / f"{model_name}-text-vision-{args.samples}.pt"
    cache_dir = resolve(args.cache_dir)
    log_dir = resolve(args.output).parent / "logs"

    generate = [
        args.python,
        "generate_act_scale_shift.py",
        "--model",
        str(resolve(args.model_path)),
        "--dataset-type",
        "text-vision",
        "--nsamples",
        str(args.samples),
        "--cache_dir",
        str(cache_dir),
        "--batch_size",
        "1",
        "--scales-output-path",
        str(scales_dir),
        "--attn_implementation",
        args.attention,
    ]
    train = [
        args.python,
        "main.py",
        "--model",
        str(resolve(args.model_path)),
        "--mode",
        "train",
        "--epochs",
        str(args.epochs),
        "--wbits",
        str(args.w_bits),
        "--abits",
        str(args.a_bits),
        "--let",
        "--loss_multi_modal_mae_alpha",
        "--vision_loss_weight",
        "0.5",
        "--dataset-type",
        "text-vision",
        "--nsamples",
        str(args.samples),
        "--cache_dir",
        str(cache_dir),
        "--batch_size",
        "1",
        "--output_dir",
        str(log_dir),
        "--no_output_timestamp",
        "--mas_params_output",
        str(resolve(args.output)),
        "--act-scales",
        str(act_scales),
        "--symmetric",
        "--group_size",
        "0",
        "--attn_implementation",
        args.attention,
    ]
    environment = common_environment(args, workdir)
    environment["inference_mode"] = "split_scales"
    environment["MASQUANT_VISION_JSON"] = str(resolve(args.calibration_json))
    environment["MASQUANT_IMAGE_ROOT"] = str(resolve(args.image_root))
    return [generate, train], workdir, environment, act_scales, generated_act_scales


def print_command(command: list[str], workdir: Path) -> None:
    print(f"workdir: {workdir}")
    print(shlex.join(command))


def main() -> None:
    from run_metadata import run
    args = parse_args()
    validate(args)
    output = resolve(args.output)

    if args.method in {"mbq", "qig"}:
        command, workdir, environment = mbq_or_qig_command(args)
        print_command(command, workdir)
        if args.dry_run:
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        run(command,workdir,environment,output.parent,args)
    else:
        commands, workdir, environment, act_scales, generated_act_scales = masquant_commands(args)
        for command in commands:
            print_command(command, workdir)
        if args.dry_run:
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        act_scales.parent.mkdir(parents=True, exist_ok=True)
        resolve(args.cache_dir).mkdir(parents=True, exist_ok=True)
        if args.force or not act_scales.is_file():
            run(commands[0],workdir,environment,output.parent,args)
            if generated_act_scales != act_scales:
                if not generated_act_scales.is_file():
                    raise SystemExit(
                        "MASQuant scale collection finished without its expected output: "
                        f"{generated_act_scales}"
                    )
                generated_act_scales.replace(act_scales)
        else:
            print(f"Reusing activation scaling factors: {act_scales}")
        if not act_scales.is_file():
            raise SystemExit(f"MASQuant did not create activation scaling factors: {act_scales}")
        run(commands[1],workdir,environment,output.parent,args)

    if not output.is_file() or output.stat().st_size == 0:
        raise SystemExit(f"quantization preparation finished without output: {output}")
    print(f"created: {output}")


if __name__ == "__main__":
    main()
