#!/usr/bin/env python
"""Step-by-step smoke test for the Qwen3-VL MQuant pipeline.

This script intentionally avoids a full calibration run. It applies the same
major transformations used by calib_mquant_qwen3vl_llm_static.sh and generates a
short answer after each stable checkpoint so we can localize the first broken
stage.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third" / "VLMEvalKit"))

from eval_general import (  # noqa: E402
    _MQuantQwen3VLAdapter,
    _configure_activation_quantizers,
    _setup_online_llm_hadamard,
    get_model,
)
from fake_quant import gptq, quant_utils  # noqa: E402
from fake_quant import utils as mquant_utils  # noqa: E402
from fake_quant.qwen3vl_rotation import (  # noqa: E402
    fuse_qwen3vl_layer_norms,
    patch_qwen3_for_mquant_compat,
    rotate_qwen3vl_model,
)


class _Rows:
    def __init__(self, rows):
        self._rows = rows
        self.iloc = self

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, idx):
        return self._rows[idx]


class SmokeDataset:
    def __init__(self, image_path: str, prompt: str, count: int):
        self.data = _Rows(
            [{"image": image_path, "prompt": prompt} for _ in range(count)]
        )
        self.dump_image = None

    def build_prompt(self, row):
        return [
            {"type": "image", "value": row["image"]},
            {"type": "text", "value": row["prompt"]},
        ]


def build_mquant_args(cli) -> SimpleNamespace:
    return SimpleNamespace(
        quant=True,
        quant_llm=True,
        quant_visual_clip=False,
        quant_cross_attention=False,
        rotate=True,
        rotate_llm=True,
        rotate_visual_clip=False,
        rotate_visual_cross_attn=False,
        rotate_mode=cli.rotate_mode,
        visual_a_bits=16,
        llm_a_bits=cli.llm_a_bits,
        a_groupsize=-1,
        a_asym=False,
        a_clip_ratio=1.0,
        visual_w_bits=16,
        llm_w_bits=cli.llm_w_bits,
        w_groupsize=-1,
        w_asym=False,
        visual_w_rtn=False,
        llm_w_rtn=cli.weight_method == "rtn",
        visual_w_clip=False,
        llm_w_clip=True,
        percdamp=0.01,
        act_order=True,
        int8_down_proj=False,
        act_per_tensor=False,
        nsamples=cli.nsamples,
        skip_names=[],
        no_fuse_visual_clip=True,
        no_fuse_visual_cross_attn=True,
        no_fuse_llm=False,
        not_fuse_layer_norms=False,
        llm_static=False,
        visual_static=False,
        calib_num=cli.calib_num,
        calib_mode="v2",
        dataset_name="MQUANT_STEP_SMOKE",
        debug_llm_layer_limit=cli.llm_layer_limit,
        online_visual_hadamard=False,
        online_llm_hadamard=True,
        fp32_had=False,
        visual_split=False,
        llm_split=False,
    )


def build_model_args(cli) -> str:
    model_args = f"pretrained={cli.model_path}"
    if cli.attn_implementation:
        model_args += f",attn_implementation={cli.attn_implementation}"
    return model_args


def response_flags(answer: str, tokenizer, max_new_tokens: int):
    text = answer.strip()
    flags = []
    if not text:
        flags.append("empty")
    if "白癜 shareholder refunds" in text:
        flags.append("known_bad_prefix")
    try:
        token_count = len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        token_count = len(tokenizer.encode(text))
    if token_count >= max_new_tokens:
        flags.append("hit_max_new_tokens")

    if text:
        ascii_printable = sum(1 for ch in text if 32 <= ord(ch) < 127)
        ascii_ratio = ascii_printable / len(text)
        if ascii_ratio < 0.35:
            flags.append("low_ascii_ratio")
    return flags, token_count


@torch.no_grad()
def smoke(stage: str, wrapper, cli, results):
    started = time.time()
    message = [
        {"type": "image", "value": cli.image},
        {"type": "text", "value": cli.prompt},
    ]
    answer = wrapper.generate(message, dataset="MQUANT_STEP_SMOKE")
    tokenizer = getattr(wrapper, "tokenizer", None) or wrapper.processor.tokenizer
    flags, token_count = response_flags(answer, tokenizer, cli.max_new_tokens)
    result = {
        "stage": stage,
        "elapsed_sec": round(time.time() - started, 3),
        "flags": flags,
        "token_count": token_count,
        "answer": answer,
    }
    results.append(result)
    status = "SUSPECT" if flags else "OK"
    print(f"\n[{status}] {stage} ({result['elapsed_sec']}s, tokens={token_count})")
    print(answer)
    if cli.fail_on_suspect and flags:
        raise RuntimeError(f"Suspicious output after {stage}: {', '.join(flags)}")


def maybe_write_results(path: str | None, results):
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote step outputs to {output}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Control-variable smoke test for Qwen3-VL MQuant stages."
    )
    parser.add_argument(
        "--model_path",
        default="/path/to/models/Qwen3-VL-8B-Instruct",
    )
    parser.add_argument(
        "--image",
        default=str(ROOT / "assert" / "images" / "demo.jpeg"),
        help="Image used for every smoke generation. Use a COCO image here if desired.",
    )
    parser.add_argument(
        "--prompt",
        default="Describe this image in one short English sentence.",
    )
    parser.add_argument(
        "--attn_implementation",
        default="flash_attention_2",
        choices=["flash_attention_2", "sdpa", "eager"],
    )
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--llm_w_bits", type=int, default=4)
    parser.add_argument("--llm_a_bits", type=int, default=8)
    parser.add_argument("--rotate_mode", default="hadamard", choices=["hadamard", "random"])
    parser.add_argument("--nsamples", type=int, default=1)
    parser.add_argument("--calib_num", type=int, default=2)
    parser.add_argument(
        "--weight_method",
        choices=["gptq", "rtn"],
        default="gptq",
        help="Mini weight-quant stage method when --run_weight_quant is set.",
    )
    parser.add_argument(
        "--run_weight_quant",
        action="store_true",
        help="Run mini LLM W4 weight quantization after wrapper/hadamard checks.",
    )
    parser.add_argument(
        "--llm_layer_limit",
        type=int,
        default=None,
        help=(
            "Only quantize the first N LLM layers in the smoke GPTQ stage. "
            "Omit or set <=0 for all layers."
        ),
    )
    parser.add_argument(
        "--run_static_calib",
        action="store_true",
        help="Run mini static activation calibration after activation quantizer config.",
    )
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--fail_on_suspect", action="store_true")
    return parser.parse_args()


def main():
    cli = parse_args()
    if not Path(cli.image).exists():
        raise FileNotFoundError(cli.image)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    model_args = build_model_args(cli)
    args = build_mquant_args(cli)
    mquant_utils.seed_everything(42)

    print("Loading Qwen3-VL model...")
    lm = get_model("qwen3_vl").create_from_arg_string(
        model_args, {"batch_size": 1, "device": None}
    )
    wrapper = _MQuantQwen3VLAdapter(lm, max_new_tokens=cli.max_new_tokens)
    wrapper.generate_kwargs["max_new_tokens"] = cli.max_new_tokens

    results = []
    smoke("00_fp_baseline", wrapper, cli, results)

    patch_qwen3_for_mquant_compat(wrapper.model)
    smoke("01_qwen3_compat_patch", wrapper, cli, results)

    fuse_qwen3vl_layer_norms(wrapper, args)
    smoke("02_llm_layernorm_fuse", wrapper, cli, results)

    rotate_qwen3vl_model(wrapper.model, args)
    print(
        "\n[SKIP] 03_llm_rotate_online_pending_hook: rotate has prepared "
        "down_proj weights for online Hadamard, but the runtime hook is not "
        "installed yet. This intermediate state is not expected to generate."
    )

    quant_utils.qwen3vl_add_act_qaunt(wrapper, args)
    _setup_online_llm_hadamard(wrapper, args)
    smoke("04_rotate_wrappers_online_hadamard", wrapper, cli, results)

    dataset_count = max(cli.nsamples, cli.calib_num, 1)
    dataset = SmokeDataset(cli.image, cli.prompt, dataset_count)

    if cli.run_weight_quant:
        started = time.time()
        print(
            f"\nRunning mini {cli.weight_method.upper()} weight quantization "
            f"with nsamples={cli.nsamples}..."
        )
        gptq.qwen3vl_rtn_gptq_fwrd_plus(
            wrapper, dataset, mquant_utils.DEV, args.dataset_name, args
        )
        print(f"Mini weight quantization finished in {time.time() - started:.1f}s")
        smoke(f"05_weight_quant_{cli.weight_method}", wrapper, cli, results)
    else:
        print("\n[SKIP] 05_weight_quant: pass --run_weight_quant to test this stage.")

    _configure_activation_quantizers(wrapper, args)
    smoke("06_activation_quantizer_config", wrapper, cli, results)

    if cli.run_static_calib:
        started = time.time()
        print(f"\nRunning mini static activation calibration with calib_num={cli.calib_num}...")
        static_args = copy.deepcopy(args)
        static_args.llm_static = True
        _configure_activation_quantizers(wrapper, static_args)
        quant_utils.calib_qwen2vl_plus(wrapper, static_args, dataset, static_args.calib_num)
        print(f"Mini static calibration finished in {time.time() - started:.1f}s")
        smoke("07_static_activation_calib", wrapper, cli, results)
    else:
        print("\n[SKIP] 07_static_activation_calib: pass --run_static_calib to test this stage.")

    maybe_write_results(cli.output_json, results)


if __name__ == "__main__":
    main()
