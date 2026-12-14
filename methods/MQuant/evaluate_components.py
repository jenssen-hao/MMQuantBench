#!/usr/bin/env python3
"""Track 3 Qwen3-VL component combinations, using the shared evaluator."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--vit-method", choices=("bf16","gptq","noisyquant","smoothquant","mquant"), required=True)
    parser.add_argument("--llm-method", choices=("bf16","mquant"), required=True)
    parser.add_argument("--vit-samples", type=int, default=128)
    opts, remaining = parser.parse_known_args()
    import eval_general as base
    sys.argv = [sys.argv[0], *remaining]
    args = base.parse_eval_args()
    if args.model != "qwen3_vl":
        raise ValueError("Component experiments use --model qwen3_vl")
    if not args.output_path or opts.vit_samples < 1:
        raise ValueError("output_path and positive vit-samples are required")
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    native = base.apply_mquant

    def apply_components(lm, args):
        metadata = {"vit_method":opts.vit_method,"llm_method":opts.llm_method,
                    "vit_weight_bits":args.visual_w_bits,"vit_activation_bits":args.visual_a_bits,
                    "order":["vision","llm"]}
        if opts.vit_method in ("gptq","noisyquant","smoothquant"):
            dataset = base._build_calibration_dataset(args)
            n = len(dataset.data)
            if opts.vit_samples > n:
                raise ValueError("ViT sample count exceeds dataset")
            from calibration import select_indices
            indices = select_indices(n,opts.vit_samples)
            wrapper = base._MQuantQwen3VLAdapter(lm, max_new_tokens=1)
            wrapper.set_dump_image(getattr(dataset,"dump_image",None))
            def runners():
                for index in indices:
                    def run(index=index):
                        wrapper.generate(message=dataset.build_prompt(dataset.data.iloc[index]), dataset=args.dataset_name)
                    yield run
            vision = wrapper.model.visual
            if opts.vit_method == "gptq":
                from vision_quant.gptq.qwen3vl import apply_qwen3vl_vision_gptq
                summary = apply_qwen3vl_vision_gptq(vision, runners(), opts.vit_samples,
                    weight_bits=args.visual_w_bits, activation_bits=args.visual_a_bits,
                    percdamp=.01, groupsize=-1, act_order=True, symmetric=True)
            elif opts.vit_method == "smoothquant":
                from vision_quant.smoothquant import collect_qwen3vl_vision_scales, apply_qwen3vl_vision_smoothquant, save_scale_artifact
                artifact = collect_qwen3vl_vision_scales(vision, runners(), opts.vit_samples)
                save_scale_artifact(artifact, str(output / "vit_scales.pt"))
                summary = apply_qwen3vl_vision_smoothquant(vision, artifact,
                    weight_bits=args.visual_w_bits, activation_bits=args.visual_a_bits, alpha=.5)
            else:
                from vision_quant.noisyquant import collect_qwen3vl_vision_noisyquant, apply_qwen3vl_vision_noisyquant, save_noisyquant_artifact
                artifact = collect_qwen3vl_vision_noisyquant(vision, runners(), opts.vit_samples,
                    weight_bits=args.visual_w_bits, activation_bits=args.visual_a_bits, seed=42)
                save_noisyquant_artifact(artifact, str(output / "vit_noisyquant.pt"))
                summary = apply_qwen3vl_vision_noisyquant(vision, artifact,
                    weight_bits=args.visual_w_bits, activation_bits=args.visual_a_bits)
            metadata["vision"] = asdict(summary)
            column = "index" if "index" in dataset.data else "id"
            metadata["vision_samples"] = [{"row":i,"id":str(dataset.data.iloc[i][column])} for i in indices]
            # The generic visual adapters own these linears; MQuant owns the LLM.
            args.visual_w_bits = args.visual_a_bits = 16
        if opts.llm_method == "mquant" or opts.vit_method == "mquant":
            native(lm,args)
        (output / "component_manifest.json").write_text(json.dumps(metadata, indent=2, default=str)+"\n")
    base.apply_mquant = apply_components
    base.cli_evaluate(args)

if __name__ == "__main__":
    main()
