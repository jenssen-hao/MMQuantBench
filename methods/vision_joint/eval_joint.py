#!/usr/bin/env python3
"""Evaluate GPTQ ViT + native MBQ/QIG LLM, without modifying either project."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def parse_joint_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--llm-method', choices=['mbq', 'qig'], required=True)
    parser.add_argument('--vit-mode', choices=['gptq', 'bf16'], default='gptq')
    parser.add_argument('--vit-calib-num', type=int, default=128)
    parser.add_argument('--vit-calib-tsv', required=True)
    parser.add_argument('--vit-checkpoint', default=str(HERE/'artifacts/gptq_vit_w4a8_cal128.pt'))
    parser.add_argument('--model-path', required=True)
    return parser.parse_known_args(argv)


def main():
    opts, remaining = parse_joint_args()
    backend = ROOT / 'methods' / ('MBQ' if opts.llm_method == 'mbq' else 'QIG')
    # Each subprocess imports exactly one of the two packages named qmllm.
    sys.path[:0] = [str(HERE), str(backend), str(ROOT/'model-eval'), str(ROOT/'methods/MQuant')]
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import numpy as np
    import torch
    random.seed(0)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    from joint_quant import (preserved_vision_fingerprints, quantize_or_load_vision,
                             sha256, write_json)

    spec = importlib.util.spec_from_file_location('track3_base_eval', ROOT/'methods/MBQ/eval_general.py')
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    sys.argv = [sys.argv[0], *remaining]
    args = base.parse_eval_args()
    if args.model != 'qwen3_vl' or not args.output_path:
        raise ValueError('Use --model qwen3_vl and --output_path')
    model_args = base.simple_parse_args_string(args.model_args)
    if Path(model_args['pretrained']).resolve() != Path(opts.model_path).resolve():
        raise ValueError('--model-path and model_args pretrained must agree')
    if args.w_bit != 4 or args.a_bit != 8 or not args.pseudo_quant:
        raise ValueError('This experiment requires --pseudo_quant --w_bit 4 --a_bit 8')
    args.method = 'mbq'  # Dispatch hook below selects the actual native method.
    args.track3_llm_method = opts.llm_method
    args.track3_vit_mode = opts.vit_mode
    args.track3_calibration_recipe = 'shared_GPTQ_ViT_plus_fixed_native_LLM_scales'
    args.track3_options = vars(opts)
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    native = importlib.import_module(f'qmllm.methods.{opts.llm_method}.entry')
    native_entry = getattr(native, f'{opts.llm_method}_entry')
    original_create = base.get_model
    holder = {}

    # Keep the existing evaluator's single-model loading path intact.
    def get_model(name):
        cls = original_create(name)
        class Factory:
            @staticmethod
            def create_from_arg_string(*a, **kw):
                lm = cls.create_from_arg_string(*a, **kw)
                holder['lm'] = lm
                return lm
        return Factory
    base.get_model = get_model

    def apply_joint(process_model, **kwargs):
        started = time.time()
        lm = holder['lm']
        before = preserved_vision_fingerprints(lm.model)
        metadata = {'llm_method': opts.llm_method, 'llm_w_bits': 4, 'llm_a_bits': 8,
                    'llm_scale_path': str(Path(args.scale_path).resolve()),
                    'llm_scale_sha256': sha256(args.scale_path),
                    'llm_recalibrated': False,
                    'recipe': args.track3_calibration_recipe,
                    'model_args': model_args, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                    'torch': torch.__version__, 'backend_root': str(backend),
                    'native_source_sha256': {
                        str(p.relative_to(ROOT)): sha256(p) for p in [
                            ROOT/'methods/MBQ/eval_general.py', Path(native.__file__),
                            backend/'qmllm'/ 'methods'/opts.llm_method/'quantize/pre_quant.py',
                            backend/'qmllm/quantization/qlinear.py',
                            backend/'qmllm/quantization/quant_funcs.py']},
                    'source_sha256': {str(p.relative_to(ROOT)): sha256(p)
                                      for p in [HERE/'eval_joint.py', HERE/'joint_quant.py',
                                                *sorted((ROOT/'methods/MQuant/vision_quant/gptq').glob('*.py'))]}}
        metadata['vision'] = quantize_or_load_vision(lm, opts) if opts.vit_mode == 'gptq' else {'mode': 'bf16'}
        # Native MBQ/QIG only quantize decoder blocks; cached scales remain fixed.
        if opts.llm_method == 'qig':
            kwargs['run_qig_process'] = kwargs.pop('run_mbq_process')
        result = native_entry(process_model, **kwargs)
        count = sum(type(m).__name__ == 'WALinear' for m in lm.model.language_model.modules())
        if count != 252:
            raise RuntimeError(f'Expected 252 W4A8 decoder linears, got {count}')
        after = preserved_vision_fingerprints(lm.model)
        if before != after:
            raise RuntimeError('Patch embedding/merger changed unexpectedly')
        metadata.update(llm_quantized_linears=count, preserved_vision_fingerprints=after,
                        quantization_seconds=time.time()-started)
        write_json(output/'quantization_manifest.json', metadata)
        # The MBQ label is only needed to enter the base loader's dispatch branch.
        # Export the real method in evaluator JSONs after that branch is entered.
        args.method = opts.llm_method
        print('TRACK3_QUANTIZATION_VERIFIED', json.dumps({
            'llm_method': opts.llm_method, 'llm_linears': count,
            'vit_linears': metadata['vision'].get('quantized_linears', 0),
            'patch_and_mergers_preserved': True}), flush=True)
        return result
    base.mbq_entry = apply_joint
    raise SystemExit(base.cli_evaluate(args))


if __name__ == '__main__':
    main()
