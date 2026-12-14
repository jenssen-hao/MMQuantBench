"""ViT checkpoint/calibration support shared by MBQ and QIG experiments."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from vision_quant.gptq.qwen3vl import (
    ActivationQuantLinear, _LINEAR_PATHS, _resolve_child, _replace_child,
    apply_qwen3vl_vision_gptq,
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')
    tmp.replace(path)


def calibration_records(tsv, count):
    """Deterministic floor(linspace) selection. Reference answers are never read."""
    with Path(tsv).open(newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    if not 1 <= count <= len(rows):
        raise ValueError(f'Invalid calibration count {count}/{len(rows)}')
    indices = [0] if count == 1 else [i*(len(rows)-1)//(count-1) for i in range(count)]
    records = []
    for i in indices:
        row = rows[i]
        if 'image_path' in row and row['image_path']:
            image = Path(row['image_path'])
        else:
            import base64, io
            from PIL import Image
            value = row['image']
            by_id = {str(record['index']):record for record in rows}
            seen = set()
            while len(value) < 64 and value in by_id:
                if value in seen:
                    raise ValueError('Cyclic image reference in calibration TSV')
                seen.add(value)
                value = by_id[value]['image']
            content = base64.b64decode(value, validate=True)
            cache = Path(tsv).resolve().parent / '.mmquantbench-images'
            cache.mkdir(exist_ok=True)
            image = cache / (hashlib.sha256(content).hexdigest() + '.jpg')
            if not image.exists():
                with Image.open(io.BytesIO(content)) as decoded:
                    decoded.convert('RGB').save(image)

        if not image.is_absolute():
            image = Path(tsv).parent / image
        if not image.is_file():
            raise FileNotFoundError(image)
        records.append({'source_row': i, 'question_id': str(row['index']),
                        'question': row['question'], 'image_path': str(image.resolve())})
    return records


def calibration_runners(lm, records, min_pixels=200704, max_pixels=1605632):
    from qwen_vl_utils import process_vision_info
    for record in records:
        def run(record=record):
            messages = []
            if lm.system_prompt:
                messages.append({'role': 'system', 'content': lm.system_prompt})
            messages.append({'role': 'user', 'content': [
                {'type': 'image', 'image': Path(record['image_path']).as_uri(),
                 'min_pixels': min_pixels, 'max_pixels': max_pixels},
                {'type': 'text', 'text': record['question']},
            ]})
            text = lm.processor.apply_chat_template([messages], tokenize=False,
                                                    add_generation_prompt=True)
            images, videos = process_vision_info([messages], image_patch_size=16)
            inputs = lm.processor(text=text, images=images, videos=videos,
                                  do_resize=False, padding=True, return_tensors='pt').to(lm.device)
            # Capture exits at the first ViT block: no language forward or answer labels.
            with torch.inference_mode():
                lm.model(**inputs, use_cache=False)
        yield run


def checkpoint_spec(lm, opts):
    model_dir = Path(opts.model_path)
    records = calibration_records(opts.vit_calib_tsv, opts.vit_calib_num)
    return {
        'format': 'mmquantbench-gptq-vit-v1',
        'model_path': str(model_dir.resolve()),
        'model_config_sha256': sha256(model_dir / 'config.json'),
        'vision_config': lm.model.config.vision_config.to_dict(),
        'weight_bits': 4, 'activation_bits': 8, 'groupsize': -1,
        'percdamp': .01, 'act_order': True, 'symmetric': True,
        'activation_scheme': 'dynamic_per_token_symmetric_absmax',
        'min_pixels': 200704, 'max_pixels': 1605632,
        'calibration_dataset': 'TextVQA_VAL', 'calibration_count': len(records),
        'calibration_selection': 'floor(linspace(0,N-1,count))',
        'calibration_tsv_sha256': sha256(opts.vit_calib_tsv),
        'answer_labels_used': False, 'calibration_overlaps_textvqa_eval': True,
        'records': records,
    }


def quantize_or_load_vision(lm, opts):
    vision = lm.model.visual
    spec = checkpoint_spec(lm, opts)
    checkpoint = Path(opts.vit_checkpoint)
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if payload['spec'] != spec:
            raise ValueError('ViT checkpoint configuration/selection does not match this run')
        for block in vision.blocks:
            for name in _LINEAR_PATHS:
                layer = _resolve_child(block, name)
                if not isinstance(layer, torch.nn.Linear):
                    raise TypeError('ViT checkpoint must be installed on an unquantized model')
                _replace_child(block, name, ActivationQuantLinear(layer, 8))
        vision.blocks.load_state_dict(payload['blocks'], strict=True)
        origin = 'loaded_shared_checkpoint'
    else:
        summary = apply_qwen3vl_vision_gptq(
            vision, calibration_runners(lm, spec['records']), len(spec['records']),
            weight_bits=4, activation_bits=8, groupsize=-1,
            percdamp=.01, act_order=True, symmetric=True,
        )
        if summary.num_samples != opts.vit_calib_num:
            raise RuntimeError('Incomplete ViT calibration')
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint.with_suffix('.tmp')
        torch.save({'spec': spec, 'blocks': {
            k: v.detach().cpu() for k, v in vision.blocks.state_dict().items()
        }}, tmp)
        tmp.replace(checkpoint)
        write_json(checkpoint.with_suffix('.json'), spec)
        origin = 'calibrated_and_saved'
    count = sum(isinstance(m, ActivationQuantLinear) for m in vision.modules())
    if count != 108:
        raise RuntimeError(f'Expected 108 quantized ViT linears, found {count}')
    return {'mode': 'gptq_w4a8', 'origin': origin, 'quantized_linears': count,
            'checkpoint': str(checkpoint.resolve()), 'sha256': sha256(checkpoint),
            'spec': spec}


def preserved_vision_fingerprints(model):
    modules = {'patch': model.visual.patch_embed, 'merger': model.visual.merger,
               'deepstack_mergers': model.visual.deepstack_merger_list}
    result = {}
    for name, module in modules.items():
        h = hashlib.sha256()
        for key, tensor in module.state_dict().items():
            h.update(key.encode())
            h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        result[name] = h.hexdigest()
    return result
