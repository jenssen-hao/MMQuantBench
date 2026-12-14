#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES=1
export FORCE_QWENVL_VIDEO_READER=decord

python3 -W ignore eval_general.py \
    --model internvl3_5 \
    --model_args pretrained="/path/to/models/InternVL3_5-14B-Instruct",max_pixels=786432,max_num_frames=32,attn_implementation=flash_attention_2,modality=video \
    --tasks mvbench \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix internvl3_5_14B_mbq_w8a8 \
    --output_path "/path/to/benchmark/methods/MBQ/results_internvl3_5_14B_w8a8/mvbench" \
    --method mbq \
    --pseudo_quant \
    --w_bit 8 \
    --a_bit 8 \
    --scale_path "/path/to/benchmark/methods/MBQ/scale_cache/mbq/internvl3_5_14B_w8a8.pt" \
    --verbosity DEBUG
