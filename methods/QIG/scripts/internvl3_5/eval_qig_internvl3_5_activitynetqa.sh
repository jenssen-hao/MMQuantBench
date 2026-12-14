#!/usr/bin/env bash
export HF_HOME="${HF_HOME:-/path/to/huggingface-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"

echo "HF_HOME=$HF_HOME"
echo "HF_HUB_CACHE=$HF_HUB_CACHE"
echo "HF_DATASETS_CACHE=$HF_DATASETS_CACHE"

set -euo pipefail
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export CUDA_VISIBLE_DEVICES=0
MODEL_PATH="/path/to/models/InternVL3_5-14B-Instruct"
W_BITS=8
A_BITS=8

CALIB_DATA="coco"
N_CALIB_SAMPLES=128
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_NAME="$(basename "${MODEL_PATH}")"

QUANT_TAG="w${W_BITS}a${A_BITS}"
CALIB_TAG="${CALIB_DATA}${N_CALIB_SAMPLES}"
SCALE_PATH="${ROOT_DIR}/scale_cache/qig/${MODEL_NAME}_${QUANT_TAG}_${CALIB_TAG}.pt"
OUTPUT_PATH="${ROOT_DIR}/results/${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}/activitynetqa"

cd "${ROOT_DIR}"
python3 -W ignore main.py \
    --model internvl3_5 \
    --model_args "pretrained=${MODEL_PATH},max_pixels=786432,max_num_frames=32,attn_implementation=flash_attention_2,modality=video" \
    --tasks activitynetqa \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix "${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}" \
    --output_path "${OUTPUT_PATH}" \
    --method qig \
    --pseudo_quant \
    --w_bit "${W_BITS}" \
    --a_bit "${A_BITS}" \
    --w_group 128 \
    --scale_path "${SCALE_PATH}"
