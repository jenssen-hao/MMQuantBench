#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=4
MODEL_PATH="/path/to/models/Qwen3-VL-32B-Instruct"
W_BITS=8
A_BITS=8

CALIB_DATA="coco"
N_CALIB_SAMPLES=128

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_NAME="$(basename "${MODEL_PATH}")"

QUANT_TAG="w${W_BITS}a${A_BITS}"
CALIB_TAG="${CALIB_DATA}${N_CALIB_SAMPLES}"
SCALE_PATH="${ROOT_DIR}/scale_cache/qig/${MODEL_NAME}_${QUANT_TAG}_${CALIB_TAG}.pt"
OUTPUT_PATH="${ROOT_DIR}/results/${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}/image"

# export PYTHONUNBUFFERED=1
# export TOKENIZERS_PARALLELISM=false

#gqa,textvqa_val,docvqa_val,chartqa,mme,mmbench_en_dev

cd "${ROOT_DIR}"
python3 -W ignore main.py \
    --model qwen3_vl \
    --model_args "pretrained=${MODEL_PATH},device_map=auto" \
    --tasks gqa,chartqa,mme,mmbench_en_dev,textvqa_val,docvqa_val \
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
