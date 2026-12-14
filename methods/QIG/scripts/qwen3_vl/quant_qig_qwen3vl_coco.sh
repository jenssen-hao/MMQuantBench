#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=6
MODEL_PATH="/path/to/models/Qwen3-VL-32B-Instruct"
W_BITS=8
A_BITS=8

CALIB_DATA="coco"
N_CALIB_SAMPLES=128

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_NAME="$(basename "${MODEL_PATH}")"

QUANT_TAG="w${W_BITS}a${A_BITS}"
CALIB_TAG="${CALIB_DATA}${N_CALIB_SAMPLES}"
COCO_JSON="/path/to/benchmark/methods/MBQ/data/coco/coco.json"
COCO_IMAGE_ROOT="/path/to/benchmark/methods/MBQ/data"
SCALE_PATH="${ROOT_DIR}/scale_cache/qig/${MODEL_NAME}_${QUANT_TAG}_${CALIB_TAG}.pt"

# export PYTHONUNBUFFERED=1
# export TOKENIZERS_PARALLELISM=false

cd "${ROOT_DIR}"
python3 -W ignore main_quant.py \
    --model qwen3_vl \
    --model_args "pretrained=${MODEL_PATH},device_map=auto" \
    --calib_data "${CALIB_DATA}" \
    --data_path "${COCO_JSON}" \
    --image_folder "${COCO_IMAGE_ROOT}" \
    --n_samples "${N_CALIB_SAMPLES}" \
    --micro_batch_size 1 \
    --method qig \
    --run_process \
    --w_bit "${W_BITS}" \
    --a_bit "${A_BITS}" \
    --w_group 128 \
    --reweight \
    --distort \
    --loss_mode mae \
    --scale_path "${SCALE_PATH}"
