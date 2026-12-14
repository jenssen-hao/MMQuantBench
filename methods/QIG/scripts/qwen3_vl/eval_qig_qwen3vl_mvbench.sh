#!/usr/bin/env bash
set -euo pipefail
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=7
MODEL_PATH="/path/to/models/Qwen3-VL-8B-Instruct"
W_BITS=8
A_BITS=8

CALIB_DATA="coco"
N_CALIB_SAMPLES=128

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_NAME="$(basename "${MODEL_PATH}")"

QUANT_TAG="w${W_BITS}a${A_BITS}"
CALIB_TAG="${CALIB_DATA}${N_CALIB_SAMPLES}"
SCALE_PATH="${ROOT_DIR}/scale_cache/qig/${MODEL_NAME}_${QUANT_TAG}_${CALIB_TAG}.pt"
OUTPUT_PATH="${ROOT_DIR}/results/${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}/mvbench"
LOG_PATH="${ROOT_DIR}/${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}_mvbench_debug.log"
PATCH_DIR="${ROOT_DIR}/scripts/qwen3_vl/runtime_patches"

export FORCE_QWENVL_VIDEO_READER=decord
export VIDEO_READER_BACKEND=decord
export TRANSFORMERS_VERBOSITY=info
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
# MVBench uses tee for long-running debug logs; keep output visible in real time.
export PYTHONUNBUFFERED=1
# export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PATCH_DIR}"

cd "${ROOT_DIR}"
python3 -W ignore main.py \
    --model qwen3_vl \
    --model_args "pretrained=${MODEL_PATH},device_map=auto,max_pixels=786432,max_num_frames=32,attn_implementation=flash_attention_2" \
    --tasks mvbench \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix "${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}" \
    --output_path "${OUTPUT_PATH}" \
    --method qig \
    --pseudo_quant \
    --w_bit "${W_BITS}" \
    --a_bit "${A_BITS}" \
    --w_group 128 \
    --scale_path "${SCALE_PATH}" \
    --verbosity DEBUG 2>&1 | tee "${LOG_PATH}"
