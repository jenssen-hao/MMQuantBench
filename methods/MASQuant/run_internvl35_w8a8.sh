#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GPU_ID=3
MODEL_PATH="/path/to/models/InternVL3_5-14B-Instruct"
WBITS=8
ABITS=8

NSAMPLES=128
EPOCHS=2
INFERENCE_MODE="split_scales"

PYTHON="python"
DATASET_TYPE="text-vision"
MODEL_NAME="$(basename "$MODEL_PATH")"
QUANT_NAME="W${WBITS}A${ABITS}"
ACT_SCALES_DIR="./act_scales/${MODEL_NAME}/${QUANT_NAME}"
OUTPUT_DIR="./outputs/${MODEL_NAME}/${QUANT_NAME}/logs"
MAS_PARAMS_OUTPUT="./outputs/${MODEL_NAME}/${QUANT_NAME}/${DATASET_TYPE}-${NSAMPLES}-${EPOCHS}epochs-parameters.pth"
ACT_SCALES="${ACT_SCALES_DIR}/${MODEL_NAME}-${DATASET_TYPE}-${NSAMPLES}.pt"
DATA_CACHE_DIR="${DATA_CACHE_DIR:-./data_cache}"
HF_HOME_PATH="${HF_HOME:-/path/to/huggingface-cache}"
HF_HUB_CACHE_PATH="${HF_HUB_CACHE:-${HF_HOME_PATH}/hub}"
HF_MODULES_CACHE_PATH="${HF_MODULES_CACHE:-${HF_HOME_PATH}/modules}"

export inference_mode="$INFERENCE_MODE"
export HF_HOME="$HF_HOME_PATH"
export HF_HUB_CACHE="$HF_HUB_CACHE_PATH"
export HF_MODULES_CACHE="$HF_MODULES_CACHE_PATH"
export MASQUANT_VISION_JSON="./dataset/sharegpt4v_instruct_gpt4-vision_cap100k_filtered_coco_image.json"
export MASQUANT_IMAGE_ROOT="/path/to/benchmark/methods/MBQ/data"

mkdir -p "$DATA_CACHE_DIR" "$HF_HOME" "$HF_HUB_CACHE" "$HF_MODULES_CACHE" "$ACT_SCALES_DIR" "$OUTPUT_DIR" "$(dirname "$MAS_PARAMS_OUTPUT")"

if [[ -f "$ACT_SCALES" ]]; then
    echo "Found activation scales: $ACT_SCALES"
    echo "Skip generate_act_scale_shift.py"
else
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" generate_act_scale_shift.py \
        --model "$MODEL_PATH" \
        --dataset-type "$DATASET_TYPE" \
        --nsamples "$NSAMPLES" \
        --cache_dir "$DATA_CACHE_DIR" \
        --batch_size 1 \
        --scales-output-path "$ACT_SCALES_DIR"
fi

if [[ ! -f "$ACT_SCALES" ]]; then
    echo "Activation scale file not found: $ACT_SCALES" >&2
    exit 1
fi

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" main.py \
    --model "$MODEL_PATH" \
    --mode train \
    --epochs "$EPOCHS" \
    --wbits "$WBITS" \
    --abits "$ABITS" \
    --let \
    --loss_multi_modal_mae_alpha \
    --vision_loss_weight 0.5 \
    --dataset-type "$DATASET_TYPE" \
    --nsamples "$NSAMPLES" \
    --cache_dir "$DATA_CACHE_DIR" \
    --batch_size 1 \
    --output_dir "$OUTPUT_DIR" \
    --no_output_timestamp \
    --mas_params_output "$MAS_PARAMS_OUTPUT" \
    --act-scales "$ACT_SCALES" \
    --symmetric \
    --group_size 0 \
    --attn_implementation flash_attention_2
