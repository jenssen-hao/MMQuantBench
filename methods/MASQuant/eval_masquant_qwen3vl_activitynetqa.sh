#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GPU_ID=0
MODEL_PATH="/path/to/models/Qwen3-VL-8B-Instruct"
WBITS=8
ABITS=8
DATASET_TYPE="text-vision"
NSAMPLES=128
EPOCHS=2

PYTHON="python"
MODEL_NAME="$(basename "$MODEL_PATH")"
QUANT_NAME="W${WBITS}A${ABITS}"
MAS_PARAMS="${MAS_PARAMS:-./outputs/${MODEL_NAME}/${QUANT_NAME}/${DATASET_TYPE}-${NSAMPLES}-${EPOCHS}epochs-parameters.pth}"
OUTPUT_PATH="./results/${MODEL_NAME}/${QUANT_NAME}/activitynetqa"

export inference_mode="split_scales"
export HF_HOME="${HF_HOME:-/path/to/huggingface-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export FORCE_QWENVL_VIDEO_READER=decord
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "MASQuant parameter path: $MAS_PARAMS"
if [[ ! -f "$MAS_PARAMS" ]]; then
    echo "MASQuant parameter .pth not found." >&2
    echo "Expected path: $MAS_PARAMS" >&2
    echo "Derived from MODEL_PATH=${MODEL_PATH}, WBITS=${WBITS:-4}, ABITS=${ABITS:-8}, DATASET_TYPE=${DATASET_TYPE:-text-vision}, NSAMPLES=${NSAMPLES:-128}, EPOCHS=${EPOCHS:-2}." >&2
    echo "Run the matching training script first, or override MAS_PARAMS with the exact .pth path." >&2
    exit 1
fi

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_MODULES_CACHE" "$OUTPUT_PATH"

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" eval_general.py \
    --model qwen3_vl \
    --model_args pretrained="$MODEL_PATH",max_pixels=786432,max_num_frames=32 \
    --tasks activitynetqa \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix qwen3_vl_masquant_w${WBITS}a${ABITS} \
    --output_path "$OUTPUT_PATH" \
    --method masquant \
    --resume "$MAS_PARAMS" \
    --w_bit "$WBITS" \
    --a_bit "$ABITS" \
    --symmetric \
    --group_size 0 \
    --inference_mode split_scales \
    --attn_implementation flash_attention_2
