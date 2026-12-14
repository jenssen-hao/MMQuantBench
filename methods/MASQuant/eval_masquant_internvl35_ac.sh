#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GPU_ID="${GPU_ID:-1}"
MODEL_PATH="/path/to/models/InternVL3_5-14B-Instruct"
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
TASKS="activitynetqa"
LIMIT="${LIMIT:-}"
LIMIT_ARGS=()
if [[ -n "$LIMIT" ]]; then
    LIMIT_ARGS=(--limit "$LIMIT")
fi
HF_HOME_PATH="${HF_HOME:-/path/to/huggingface-cache}"
HF_HUB_CACHE_PATH="${HF_HUB_CACHE:-${HF_HOME_PATH}/hub}"
HF_MODULES_CACHE_PATH="${HF_MODULES_CACHE:-${HF_HOME_PATH}/modules}"

export inference_mode="split_scales"
export HF_HOME="$HF_HOME_PATH"
export HF_HUB_CACHE="$HF_HUB_CACHE_PATH"
export HF_MODULES_CACHE="$HF_MODULES_CACHE_PATH"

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
    --model internvl3_5 \
    --model_args pretrained="$MODEL_PATH",device_map=auto,use_flash_attn=True,modality=video \
    --tasks "$TASKS" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix internvl35_masquant_w${WBITS}a${ABITS} \
    --output_path "$OUTPUT_PATH" \
    "${LIMIT_ARGS[@]}" \
    --method masquant \
    --resume "$MAS_PARAMS" \
    --w_bit "$WBITS" \
    --a_bit "$ABITS" \
    --symmetric \
    --group_size 0 \
    --inference_mode split_scales
