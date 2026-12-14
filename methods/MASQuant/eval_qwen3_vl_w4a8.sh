#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=0
export inference_mode="split_scales"
export HF_HOME="${HF_HOME:-/path/to/huggingface-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"

PYTHON="python"
MODEL_PATH="/path/to/models/Qwen3-VL-8B-Instruct"
MAS_PARAMS="${MAS_PARAMS:-./outputs/Qwen3-VL-8B-Instruct/W4A8/text-vision-128-2epochs-parameters.pth}"
TASKS="coco_karpathy_test,nocaps_val"
OUTPUT_PATH="./results/Qwen3-VL-8B-Instruct/W4A8/coco"

echo "MASQuant parameter path: $MAS_PARAMS"
if [[ ! -f "$MAS_PARAMS" ]]; then
    echo "MASQuant parameter .pth not found." >&2
    echo "Expected path: $MAS_PARAMS" >&2
    echo "Derived from MODEL_PATH=${MODEL_PATH}, WBITS=${WBITS:-4}, ABITS=${ABITS:-8}, DATASET_TYPE=${DATASET_TYPE:-text-vision}, NSAMPLES=${NSAMPLES:-128}, EPOCHS=${EPOCHS:-2}." >&2
    echo "Run the matching training script first, or override MAS_PARAMS with the exact .pth path." >&2
    exit 1
fi

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_MODULES_CACHE" "$OUTPUT_PATH"

"$PYTHON" eval_general.py \
    --model qwen3_vl \
    --model_args pretrained="$MODEL_PATH" \
    --tasks "$TASKS" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix qwen3_vl_8B_masquant_w4a8 \
    --output_path "$OUTPUT_PATH" \
    --method masquant \
    --resume "$MAS_PARAMS" \
    --w_bit 4 \
    --a_bit 8 \
    --symmetric \
    --group_size 0 \
    --inference_mode split_scales \
    --attn_implementation flash_attention_2
