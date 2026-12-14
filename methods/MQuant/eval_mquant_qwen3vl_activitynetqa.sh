#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GPU_ID=1
MODEL_PATH="/path/to/models/Qwen3-VL-32B-Instruct"
WBITS=8
ABITS=8
VISUAL_WBITS=16
VISUAL_ABITS=16
NSAMPLES=128
CALIB_NUM=256
MQUANT_CALIB_DATASET="TextVQA_VAL"
MAX_PIXELS=786432
MAX_NUM_FRAMES=32
PYTHON="python"
MODEL_NAME="$(basename "$MODEL_PATH")"
QUANT_NAME="W${WBITS}A${ABITS}"
OUTPUT_PATH="./results/${MODEL_NAME}/${QUANT_NAME}/activitynetqa"
TASKS="activitynetqa"

export PYTHONPATH="$PWD:$PWD/third/VLMEvalKit"
export LMUData="/path/to/LMUData"
export HF_HOME="/path/to/huggingface-cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false
export FORCE_QWENVL_VIDEO_READER=decord
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$OUTPUT_PATH" "$LMUData" "$HF_HOME" "$HF_HUB_CACHE"

echo "MQuant eval mode: in-process rotate + GPTQ + static calibration"
echo "Tasks: $TASKS"
echo "Calibration dataset: $MQUANT_CALIB_DATASET"
echo "NSAMPLES: $NSAMPLES"
echo "CALIB_NUM: $CALIB_NUM"
echo "MAX_PIXELS: $MAX_PIXELS"
echo "MAX_NUM_FRAMES: $MAX_NUM_FRAMES"

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" eval_general.py \
    --model qwen3_vl \
    --model_args pretrained="$MODEL_PATH",max_pixels="$MAX_PIXELS",max_num_frames="$MAX_NUM_FRAMES" \
    --tasks "$TASKS" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix "qwen3_vl_mquant_llm_w${WBITS}a${ABITS}_static" \
    --output_path "$OUTPUT_PATH" \
    --method mquant \
    --quant \
    --quant_llm \
    --rotate \
    --rotate_llm \
    --no_fuse_visual_clip \
    --no_fuse_visual_cross_attn \
    --llm_w_bits "$WBITS" \
    --llm_a_bits "$ABITS" \
    --visual_w_bits "$VISUAL_WBITS" \
    --visual_a_bits "$VISUAL_ABITS" \
    --llm_w_clip \
    --act_order \
    --online_llm_hadamard \
    --llm_static \
    --dataset_name "$MQUANT_CALIB_DATASET" \
    --nsamples "$NSAMPLES" \
    --calib_num "$CALIB_NUM" \
    --attn_implementation flash_attention_2
