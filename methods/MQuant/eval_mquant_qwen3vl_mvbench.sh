#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GPU_ID=3

MODEL_PATH="/path/to/models/Qwen3-VL-4B-Instruct"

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

OUTPUT_PATH="./results/${MODEL_NAME}/${QUANT_NAME}/mvbench"

TASKS="mvbench"

# 使用绝对路径，避免 sitecustomize.py 没有被 Python 找到
PATCH_DIR="$PWD/runtime_patches"

export PYTHONPATH="$PATCH_DIR:$PWD:$PWD/third/VLMEvalKit${PYTHONPATH:+:$PYTHONPATH}"

export LMUData="/path/to/LMUData"

export HF_HOME="/path/to/huggingface-cache"
export HF_HUB_CACHE="$HF_HOME/hub"

export TOKENIZERS_PARALLELISM=false

# 首选 decord
export FORCE_QWENVL_VIDEO_READER=decord

export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p \
    "$OUTPUT_PATH" \
    "$LMUData" \
    "$HF_HOME" \
    "$HF_HUB_CACHE" \
    "$PATCH_DIR"

echo "============================================================"
echo "MQuant evaluation"
echo "============================================================"
echo "GPU_ID:                    $GPU_ID"
echo "MODEL_PATH:                $MODEL_PATH"
echo "TASKS:                     $TASKS"
echo "LLM quantization:          W${WBITS}A${ABITS}"
echo "Visual quantization:       W${VISUAL_WBITS}A${VISUAL_ABITS}"
echo "Calibration dataset:       $MQUANT_CALIB_DATASET"
echo "NSAMPLES:                  $NSAMPLES"
echo "CALIB_NUM:                 $CALIB_NUM"
echo "MAX_PIXELS:                $MAX_PIXELS"
echo "MAX_NUM_FRAMES:            $MAX_NUM_FRAMES"
echo "Video backend:             $FORCE_QWENVL_VIDEO_READER"
echo "Runtime patch directory:   $PATCH_DIR"
echo "OUTPUT_PATH:               $OUTPUT_PATH"
echo "============================================================"

# ------------------------------------------------------------
# 运行前检查
# ------------------------------------------------------------
"$PYTHON" - <<'PY'
import os
import sys

print("Python executable:", sys.executable)
print("FORCE_QWENVL_VIDEO_READER:",
      os.environ.get("FORCE_QWENVL_VIDEO_READER"))

import decord
import av
import torch
import torchvision
import qwen_vl_utils
import qwen_vl_utils.vision_process as vp

print("decord version:",
      getattr(decord, "__version__", "unknown"))
print("av version:",
      getattr(av, "__version__", "unknown"))
print("torch version:",
      getattr(torch, "__version__", "unknown"))
print("torchvision version:",
      getattr(torchvision, "__version__", "unknown"))
print("qwen_vl_utils path:",
      qwen_vl_utils.__file__)
print("vision_process path:",
      vp.__file__)
print("selected video backend:",
      vp.get_video_reader_backend())

assert vp.get_video_reader_backend() == "decord", (
    "Video backend is not decord"
)

print("Video backend preflight passed.")
PY

LOG_FILE="$OUTPUT_PATH/run_$(date '+%Y%m%d_%H%M%S').log"

echo "Log file: $LOG_FILE"
echo "Starting evaluation..."

CUDA_VISIBLE_DEVICES="$GPU_ID" \
"$PYTHON" eval_general.py \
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
    --attn_implementation flash_attention_2 \
    2>&1 | tee "$LOG_FILE"

echo "============================================================"
echo "Evaluation finished."
echo "Results: $OUTPUT_PATH"
echo "Log:     $LOG_FILE"
echo "============================================================"
