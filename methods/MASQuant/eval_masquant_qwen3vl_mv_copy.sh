#!/usr/bin/env bash
set -euo pipefail

echo "HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-}"
echo "HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-}"

cd "$(dirname "$0")"

# =========================
# Basic config
# =========================

GPU_ID=2

MODEL_PATH="/path/to/models/InternVL3_5-4B-Instruct"

WBITS=8
ABITS=8

DATASET_TYPE="text-vision"
NSAMPLES=128
EPOCHS=2

PYTHON="python"

MODEL_NAME="$(basename "$MODEL_PATH")"
QUANT_NAME="W${WBITS}A${ABITS}"

MAS_PARAMS="${MAS_PARAMS:-./outputs/${MODEL_NAME}/${QUANT_NAME}/${DATASET_TYPE}-${NSAMPLES}-${EPOCHS}epochs-parameters.pth}"
OUTPUT_PATH="./results/${MODEL_NAME}/${QUANT_NAME}/mvbench"

TASKS="mvbench"

# =========================
# Cache config
# =========================

HF_HOME_PATH="${HF_HOME:-/path/to/huggingface-cache}"
HF_HUB_CACHE_PATH="${HF_HUB_CACHE:-${HF_HOME_PATH}/hub}"
HF_MODULES_CACHE_PATH="${HF_MODULES_CACHE:-${HF_HOME_PATH}/modules}"

export HF_HOME="$HF_HOME_PATH"
export HF_HUB_CACHE="$HF_HUB_CACHE_PATH"
export HF_MODULES_CACHE="$HF_MODULES_CACHE_PATH"

# =========================
# Runtime config
# =========================

export inference_mode="split_scales"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# 注意：
# 这里不要 export FORCE_QWENVL_VIDEO_READER
# 这里不要 export VIDEO_READER_BACKEND
# InternVL 不走 Qwen 的 qwen_vl_utils

# =========================
# Sanity checks
# =========================

echo "========== Config =========="
echo "MODEL_PATH: $MODEL_PATH"
echo "MODEL_NAME: $MODEL_NAME"
echo "QUANT_NAME: $QUANT_NAME"
echo "WBITS: $WBITS"
echo "ABITS: $ABITS"
echo "MAS_PARAMS: $MAS_PARAMS"
echo "OUTPUT_PATH: $OUTPUT_PATH"
echo "TASKS: $TASKS"
echo "HF_HOME: $HF_HOME"
echo "CUDA_VISIBLE_DEVICES: $GPU_ID"
echo "PYTHON: $PYTHON"
echo "============================"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python not found or not executable: $PYTHON" >&2
    exit 1
fi

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Model path not found: $MODEL_PATH" >&2
    exit 1
fi

if [[ ! -f "$MAS_PARAMS" ]]; then
    echo "MASQuant parameter .pth not found." >&2
    echo "Expected path: $MAS_PARAMS" >&2
    echo "If this path is wrong, override it like:" >&2
    echo "MAS_PARAMS=/path/to/xxx.pth bash $0" >&2
    exit 1
fi

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_MODULES_CACHE" "$OUTPUT_PATH"

# =========================
# Clean evaluation
# =========================
# 关键点：
# 1. PYTHONPATH=""，避免加载旧 runtime_patches/sitecustomize.py
# 2. use_flash_attn=False，先避开 flash-attn 相关不稳定
# 3. modality=video，明确跑 MVBench 视频任务
# 4. 不做视频修复，不做 deep scan

echo "========== Start MVBench evaluation =========="

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONPATH="" "$PYTHON" eval_general.py \
    --model internvl3_5 \
    --model_args pretrained="$MODEL_PATH",device_map=auto,use_flash_attn=False,modality=video \
    --tasks "$TASKS" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix internvl35_masquant_w${WBITS}a${ABITS} \
    --output_path "$OUTPUT_PATH" \
    --method masquant \
    --resume "$MAS_PARAMS" \
    --w_bit "$WBITS" \
    --a_bit "$ABITS" \
    --symmetric \
    --group_size 0 \
    --inference_mode split_scales