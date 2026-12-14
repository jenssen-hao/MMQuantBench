#!/usr/bin/env bash
set -euo pipefail

# Qwen3-VL MQuant control-variable smoke test.
#
# Run in this order:
#   1) MODE=light  ./test_mquant_qwen3vl_coco_steps.sh
#      Checks FP -> compat patch -> fuse -> rotate+wrappers+online hadamard.
#      If this fails, the bug is before weight/static calibration.
#
#   2) MODE=weight ./test_mquant_qwen3vl_coco_steps.sh
#      Adds a tiny W4 GPTQ run with NSAMPLES=1 and only the first
#      LLM_LAYER_LIMIT decoder layers.
#      If light is OK but weight fails, the bug is in LLM weight quant / GPTQ replay.
#
#   3) MODE=static ./test_mquant_qwen3vl_coco_steps.sh
#      Adds a tiny static activation calibration with CALIB_NUM=2.
#      If weight is OK but static fails, the bug is in static activation calibration.
#
# Interpret output:
#   [OK]      stage output looks sane.
#   [SUSPECT] stage generated empty / max-length / known bad乱码 output.
# The script stops at the first SUSPECT stage by default.
#
# Note:
#   There is no separate "rotate only" online-Hadamard check. In MQuant, rotate
#   must prepare down_proj weights and the runtime Hadamard hook must be
#   installed as one paired transform.

cd "$(dirname "$0")"

GPU_ID=0
MODE="${MODE:-light}"          # light | weight | static

MODEL_PATH="/path/to/models/Qwen3-VL-8B-Instruct"
COCO_DIR="/path/to/benchmark/methods/MBQ/data/coco/train2017"
IMAGE_NAME="000000000009.jpg"
PYTHON="python"

PROMPT="Describe this image in one short English sentence."
ATTN_IMPL="flash_attention_2"
NSAMPLES=1
CALIB_NUM=2
LLM_LAYER_LIMIT=36
WEIGHT_METHOD="gptq"
FAIL_ON_SUSPECT=1

case "$MODE" in
    light)
        RUN_WEIGHT_QUANT=0
        RUN_STATIC_CALIB=0
        ;;
    weight)
        RUN_WEIGHT_QUANT=1
        RUN_STATIC_CALIB=0
        ;;
    static)
        RUN_WEIGHT_QUANT=1
        RUN_STATIC_CALIB=1
        ;;
    *)
        echo "Invalid MODE=$MODE. Use light, weight, or static." >&2
        exit 1
        ;;
esac

IMAGE_PATH="$COCO_DIR/$IMAGE_NAME"
if [[ ! -f "$IMAGE_PATH" ]]; then
    echo "Image not found: $IMAGE_PATH" >&2
    exit 1
fi

MODEL_NAME="$(basename "$MODEL_PATH")"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_JSON="./results/${MODEL_NAME}/MQuantStepSmoke/${MODE}_${IMAGE_NAME%.*}_${STAMP}.json"

export PYTHONPATH="$PWD:$PWD/third/VLMEvalKit:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-.cache/mquant-mpl}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$(dirname "$OUTPUT_JSON")" "$MPLCONFIGDIR"

cmd=(
    "$PYTHON" test_mquant_qwen3vl_steps.py
    --model_path "$MODEL_PATH"
    --image "$IMAGE_PATH"
    --prompt "$PROMPT"
    --attn_implementation "$ATTN_IMPL"
    --nsamples "$NSAMPLES"
    --calib_num "$CALIB_NUM"
    --weight_method "$WEIGHT_METHOD"
    --output_json "$OUTPUT_JSON"
)

if [[ "$RUN_WEIGHT_QUANT" == "1" ]]; then
    cmd+=(--run_weight_quant)
    cmd+=(--llm_layer_limit "$LLM_LAYER_LIMIT")
fi
if [[ "$RUN_STATIC_CALIB" == "1" ]]; then
    cmd+=(--run_static_calib)
fi
if [[ "$FAIL_ON_SUSPECT" == "1" ]]; then
    cmd+=(--fail_on_suspect)
fi

echo "MODE: $MODE"
echo "GPU_ID: $GPU_ID"
echo "Image: $IMAGE_PATH"
echo "Run weight quant: $RUN_WEIGHT_QUANT"
echo "Run static calib: $RUN_STATIC_CALIB"
echo "LLM layer limit: $LLM_LAYER_LIMIT"
echo "Output JSON: $OUTPUT_JSON"

CUDA_VISIBLE_DEVICES="$GPU_ID" "${cmd[@]}"
