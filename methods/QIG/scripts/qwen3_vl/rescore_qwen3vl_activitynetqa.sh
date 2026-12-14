#!/usr/bin/env bash
set -euo pipefail

# Rescore all existing Qwen3-VL ActivityNetQA sample JSONL files without
# rerunning model generation.
#
# Usage:
#   scripts/qwen3_vl/rescore_qwen3vl_activitynetqa.sh [OUT_DIR]
#
# Useful environment overrides:
#   WORKERS=1                 API request workers. Keep 1 for maximum stability.
#   LIMIT=20                  Rescore only the first N pending rows per sample.
#   START=100                 Skip rows before this zero-based line index.
#   RETRIES=5                 Per-row request retries.
#   TIMEOUT=60                Request timeout in seconds.
#   SLEEP=5                   Sleep between retries in seconds.
#   USE_LMMS_EVAL_DEFAULTS=1  Reuse lmms-eval ActivityNetQA API defaults if
#                             OPENAI_API_KEY is not exported.
#   RESCORE_SCRIPT=/path/to/rescore_activitynetqa_samples.py

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESCORE_SCRIPT="${RESCORE_SCRIPT:-/path/to/user/workspace/codes/MQuant/scripts/rescore_activitynetqa_samples.py}"

OUT_DIR="${1:-${OUT_DIR:-${ROOT_DIR}/results/activitynetqa_rescore_$(date +%Y%m%d_%H%M%S)}}"
WORKERS="${WORKERS:-1}"
RETRIES="${RETRIES:-5}"
TIMEOUT="${TIMEOUT:-60}"
SLEEP="${SLEEP:-5}"
USE_LMMS_EVAL_DEFAULTS="${USE_LMMS_EVAL_DEFAULTS:-0}"

if [[ ! -f "${RESCORE_SCRIPT}" ]]; then
    echo "Rescore script not found: ${RESCORE_SCRIPT}" >&2
    exit 1
fi

if [[ -z "${OPENAI_API_KEY:-}" && "${USE_LMMS_EVAL_DEFAULTS}" != "1" ]]; then
    cat >&2 <<'EOF'
OPENAI_API_KEY is not set.

Either export your judge API key:
  export OPENAI_API_KEY="..."

or reuse the lmms-eval ActivityNetQA defaults:
  USE_LMMS_EVAL_DEFAULTS=1 scripts/qwen3_vl/rescore_qwen3vl_activitynetqa.sh
EOF
    exit 1
fi

mkdir -p "${OUT_DIR}"

mapfile -t SAMPLES < <(
    find "${ROOT_DIR}/results" \
        -path "*/Qwen3-VL-*/activitynetqa/*/*_samples_activitynetqa.jsonl" \
        -type f \
        | sort
)

if [[ "${#SAMPLES[@]}" -eq 0 ]]; then
    echo "No Qwen3-VL ActivityNetQA sample files found under ${ROOT_DIR}/results" >&2
    exit 1
fi

COMMON_ARGS=(
    --workers "${WORKERS}"
    --retries "${RETRIES}"
    --timeout "${TIMEOUT}"
    --sleep "${SLEEP}"
    --resume
)

if [[ -n "${LIMIT:-}" ]]; then
    COMMON_ARGS+=(--limit "${LIMIT}")
fi

if [[ -n "${START:-}" ]]; then
    COMMON_ARGS+=(--start "${START}")
fi

if [[ "${USE_LMMS_EVAL_DEFAULTS}" == "1" ]]; then
    export PYTHONPATH="/path/to/benchmark/model-eval:${PYTHONPATH:-}"
    COMMON_ARGS+=(--use-lmms-eval-defaults)
fi

echo "Output dir: ${OUT_DIR}"
echo "Samples: ${#SAMPLES[@]}"
echo "Workers: ${WORKERS}"

for SAMPLE in "${SAMPLES[@]}"; do
    RUN_NAME="$(basename "$(dirname "$(dirname "$(dirname "${SAMPLE}")")")")"
    SAMPLE_STEM="$(basename "${SAMPLE}" .jsonl)"
    OUTPUT="${OUT_DIR}/${RUN_NAME}_${SAMPLE_STEM}_rescored.jsonl"
    SUMMARY="${OUT_DIR}/${RUN_NAME}_${SAMPLE_STEM}_summary.json"

    echo
    echo "Rescoring ${RUN_NAME}"
    echo "  sample : ${SAMPLE}"
    echo "  output : ${OUTPUT}"
    echo "  summary: ${SUMMARY}"

    python -B "${RESCORE_SCRIPT}" \
        "${SAMPLE}" \
        --output "${OUTPUT}" \
        --summary "${SUMMARY}" \
        "${COMMON_ARGS[@]}"
done

echo
echo "Done. Rescored files are in: ${OUT_DIR}"
