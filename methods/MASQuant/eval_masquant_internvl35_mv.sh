#!/usr/bin/env bash

set -Eeuo pipefail

# ============================================================
# InternVL3.5-4B + MASQuant W8A8 + MVBench
# Robust decord retry / local-copy / ffmpeg fallback
# ============================================================

# -------------------------
# Basic configuration
# -------------------------

GPU_ID=4

MODEL_PATH="/path/to/models/InternVL3_5-4B-Instruct"

WBITS=8
ABITS=8

DATASET_TYPE="text-vision"
NSAMPLES=128
EPOCHS=2

PYTHON="python"

MASQUANT_ROOT="/path/to/benchmark/methods/MASQuant"

INTERNVL_FILE="/path/to/storage/codes/lmms-eval/lmms_eval/models/simple/internvl3.py"

HF_HOME_PATH="/path/to/huggingface-cache"
HF_HUB_CACHE_PATH="${HF_HOME_PATH}/hub"
HF_MODULES_CACHE_PATH="${HF_HOME_PATH}/modules"

MVBENCH_TMP_DIR="${TMPDIR:-.cache}/mvbench_decord_cache"

MODEL_NAME="$(basename "$MODEL_PATH")"
QUANT_NAME="W${WBITS}A${ABITS}"

MAS_PARAMS="${MAS_PARAMS:-${MASQUANT_ROOT}/outputs/${MODEL_NAME}/${QUANT_NAME}/${DATASET_TYPE}-${NSAMPLES}-${EPOCHS}epochs-parameters.pth}"

OUTPUT_PATH="${MASQUANT_ROOT}/results/${MODEL_NAME}/${QUANT_NAME}/mvbench"

TASKS="mvbench"

LOG_DIR="${OUTPUT_PATH}/run_logs"
LOG_FILE="${LOG_DIR}/internvl4b_w8a8_mvbench_$(date +%Y%m%d_%H%M%S).log"

# -------------------------
# Enter project directory
# -------------------------

cd "$MASQUANT_ROOT"

mkdir -p \
    "$HF_HOME_PATH" \
    "$HF_HUB_CACHE_PATH" \
    "$HF_MODULES_CACHE_PATH" \
    "$OUTPUT_PATH" \
    "$LOG_DIR"

# Save all terminal output.
exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "InternVL3.5-4B MASQuant W8A8 MVBench"
echo "Start time: $(date)"
echo "============================================================"

# -------------------------
# Environment variables
# -------------------------

export CUDA_VISIBLE_DEVICES="$GPU_ID"

export HF_HOME="$HF_HOME_PATH"
export HF_HUB_CACHE="$HF_HUB_CACHE_PATH"
export HF_MODULES_CACHE="$HF_MODULES_CACHE_PATH"

export inference_mode="split_scales"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

export PYTHONFAULTHANDLER=1

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

export MVBENCH_TMP_DIR="$MVBENCH_TMP_DIR"

# Raise file-descriptor limit for long video evaluation.
ulimit -n 65535 2>/dev/null || true

# Remove temporary files left by an interrupted previous run.
rm -rf "$MVBENCH_TMP_DIR"
mkdir -p "$MVBENCH_TMP_DIR"

# -------------------------
# Print configuration
# -------------------------

echo "GPU_ID:             $GPU_ID"
echo "MODEL_PATH:         $MODEL_PATH"
echo "MODEL_NAME:         $MODEL_NAME"
echo "WBITS:              $WBITS"
echo "ABITS:              $ABITS"
echo "MAS_PARAMS:         $MAS_PARAMS"
echo "OUTPUT_PATH:        $OUTPUT_PATH"
echo "PYTHON:             $PYTHON"
echo "INTERNVL_FILE:      $INTERNVL_FILE"
echo "HF_HOME:            $HF_HOME"
echo "MVBENCH_TMP_DIR:    $MVBENCH_TMP_DIR"
echo "LOG_FILE:           $LOG_FILE"

# -------------------------
# Check required files
# -------------------------

if [[ ! -x "$PYTHON" ]]; then
    echo "[ERROR] Python does not exist or is not executable:"
    echo "$PYTHON"
    exit 1
fi

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "[ERROR] Model directory not found:"
    echo "$MODEL_PATH"
    exit 1
fi

if [[ ! -f "$MAS_PARAMS" ]]; then
    echo "[ERROR] MASQuant parameter file not found:"
    echo "$MAS_PARAMS"
    echo
    echo "Expected default path:"
    echo "${MASQUANT_ROOT}/outputs/${MODEL_NAME}/${QUANT_NAME}/${DATASET_TYPE}-${NSAMPLES}-${EPOCHS}epochs-parameters.pth"
    echo
    echo "Existing possible W8A8 parameter files:"
    find "${MASQUANT_ROOT}/outputs" \
        -type f \
        \( -name "*parameters.pth" -o -name "*.pth" \) \
        2>/dev/null | grep -E "4B|W8A8" || true
    exit 1
fi

if [[ ! -f "$INTERNVL_FILE" ]]; then
    echo "[ERROR] InternVL lmms-eval source file not found:"
    echo "$INTERNVL_FILE"
    exit 1
fi

if [[ ! -f "${MASQUANT_ROOT}/eval_general.py" ]]; then
    echo "[ERROR] eval_general.py not found:"
    echo "${MASQUANT_ROOT}/eval_general.py"
    exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[ERROR] ffmpeg is not installed or not in PATH."
    exit 1
fi

echo
echo "========== Software check =========="

"$PYTHON" - <<'PY'
import sys
import torch
import decord

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("decord:", decord.__version__)
PY

ffmpeg -version | head -n 1

# ============================================================
# Patch InternVL video reader
# ============================================================

echo
echo "========== Patch InternVL video reader =========="

TARGET_FILE="$INTERNVL_FILE" "$PYTHON" - <<'PY'
import os
import re
import shutil
from pathlib import Path

target = Path(os.environ["TARGET_FILE"])

text = target.read_text(encoding="utf-8")

marker = "MVBENCH_SAFE_VIDEO_READER_PATCH_V3"

if marker in text:
    print("[patch] Robust video reader patch already exists.")
    print("[patch] No duplicate patch will be added.")
    raise SystemExit(0)

backup = target.with_suffix(target.suffix + ".before_mvbench_safe_reader.bak")

if not backup.exists():
    shutil.copy2(target, backup)
    print(f"[patch] Backup created: {backup}")
else:
    print(f"[patch] Existing backup retained: {backup}")

helper_code = r'''

# ============================================================
# MVBENCH_SAFE_VIDEO_READER_PATCH_V3
# Robust reader for intermittent decord failures during long
# MVBench evaluations.
# ============================================================

def _mvbench_release_cpu_memory():
    import gc

    gc.collect()

    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def _mvbench_open_decord(video_path):
    from decord import VideoReader, cpu

    return VideoReader(
        video_path,
        ctx=cpu(0),
        num_threads=1,
    )


def _mvbench_retry_decord(video_path, retries=8, stage="original"):
    import time

    last_error = None

    for attempt in range(1, retries + 1):
        try:
            _mvbench_release_cpu_memory()

            vr = _mvbench_open_decord(video_path)

            # Force decord to touch metadata immediately.
            frame_count = len(vr)

            if frame_count <= 0:
                raise RuntimeError(
                    f"VideoReader returned invalid frame count: {frame_count}"
                )

            print(
                f"[MVBENCH-VIDEO] Open succeeded "
                f"stage={stage}, attempt={attempt}, "
                f"frames={frame_count}, path={video_path}"
            )

            return vr

        except Exception as error:
            last_error = error

            print(
                f"[MVBENCH-VIDEO][WARN] Open failed "
                f"stage={stage}, attempt={attempt}/{retries}, "
                f"path={video_path}, error={repr(error)}"
            )

            _mvbench_release_cpu_memory()

            # Increasing delay: 0.5, 1.0, 1.5, ... seconds.
            time.sleep(min(0.5 * attempt, 4.0))

    raise RuntimeError(
        f"decord failed after {retries} retries; "
        f"stage={stage}; path={video_path}; "
        f"last_error={repr(last_error)}"
    )


def _mvbench_run_ffmpeg(command, output_path, stage):
    import os
    import subprocess

    print(
        f"[MVBENCH-VIDEO][WARN] Start ffmpeg fallback "
        f"stage={stage}, output={output_path}"
    )

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=600,
        check=False,
    )

    if result.returncode != 0:
        print(
            f"[MVBENCH-VIDEO][WARN] ffmpeg failed "
            f"stage={stage}, returncode={result.returncode}"
        )
        print(result.stderr[-4000:])
        return False

    if not os.path.isfile(output_path):
        print(
            f"[MVBENCH-VIDEO][WARN] ffmpeg produced no file "
            f"stage={stage}, output={output_path}"
        )
        return False

    if os.path.getsize(output_path) <= 0:
        print(
            f"[MVBENCH-VIDEO][WARN] ffmpeg produced empty file "
            f"stage={stage}, output={output_path}"
        )
        return False

    print(
        f"[MVBENCH-VIDEO] ffmpeg succeeded "
        f"stage={stage}, size={os.path.getsize(output_path)}, "
        f"output={output_path}"
    )

    return True


def _mvbench_safe_video_reader(video_path):
    import hashlib
    import os
    import shutil
    import tempfile
    import time
    from pathlib import Path

    video_path = str(video_path)

    # --------------------------------------------------------
    # Stage 1: Retry original file.
    # --------------------------------------------------------

    try:
        return _mvbench_retry_decord(
            video_path,
            retries=8,
            stage="original",
        )
    except Exception as original_error:
        print(
            f"[MVBENCH-VIDEO][WARN] Original path exhausted retries: "
            f"{video_path}; error={repr(original_error)}"
        )

    _mvbench_release_cpu_memory()
    time.sleep(2.0)

    # --------------------------------------------------------
    # Create unique local-cache filenames.
    # --------------------------------------------------------

    tmp_root = os.environ.get(
        "MVBENCH_TMP_DIR",
        os.path.join(tempfile.gettempdir(), "mvbench_decord_cache"),
    )

    os.makedirs(tmp_root, exist_ok=True)

    path_obj = Path(video_path)
    suffix = path_obj.suffix if path_obj.suffix else ".mp4"

    path_hash = hashlib.sha1(
        video_path.encode("utf-8")
    ).hexdigest()[:16]

    local_copy = os.path.join(
        tmp_root,
        f"{path_hash}_copy{suffix}",
    )

    remux_copy = os.path.join(
        tmp_root,
        f"{path_hash}_remux.mp4",
    )

    transcode_copy = os.path.join(
        tmp_root,
        f"{path_hash}_transcode.mp4",
    )

    # --------------------------------------------------------
    # Stage 2: Atomic copy to local /tmp, then retry decord.
    # This avoids intermittent shared-filesystem/cache issues.
    # --------------------------------------------------------

    try:
        partial_copy = local_copy + ".partial"

        for path in (partial_copy, local_copy):
            if os.path.exists(path):
                os.remove(path)

        shutil.copyfile(video_path, partial_copy)

        os.replace(partial_copy, local_copy)

        print(
            f"[MVBENCH-VIDEO][WARN] Copied video to local disk: "
            f"{video_path} -> {local_copy}"
        )

        return _mvbench_retry_decord(
            local_copy,
            retries=8,
            stage="local-copy",
        )

    except Exception as local_error:
        print(
            f"[MVBENCH-VIDEO][WARN] Local-copy fallback failed: "
            f"path={video_path}, error={repr(local_error)}"
        )

    _mvbench_release_cpu_memory()
    time.sleep(2.0)

    # --------------------------------------------------------
    # Stage 3: ffmpeg remux without re-encoding.
    # --------------------------------------------------------

    try:
        if os.path.exists(remux_copy):
            os.remove(remux_copy)

        remux_command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-fflags",
            "+genpts+discardcorrupt",
            "-err_detect",
            "ignore_err",
            "-i",
            video_path,
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            remux_copy,
        ]

        if _mvbench_run_ffmpeg(
            remux_command,
            remux_copy,
            stage="remux",
        ):
            return _mvbench_retry_decord(
                remux_copy,
                retries=8,
                stage="ffmpeg-remux",
            )

    except Exception as remux_error:
        print(
            f"[MVBENCH-VIDEO][WARN] ffmpeg remux fallback failed: "
            f"path={video_path}, error={repr(remux_error)}"
        )

    _mvbench_release_cpu_memory()
    time.sleep(2.0)

    # --------------------------------------------------------
    # Stage 4: ffmpeg H.264 re-encode.
    # Used only if every lighter fallback failed.
    # --------------------------------------------------------

    try:
        if os.path.exists(transcode_copy):
            os.remove(transcode_copy)

        transcode_command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-fflags",
            "+genpts+discardcorrupt",
            "-err_detect",
            "ignore_err",
            "-i",
            video_path,
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            transcode_copy,
        ]

        if _mvbench_run_ffmpeg(
            transcode_command,
            transcode_copy,
            stage="transcode",
        ):
            return _mvbench_retry_decord(
                transcode_copy,
                retries=10,
                stage="ffmpeg-transcode",
            )

    except Exception as transcode_error:
        print(
            f"[MVBENCH-VIDEO][WARN] ffmpeg transcode fallback failed: "
            f"path={video_path}, error={repr(transcode_error)}"
        )

    raise RuntimeError(
        "All MVBench video-reading methods failed. "
        f"Original video: {video_path}"
    )


'''

# Insert the helper immediately before load_video.
load_video_pattern = re.compile(
    r"(?=^def\s+load_video\s*\()",
    flags=re.MULTILINE,
)

match = load_video_pattern.search(text)

if match is None:
    raise RuntimeError(
        "Could not find `def load_video(...)` in internvl3.py. "
        "The source file structure may differ from the expected version."
    )

text = text[:match.start()] + helper_code + text[match.start():]

# Replace the direct decord constructor inside load_video.
direct_reader_pattern = re.compile(
    r"vr\s*=\s*VideoReader\(\s*"
    r"video_path\s*,\s*"
    r"ctx\s*=\s*cpu\(0\)\s*,\s*"
    r"num_threads\s*=\s*1\s*"
    r"\)"
)

text, replacement_count = direct_reader_pattern.subn(
    "vr = _mvbench_safe_video_reader(video_path)",
    text,
    count=1,
)

if replacement_count != 1:
    raise RuntimeError(
        "Could not uniquely replace the original VideoReader line. "
        f"Replacement count: {replacement_count}"
    )

target.write_text(text, encoding="utf-8")

print("[patch] Robust MVBench video reader installed successfully.")
print(f"[patch] Patched file: {target}")
print(f"[patch] Backup file:  {backup}")
PY

echo
echo "========== Verify patch =========="

grep -n \
    "MVBENCH_SAFE_VIDEO_READER_PATCH_V3\|_mvbench_safe_video_reader" \
    "$INTERNVL_FILE" \
    | head -n 10

# Make sure Python can compile the modified source.
"$PYTHON" -m py_compile "$INTERNVL_FILE"

echo "[patch] Python syntax check passed."

# ============================================================
# Start evaluation
# ============================================================

echo
echo "============================================================"
echo "Start MVBench evaluation"
echo "Time: $(date)"
echo "============================================================"

"$PYTHON" eval_general.py \
    --model internvl3_5 \
    --model_args pretrained="$MODEL_PATH",device_map=auto,use_flash_attn=False,modality=video \
    --tasks "$TASKS" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix internvl35_4b_masquant_w8a8_mvbench \
    --output_path "$OUTPUT_PATH" \
    --method masquant \
    --resume "$MAS_PARAMS" \
    --w_bit "$WBITS" \
    --a_bit "$ABITS" \
    --symmetric \
    --group_size 0 \
    --inference_mode split_scales

EXIT_CODE=$?

echo
echo "============================================================"
echo "Evaluation finished"
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"
echo "Output path: $OUTPUT_PATH"
echo "Log file: $LOG_FILE"
echo "============================================================"

echo
echo "Video fallback statistics:"

echo -n "Original-reader warnings: "
grep -c "stage=original" "$LOG_FILE" || true

echo -n "Local-copy uses: "
grep -c "Copied video to local disk" "$LOG_FILE" || true

echo -n "ffmpeg remux successes: "
grep -c "ffmpeg succeeded stage=remux" "$LOG_FILE" || true

echo -n "ffmpeg transcode successes: "
grep -c "ffmpeg succeeded stage=transcode" "$LOG_FILE" || true

exit "$EXIT_CODE"
