#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# InternVL3.5-14B + QIG W4A8 + MVBench
#
# 只修改当前 SH，不修改任何 Python 源文件。
#
# 视频读取兜底：
#   1. 原始视频路径
#   2. Hugging Face blob 真实路径
#   3. 复制到稳定临时目录
#   4. FFmpeg 无损 remux
#   5. FFmpeg H.264 转码
#
# CUDA 初始化保护：
#   - 临时启动器首先导入并初始化 torch
#   - 之后才导入 decord
#   - 不再使用 python - 从标准输入运行
# ============================================================


# ============================================================
# GPU 与模型配置
# ============================================================

export CUDA_VISIBLE_DEVICES=4

MODEL_PATH="/path/to/models/InternVL3_5-14B-Instruct"

W_BITS=4
A_BITS=8

CALIB_DATA="coco"
N_CALIB_SAMPLES=128

MAX_PIXELS=786432
MAX_NUM_FRAMES=32

# 固定使用实际评测环境，避免当前激活环境不一致。
PYTHON="python"


# ============================================================
# 项目路径
#
# 假设当前脚本位于：
#   QIG/scripts/某目录/当前脚本.sh
#
# 所以 ../.. 为 QIG 项目根目录。
# ============================================================

ROOT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/../.." \
    && pwd
)"

MAIN_SCRIPT="${ROOT_DIR}/main.py"

MODEL_NAME="$(basename "${MODEL_PATH}")"

QUANT_TAG="w${W_BITS}a${A_BITS}"
CALIB_TAG="${CALIB_DATA}${N_CALIB_SAMPLES}"

SCALE_PATH="${ROOT_DIR}/scale_cache/qig/${MODEL_NAME}_${QUANT_TAG}_${CALIB_TAG}.pt"

OUTPUT_PATH="${ROOT_DIR}/results/${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}/mvbench"

LOG_PATH="${ROOT_DIR}/${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}_mvbench_$(date '+%Y%m%d_%H%M%S').log"


# ============================================================
# Hugging Face 缓存与离线模式
# ============================================================

export HF_HOME="/path/to/huggingface-cache"
export HF_HUB_CACHE="${HF_HOME}/hub"

export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 减少 CUDA 显存碎片。
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# 保留原有 PYTHONPATH，同时加入项目根目录。
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"


# ============================================================
# 临时目录
#
# 视频修复缓存保留，后续再次遇到同一视频可直接复用。
# 临时 Python 启动器运行结束后会自动删除。
# ============================================================

VIDEO_REPAIR_DIR="/path/to/tmp/internvl_mvbench_video_repair"
LAUNCHER_DIR="${ROOT_DIR}/.runtime_launchers"

export VIDEO_REPAIR_DIR

mkdir -p "${VIDEO_REPAIR_DIR}"
mkdir -p "${LAUNCHER_DIR}"
mkdir -p "${OUTPUT_PATH}"
mkdir -p "$(dirname "${SCALE_PATH}")"


# ============================================================
# 已知报错视频
# ============================================================

CHECK_VIDEO="${HF_HOME}/mvbench_video/star/Charades_segment/HOI88_2.6_21.6.mp4"


# ============================================================
# 基础检查
# ============================================================

if [[ ! -x "${PYTHON}" ]]; then
    echo "============================================================"
    echo "[ERROR] Python executable does not exist:"
    echo "${PYTHON}"
    echo "============================================================"
    exit 1
fi

if [[ ! -f "${MAIN_SCRIPT}" ]]; then
    echo "============================================================"
    echo "[ERROR] main.py does not exist:"
    echo "${MAIN_SCRIPT}"
    echo "============================================================"
    exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
    echo "============================================================"
    echo "[ERROR] Model directory does not exist:"
    echo "${MODEL_PATH}"
    echo "============================================================"
    exit 1
fi

if [[ ! -f "${SCALE_PATH}" ]]; then
    echo "============================================================"
    echo "[ERROR] QIG scale cache does not exist:"
    echo "${SCALE_PATH}"
    echo "============================================================"
    exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "============================================================"
    echo "[ERROR] ffmpeg is not available."
    echo "The remux/transcode fallback requires ffmpeg."
    echo "============================================================"
    exit 1
fi

if ! command -v ffprobe >/dev/null 2>&1; then
    echo "============================================================"
    echo "[ERROR] ffprobe is not available."
    echo "============================================================"
    exit 1
fi


# ============================================================
# 等待已知问题视频可见
# ============================================================

VIDEO_READY=0

for ATTEMPT in 1 2 3 4 5; do
    if [[ -f "${CHECK_VIDEO}" && -s "${CHECK_VIDEO}" ]]; then
        VIDEO_READY=1
        break
    fi

    echo "[MVBench preflight] Video unavailable, retry ${ATTEMPT}/5:"
    echo "${CHECK_VIDEO}"

    sleep "${ATTEMPT}"
done

if [[ "${VIDEO_READY}" -ne 1 ]]; then
    echo "============================================================"
    echo "[ERROR] Known MVBench video is missing or empty:"
    echo "${CHECK_VIDEO}"
    echo
    echo "Raw link:"
    readlink "${CHECK_VIDEO}" 2>/dev/null || true
    echo
    echo "Resolved path:"
    readlink -f "${CHECK_VIDEO}" 2>/dev/null || true
    echo "============================================================"
    exit 1
fi


# ============================================================
# 打印配置
# ============================================================

echo "============================================================"
echo "InternVL3.5 QIG MVBench evaluation"
echo "============================================================"
echo "Root        : ${ROOT_DIR}"
echo "Python      : ${PYTHON}"
echo "Main        : ${MAIN_SCRIPT}"
echo "Model       : ${MODEL_PATH}"
echo "Scale       : ${SCALE_PATH}"
echo "Output      : ${OUTPUT_PATH}"
echo "Log         : ${LOG_PATH}"
echo "Quant       : W${W_BITS}A${A_BITS}"
echo "Calibration : ${CALIB_DATA}, ${N_CALIB_SAMPLES} samples"
echo "Max pixels  : ${MAX_PIXELS}"
echo "Max frames  : ${MAX_NUM_FRAMES}"
echo "GPU         : ${CUDA_VISIBLE_DEVICES}"
echo "HF_HOME     : ${HF_HOME}"
echo "Video cache : ${VIDEO_REPAIR_DIR}"
echo "Offline     : ${HF_HUB_OFFLINE}"
echo "============================================================"

echo
echo "[MVBench preflight] Known failing video:"
ls -lh "${CHECK_VIDEO}"

echo
echo "[MVBench preflight] Resolved file:"
ls -lhL "${CHECK_VIDEO}"

echo
echo "[MVBench preflight] Real path:"
readlink -f "${CHECK_VIDEO}"

echo
echo "[MVBench preflight] ffprobe information:"

ffprobe \
    -v error \
    -select_streams v:0 \
    -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames \
    -of default=noprint_wrappers=1 \
    "${CHECK_VIDEO}"

echo


# ============================================================
# CUDA 单独预检
#
# 使用 -c 而不是标准输入，且 torch 是第一个第三方库。
# CUDA_VISIBLE_DEVICES=5 后，物理 GPU 5 映射为 cuda:0。
# ============================================================

echo "[CUDA preflight] Initializing PyTorch CUDA..."

"${PYTHON}" -W ignore -c '
import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")

torch.cuda.set_device(0)

probe = torch.zeros(
    1,
    device="cuda:0",
)

print("[CUDA preflight] OK")
print("  torch        :", torch.__version__)
print("  device count :", torch.cuda.device_count())
print("  current      :", torch.cuda.current_device())
print("  device name  :", torch.cuda.get_device_name(0))

del probe
torch.cuda.empty_cache()
'

echo


# ============================================================
# 创建临时 Python 启动器
#
# 该文件只用于当前运行，退出时自动删除。
# ============================================================

PATCH_LAUNCHER="$(
    mktemp "${LAUNCHER_DIR}/internvl_mvbench_launcher.XXXXXX.py"
)"

cleanup_launcher() {
    rm -f "${PATCH_LAUNCHER}"
}

trap cleanup_launcher EXIT INT TERM


cat > "${PATCH_LAUNCHER}" <<'PY'
from __future__ import annotations

import gc
import hashlib
import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path


# ============================================================
# 必须先导入和初始化 Torch/CUDA
#
# 不要在此之前导入 decord、av 或其他 C++ 扩展。
# ============================================================

import torch


if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable in the evaluation process."
    )

# CUDA_VISIBLE_DEVICES=5 后，物理 GPU 5 对应进程内 cuda:0。
torch.cuda.set_device(0)

# 强制完成 CUDA 初始化。
_cuda_probe = torch.zeros(
    1,
    device="cuda:0",
)

print(
    "[CUDA INIT] initialized successfully:",
    file=sys.stderr,
    flush=True,
)

print(
    "[CUDA INIT] torch:",
    torch.__version__,
    file=sys.stderr,
    flush=True,
)

print(
    "[CUDA INIT] device:",
    torch.cuda.current_device(),
    file=sys.stderr,
    flush=True,
)

print(
    "[CUDA INIT] name:",
    torch.cuda.get_device_name(0),
    file=sys.stderr,
    flush=True,
)

del _cuda_probe
torch.cuda.empty_cache()


# ============================================================
# CUDA 初始化完成后再导入 Decord
# ============================================================

import decord
from decord import VideoReader, cpu


# ============================================================
# 导入 InternVL 模型适配文件
# ============================================================

import lmms_eval.models.simple.internvl3 as internvl3_module


VIDEO_REPAIR_DIR = Path(
    os.environ.get(
        "VIDEO_REPAIR_DIR",
        "/path/to/tmp/internvl_mvbench_video_repair",
    )
)

VIDEO_REPAIR_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


print(
    "[INTERNVL VIDEO PATCH] Python:",
    sys.executable,
    file=sys.stderr,
    flush=True,
)

print(
    "[INTERNVL VIDEO PATCH] internvl3.py:",
    internvl3_module.__file__,
    file=sys.stderr,
    flush=True,
)

print(
    "[INTERNVL VIDEO PATCH] repair cache:",
    VIDEO_REPAIR_DIR,
    file=sys.stderr,
    flush=True,
)


# ============================================================
# 辅助函数
# ============================================================

def normalize_path(path: object) -> str:
    value = str(path)

    if value.startswith("file://"):
        value = value[7:]

    return value


def wait_for_video(
    path: object,
    attempts: int = 5,
) -> str:
    value = normalize_path(path)

    for attempt in range(1, attempts + 1):
        if (
            os.path.isfile(value)
            and os.path.getsize(value) > 0
        ):
            return value

        print(
            "[INTERNVL VIDEO PATCH] video temporarily "
            "unavailable: "
            f"attempt={attempt}/{attempts}, "
            f"path={value}",
            file=sys.stderr,
            flush=True,
        )

        gc.collect()
        time.sleep(min(attempt, 3))

    raise FileNotFoundError(
        f"Video is unavailable after {attempts} checks: "
        f"{value}"
    )


def make_video_key(path: str) -> str:
    real_path = os.path.realpath(path)

    digest = hashlib.sha256(
        real_path.encode("utf-8")
    ).hexdigest()[:16]

    basename = Path(path).name

    return f"{digest}_{basename}"


def validate_decord_reader(
    reader,
    path: str,
) -> None:
    frame_count = len(reader)

    if frame_count <= 0:
        raise RuntimeError(
            f"Decord returned zero frames: {path}"
        )

    indices = sorted(
        {
            0,
            frame_count // 2,
            frame_count - 1,
        }
    )

    # 强制进行随机访问，避免只初始化成功，
    # 真正 load_video/get_batch 时才失败。
    _ = reader.get_batch(indices)


def open_with_decord(
    path: object,
    label: str,
    attempts: int = 3,
):
    value = wait_for_video(path)
    last_error = None

    for attempt in range(1, attempts + 1):
        try:
            reader = VideoReader(
                value,
                ctx=cpu(0),
                num_threads=1,
            )

            validate_decord_reader(
                reader,
                value,
            )

            if attempt > 1:
                print(
                    "[INTERNVL VIDEO PATCH] Decord recovered: "
                    f"method={label}, "
                    f"attempt={attempt}/{attempts}, "
                    f"path={value}",
                    file=sys.stderr,
                    flush=True,
                )

            return reader

        except Exception as exc:
            last_error = exc

            print(
                "[INTERNVL VIDEO PATCH] Decord failed: "
                f"method={label}, "
                f"attempt={attempt}/{attempts}, "
                f"path={value}, "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

            gc.collect()
            time.sleep(min(0.5 * attempt, 2.0))

    raise RuntimeError(
        f"{label} failed after {attempts} attempts: "
        f"{last_error}"
    ) from last_error


def copy_to_stable_path(
    source_path: object,
) -> Path:
    source = wait_for_video(source_path)

    destination = (
        VIDEO_REPAIR_DIR
        / f"copy_{make_video_key(source)}"
    )

    if (
        destination.is_file()
        and destination.stat().st_size > 0
    ):
        return destination

    temporary = Path(
        str(destination) + ".part"
    )

    if temporary.exists():
        temporary.unlink()

    shutil.copy2(
        source,
        temporary,
    )

    os.replace(
        temporary,
        destination,
    )

    print(
        "[INTERNVL VIDEO PATCH] stable copy created: "
        f"source={source}, "
        f"destination={destination}, "
        f"size={destination.stat().st_size}",
        file=sys.stderr,
        flush=True,
    )

    return destination


def run_ffmpeg(
    command: list[str],
    timeout: int,
    label: str,
) -> None:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code "
            f"{result.returncode}: "
            f"{result.stderr.strip()}"
        )


def remux_video(
    source_path: object,
) -> Path:
    source = wait_for_video(source_path)

    key = make_video_key(source)

    destination = (
        VIDEO_REPAIR_DIR
        / f"remux_{key}.mp4"
    )

    if (
        destination.is_file()
        and destination.stat().st_size > 0
    ):
        return destination

    temporary = Path(
        str(destination) + ".part.mp4"
    )

    if temporary.exists():
        temporary.unlink()

    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        source,
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "copy",
        "-movflags",
        "+faststart",
        str(temporary),
    ]

    run_ffmpeg(
        command,
        timeout=180,
        label="ffmpeg remux",
    )

    if (
        not temporary.is_file()
        or temporary.stat().st_size <= 0
    ):
        raise RuntimeError(
            "FFmpeg remux produced an empty file."
        )

    os.replace(
        temporary,
        destination,
    )

    print(
        "[INTERNVL VIDEO PATCH] remux created: "
        f"{destination}",
        file=sys.stderr,
        flush=True,
    )

    return destination


def transcode_video(
    source_path: object,
) -> Path:
    source = wait_for_video(source_path)

    key = make_video_key(source)

    destination = (
        VIDEO_REPAIR_DIR
        / f"h264_{key}.mp4"
    )

    if (
        destination.is_file()
        and destination.stat().st_size > 0
    ):
        return destination

    temporary = Path(
        str(destination) + ".part.mp4"
    )

    if temporary.exists():
        temporary.unlink()

    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        source,
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]

    run_ffmpeg(
        command,
        timeout=600,
        label="ffmpeg H.264 transcode",
    )

    if (
        not temporary.is_file()
        or temporary.stat().st_size <= 0
    ):
        raise RuntimeError(
            "FFmpeg transcode produced an empty file."
        )

    os.replace(
        temporary,
        destination,
    )

    print(
        "[INTERNVL VIDEO PATCH] H.264 file created: "
        f"{destination}",
        file=sys.stderr,
        flush=True,
    )

    return destination


# ============================================================
# InternVL MVBench 安全视频读取函数
# ============================================================

def robust_mvbench_video_reader(
    video_path,
):
    original_path = normalize_path(
        video_path
    )

    errors: list[str] = []

    try:
        original_path = wait_for_video(
            original_path
        )
    except Exception as exc:
        raise RuntimeError(
            "MVBench video is unavailable.\n"
            f"Video: {original_path}\n"
            f"Error: {type(exc).__name__}: {exc}"
        ) from exc

    real_path = os.path.realpath(
        original_path
    )

    print(
        "[INTERNVL VIDEO PATCH] opening video: "
        f"original={original_path}, "
        f"real={real_path}",
        file=sys.stderr,
        flush=True,
    )

    # --------------------------------------------------------
    # 1. 原始 snapshot 路径
    # --------------------------------------------------------

    try:
        return open_with_decord(
            original_path,
            label="original-path",
            attempts=3,
        )

    except Exception as exc:
        errors.append(
            "original-path: "
            f"{type(exc).__name__}: {exc}"
        )

    # --------------------------------------------------------
    # 2. Hugging Face blob 真实路径
    # --------------------------------------------------------

    if real_path != original_path:
        try:
            return open_with_decord(
                real_path,
                label="real-blob-path",
                attempts=3,
            )

        except Exception as exc:
            errors.append(
                "real-blob-path: "
                f"{type(exc).__name__}: {exc}"
            )

    # --------------------------------------------------------
    # 3. 复制到稳定临时目录
    # --------------------------------------------------------

    stable_copy = None

    try:
        stable_copy = copy_to_stable_path(
            real_path
        )

        return open_with_decord(
            stable_copy,
            label="stable-copy",
            attempts=3,
        )

    except Exception as exc:
        errors.append(
            "stable-copy: "
            f"{type(exc).__name__}: {exc}"
        )

    # --------------------------------------------------------
    # 4. FFmpeg 无损 remux
    # --------------------------------------------------------

    ffmpeg_source = (
        stable_copy
        if stable_copy is not None
        else Path(real_path)
    )

    try:
        remuxed = remux_video(
            ffmpeg_source
        )

        return open_with_decord(
            remuxed,
            label="ffmpeg-remux",
            attempts=3,
        )

    except Exception as exc:
        errors.append(
            "ffmpeg-remux: "
            f"{type(exc).__name__}: {exc}"
        )

    # --------------------------------------------------------
    # 5. FFmpeg H.264 转码
    # --------------------------------------------------------

    try:
        transcoded = transcode_video(
            ffmpeg_source
        )

        return open_with_decord(
            transcoded,
            label="ffmpeg-h264",
            attempts=3,
        )

    except Exception as exc:
        errors.append(
            "ffmpeg-h264: "
            f"{type(exc).__name__}: {exc}"
        )

    raise RuntimeError(
        "All InternVL MVBench video-reading methods failed.\n"
        f"Original video: {original_path}\n"
        f"Resolved video: {real_path}\n"
        "Errors:\n  - "
        + "\n  - ".join(errors)
    )


# ============================================================
# 安装补丁
# ============================================================

if not hasattr(
    internvl3_module,
    "_mvbench_safe_video_reader",
):
    raise RuntimeError(
        "internvl3.py does not contain "
        "_mvbench_safe_video_reader."
    )

internvl3_module._mvbench_safe_video_reader = (
    robust_mvbench_video_reader
)


print(
    "[INTERNVL VIDEO PATCH] installed successfully.",
    file=sys.stderr,
    flush=True,
)

print(
    "[INTERNVL VIDEO PATCH] fallback chain: "
    "original → blob → copy → remux → H.264",
    file=sys.stderr,
    flush=True,
)


# ============================================================
# 执行真正的 main.py
# ============================================================

if len(sys.argv) < 2:
    raise RuntimeError(
        "Missing target main.py argument."
    )

target_script = Path(
    sys.argv[1]
).resolve()

if not target_script.is_file():
    raise FileNotFoundError(
        f"main.py does not exist: {target_script}"
    )

target_arguments = sys.argv[2:]

sys.argv = [
    str(target_script),
    *target_arguments,
]

target_directory = str(
    target_script.parent
)

if target_directory not in sys.path:
    sys.path.insert(
        0,
        target_directory,
    )

print(
    "[INTERNVL VIDEO PATCH] running target:",
    target_script,
    file=sys.stderr,
    flush=True,
)

runpy.run_path(
    str(target_script),
    run_name="__main__",
)
PY


# ============================================================
# 正式执行评测
# ============================================================

echo
echo "[Evaluation] Temporary launcher:"
echo "${PATCH_LAUNCHER}"
echo

cd "${ROOT_DIR}"

set +e

"${PYTHON}" -W ignore \
    "${PATCH_LAUNCHER}" \
    "${MAIN_SCRIPT}" \
    --model internvl3_5 \
    --model_args "pretrained=${MODEL_PATH},max_pixels=${MAX_PIXELS},max_num_frames=${MAX_NUM_FRAMES},attn_implementation=flash_attention_2,modality=video" \
    --tasks mvbench \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix "${MODEL_NAME}_qig_${QUANT_TAG}_${CALIB_TAG}" \
    --output_path "${OUTPUT_PATH}" \
    --method qig \
    --pseudo_quant \
    --w_bit "${W_BITS}" \
    --a_bit "${A_BITS}" \
    --w_group 128 \
    --scale_path "${SCALE_PATH}" \
    --verbosity DEBUG \
    2>&1 | tee "${LOG_PATH}"

PIPE_CODES=("${PIPESTATUS[@]}")

set -e

PYTHON_EXIT_CODE="${PIPE_CODES[0]}"
TEE_EXIT_CODE="${PIPE_CODES[1]}"


# ============================================================
# 退出状态
# ============================================================

if [[ "${PYTHON_EXIT_CODE}" -ne 0 ]]; then
    echo "============================================================"
    echo "[ERROR] InternVL MVBench evaluation failed."
    echo "Python exit code: ${PYTHON_EXIT_CODE}"
    echo "Log: ${LOG_PATH}"
    echo "============================================================"
    exit "${PYTHON_EXIT_CODE}"
fi

if [[ "${TEE_EXIT_CODE}" -ne 0 ]]; then
    echo "============================================================"
    echo "[ERROR] tee failed to write the log."
    echo "tee exit code: ${TEE_EXIT_CODE}"
    echo "Log: ${LOG_PATH}"
    echo "============================================================"
    exit "${TEE_EXIT_CODE}"
fi

echo "============================================================"
echo "InternVL MVBench evaluation completed successfully."
echo "Output: ${OUTPUT_PATH}"
echo "Log:    ${LOG_PATH}"
echo "============================================================"