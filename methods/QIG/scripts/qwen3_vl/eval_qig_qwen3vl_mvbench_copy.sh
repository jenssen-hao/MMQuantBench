#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Qwen3-VL-4B + QIG W8A8 + MVBench
#
# 只修改当前 SH，不修改任何 Python 源文件。
#
# 修复内容：
#   1. 优先使用 Decord；
#   2. Decord 失败自动重试；
#   3. 使用 Hugging Face blob 真实路径；
#   4. torchvision 缺 video_fps 时自动恢复；
#   5. 短视频帧数不足时动态限制 nframes：
#        31 帧视频：32 -> 30
#        15 帧视频：32 -> 14
#   6. 临时 Python 启动器运行结束后自动删除。
# ============================================================


# ============================================================
# GPU、模型和量化配置
# ============================================================

export CUDA_VISIBLE_DEVICES=5

MODEL_PATH="/path/to/models/Qwen3-VL-8B-Instruct"

W_BITS=8
A_BITS=8

CALIB_DATA="coco"
N_CALIB_SAMPLES=128

MAX_PIXELS=786432
MAX_NUM_FRAMES=32

# 明确指定实际使用的 Python 环境。
PYTHON="python"


# ============================================================
# 项目路径
#
# 假设脚本位于：
#   QIG/scripts/qwen3_vl/当前脚本.sh
#
# 因此 ../.. 是 QIG 项目根目录。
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
# Hugging Face 与运行环境
# ============================================================

export HF_HOME="/path/to/huggingface-cache"
export HF_HUB_CACHE="${HF_HOME}/hub"

# 数据和模型已经下载完成，评测期间固定当前缓存。
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Qwen 视频读取优先使用 Decord。
export FORCE_QWENVL_VIDEO_READER=decord
export VIDEO_READER_BACKEND=decord

export TRANSFORMERS_VERBOSITY=info
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# 不再使用旧的 runtime_patches/sitecustomize。
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"


# ============================================================
# 临时目录与输出目录
# ============================================================

LAUNCHER_DIR="${ROOT_DIR}/.runtime_launchers"

mkdir -p "${LAUNCHER_DIR}"
mkdir -p "${OUTPUT_PATH}"
mkdir -p "$(dirname "${SCALE_PATH}")"
mkdir -p "${HF_HOME}"
mkdir -p "${HF_HUB_CACHE}"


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


# ============================================================
# 打印配置
# ============================================================

echo "============================================================"
echo "Qwen3-VL QIG MVBench evaluation"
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
echo "Video reader: ${FORCE_QWENVL_VIDEO_READER}"
echo "Offline     : ${HF_HUB_OFFLINE}"
echo "============================================================"


# ============================================================
# CUDA 预检
#
# CUDA_VISIBLE_DEVICES=7 后，
# 物理 GPU 7 在 Python 进程内对应 cuda:0。
# ============================================================

echo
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
# 已知短视频预检
# ============================================================

SHORT_VIDEO="${HF_HOME}/mvbench_video/vlnqa/left/1090_frame31.mp4"

if [[ -e "${SHORT_VIDEO}" && -s "${SHORT_VIDEO}" ]]; then
    echo "[MVBench preflight] Known short video exists:"
    ls -lhL "${SHORT_VIDEO}"
else
    echo "[MVBench preflight] Warning: known short video is unavailable:"
    echo "${SHORT_VIDEO}"
fi

echo


# ============================================================
# 创建临时 Python 启动器
# ============================================================

PATCH_LAUNCHER="$(
    mktemp "${LAUNCHER_DIR}/qwen_mvbench_launcher.XXXXXX.py"
)"

cleanup_launcher() {
    rm -f "${PATCH_LAUNCHER}"
}

trap cleanup_launcher EXIT INT TERM


cat > "${PATCH_LAUNCHER}" <<'PY'
from __future__ import annotations

import gc
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path


# ============================================================
# 首先初始化 Torch/CUDA
#
# 不要在此之前导入 torchvision、PyAV 或 Decord。
# ============================================================

import torch


if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable in the Qwen evaluation process."
    )

torch.cuda.set_device(0)

_cuda_probe = torch.zeros(
    1,
    device="cuda:0",
)

print(
    "[CUDA INIT] initialized successfully.",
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
# CUDA 初始化后导入视频模块
# ============================================================

import torchvision.io as torchvision_io

import qwen_vl_utils
import qwen_vl_utils.vision_process as vision_process


print(
    "[QWEN PATCH] Python:",
    sys.executable,
    file=sys.stderr,
    flush=True,
)

print(
    "[QWEN PATCH] qwen_vl_utils:",
    qwen_vl_utils.__file__,
    file=sys.stderr,
    flush=True,
)

print(
    "[QWEN PATCH] vision_process:",
    vision_process.__file__,
    file=sys.stderr,
    flush=True,
)


# ============================================================
# 短视频 nframes 动态限制
#
# 典型错误：
#   nframes should in interval [2, 31], but got 32
#
# Qwen 要求 nframes 是 FRAME_FACTOR 的倍数。
# FRAME_FACTOR 通常为 2。
#
# 因此：
#   31 帧 -> 最大合法值 30
#   15 帧 -> 最大合法值 14
# ============================================================

original_smart_nframes = vision_process.smart_nframes


def safe_smart_nframes(
    ele,
    total_frames,
    video_fps,
):
    patched_ele = dict(ele)

    total_frames = int(total_frames)

    frame_factor = int(
        getattr(
            vision_process,
            "FRAME_FACTOR",
            2,
        )
    )

    max_valid_frames = (
        total_frames // frame_factor
    ) * frame_factor

    if max_valid_frames < frame_factor:
        raise ValueError(
            "Video contains too few frames for Qwen. "
            f"total_frames={total_frames}, "
            f"FRAME_FACTOR={frame_factor}"
        )

    # --------------------------------------------------------
    # 显式传入 nframes 的情况
    # --------------------------------------------------------

    if "nframes" in patched_ele:
        raw_requested = patched_ele["nframes"]

        try:
            requested = int(
                float(raw_requested)
            )
        except (TypeError, ValueError):
            requested = raw_requested

        try:
            rounded_requested = int(
                vision_process.round_by_factor(
                    requested,
                    frame_factor,
                )
            )
        except Exception:
            rounded_requested = int(requested)

        if rounded_requested > total_frames:
            patched_ele["nframes"] = max_valid_frames

            print(
                "[QWEN FRAME PATCH] clamp nframes: "
                f"requested={raw_requested}, "
                f"rounded={rounded_requested}, "
                f"total_frames={total_frames}, "
                f"use={max_valid_frames}",
                file=sys.stderr,
                flush=True,
            )

    # --------------------------------------------------------
    # 通过 max_frames/min_frames 采样的情况
    # --------------------------------------------------------

    else:
        if "max_frames" in patched_ele:
            try:
                requested_max = int(
                    float(patched_ele["max_frames"])
                )
            except (TypeError, ValueError):
                requested_max = max_valid_frames

            if requested_max > max_valid_frames:
                patched_ele["max_frames"] = max_valid_frames

                print(
                    "[QWEN FRAME PATCH] clamp max_frames: "
                    f"requested={requested_max}, "
                    f"total_frames={total_frames}, "
                    f"use={max_valid_frames}",
                    file=sys.stderr,
                    flush=True,
                )

        if "min_frames" in patched_ele:
            try:
                requested_min = int(
                    float(patched_ele["min_frames"])
                )
            except (TypeError, ValueError):
                requested_min = frame_factor

            if requested_min > max_valid_frames:
                patched_ele["min_frames"] = max_valid_frames

                print(
                    "[QWEN FRAME PATCH] clamp min_frames: "
                    f"requested={requested_min}, "
                    f"total_frames={total_frames}, "
                    f"use={max_valid_frames}",
                    file=sys.stderr,
                    flush=True,
                )

    try:
        result = original_smart_nframes(
            patched_ele,
            total_frames=total_frames,
            video_fps=video_fps,
        )

    except ValueError as exc:
        message = str(exc)

        if "nframes should in interval" not in message:
            raise

        result = max_valid_frames

        print(
            "[QWEN FRAME PATCH] interval fallback: "
            f"error={message}, "
            f"total_frames={total_frames}, "
            f"use={result}",
            file=sys.stderr,
            flush=True,
        )

    result = int(result)

    # 最终保险。
    if (
        result > total_frames
        or result < frame_factor
        or result % frame_factor != 0
    ):
        print(
            "[QWEN FRAME PATCH] final correction: "
            f"returned={result}, "
            f"total_frames={total_frames}, "
            f"use={max_valid_frames}",
            file=sys.stderr,
            flush=True,
        )

        result = max_valid_frames

    return result


vision_process.smart_nframes = safe_smart_nframes


print(
    "[QWEN FRAME PATCH] dynamic short-video clamp enabled.",
    file=sys.stderr,
    flush=True,
)


# ============================================================
# 视频路径处理
# ============================================================

def normalize_video_path(
    video_path: object,
) -> str:
    path = str(video_path)

    if path.startswith("file://"):
        path = path[7:]

    return path


def wait_for_video_file(
    video_path: object,
    attempts: int = 8,
) -> str:
    """
    等待 Hugging Face snapshot 链接可见，并返回真实 blob 路径。
    """
    path = normalize_video_path(
        video_path
    )

    last_state = "unknown"

    for attempt in range(1, attempts + 1):
        try:
            exists = os.path.exists(path)
            is_file = os.path.isfile(path)

            size = (
                os.path.getsize(path)
                if is_file
                else 0
            )

            last_state = (
                f"exists={exists}, "
                f"isfile={is_file}, "
                f"size={size}"
            )

            if exists and is_file and size > 0:
                real_path = os.path.realpath(path)

                if (
                    os.path.isfile(real_path)
                    and os.path.getsize(real_path) > 0
                ):
                    return real_path

        except OSError as exc:
            last_state = (
                f"{type(exc).__name__}: {exc}"
            )

        print(
            "[QWEN VIDEO PATCH] video temporarily unavailable: "
            f"attempt={attempt}/{attempts}, "
            f"path={path}, "
            f"state={last_state}",
            file=sys.stderr,
            flush=True,
        )

        gc.collect()
        time.sleep(
            min(0.5 * attempt, 3.0)
        )

    raise FileNotFoundError(
        "Video is unavailable after "
        f"{attempts} checks: {path}; "
        f"last_state={last_state}"
    )


# ============================================================
# PyAV 获取真实视频 FPS
# ============================================================

def probe_fps_with_pyav(
    video_path: object,
) -> float:
    import av

    path = wait_for_video_file(
        video_path
    )

    with av.open(
        path,
        mode="r",
    ) as container:
        video_streams = [
            stream
            for stream in container.streams
            if stream.type == "video"
        ]

        if not video_streams:
            raise RuntimeError(
                f"No video stream found: {path}"
            )

        stream = video_streams[0]

        candidate_rates = (
            getattr(stream, "average_rate", None),
            getattr(stream, "base_rate", None),
            getattr(stream, "guessed_rate", None),
        )

        for rate in candidate_rates:
            if rate is None:
                continue

            try:
                fps = float(rate)
            except (
                TypeError,
                ValueError,
                ZeroDivisionError,
            ):
                continue

            if fps > 0:
                return fps

        frame_count = getattr(
            stream,
            "frames",
            None,
        )

        duration = getattr(
            stream,
            "duration",
            None,
        )

        time_base = getattr(
            stream,
            "time_base",
            None,
        )

        if frame_count and duration and time_base:
            duration_seconds = float(
                duration * time_base
            )

            if duration_seconds > 0:
                fps = (
                    float(frame_count)
                    / duration_seconds
                )

                if fps > 0:
                    return fps

    raise RuntimeError(
        f"PyAV cannot determine FPS: {path}"
    )


# ============================================================
# ffprobe 获取真实视频 FPS
# ============================================================

def probe_fps_with_ffprobe(
    video_path: object,
) -> float:
    path = wait_for_video_file(
        video_path
    )

    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    for line in result.stdout.splitlines():
        value = line.strip()

        if (
            not value
            or value in {"0/0", "N/A"}
        ):
            continue

        try:
            if "/" in value:
                numerator, denominator = (
                    value.split("/", 1)
                )

                numerator = float(numerator)
                denominator = float(denominator)

                if denominator == 0:
                    continue

                fps = numerator / denominator

            else:
                fps = float(value)

        except (
            TypeError,
            ValueError,
            ZeroDivisionError,
        ):
            continue

        if fps > 0:
            return fps

    raise RuntimeError(
        f"ffprobe cannot determine FPS: {path}"
    )


def probe_video_fps(
    video_path: object,
) -> float:
    path = normalize_video_path(
        video_path
    )

    pyav_error = None

    try:
        fps = probe_fps_with_pyav(
            path
        )

        print(
            "[QWEN VIDEO PATCH] FPS recovered with PyAV: "
            f"fps={fps:.6f}, path={path}",
            file=sys.stderr,
            flush=True,
        )

        return fps

    except Exception as exc:
        pyav_error = exc

        print(
            "[QWEN VIDEO PATCH] PyAV FPS probe failed: "
            f"path={path}, "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )

    try:
        fps = probe_fps_with_ffprobe(
            path
        )

        print(
            "[QWEN VIDEO PATCH] FPS recovered with ffprobe: "
            f"fps={fps:.6f}, path={path}",
            file=sys.stderr,
            flush=True,
        )

        return fps

    except Exception as ffprobe_error:
        raise RuntimeError(
            "Unable to determine video FPS. "
            f"path={path}; "
            f"PyAV error={pyav_error}; "
            f"ffprobe error={ffprobe_error}"
        ) from ffprobe_error


# ============================================================
# 修补 torchvision.io.read_video
# ============================================================

original_torchvision_read_video = (
    torchvision_io.read_video
)


def read_video_with_fps_recovery(
    filename,
    *args,
    **kwargs,
):
    real_path = wait_for_video_file(
        filename
    )

    last_error = None

    for attempt in range(1, 5):
        try:
            video, audio, info = (
                original_torchvision_read_video(
                    real_path,
                    *args,
                    **kwargs,
                )
            )

            if video is None:
                raise RuntimeError(
                    "torchvision returned video=None"
                )

            if video.size(0) <= 0:
                raise RuntimeError(
                    "torchvision decoded zero frames"
                )

            break

        except Exception as exc:
            last_error = exc

            print(
                "[QWEN VIDEO PATCH] torchvision read failed: "
                f"attempt={attempt}/4, "
                f"path={real_path}, "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

            gc.collect()
            time.sleep(
                min(0.5 * attempt, 2.0)
            )

    else:
        raise RuntimeError(
            "torchvision failed after 4 attempts. "
            f"path={real_path}; "
            f"last_error={last_error}"
        ) from last_error

    info = dict(
        info or {}
    )

    current_fps = info.get(
        "video_fps",
        None,
    )

    try:
        fps_is_valid = (
            current_fps is not None
            and float(current_fps) > 0
        )
    except (
        TypeError,
        ValueError,
        ZeroDivisionError,
    ):
        fps_is_valid = False

    if not fps_is_valid:
        recovered_fps = probe_video_fps(
            real_path
        )

        info["video_fps"] = float(
            recovered_fps
        )

        print(
            "[QWEN VIDEO PATCH] torchvision returned no "
            "valid video_fps; inserted recovered value: "
            f"fps={recovered_fps:.6f}, "
            f"path={real_path}",
            file=sys.stderr,
            flush=True,
        )

    return video, audio, info


torchvision_io.read_video = (
    read_video_with_fps_recovery
)

if hasattr(
    vision_process,
    "io",
):
    vision_process.io.read_video = (
        read_video_with_fps_recovery
    )


# ============================================================
# 给 Qwen Decord 后端增加重试
# ============================================================

video_backends = getattr(
    vision_process,
    "VIDEO_READER_BACKENDS",
    {},
)

original_decord_backend = (
    video_backends.get("decord")
)

original_torchvision_backend = (
    video_backends.get("torchvision")
)


if original_decord_backend is None:
    raise RuntimeError(
        "qwen_vl_utils has no Decord backend."
    )


def decord_backend_with_retry(
    video_element,
    *args,
    **kwargs,
):
    if not isinstance(video_element, dict):
        return original_decord_backend(
            video_element,
            *args,
            **kwargs,
        )

    patched_element = dict(
        video_element
    )

    original_path = patched_element.get(
        "video"
    )

    if isinstance(original_path, str):
        patched_element["video"] = (
            wait_for_video_file(
                original_path
            )
        )

    last_error = None

    for attempt in range(1, 6):
        try:
            result = original_decord_backend(
                patched_element,
                *args,
                **kwargs,
            )

            if attempt > 1:
                print(
                    "[QWEN VIDEO PATCH] Decord recovered: "
                    f"attempt={attempt}/5, "
                    f"path={patched_element.get('video')}",
                    file=sys.stderr,
                    flush=True,
                )

            return result

        except Exception as exc:
            last_error = exc

            print(
                "[QWEN VIDEO PATCH] Decord failed: "
                f"attempt={attempt}/5, "
                f"path={patched_element.get('video')}, "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

            gc.collect()
            time.sleep(
                min(0.5 * attempt, 2.0)
            )

    # 抛出后，Qwen 的 fetch_video 会回退 torchvision。
    raise RuntimeError(
        "Decord failed after 5 attempts. "
        f"path={patched_element.get('video')}; "
        f"last_error={last_error}"
    ) from last_error


video_backends["decord"] = (
    decord_backend_with_retry
)


# ============================================================
# 给 Qwen torchvision 后端增加重试
# ============================================================

if original_torchvision_backend is None:
    raise RuntimeError(
        "qwen_vl_utils has no torchvision backend."
    )


def torchvision_backend_with_retry(
    video_element,
    *args,
    **kwargs,
):
    last_error = None

    for attempt in range(1, 4):
        try:
            return original_torchvision_backend(
                video_element,
                *args,
                **kwargs,
            )

        except Exception as exc:
            last_error = exc

            print(
                "[QWEN VIDEO PATCH] torchvision backend failed: "
                f"attempt={attempt}/3, "
                f"path={video_element.get('video')}, "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

            gc.collect()
            time.sleep(
                min(0.5 * attempt, 2.0)
            )

    raise RuntimeError(
        "Qwen torchvision backend failed after 3 attempts. "
        f"path={video_element.get('video')}; "
        f"last_error={last_error}"
    ) from last_error


video_backends["torchvision"] = (
    torchvision_backend_with_retry
)


# ============================================================
# 确认后端
# ============================================================

try:
    vision_process.get_video_reader_backend.cache_clear()
except AttributeError:
    pass

selected_backend = (
    vision_process.get_video_reader_backend()
)


print(
    "[QWEN PATCH] installed successfully.",
    file=sys.stderr,
    flush=True,
)

print(
    "[QWEN PATCH] selected backend:",
    selected_backend,
    file=sys.stderr,
    flush=True,
)

print(
    "[QWEN PATCH] Decord retry: 5 attempts.",
    file=sys.stderr,
    flush=True,
)

print(
    "[QWEN PATCH] missing video_fps: "
    "PyAV/ffprobe recovery.",
    file=sys.stderr,
    flush=True,
)

print(
    "[QWEN PATCH] short-video nframes: "
    "dynamic FRAME_FACTOR-aligned clamp.",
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
    "[QWEN PATCH] running target:",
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

echo "[Evaluation] Temporary launcher:"
echo "${PATCH_LAUNCHER}"
echo

cd "${ROOT_DIR}"

set +e

"${PYTHON}" -W ignore \
    "${PATCH_LAUNCHER}" \
    "${MAIN_SCRIPT}" \
    --model qwen3_vl \
    --model_args "pretrained=${MODEL_PATH},device_map=auto,max_pixels=${MAX_PIXELS},max_num_frames=${MAX_NUM_FRAMES},attn_implementation=flash_attention_2" \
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
# 退出状态检查
# ============================================================

if [[ "${PYTHON_EXIT_CODE}" -ne 0 ]]; then
    echo "============================================================"
    echo "[ERROR] Qwen MVBench evaluation failed."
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
echo "Qwen MVBench evaluation completed successfully."
echo "Output: ${OUTPUT_PATH}"
echo "Log:    ${LOG_PATH}"
echo "============================================================"