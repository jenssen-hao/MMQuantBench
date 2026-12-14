#!/usr/bin/env bash
set -euo pipefail

cd /path/to/benchmark/methods/MBQ

export CUDA_VISIBLE_DEVICES=4
export FORCE_QWENVL_VIDEO_READER=decord
export VIDEO_READER_BACKEND=decord
export PYTHONUNBUFFERED=1
export TRANSFORMERS_VERBOSITY=info
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Runtime-only patch:
# 保持 max_num_frames=32 不变；
# 如果某个短视频不足 32 帧，则自动 clamp 到合法帧数，例如 31 -> 30。
PATCH_DIR="./runtime_patches"
mkdir -p "$PATCH_DIR"

cat > "$PATCH_DIR/sitecustomize.py" <<'PY'
try:
    import re
    import qwen_vl_utils.vision_process as vp

    old_smart_nframes = vp.smart_nframes

    def patched_smart_nframes(ele, total_frames, video_fps):
        try:
            return old_smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
        except ValueError as error:
            message = str(error)

            if "nframes should in interval" not in message:
                raise

            frame_factor = getattr(vp, "FRAME_FACTOR", 2)

            match = re.search(r"got\s+(\d+)", message)
            if match is None:
                raise

            requested = int(match.group(1))

            if requested > total_frames and total_frames >= frame_factor:
                clamped = (total_frames // frame_factor) * frame_factor
                clamped = max(frame_factor, min(clamped, total_frames))

                print(
                    f"[runtime patch] Clamp video nframes from {requested} to {clamped} "
                    f"because total_frames={total_frames}",
                    flush=True,
                )

                return clamped

            raise

    vp.smart_nframes = patched_smart_nframes
    print("[runtime patch] qwen_vl_utils smart_nframes patched", flush=True)

except Exception as error:
    print(f"[runtime patch] skipped: {error}", flush=True)
PY

export PYTHONPATH="$PATCH_DIR:${PYTHONPATH:-}"

python3 -W ignore eval_general.py \
    --model qwen3_vl \
    --model_args pretrained="/path/to/models/Qwen3-VL-32B-Instruct",max_pixels=786432,max_num_frames=32,attn_implementation=flash_attention_2 \
    --tasks mvbench \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix qwen3_vl_32B_mbq_w8a8 \
    --output_path "/path/to/benchmark/methods/MBQ/results_qwen3vl_32B_w8a8/mvbench" \
    --method mbq \
    --pseudo_quant \
    --w_bit 8 \
    --a_bit 8 \
    --scale_path "/path/to/benchmark/methods/MBQ/scale_cache/mbq/qwen3vl_32B_w8a8.pt" \
    --verbosity DEBUG 2>&1 | tee qwen3vl_32B_mvbench_debug.log