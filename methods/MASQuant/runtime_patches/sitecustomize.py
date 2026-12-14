import time
import gc

# ------------------------------------------------------------
# Patch 1: make decord.VideoReader robust for InternVL MVBench
# ------------------------------------------------------------
try:
    import decord
    import decord.video_reader as decord_video_reader

    _OldVideoReader = decord.VideoReader

    def _RetryVideoReader(uri, *args, **kwargs):
        last_error = None

        for i in range(8):
            try:
                return _OldVideoReader(uri, *args, **kwargs)
            except Exception as e:
                last_error = e
                print(
                    f"[runtime patch] decord.VideoReader failed, retry {i + 1}/8: {uri} | {e}",
                    flush=True,
                )
                gc.collect()
                time.sleep(2)

        print(
            f"[runtime patch] decord.VideoReader final failed after retries: {uri}",
            flush=True,
        )
        raise last_error

    # This is important because internvl3.py usually does:
    # from decord import VideoReader, cpu
    decord.VideoReader = _RetryVideoReader
    decord_video_reader.VideoReader = _RetryVideoReader

    print("[runtime patch] decord.VideoReader retry patch installed", flush=True)

except Exception as error:
    print(f"[runtime patch] decord retry patch skipped: {error}", flush=True)


# ------------------------------------------------------------
# Patch 2: keep your original qwen_vl_utils smart_nframes patch
# Harmless for InternVL; useful if the same script style is reused.
# ------------------------------------------------------------
try:
    import re
    import qwen_vl_utils.vision_process as vp

    old_smart_nframes = vp.smart_nframes

    def patched_smart_nframes(ele, total_frames=None, video_fps=None):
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

            if total_frames is not None and requested > total_frames and total_frames >= frame_factor:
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
    print(f"[runtime patch] qwen_vl_utils patch skipped: {error}", flush=True)
