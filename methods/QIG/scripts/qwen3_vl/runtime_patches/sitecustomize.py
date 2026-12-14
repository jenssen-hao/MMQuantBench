import re

import qwen_vl_utils.vision_process as vision_process


_original_smart_nframes = vision_process.smart_nframes


def patched_smart_nframes(element, total_frames, video_fps):
    try:
        return _original_smart_nframes(element, total_frames=total_frames, video_fps=video_fps)
    except ValueError as error:
        match = re.search(r"got\s+(\d+)", str(error))
        if "nframes should in interval" not in str(error) or match is None:
            raise

        frame_factor = getattr(vision_process, "FRAME_FACTOR", 2)
        requested = int(match.group(1))
        if requested <= total_frames or total_frames < frame_factor:
            raise

        clamped = max(frame_factor, (total_frames // frame_factor) * frame_factor)
        print(
            f"[runtime patch] Clamp video nframes from {requested} to {clamped} "
            f"because total_frames={total_frames}",
            flush=True,
        )
        return clamped


vision_process.smart_nframes = patched_smart_nframes
