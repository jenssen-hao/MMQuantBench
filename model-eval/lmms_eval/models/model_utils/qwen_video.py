"""Frame-count handling shared by Qwen3-VL video evaluations."""

from functools import wraps
import logging
import re


def install_short_video_frame_clamp():
    """Clamp an oversized frame request to a valid temporal patch boundary."""
    import qwen_vl_utils.vision_process as vision_process

    original = vision_process.smart_nframes
    if getattr(original, "_mmquantbench_short_video_clamp", False):
        return

    @wraps(original)
    def smart_nframes(element, total_frames, video_fps):
        try:
            return original(element, total_frames=total_frames, video_fps=video_fps)
        except ValueError as error:
            message = str(error)
            match = re.search(r"got\s+(\d+)", message)
            if "nframes should in interval" not in message or match is None:
                raise
            factor = vision_process.FRAME_FACTOR
            requested = int(match.group(1))
            if requested <= total_frames or total_frames < factor:
                raise
            clamped = total_frames // factor * factor
            logging.getLogger(__name__).warning(
                "Clamp video nframes from %s to %s because total_frames=%s",
                requested, clamped, total_frames,
            )
            return clamped

    smart_nframes._mmquantbench_short_video_clamp = True
    vision_process.smart_nframes = smart_nframes
