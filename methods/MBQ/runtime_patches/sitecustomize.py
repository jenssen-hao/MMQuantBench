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
