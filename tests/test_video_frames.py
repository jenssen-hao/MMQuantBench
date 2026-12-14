"""Decode real short clips through the shared Qwen3-VL evaluation path."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model-eval"))

from lmms_eval.models.simple.qwen3_vl import Qwen3_VL
from qwen_vl_utils import process_vision_info
from qwen_vl_utils import vision_process


def write_clip(path, frames):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for index in range(frames):
            pixels = np.full((32, 32, 3), index, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class VideoFrameTests(unittest.TestCase):
    def test_shared_adapter_decodes_short_and_normal_clips(self):
        model = SimpleNamespace(min_pixels=1024, max_pixels=1024,
                                fps=None, total_pixels=None, max_num_frames=32)
        with tempfile.TemporaryDirectory() as folder:
            for total_frames, expected in ((31, 30), (64, 32)):
                path = Path(folder) / f"clip_{total_frames}.mp4"
                write_clip(path, total_frames)
                for backend in ("decord", "torchvision"):
                    with self.subTest(total_frames=total_frames, backend=backend):
                        messages = [{"role": "user", "content": [{
                            "type": "video", "video": str(path),
                            **Qwen3_VL._build_video_kwargs(model),
                        }]}]
                        with patch.object(vision_process, "get_video_reader_backend",
                                          return_value=backend):
                            _, videos, _ = process_vision_info(
                                messages, return_video_kwargs=True,
                                image_patch_size=16, return_video_metadata=True)
                        frames, metadata = videos[0]
                        self.assertEqual(frames.shape[0], expected)
                        self.assertEqual(len(metadata["frames_indices"]), expected)
                        self.assertLess(max(metadata["frames_indices"]), total_frames)
                        self.assertEqual(metadata["video_backend"], backend)

    def test_invalid_inputs_still_fail(self):
        with self.assertRaises(ValueError):
            vision_process.smart_nframes({"nframes": 32}, total_frames=1, video_fps=8)
        with self.assertRaises(ValueError):
            vision_process.smart_nframes({"nframes": 0}, total_frames=31, video_fps=8)
        with self.assertRaises(AssertionError):
            vision_process.smart_nframes({"nframes": 32, "fps": 2},
                                        total_frames=31, video_fps=8)


if __name__ == "__main__":
    unittest.main()
