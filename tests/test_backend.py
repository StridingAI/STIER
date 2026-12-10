import tempfile
import unittest
from pathlib import Path

from stier.backend import _inputs
from stier.input import write_json


class BackendInputTest(unittest.TestCase):
    def test_stereo_geometry_receives_flat_intrinsics(self):
        matrix = [[240, 0, 320], [0, 241, 424], [0, 0, 1]]
        calibration = {
            "distortion_model": "pinhole",
            "K": matrix,
            "T_b_c": [0, 0, 0, 0, 0, 0, 1],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "frame.png"
            image.touch()
            views = {}
            for name, camera in (("primary", "camera2"), ("secondary", "camera3")):
                source = {"source_frame_id": camera, "timestamp_ns": 0}
                views[camera] = {**source, "rgb_frame": str(image)}
                write_json(root / f"{name}.json", {
                    "records": [{**source, "hands": {"left": None, "right": None}}],
                })
            write_json(root / "stereo.json", {
                "episode_id": "test",
                "camera": {"primary": calibration, "secondary": calibration},
                "frames": [{
                    "episode_frame_index": 0,
                    "source_frame_id": "camera2",
                    "source_timestamp_ns": 0,
                    "slam_segment_id": "segment_0",
                    "camera_frames": views,
                }],
            })
            timeline, _, _ = _inputs(root, root)
        self.assertEqual(timeline["camera"]["primary"]["K"], [240, 0, 320, 0, 241, 424, 0, 0, 1])
