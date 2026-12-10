import subprocess
import tempfile
import unittest
from pathlib import Path

from stier.input import prepare, probe, read_json, write_json


class StereoInputTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        calibration = {"width": 64, "height": 48}
        self.manifest = self.root / "sequence.json"
        self.spec = {
            "left": "left.mkv",
            "right": "right.mkv",
            "camera": {"primary": calibration, "secondary": calibration},
        }

    def video(self, name, frames, start_seconds=0):
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                "color=size=64x48:rate=30",
                "-frames:v", str(frames), "-c:v", "ffv1",
                "-output_ts_offset", str(start_seconds), str(self.root / name),
            ],
            check=True,
        )

    def test_keeps_source_identity_and_timestamp_of_each_view(self):
        self.video("left.mkv", 2)
        self.video("right.mkv", 2)
        self.spec["frames"] = [
            {
                "source_frame_id": f"l-{index}",
                "source_timestamp_ns": index * 33_333_333,
                "camera_frames": {"camera3": {"source_frame_id": f"r-{index}"}},
            }
            for index in range(2)
        ]
        write_json(self.manifest, self.spec)
        output = self.root / "prepared"
        self.assertEqual(prepare(self.manifest, output), 2)
        frame = read_json(output / "stereo.json")["frames"][1]
        self.assertEqual(frame["source_frame_id"], "l-1")
        self.assertEqual(frame["source_timestamp_ns"], 33_333_333)
        self.assertEqual(frame["camera_frames"]["camera3"]["source_frame_id"], "r-1")
        self.assertTrue(Path(frame["camera_frames"]["camera3"]["rgb_frame"]).is_file())

    def test_rejects_unpaired_frames(self):
        self.video("left.mkv", 2)
        self.video("right.mkv", 3)
        write_json(self.manifest, self.spec)
        with self.assertRaisesRegex(ValueError, "share a frame clock"):
            prepare(self.manifest, self.root / "prepared")

    def test_rejects_capture_time_mismatch_before_decoding(self):
        self.video("left.mkv", 2)
        self.video("right.mkv", 2)
        self.spec["frames"] = [
            {
                "camera_frames": {
                    "camera2": {"timestamp_ns": 1_000_000_000 + index * 33_333_333},
                    "camera3": {"timestamp_ns": 1_200_000_000 + index * 33_333_333},
                }
            }
            for index in range(2)
        ]
        write_json(self.manifest, self.spec)
        output = self.root / "prepared"
        with self.assertRaisesRegex(ValueError, r"capture timestamps at frame 0.*10 ms"):
            prepare(self.manifest, output)
        self.assertFalse(output.exists())

    def test_accepts_independent_pts_origins_and_preserves_capture_times(self):
        self.video("left.mkv", 2)
        self.video("right.mkv", 2, start_seconds=3)
        self.assertEqual(probe(self.root / "right.mkv")[1][0], 3_000_000_000)
        self.spec["frames"] = [
            {
                "source_timestamp_ns": 1_000_000_000 + index * 33_333_333,
                "camera_frames": {
                    "camera3": {"timestamp_ns": 1_005_000_000 + index * 33_333_333},
                },
            }
            for index in range(2)
        ]
        write_json(self.manifest, self.spec)
        output = self.root / "prepared"
        self.assertEqual(prepare(self.manifest, output), 2)
        frame = read_json(output / "stereo.json")["frames"][0]
        self.assertEqual(frame["camera_frames"]["camera2"]["timestamp_ns"], 1_000_000_000)
        self.assertEqual(frame["camera_frames"]["camera3"]["timestamp_ns"], 1_005_000_000)

    def test_rejects_nonincreasing_capture_times_in_either_view(self):
        self.video("left.mkv", 2)
        self.video("right.mkv", 2)
        for repeated_view in ("camera2", "camera3"):
            with self.subTest(view=repeated_view):
                self.spec["frames"] = [
                    {"camera_frames": {
                        view: {"timestamp_ns": 1_000_000_000 + (0 if view == repeated_view else i * 1_000_000)}
                        for view in ("camera2", "camera3")
                    }}
                    for i in range(2)
                ]
                write_json(self.manifest, self.spec)
                output = self.root / f"prepared-{repeated_view}"
                with self.assertRaisesRegex(ValueError, "Capture timestamps must be strictly increasing"):
                    prepare(self.manifest, output)
                self.assertFalse(output.exists())
