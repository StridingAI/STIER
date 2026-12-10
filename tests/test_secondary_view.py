import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from stier.reconstruction.camera import camera_from_calibration
from stier.reconstruction.motion.secondary_view import _conflicts_with_other_hand, _secondary_input, recover_secondary
from stier.reconstruction.motion.temporal import _identity_matrix


class SecondaryViewTest(unittest.TestCase):
    def setUp(self):
        self.rotation = Rotation.from_euler("z", 30, degrees=True)
        self.offset = np.array([0.10, 0, 0])
        self.joints = np.zeros((21, 3))
        self.joints[:, 0] = np.linspace(0.02, 0.10, 21)
        self.joints[:, 2] = 0.40
        calibrated = self.rotation.apply(self.joints) + self.offset
        calibration = {"distortion_model": "pinhole", "width": 640, "height": 480,
                       "K": [320, 0, 320, 0, 320, 240, 0, 0, 1]}
        self.timeline = {
            "camera": {
                "primary": dict(calibration, T_b_c=[0, 0, 0, 0, 0, 0, 1]),
                "secondary": dict(calibration, T_b_c=[*self.offset, *self.rotation.as_quat()]),
            }, "records": [],
        }
        self.completion = {"records": []}
        self.stereo = {"records": []}
        self.final = {"records": [], "joint_contract": "primary MANO FK"}
        self.poses = {"records": []}
        self.world = []
        for i in range(3):
            timestamp = 20_000_000 * i
            self.timeline["records"].append({
                "episode_id": "episode", "slam_segment_id": "segment", "source_timestamp_ns": timestamp,
                "camera_frames": {
                    "camera2": {"timestamp_ns": timestamp},
                    "camera3": {"timestamp_ns": timestamp, "source_frame_id": "secondary-" + str(i),
                                "rgb_frame": "secondary.jpg"},
                },
            })
            roi = {"bbox_xyxy": [10, 10, 100, 100], "physical_track_id": "track",
                   "owner_epoch_id": "owner"}
            self.completion["records"].append({
                "hands": {"left": {"delivered_bboxes": {"camera3": roi}},
                          "right": {"delivered_bboxes": {}}},
            })
            stereo = {"joints": [{"valid": i != 1, "j_c2_m": p.tolist()} for p in calibrated]}
            empty = {"joints": [{"valid": False} for _ in range(21)]}
            self.stereo["records"].append({"hands": {"left": stereo, "right": empty}})
            self.final["records"].append({"hands": {
                "left": dict(copy.deepcopy(stereo), all_21_valid=i != 1),
                "right": dict(copy.deepcopy(empty), all_21_valid=False),
            }})
            self.poses["records"].append({"hands": {"left": {}, "right": {}}})
            transform = np.eye(4)
            transform[1, 3] = 0.10
            self.world.append({"T_W_C2": transform.tolist()})

    def test_only_missing_hand_uses_transformed_secondary_pose(self):
        def infer(rectified, world, *args, **kwargs):
            self.assertTrue(all(frame["T_W_C2"] is None for frame in world))
            return {
                "identity": _identity_matrix(rectified["records"]),
                "direct_valid": np.array([[True] * 3, [False] * 3]),
                "root": np.zeros((2, 3, 3)), "pose": np.zeros((2, 3, 45)),
                "betas": np.zeros((2, 3, 10)),
                "joints": np.broadcast_to(self.joints, (2, 3, 21, 3)),
            }, {"direct_window_calls": 1}

        def fk(side, translation, root, pose, betas):
            return Rotation.from_rotvec(root).apply(self.joints)[None]

        before = copy.deepcopy(self.final)
        with patch("stier.reconstruction.motion.secondary_view.run_official_temporal_backend", infer):
            metrics = recover_secondary(self.timeline, self.completion, self.stereo, self.final,
                                        self.poses, self.world, Path("secondary"), None, {}, fk, 10)
        self.assertEqual(metrics["recovered_hand_frames"], 1)
        self.assertEqual(self.final["records"][0], before["records"][0])
        self.assertEqual(self.final["records"][2], before["records"][2])
        result = self.final["records"][1]["hands"]["left"]
        points = self.rotation.apply(self.joints) + self.offset
        np.testing.assert_allclose([j["j_c2_m"] for j in result["joints"]], points, atol=1e-8)
        np.testing.assert_allclose([j["j_w_m"] for j in result["joints"]], points + [0, 0.1, 0], atol=1e-8)
        self.assertEqual(result["mano_assembly_mano"]["parameter_source"], "direct_secondary")
        self.assertEqual(result["mano_assembly_mano"]["translation_state"], "stereo_endpoint_depth")
        self.assertTrue(self.poses["records"][1]["hands"]["left"]["world"]["valid"])

    def test_secondary_target_needs_sync_and_same_track_anchor(self):
        frame = self.timeline["records"][1]["camera_frames"]["camera3"]
        frame["timestamp_ns"] += 11_000_000
        inputs = self.timeline, self.completion, self.stereo, self.final, Path("secondary")
        self.assertFalse(_secondary_input(*inputs)[1])
        frame["timestamp_ns"] -= 11_000_000
        self.completion["records"][1]["hands"]["left"]["delivered_bboxes"]["camera3"][
            "owner_epoch_id"] = "different-epoch"
        self.assertFalse(_secondary_input(*inputs)[1])

    def test_secondary_pose_supported_by_opposite_box_is_rejected(self):
        camera = camera_from_calibration(self.timeline["camera"]["secondary"])
        hands = {"left": {"bbox_xyxy": [330, 215, 357, 265]},
                 "right": {"bbox_xyxy": [330, 215, 430, 265]}}
        self.assertTrue(_conflicts_with_other_hand(self.joints, hands, "left", camera))
        self.assertFalse(_conflicts_with_other_hand(self.joints, hands, "right", camera))


if __name__ == "__main__":
    unittest.main()
