import copy
from math import cos, sin
import unittest

import numpy as np

from stier.local_review import (
    Fisheye624, Stereo, Window, apply_window, associate, observation, plan,
)


def camera(x, model="pinhole"):
    return {"K": [360, 0, 320, 0, 360, 240, 0, 0, 1], "distortion_model": model,
            "D": [0] * 6 if model == "ds" else [], "T_b_c": [x, 0, 0, 0, 0, 0, 1]}


def roi(box, name):
    return {"bbox_xyxy": box, "physical_track_id": name, "owner_epoch_id": name,
            "candidate_id": name, "local_review": {"source": "sam_qwen"}}


class LocalReviewTest(unittest.TestCase):
    def setUp(self):
        self.stereo = Stereo({"primary": camera(0), "secondary": camera(0.08)})
        self.primary = [310, 230, 330, 250]
        self.secondary = [274, 230, 294, 250]
        self.rival_primary = [310, 300, 330, 320]
        self.rival_secondary = [274, 300, 294, 320]

    def test_rays_gate_depth_and_disambiguate_rival(self):
        self.assertAlmostEqual(self.stereo.error(self.primary, self.secondary), 0)
        self.assertGreater(self.stereo.error(self.secondary, self.primary), 1)
        self.assertGreater(self.stereo.error(self.primary, self.rival_secondary), 0.06)
        ds = Stereo({"primary": camera(0, "ds"), "secondary": camera(0.08, "ds")})
        self.assertAlmostEqual(ds.error(self.primary, self.secondary), 0)

    def test_fisheye624_applies_radial_inverse_and_native_rotation(self):
        config = {**camera(0, "fisheye624"), "width": 640, "height": 480,
                  "projection_params": [360, 320, 240, 0.04, *([0] * 11)],
                  "R_camera_from_native": [[0, -1, 0], [1, 0, 0], [0, 0, 1]]}
        lens = Fisheye624(config)
        theta = 0.55
        np.testing.assert_allclose(lens.ray(320 + 360 * theta * (1 + 0.04 * theta**2), 240),
                                   [0, sin(theta), cos(theta)], atol=1e-10)
        self.assertIsNone(lens.ray(-1, 240))

    def test_plan_prioritizes_a_missing_observation_with_stereo_support(self):
        tracks = {view: {"records": [{"timestamp_ns": frame * 50_000_000,
                   "hands": {"left": roi(self.primary if view == "primary" else self.secondary, view),
                             "right": None}} for frame in range(9)]}
                  for view in ("primary", "secondary")}
        diagnostics = {view: [{"left": (400, None), "right": (0, None)} for _ in range(9)]
                       for view in tracks}
        self.assertEqual(plan(tracks, diagnostics, self.stereo), [])
        tracks["secondary"]["records"][4]["hands"]["left"] = None
        diagnostics["secondary"][4]["left"] = (0, "no_confirmed_target")
        [window] = plan(tracks, diagnostics, self.stereo)
        self.assertEqual(window.anchors, [1, 4, 7])
        self.assertEqual(window.risks, {"left": ["one_view_missing"]})

    def test_missing_observation_preserves_matched_incumbent_and_timeline(self):
        window = Window(0, 1, 2, {"left": ["one_view_missing"]})
        tracks = {view: {"records": [{"source_frame_id": f"{view}:{index}",
                   "timestamp_ns": index * 30_000_000,
                   "hands": {"left": roi(box, view), "right": None}} for index in range(3)]}
                  for view, box in (("primary", self.primary), ("secondary", self.secondary))}
        tracks["secondary"]["records"][1]["hands"]["left"] = None
        original = copy.deepcopy(tracks)
        match = {"primary": {}, "secondary": {1: {"left": roi(self.secondary, "new:secondary")}}}
        reviewed = {"primary": {}, "secondary": {}}
        tracks["secondary"]["records"][1]["timestamp_ns"] += 15_000_000
        self.assertEqual(apply_window(window, tracks, self.stereo, match, reviewed), [])
        tracks["secondary"]["records"][1]["timestamp_ns"] -= 15_000_000
        self.assertEqual(tracks, original)
        self.assertEqual(apply_window(window, tracks, self.stereo, match, reviewed),
                         [{"view": "secondary", "side": "left", "replaced_frames": 1}])
        left = tracks["primary"]["records"][1]
        right = tracks["secondary"]["records"][1]
        self.assertEqual(left["hands"]["left"]["physical_track_id"], "primary")
        self.assertEqual(right["hands"]["left"]["candidate_id"], "new:secondary")
        self.assertEqual(right["source_frame_id"], "secondary:1")
        self.assertEqual(tracks["secondary"]["records"][0], original["secondary"]["records"][0])


    def test_joint_swap_reuses_both_crops_when_geometry_alone_agrees(self):
        current = {
            "primary": {"left": roi(self.rival_primary, "pr"), "right": roi(self.primary, "pl")},
            "secondary": {"left": roi(self.rival_secondary, "sr"), "right": roi(self.secondary, "sl")},
        }
        observed = {
            "primary": {"left": roi(self.primary, "new-pl"), "right": roi(self.rival_primary, "new-pr")},
            "secondary": {"left": roi(self.secondary, "new-sl"), "right": roi(self.rival_secondary, "new-sr")},
        }
        self.assertAlmostEqual(self.stereo.error(self.rival_primary, self.rival_secondary), 0)
        updated = associate(self.stereo, current, observed)
        for view, ids in (("primary", ("pl", "pr")), ("secondary", ("sl", "sr"))):
            for side, name in zip(("left", "right"), ids):
                self.assertEqual(updated[view][side]["candidate_id"], name)
                self.assertEqual(updated[view][side]["bbox_xyxy"], observed[view][side]["bbox_xyxy"])

    def test_lone_view_is_valid_evidence_but_inconsistent_pair_is_not(self):
        current = {view: {"left": None, "right": None} for view in ("primary", "secondary")}
        observed = {"primary": {"left": roi(self.primary, "new")}, "secondary": {}}
        self.assertEqual(associate(self.stereo, current, observed), observed)
        current["secondary"]["left"] = roi(self.rival_secondary, "s")
        self.assertEqual(associate(self.stereo, current, observed), {"primary": {}, "secondary": {}})

    def test_one_instance_cannot_occupy_both_sides(self):
        candidate = roi(self.primary, "confirmed-left")
        current = {"primary": {"left": candidate, "right": None}, "secondary": {"left": None, "right": None}}
        observed = {"primary": {"right": candidate}, "secondary": {}}
        self.assertEqual(associate(self.stereo, current, observed), {"primary": {}, "secondary": {}})

    def test_two_propagated_hands_have_distinct_source_bound_candidate_ids(self):
        rows = [{"camera": "camera2", "native_frame_id": f"frame:{i}", "source_timestamp_ns": i}
                for i in range(3)]
        left = observation(rows, 1, 0, 2, self.primary, None, "H1", "H2")
        right = observation(rows, 1, 0, 2, self.rival_primary, None, "H2", "H1")
        self.assertNotEqual(left["candidate_id"], right["candidate_id"])
        self.assertTrue(left["candidate_id"].startswith("camera2:frame:1:"))
        self.assertEqual(left["last_observed_timestamp_ns"], 0)


if __name__ == "__main__":
    unittest.main()
