import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stier.frontend import run
from stier.input import read_json, write_json
from stier.local_review import Stereo
from stier.stereo_review import (
    agree_with_witness, agreed_side, apply_side, confirmation_packets, review_packets,
    anchored_side, single_hand_view, swap_pair, temporal_evidence, track_bindings, witness_frames,
)


def camera(x):
    return {"K": [360, 0, 320, 0, 360, 240, 0, 0, 1], "T_b_c": [x, 0, 0, 0, 0, 0, 1]}


def hand(box, track):
    return {"bbox_xyxy": box, "physical_track_id": track, "owner_epoch_id": track}


class StereoReviewTest(unittest.TestCase):
    def test_frontend_writes_reassociated_tracks_before_reconstruction(self):
        calibration = {
            "primary": dict(camera(0), width=640, height=480),
            "secondary": dict(camera(0.08), width=640, height=480),
        }
        tracks = {
            view: {"records": [{"hands": {"left": None, "right": hand([20, 20, 40, 40], view)}}], "stats": {}}
            for view in calibration
        }

        def correct(_runtime, outputs, _stereo):
            self.assertEqual(outputs, tracks)
            hands = outputs["primary"]["records"][0]["hands"]
            hands["left"], hands["right"] = hands["right"], None
            return {"primary": 1}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "stereo.json", {"camera": calibration})
            with (
                patch("stier.frontend.prepare_samples", side_effect=lambda *_: [{"source_timestamp_ns": 0}]),
                patch("stier.frontend.anchor_requests", return_value=[]),
                patch("stier.frontend.run_sam"),
                patch("stier.frontend.track", return_value=tracks),
                patch("stier.frontend.recover_tracks", return_value={"windows": [], "additional_sam_anchors": 0}),
                patch("stier.frontend.reassociate", side_effect=correct),
            ):
                run(root, root / "tracks", {})
            observed = read_json(root / "tracks/primary.json")
            self.assertEqual(observed["stats"]["positive_frames"], {"left": 1, "right": 0})
            self.assertEqual(observed["records"][0]["hands"]["left"]["physical_track_id"], "primary")

    def test_conflict_links_two_fragments_and_preserves_physical_identity(self):
        tracks = {
            "primary": {"records": [
                {"timestamp_ns": i * 50_000_000, "hands": {
                    "left": None, "right": hand([310, 230, 330, 250], f"p{i // 12}")}}
                for i in range(24)
            ]},
            "secondary": {"records": [
                {"timestamp_ns": i * 50_000_000, "hands": {
                    "left": hand([274, 230, 294, 250], "s"), "right": None}}
                for i in range(24)
            ]},
        }
        stereo = Stereo({"primary": camera(0), "secondary": camera(0.08)})
        groups = track_bindings(tracks, stereo, disagreement=True)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 24)
        self.assertEqual(len({m.index for packet in review_packets(groups[0]) for m in packet}), 9)
        first = review_packets(groups[0])
        confirm = confirmation_packets(groups[0], first)
        self.assertEqual(len({m.index for packet in [*first, *confirm] for m in packet}), 18)
        self.assertIsNone(agreed_side(["left", "right", "left"]))
        self.assertIsNone(agreed_side(["left", "right", "left"], ["right", "right", "left"]))
        self.assertEqual(agreed_side(["left", "right", "left"], ["left", "left", "right"]), "left")
        self.assertEqual(agreed_side(["left", None, "left"]), "left")
        original = copy.deepcopy(tracks["secondary"])
        self.assertEqual(apply_side(tracks, groups[0], "left"), {"primary": 24})
        self.assertEqual(tracks["secondary"], original)
        self.assertEqual(tracks["primary"]["records"][-1]["hands"]["left"]["physical_track_id"], "p1")
        self.assertFalse(track_bindings(tracks, stereo, disagreement=True))
        self.assertEqual(len(track_bindings(tracks, stereo, disagreement=False)), 1)

    def test_control_cannot_trigger_when_incumbent_matches(self):
        rows = {"primary": {}, "secondary": {}}
        for view, x in (("primary", 310), ("secondary", 274)):
            rows[view]["records"] = [
                {"timestamp_ns": i * 50_000_000, "hands": {
                    "left": hand([x, 230, x+20, 250], "left"),
                    "right": hand([x, 275, x+20, 295], "right")}}
                for i in range(12)
            ]
        stereo = Stereo({"primary": camera(0), "secondary": camera(0.08)})
        self.assertEqual(track_bindings(rows, stereo, disagreement=True), [])
        self.assertEqual(len(track_bindings(rows, stereo, disagreement=False)), 2)

    def test_replacement_requires_a_single_hand_in_the_other_view(self):
        tracks = {
            view: {"records": [
                {"timestamp_ns": i * 50_000_000, "hands": hands.copy()}
                for i in range(12)
            ]}
            for view, hands in {
                "primary": {"left": None, "right": hand([310, 230, 330, 250], "p")},
                "secondary": {"left": hand([274, 230, 294, 250], "s"),
                              "right": hand([274, 310, 294, 330], "unpaired")},
            }.items()
        }
        stereo = Stereo({"primary": camera(0), "secondary": camera(0.08)})
        groups = track_bindings(tracks, stereo, disagreement=True)
        self.assertEqual(len(groups[0]), 12)
        self.assertEqual(single_hand_view(tracks, groups[0]), 0)
        packets = review_packets(groups[0])
        self.assertEqual(len({m.index for packet in packets for m in packet}
                             | {m.index for m in witness_frames(groups[0], packets)}), 12)
        self.assertEqual(apply_side(copy.deepcopy(tracks), groups[0], "right"), {"secondary": 12})
        for row in tracks["primary"]["records"]:
            row["hands"]["left"] = hand([310, 360, 330, 380], "another")
        self.assertEqual(track_bindings(tracks, stereo, disagreement=True), [])

    def test_witness_only_confirms_the_view_that_kept_one_hand(self):
        first, second = ["left", "right", "right"], ["left", "right", "left"]
        self.assertEqual(agree_with_witness("right", first, second, ["right"] * 3), "right")
        self.assertIsNone(agree_with_witness("right", first, second, ["left"] * 3))
        self.assertIsNone(agree_with_witness("right", first, [None] * 3, ["right"] * 3))


    def test_two_hand_assignment_swaps_both_tracks_only_when_unique(self):
        tracks = {
            view: {"records": [
                {"timestamp_ns": i * 50_000_000, "hands": {
                    a: hand([x, y, x + 20, y + 20], f"{view}-{a}")
                    for a, y in zip(("left", "right"), ys, strict=True)
                }}
                for i in range(12)
            ]}
            for view, x, ys in (("primary", 310, (185, 290)), ("secondary", 274, (290, 185)))
        }
        stereo = Stereo({"primary": camera(0), "secondary": camera(0.08)})
        self.assertEqual(temporal_evidence(tracks, stereo)[1], [list(range(12))])
        initial = copy.deepcopy(tracks["secondary"]["records"][0]["hands"])
        self.assertEqual(swap_pair(tracks, list(range(12)), "secondary"), {"secondary": 24})
        final = tracks["secondary"]["records"][0]["hands"]
        self.assertEqual(final["left"]["physical_track_id"], initial["right"]["physical_track_id"])
        self.assertEqual(final["right"]["bbox_xyxy"], initial["left"]["bbox_xyxy"])
        self.assertEqual(temporal_evidence(tracks, stereo)[1], [])

    def test_same_physical_track_can_inherit_an_anchor_after_a_conflict(self):
        stereo = Stereo({"primary": camera(0), "secondary": camera(0.08)})
        tracks = {
            "primary": {"records": [
                {"timestamp_ns": i * 50_000_000, "hands": {
                    "left": hand([310, 290, 330, 310], "p-left"),
                    "right": hand([310, 185, 330, 205], "p-right")}} for i in range(24)
            ]},
            "secondary": {"records": [
                {"timestamp_ns": i * 50_000_000, "hands": {
                    "left": hand([274, 185, 294, 205], "s-first") if i < 12 else None,
                    "right": None if i < 12 else hand([274, 185, 294, 205], "s-last")}}
                for i in range(24)
            ]},
        }
        conflicts = track_bindings(tracks, stereo, disagreement=True)
        anchors, _ = temporal_evidence(tracks, stereo)
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(anchored_side(tracks, conflicts[0], anchors), "right")
        self.assertEqual(apply_side(tracks, conflicts[0], "right"), {"secondary": 12})
        self.assertEqual(tracks["primary"]["records"][0]["hands"]["left"]["physical_track_id"], "p-left")
