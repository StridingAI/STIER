"""Recover missing primary-view hands from calibrated secondary HaWoR tracks."""

from bisect import bisect_left
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from stier.input import SYNC_NS
from stier.reconstruction.camera import camera_from_calibration, project_camera
from stier.reconstruction.stereo.contracts import canonical_sha256
from .final_pose import MANO_ROOT_TO_PROJECT_AXES, _matrix
from .fusion import MAX_METRIC_DEPTH_M, MIN_METRIC_DEPTH_M, _model_candidate, _scale_profiles
from .mano_assembly import PROFILE_ID
from .temporal import SIDES, _valid_runs, run_official_temporal_backend


def _secondary_input(timeline, completion, stereo, final, window_dir):
    records = []
    for frame, delivered in zip(timeline["records"], completion["records"], strict=True):
        cameras = frame["camera_frames"]
        secondary = cameras["camera3"]
        synced = abs(secondary["timestamp_ns"] - cameras["camera2"]["timestamp_ns"]) <= SYNC_NS
        context = {key: frame[key] for key in ("episode_id", "slam_segment_id")}
        hands = {}
        for side in SIDES:
            roi = delivered["hands"][side]["delivered_bboxes"].get("camera3")
            hands[side] = {"valid": False}
            if roi is not None and synced:
                track = {key: roi[key] for key in ("owner_epoch_id", "physical_track_id")}
                hands[side] = {
                    "valid": True, "bbox_xyxy": roi["bbox_xyxy"],
                    "physical_track_ids": {"camera3": track["physical_track_id"]},
                    "completion_identity_context": {**context, "side": side, "support": {"camera3": track}},
                }
        records.append({**context, "source_frame_id": secondary["source_frame_id"],
                        "source_rgb": secondary["rgb_frame"], "hands": hands})

    targets = set()
    for side in SIDES:
        for run in _valid_runs(records, side):
            missing = [i for i in run if not final["records"][i]["hands"][side]["all_21_valid"]]
            anchored = any(stereo["records"][i]["hands"][side]["joints"][0]["valid"] for i in run)
            if missing and anchored:
                targets.update((side, i) for i in missing)
            else:
                for i in run:
                    records[i]["hands"][side]["valid"] = False
    return {"records": records, "camera": timeline["camera"]["secondary"],
            "rectification": {"virtual_windows_root": str(window_dir)}}, targets


def _metric_anchor(frame, anchors, timestamps, max_gap):
    index = bisect_left(anchors, frame)
    if index < len(anchors) and anchors[index] == frame:
        return ((frame,), 0.)
    if 0 < index < len(anchors):
        left, right = anchors[index - 1:index + 1]
        if right - left - 1 <= max_gap:
            return ((left, right), (timestamps[frame] - timestamps[left]) / (timestamps[right] - timestamps[left]))
    return ((), 0.)


def _conflicts_with_other_hand(points, hands, side, camera):
    other_side = SIDES[1 - SIDES.index(side)]
    other = hands[other_side].get("bbox_xyxy")
    if other is None:
        return False
    pixels, valid = project_camera(points, camera)

    def inside(box):
        lower, upper = np.asarray(box).reshape(2, 2)
        return valid & ((pixels >= lower) & (pixels <= upper)).all(axis=1)

    other_support = inside(other)
    return bool(other_support[0] and other_support.sum() > inside(hands[side]["bbox_xyxy"]).sum())


def recover_secondary(timeline, completion, stereo, final, final_pose, world, work,
                      source_root, assets, fk, max_gap):
    rectified, targets = _secondary_input(timeline, completion, stereo, final, work / "virtual_windows")
    counts = Counter(eligible_hand_frames=len(targets), recovered_hand_frames=0)
    if not targets:
        return dict(counts)

    # The secondary stream supplies direct observations only.
    secondary, metrics = run_official_temporal_backend(
        rectified, [{"T_W_C2": None}] * len(world), work / "hawor",
        official_source_root=source_root, assets=assets, max_fill_gap_frames=0,
    )
    cameras = timeline["camera"]
    primary = camera_from_calibration(cameras["primary"])
    secondary_camera = camera_from_calibration(cameras["secondary"])
    primary_from_secondary = np.linalg.solve(primary.T_B_C2, secondary_camera.T_B_C2)
    rotation, translation = primary_from_secondary[:3, :3], primary_from_secondary[:3, 3]
    projected = {"records": [{"hands": {
        side: {"joints": [{**joint, "j_c2_m": (np.asarray(joint["j_c2_m"]) - translation) @ rotation}
                           if joint["valid"] else joint for joint in record["hands"][side]["joints"]]}
        for side in SIDES}} for record in stereo["records"]]}
    profiles = _scale_profiles(projected, secondary)
    world_from_primary = [_matrix(row["T_W_C2"]) for row in world]
    timestamps = [row["source_timestamp_ns"] for row in timeline["records"]]

    first_secondary_segment = 1 + max(
        (hand["mano_assembly_mano"]["segment_id"] for row in final["records"]
         for hand in row["hands"].values() if "mano_assembly_mano" in hand),
        default=-1,
    )
    for side_index, side in enumerate(SIDES):
        candidates = []
        for run in _valid_runs(rectified["records"], side):
            anchors = {i: projected["records"][i]["hands"][side]["joints"][0]["j_c2_m"]
                       for i in run if projected["records"][i]["hands"][side]["joints"][0]["valid"]}
            anchor_frames = list(anchors)
            for i in run:
                if (side, i) not in targets or not secondary["direct_valid"][side_index, i]:
                    continue
                counts["direct_hand_frames"] += 1
                wrist = secondary["joints"][side_index, i, 0]
                frames, alpha = _metric_anchor(i, anchor_frames, timestamps, max_gap)
                metric_wrist = None
                source = "depth_profile"
                if len(frames) == 1:
                    metric_wrist, source = anchors[i], "stereo_wrist"
                elif len(frames) == 2:
                    left, right = frames
                    positions = [anchors[left], anchors[right]]
                    transforms = [world_from_primary[j] for j in (left, i, right)]
                    if all(transform is not None for transform in transforms):
                        first, current, last = [transform @ primary_from_secondary for transform in transforms]
                        p, q = [transform[:3, :3] @ point + transform[:3, 3]
                                for transform, point in zip((first, last), positions, strict=True)]
                        depth = (current[:3, :3].T @ ((1 - alpha) * p + alpha * q - current[:3, 3]))[2]
                    else:
                        depth = (1 - alpha) * positions[0][2] + alpha * positions[1][2]
                    metric_wrist, source = wrist * (depth / wrist[2]), "stereo_endpoint_depth"
                identity = secondary["identity"][side_index, i]
                candidate, reason = _model_candidate(
                    secondary, profiles, i, side_index, "direct",
                    {"owner_identity_id": identity, "camera2_wrist_ray_c2": wrist}, translation=metric_wrist,
                )
                if candidate is None:
                    counts[reason] += 1
                    continue
                candidate["root_orient"] = Rotation.from_matrix(
                    rotation @ Rotation.from_rotvec(candidate["root_orient"]).as_matrix()).as_rotvec()
                candidate["translation_c2_m"] = rotation @ candidate["translation_c2_m"] + translation
                candidates.append((i, run[0], source, candidate))
        if not candidates:
            continue
        roots, poses, betas = (np.stack([candidate[key] for _, _, _, candidate in candidates])
                              for key in ("root_orient", "hand_pose", "betas"))
        joints = fk(side, np.zeros_like(roots), roots, poses, betas)
        for (i, start, source, candidate), points in zip(candidates, joints, strict=True):
            wrist = candidate["translation_c2_m"]
            scale = candidate["scale"]
            points = wrist + scale * (points - points[0])
            if not (np.isfinite(points).all()
                    and ((points[:, 2] >= MIN_METRIC_DEPTH_M) & (points[:, 2] <= MAX_METRIC_DEPTH_M)).all()):
                counts["primary_depth_out_of_range"] += 1
                continue
            if _conflicts_with_other_hand((points - translation) @ rotation,
                                          rectified["records"][i]["hands"], side, secondary_camera):
                counts["secondary_view_identity_conflict"] += 1
                continue
            hand = final["records"][i]["hands"][side]
            state = "temporal_mano_direct_secondary"
            root = candidate["root_orient"]
            local = np.eye(4)
            local[:3, :3] = Rotation.from_rotvec(root).as_matrix() @ MANO_ROOT_TO_PROJECT_AXES[side]
            local[:3, 3] = wrist
            transform = world_from_primary[i]
            hand.update(state="valid", valid_joint_count=21, all_21_valid=True)
            for joint, point in zip(hand["joints"], points, strict=True):
                joint.update(valid=True, world_valid=transform is not None, failure_reasons=[],
                             j_c2_m=point.tolist(),
                             j_w_m=(transform[:3, :3] @ point + transform[:3, 3]).tolist()
                             if transform is not None else None)
            hand["mano_assembly_mano"] = {
                "profile_id": PROFILE_ID,
                "segment_id": first_secondary_segment + side_index * len(world) + start, "side": side,
                "coordinate_frame": "camera2_optical", "unit": "metre",
                "root_axis_angle": root.tolist(), "pose_axis_angle": candidate["hand_pose"].tolist(),
                "betas": candidate["betas"].tolist(), "scale": scale,
                "translation_wrist_c2_m": wrist.tolist(), "project_root_matrix": local[:3, :3].tolist(),
                "root_state": state, "parameter_source": "direct_secondary",
                "translation_state": source, "observation_source": state, "observation_variance_m2": None,
            }
            final_pose["records"][i]["hands"][side] = {
                "state": state, "c2": {"valid": True, "T": local.tolist()},
                "world": {"valid": transform is not None,
                          "T": (transform @ local).tolist() if transform is not None else None},
            }
            counts["recovered_hand_frames"] += 1
            counts[source] += 1
    if counts["recovered_hand_frames"]:
        final["joint_contract"] += "; secondary-view fallback uses tracked HaWoR shape and calibrated translation"
    final_pose["canonical_joints_semantic_sha256"] = canonical_sha256(final)
    return {**counts, "windows": metrics["direct_window_calls"]}
