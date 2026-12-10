from __future__ import annotations
from collections import defaultdict
import json
from typing import Any
import numpy as np
from stier.reconstruction.stereo_geometry import SIDES
from stier.reconstruction.camera import camera_from_calibration, unproject_camera
from stier.reconstruction.stereo.geometry import StereoThresholds
from stier.reconstruction.stereo.selection import completion_identity_hand
from stier.reconstruction.stereo.stereo_hand_joints import triangulate_hand_pair
from .temporal import owner_identity_id, stereo_pair_identity_id


PALM_INDICES = (0, 1, 5, 9, 13, 17)


BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


MIN_DEPTH_PROFILE_FRAMES = 12


MIN_RAW_DEPTH_SPAN_M = 0.05


MIN_DEPTH_SLOPE = 0.25


MAX_DEPTH_SLOPE = 4.0


MAX_DEPTH_RESIDUAL_P95_M = 0.05


MAX_DEPTH_EXTRAPOLATION_FRACTION = 0.10


MIN_METRIC_DEPTH_M = 0.05


MAX_METRIC_DEPTH_M = 3.0


MAX_WRIST_VELOCITY_M_S = 0.6


MAX_ENDPOINT_PALM_RESIDUAL_M = 0.08


MAX_UNANCHORED_ENDPOINT_PALM_RESIDUAL_M = 0.04


MIN_BONE_LENGTH_RATIO = 0.5


MAX_BONE_LENGTH_RATIO = 2.0


def collect_current_stereo_measurements(
    timeline: dict[str, Any],
    completion: dict[str, Any],
    crop_cache: Any,
) -> dict[tuple[int, str], dict[str, Any]]:
    output = {}
    thresholds = StereoThresholds()
    camera2, camera3 = timeline["camera"]["primary"], timeline["camera"]["secondary"]
    camera2_model = camera_from_calibration(camera2)
    for frame_index, (timeline_record, completion_record) in enumerate(
        zip(timeline["records"], completion["records"], strict=True)
    ):
        for side in SIDES:
            delivered = completion_identity_hand(timeline, completion, frame_index, side)
            identity_record = {
                "episode_id": timeline_record.get("episode_id", timeline.get("episode_id")),
                "slam_segment_id": timeline_record.get("slam_segment_id", timeline.get("slam_segment_id")),
                "hands": {side: delivered},
            }
            owner_identity = owner_identity_id(identity_record, side)
            delivered_bboxes = delivered.get("delivered_bboxes") or {}
            camera2_bbox = delivered_bboxes.get("camera2")
            if owner_identity is None or not isinstance(camera2_bbox, dict):
                continue
            camera_record = timeline_record["camera_frames"]["camera2"]
            try:
                camera2_hand = crop_cache.resolve(
                    frame_index=frame_index,
                    source_frame_id=camera_record["source_frame_id"],
                    side=side,
                    view="camera2",
                    delivered_bbox=camera2_bbox,
                    rgb_frame=camera_record["rgb_frame"],
                    completion_gap_id=delivered.get("completion_gap_id"),
                )
            except (KeyError, RuntimeError, TypeError, ValueError):
                continue
            wrist_2d = None
            joints_2d = (camera2_hand or {}).get("joints_2d")
            if isinstance(joints_2d, dict):
                wrist_2d = joints_2d.get("wrist")
            elif isinstance(joints_2d, list) and joints_2d:
                wrist_2d = joints_2d[0]
            try:
                pixels = np.asarray([wrist_2d], dtype=np.float64)
            except (TypeError, ValueError):
                pixels = np.empty((0, 2), dtype=np.float64)
            ray = None
            if pixels.shape == (1, 2) and np.isfinite(pixels).all():
                rays, ray_valid = unproject_camera(pixels, camera2_model)
                if bool(ray_valid[0]) and np.isfinite(rays[0]).all() and rays[0, 2] > 1e-6:
                    ray = rays[0]
            measurement: dict[str, Any] = {
                "owner_identity_id": owner_identity,
                "stereo_pair_identity_id": stereo_pair_identity_id(identity_record, side),
                "camera2_wrist_ray_c2": ray,
                "stereo_joints": {},
                "stereo_quality": {},
            }
            camera3_bbox = delivered_bboxes.get("camera3")
            if measurement["stereo_pair_identity_id"] and isinstance(camera3_bbox, dict):
                camera_record = timeline_record["camera_frames"]["camera3"]
                try:
                    camera3_hand = crop_cache.resolve(
                        frame_index=frame_index,
                        source_frame_id=camera_record["source_frame_id"],
                        side=side,
                        view="camera3",
                        delivered_bbox=camera3_bbox,
                        rgb_frame=camera_record["rgb_frame"],
                        completion_gap_id=delivered.get("completion_gap_id"),
                    )
                except (KeyError, RuntimeError, TypeError, ValueError):
                    camera3_hand = None
                joints = triangulate_hand_pair(camera2_hand, camera3_hand, camera2, camera3, None, thresholds)
                for index, item in enumerate(joints):
                    if index not in PALM_INDICES or item.get("valid") is not True or item.get("source") != "observed_stereo":
                        continue
                    measurement["stereo_joints"][index] = np.asarray(item["j_c2_m"], dtype=np.float64)
                    measurement["stereo_quality"][index] = {
                        name: item.get(name)
                        for name in (
                            "max_reprojection_error_px",
                            "ray_residual_m",
                            "triangulation_angle_deg",
                            "range_c2_m",
                        )
                    }
            if ray is not None or measurement["stereo_joints"]:
                output[(frame_index, side)] = measurement
    return output


def _robust_affine_profile(raw_depth: list[float], metric_depth: list[float]) -> dict[str, Any]:
    x = np.asarray(raw_depth, dtype=np.float64)
    y = np.asarray(metric_depth, dtype=np.float64)
    profile: dict[str, Any] = {
        "valid": False,
        "sample_count": int(len(x)),
        "inlier_count": 0,
        "failure_reasons": [],
    }
    if len(x) < MIN_DEPTH_PROFILE_FRAMES:
        profile["failure_reasons"].append("metric_depth_calibration_frames_insufficient")
        return profile
    low, high = np.percentile(x, [5, 95])
    profile.update({"raw_depth_p05_m": float(low), "raw_depth_p95_m": float(high), "raw_depth_span_m": float(high - low)})
    if high - low < MIN_RAW_DEPTH_SPAN_M:
        profile["failure_reasons"].append("metric_depth_calibration_span_insufficient")
        return profile
    keep = np.ones(len(x), dtype=np.bool_)
    slope = intercept = 0.0
    for _ in range(4):
        design = np.column_stack((x[keep], np.ones(int(keep.sum()))))
        slope, intercept = np.linalg.lstsq(design, y[keep], rcond=None)[0]
        residual = y - (slope * x + intercept)
        center = float(np.median(residual[keep]))
        mad = float(np.median(np.abs(residual[keep] - center)))
        next_keep = np.abs(residual - center) <= max(0.01, 3.0 * 1.4826 * mad)
        if int(next_keep.sum()) < MIN_DEPTH_PROFILE_FRAMES:
            keep = next_keep
            break
        if np.array_equal(next_keep, keep):
            break
        keep = next_keep
    if int(keep.sum()) < MIN_DEPTH_PROFILE_FRAMES:
        profile["inlier_count"] = int(keep.sum())
        profile["failure_reasons"].append("metric_depth_calibration_inliers_insufficient")
        return profile
    residual = np.abs(y[keep] - (slope * x[keep] + intercept))
    profile.update(
        {
            "inlier_count": int(keep.sum()),
            "slope": float(slope),
            "intercept_m": float(intercept),
            "residual_p50_m": float(np.percentile(residual, 50)),
            "residual_p95_m": float(np.percentile(residual, 95)),
        }
    )
    if not MIN_DEPTH_SLOPE <= slope <= MAX_DEPTH_SLOPE:
        profile["failure_reasons"].append("metric_depth_calibration_slope_implausible")
    if profile["residual_p95_m"] > MAX_DEPTH_RESIDUAL_P95_M:
        profile["failure_reasons"].append("metric_depth_calibration_residual_above_maximum")
    profile["valid"] = not profile["failure_reasons"]
    return profile


def _observed_scale_joints(hand: dict[str, Any]) -> dict[int, np.ndarray]:
    joints = hand.get("joints")
    if not isinstance(joints, list) or len(joints) != 21:
        return {}
    output = {}
    for index, item in enumerate(joints):
        # The observed canonical contract already incorporates stereo validity;
        # its serialized joints omit the upstream source and geometry diagnostics.
        if item.get("valid") is not True:
            continue
        point = np.asarray(item.get("j_c2_m"), dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            continue
        output[index] = point
    return output


def _scale_profiles(
    canonical: dict[str, Any], temporal: dict[str, np.ndarray]
) -> dict[tuple[str, str], dict[str, Any]]:
    samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    raw_depths: dict[tuple[str, str], list[float]] = defaultdict(list)
    metric_depths: dict[tuple[str, str], list[float]] = defaultdict(list)
    observed_bones = defaultdict(lambda: [[] for _ in BONES])
    scale_frames: dict[tuple[str, str], int] = defaultdict(int)
    partial_frames: dict[tuple[str, str], int] = defaultdict(int)
    for side_index, side in enumerate(SIDES):
        for frame_index, record in enumerate(canonical["records"]):
            identity = str(temporal["identity"][side_index, frame_index])
            if not identity or not temporal["direct_valid"][side_index, frame_index]:
                continue
            observed = _observed_scale_joints(record["hands"][side])
            model = temporal["joints"][side_index, frame_index]
            if not np.isfinite(model).all():
                continue
            key = (side, identity)
            before = len(samples[key])
            if 0 in observed:
                raw_depths[key].append(float(model[0, 2]))
                metric_depths[key].append(float(observed[0][2]))
            for bone_index, (parent, child) in enumerate(BONES):
                if parent not in observed or child not in observed:
                    continue
                denominator = float(np.linalg.norm(model[child] - model[parent]))
                numerator = float(np.linalg.norm(observed[child] - observed[parent]))
                if denominator > 1e-6 and numerator > 1e-6:
                    samples[key].append(numerator / denominator)
                    observed_bones[key][bone_index].append(numerator)
            if len(samples[key]) > before:
                scale_frames[key] += 1
                partial_frames[key] += int(len(observed) < 21)
    profiles = {}
    for key, values in samples.items():
        support = {
            "sample_count": len(values),
            "bone_sample_count": len(values),
            "scale_frame_count": scale_frames[key],
            "partial_scale_frame_count": partial_frames[key],
            "depth_wrist_sample_count": len(raw_depths[key]),
            "observed_bone_sample_counts": [len(value) for value in observed_bones[key]],
        }
        if len(values) < 8:
            profiles[key] = {
                "valid": False,
                "scale_valid": False,
                "depth_valid": False,
                **support,
            }
            continue
        scale = float(np.median(values))
        if not 0.5 <= scale <= 2.0:
            profiles[key] = {
                "valid": False,
                "scale_valid": False,
                "depth_valid": False,
                **support,
                "scale": scale,
            }
            continue
        depth = _robust_affine_profile(raw_depths[key], metric_depths[key])
        profiles[key] = {
            "valid": depth.get("valid") is True,
            "scale_valid": True,
            "depth_valid": depth.get("valid") is True,
            **support,
            "scale": scale,
            "depth": depth,
            "observed_bone_lengths_m": [
                float(np.median(lengths)) if lengths else None for lengths in observed_bones[key]
            ],
        }
    return profiles


def _model_candidate(
    temporal: dict[str, np.ndarray],
    profiles: dict[tuple[str, str], dict[str, Any]],
    frame_index: int,
    side_index: int,
    source: str,
    measurement: dict[str, Any] | None,
    translation: np.ndarray | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    side = SIDES[side_index]
    identity = str(temporal["identity"][side_index, frame_index])
    profile = profiles.get((side, identity))
    if not identity or not profile or profile.get("scale_valid") is not True:
        return None, "metric_scale_profile_invalid"
    raw = temporal["joints"][side_index, frame_index]
    if not np.isfinite(raw).all():
        return None, "hawor_joints_invalid"
    local = float(profile["scale"]) * (raw - raw[0])
    candidate = {
        "source": source,
        "identity_id": identity,
        "scale": float(profile["scale"]),
        "local_joints_c2_m": local,
        "root_orient": temporal["root"][side_index, frame_index].copy(),
        "hand_pose": temporal["pose"][side_index, frame_index].copy(),
        "betas": temporal["betas"][side_index, frame_index].copy(),
    }
    if measurement is not None and measurement.get("owner_identity_id") != identity:
        reason = "current_frame_stereo_context_mismatch"
        return None, "filled_current_stereo_context_mismatch" if source == "filled" else reason
    stereo = {} if measurement is None else measurement.get("stereo_joints") or {}
    alignment_reasons = (
        _stereo_alignment_gate_reasons(candidate, measurement)
        if source == "direct" or stereo
        else []
    )
    if "current_frame_stereo_context_mismatch" in alignment_reasons:
        reason = "current_frame_stereo_context_mismatch"
        return None, "filled_current_stereo_context_mismatch" if source == "filled" else reason
    if source == "direct" and stereo and not alignment_reasons:
        before = {
            name: np.asarray(candidate[name]).copy()
            for name in ("root_orient", "hand_pose", "betas", "local_joints_c2_m")
        }
        candidate = _apply_translation_correction(candidate, stereo)
        for name, value in before.items():
            if not np.array_equal(np.asarray(candidate[name]), value):
                raise RuntimeError("direct translation correction changed non-translation MANO state")
        corrected = np.asarray(candidate["joints_c2_m"], dtype=np.float64)
        if not ((corrected[:, 2] >= MIN_METRIC_DEPTH_M) & (corrected[:, 2] <= MAX_METRIC_DEPTH_M)).all():
            return None, "stereo_corrected_joints_outside_camera2_range"
        candidate["current_frame_stereo_alignment_reasons"] = []
        return candidate, None
    if translation is None:
        if measurement is None:
            return None, "camera2_wrist_ray_context_mismatch"
        depth_profile = profile.get("depth") or {}
        if profile.get("depth_valid") is not True or depth_profile.get("valid") is not True:
            if stereo and alignment_reasons:
                return None, alignment_reasons[0]
            return None, "metric_depth_profile_invalid"
        raw_depth = float(raw[0, 2])
        low, high = float(depth_profile["raw_depth_p05_m"]), float(depth_profile["raw_depth_p95_m"])
        margin = (high - low) * MAX_DEPTH_EXTRAPOLATION_FRACTION
        if not low - margin <= raw_depth <= high + margin:
            return None, "hawor_depth_outside_calibrated_domain"
        depth = float(depth_profile["slope"]) * raw_depth + float(depth_profile["intercept_m"])
        ray = None if measurement is None else measurement.get("camera2_wrist_ray_c2")
        ray = np.asarray(ray, dtype=np.float64) if ray is not None else None
        if ray is None or ray.shape != (3,) or not np.isfinite(ray).all() or ray[2] <= 1e-6:
            return None, "camera2_wrist_ray_unavailable"
        if not MIN_METRIC_DEPTH_M <= depth <= MAX_METRIC_DEPTH_M:
            return None, "calibrated_metric_depth_implausible"
        anchor = ray * (depth / ray[2])
    else:
        anchor = np.asarray(translation, dtype=np.float64)
    if anchor.shape != (3,) or not np.isfinite(anchor).all():
        return None, "metric_translation_invalid"
    joints = local + anchor
    if not np.isfinite(joints).all() or not ((joints[:, 2] >= MIN_METRIC_DEPTH_M) & (joints[:, 2] <= MAX_METRIC_DEPTH_M)).all():
        return None, "metric_joints_outside_camera2_range"
    candidate.update({"translation_c2_m": anchor, "joints_c2_m": joints})
    if source == "direct":
        candidate["current_frame_stereo_alignment_reasons"] = alignment_reasons
    return candidate, None


def _apply_translation_correction(candidate: dict[str, Any], measurements: dict[int, np.ndarray]) -> dict[str, Any]:
    """Align the palm by median translation; the wrist is included but is not forced exact."""
    usable = [index for index in PALM_INDICES if index in measurements]
    translation = np.median(
        np.stack([measurements[index] - candidate["local_joints_c2_m"][index] for index in usable]), axis=0
    )
    output = {**candidate, "translation_c2_m": translation}
    output["joints_c2_m"] = candidate["local_joints_c2_m"] + translation
    output["current_frame_stereo_corrected"] = True
    output["current_frame_stereo_joint_indices"] = usable
    return output


def _stereo_context_matches(identity: str, measurement: dict[str, Any] | None) -> bool:
    if measurement is None:
        return False
    pair_identity = measurement.get("stereo_pair_identity_id")
    try:
        owner_values = json.loads(identity)
        pair_values = json.loads(pair_identity)
    except (TypeError, ValueError):
        return False
    return (
        measurement.get("owner_identity_id") == identity
        and isinstance(owner_values, list)
        and isinstance(pair_values, list)
        and pair_values[:-1] == owner_values
        and isinstance(pair_values[-1] if pair_values else None, str)
    )


def _stereo_alignment_gate_reasons(
    candidate: dict[str, Any], measurement: dict[str, Any] | None
) -> list[str]:
    if measurement is None:
        return ["current_frame_stereo_unavailable"]
    stereo = measurement.get("stereo_joints") or {}
    if not stereo:
        return ["current_frame_stereo_unavailable"]
    reasons = []
    if not _stereo_context_matches(candidate.get("identity_id"), measurement):
        reasons.append("current_frame_stereo_context_mismatch")
    usable = [index for index in PALM_INDICES if index in stereo]
    if 0 not in usable or len(usable) < 4:
        reasons.append("current_frame_stereo_palm_insufficient")
    for index in usable:
        try:
            point = np.asarray(stereo[index], dtype=np.float64)
        except (TypeError, ValueError):
            point = np.empty(0, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            reasons.append("current_frame_stereo_points_invalid")
            break
    thresholds = StereoThresholds()
    quality = measurement.get("stereo_quality") or {}
    for index in usable:
        item = quality.get(index) or {}
        values = (
            item.get("max_reprojection_error_px"),
            item.get("ray_residual_m"),
            item.get("triangulation_angle_deg"),
            item.get("range_c2_m"),
        )
        if not all(isinstance(value, (int, float)) and np.isfinite(value) for value in values):
            reasons.append("current_frame_stereo_geometry_missing")
            break
        reprojection, ray_residual, angle, range_c2 = map(float, values)
        if (
            reprojection > thresholds.max_reprojection_error_px
            or ray_residual > thresholds.max_ray_residual_m
            or angle < thresholds.min_triangulation_angle_deg
            or not thresholds.min_range_m <= range_c2 <= thresholds.max_range_m
        ):
            reasons.append("current_frame_stereo_geometry_rejected")
            break
    return list(dict.fromkeys(reasons))


def _current_stereo_gate_reasons(
    candidate: dict[str, Any], measurement: dict[str, Any]
) -> list[str]:
    stereo = measurement.get("stereo_joints") or {}
    if not stereo:
        return []
    return [
        f"filled_{reason.replace('current_frame_stereo', 'current_stereo')}"
        for reason in _stereo_alignment_gate_reasons(candidate, measurement)
    ]


def _filled_gate_reasons(
    candidate: dict[str, Any],
    profile: dict[str, Any],
    left_points: np.ndarray,
    right_points: np.ndarray,
    alpha: float,
    duration_sec: float,
    measurement: dict[str, Any] | None,
) -> list[str]:
    joints = np.asarray(candidate.get("joints_c2_m"), dtype=np.float64)
    local = np.asarray(candidate.get("local_joints_c2_m"), dtype=np.float64)
    reasons = []
    if joints.shape != (21, 3) or local.shape != (21, 3) or not np.isfinite(joints).all() or not np.isfinite(local).all():
        return ["filled_non_finite"]
    if not ((joints[:, 2] >= MIN_METRIC_DEPTH_M) & (joints[:, 2] <= MAX_METRIC_DEPTH_M)).all():
        reasons.append("filled_camera2_depth_outside_range")
    reference_bones = np.asarray(profile.get("observed_bone_lengths_m"), dtype=np.float64)
    candidate_bones = np.asarray([np.linalg.norm(local[child] - local[parent]) for parent, child in BONES])
    if (
        reference_bones.shape != candidate_bones.shape
        or not np.isfinite(reference_bones).all()
        or np.any(reference_bones <= 1e-6)
        or np.any(candidate_bones <= 1e-6)
    ):
        reasons.append("filled_bone_profile_invalid")
    else:
        ratios = candidate_bones / reference_bones
        if np.any((ratios < MIN_BONE_LENGTH_RATIO) | (ratios > MAX_BONE_LENGTH_RATIO)):
            reasons.append("filled_bone_scale_implausible")
    left_local = left_points - left_points[0]
    right_local = right_points - right_points[0]
    expected_local = (1.0 - alpha) * left_local + alpha * right_local
    palm_residual = float(np.max(np.linalg.norm(local[list(PALM_INDICES)] - expected_local[list(PALM_INDICES)], axis=1)))
    stereo = {} if measurement is None else measurement.get("stereo_joints") or {}
    residual_limit = MAX_ENDPOINT_PALM_RESIDUAL_M if 0 in stereo and len(stereo) >= 4 else MAX_UNANCHORED_ENDPOINT_PALM_RESIDUAL_M
    if palm_residual > residual_limit:
        reasons.append("filled_endpoint_palm_residual_above_maximum")
    expected_wrist = (1.0 - alpha) * left_points[0] + alpha * right_points[0]
    if float(np.linalg.norm(joints[0] - expected_wrist)) > residual_limit:
        reasons.append("filled_return_jump_above_maximum")
    if not np.isfinite(duration_sec) or duration_sec <= 0.0:
        reasons.append("filled_endpoint_time_invalid")
    elif float(np.linalg.norm(right_points[0] - left_points[0])) / duration_sec > MAX_WRIST_VELOCITY_M_S:
        reasons.append("filled_endpoint_velocity_above_maximum")
    if stereo:
        reasons.extend(_current_stereo_gate_reasons(candidate, measurement))
    return list(dict.fromkeys(reasons))
