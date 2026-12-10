from __future__ import annotations
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation
from stier.reconstruction.motion.temporal import owner_identity_id
from stier.reconstruction.stereo.contracts import canonical_sha256
from stier.reconstruction.stereo.final_pose import FINAL_POSE_SCHEMA
from stier.reconstruction.stereo.wrist_pose_continuity import slerp_quaternion


SIDES = ("left", "right")


PROFILE_ID = "hawor_temporal_mano_root_pose_v1"


MANO_ROOT_TO_PROJECT_AXES = {
    "left": np.asarray(
        [
            [-0.04752664640545845, -0.16005939245224, 0.9859625697135925],
            [-0.9949706792831421, -0.07954678684473038, -0.060874346643686295],
            [0.08817366510629654, -0.9838970303535461, -0.15547379851341248],
        ],
        dtype=np.float64,
    ),
    "right": np.asarray(
        [
            [-0.04752664640545845, 0.16005939245224, -0.9859625697135925],
            [0.9949706792831421, -0.07954678684473038, -0.060874346643686295],
            [-0.08817366510629654, -0.9838970303535461, -0.15547379851341248],
        ],
        dtype=np.float64,
    ),
}


@dataclass(frozen=True)
class TemporalRootPoseConfig:
    maximum_internal_gap_frames: int = 10
    isolated_anomaly_step_deg: float = 12.0
    maximum_gap_step_deg: float = 12.0

    def validate(self) -> None:
        if self.maximum_internal_gap_frames < 0:
            raise ValueError("maximum_internal_gap_frames must be non-negative")
        if self.isolated_anomaly_step_deg <= 0.0 or self.maximum_gap_step_deg <= 0.0:
            raise ValueError("temporal root pose angle limits must be positive")


def _matrix(value: Any) -> np.ndarray | None:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        return None
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        return None
    return matrix


def _wrist(hand: dict[str, Any], coordinate: str, validity: str) -> np.ndarray | None:
    joints = hand.get("joints")
    if not isinstance(joints, list) or len(joints) != 21:
        return None
    joint = joints[0]
    if not isinstance(joint, dict) or joint.get("name") != "wrist" or joint.get(validity) is not True:
        return None
    try:
        value = np.asarray(joint.get(coordinate), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return value if value.shape == (3,) and np.isfinite(value).all() else None


def _orientation_context(record: dict[str, Any], side: str) -> str | None:
    return owner_identity_id(record, side)


def _audit_context(record: dict[str, Any], side: str) -> list[Any] | None:
    context = _orientation_context(record, side)
    if context is None:
        return None
    hand = record["hands"][side]
    tracks = hand.get("physical_track_ids") or {}
    values = json.loads(context)
    if isinstance(values[-1], dict):
        values.append(tracks.get("camera2"))
    camera3_track = tracks.get("camera3")
    return [*values, camera3_track if isinstance(camera3_track, str) and camera3_track else None]


def _context_runs(contexts: list[str | None]) -> list[tuple[int, int]]:
    runs = []
    start = 0
    while start < len(contexts):
        if contexts[start] is None:
            start += 1
            continue
        stop = start + 1
        while stop < len(contexts) and contexts[stop] == contexts[start]:
            stop += 1
        runs.append((start, stop))
        start = stop
    return runs


def _angle_deg(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.degrees((Rotation.from_quat(left).inv() * Rotation.from_quat(right)).magnitude()))


def _complete_rotation_run(
    quaternions: np.ndarray,
    valid: np.ndarray,
    states: list[str],
    timestamps_ns: np.ndarray,
    config: TemporalRootPoseConfig,
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    quaternions = quaternions.copy()
    valid = valid.copy()
    states = list(states)
    rejected = np.zeros(len(valid), dtype=np.bool_)
    gap_lengths = np.zeros(len(valid), dtype=np.int64)
    measurement_distances = np.zeros(len(valid), dtype=np.int64)
    gap_events = []

    prior = None
    for frame in range(len(valid)):
        if not valid[frame]:
            continue
        if prior is not None and float(np.dot(quaternions[prior], quaternions[frame])) < 0.0:
            quaternions[frame] *= -1.0
        prior = frame

    original_valid = valid.copy()
    for frame in range(1, len(valid) - 1):
        if not (original_valid[frame - 1] and original_valid[frame] and original_valid[frame + 1]):
            continue
        incoming = _angle_deg(quaternions[frame - 1], quaternions[frame])
        outgoing = _angle_deg(quaternions[frame], quaternions[frame + 1])
        bridge = _angle_deg(quaternions[frame - 1], quaternions[frame + 1])
        if (
            incoming > config.isolated_anomaly_step_deg
            and outgoing > config.isolated_anomaly_step_deg
            and bridge <= config.isolated_anomaly_step_deg
        ):
            valid[frame] = False
            rejected[frame] = True
            states[frame] = "isolated_rotation_anomaly_rejected"

    cursor = 0
    while cursor < len(valid):
        if valid[cursor]:
            cursor += 1
            continue
        start = cursor
        while cursor < len(valid) and not valid[cursor]:
            cursor += 1
        stop = cursor
        gap_length = stop - start
        bounded = start > 0 and stop < len(valid) and valid[start - 1] and valid[stop]
        endpoint_rotation = _angle_deg(quaternions[start - 1], quaternions[stop]) if bounded else None
        average_step = endpoint_rotation / (gap_length + 1) if endpoint_rotation is not None else None
        accepted = (
            bounded
            and gap_length <= config.maximum_internal_gap_frames
            and average_step is not None
            and average_step <= config.maximum_gap_step_deg
        )
        event = {
            "start": start,
            "end": stop - 1,
            "length": gap_length,
            "bounded": bounded,
            "endpoint_rotation_deg": endpoint_rotation,
            "average_rotation_deg_per_frame": average_step,
            "accepted": accepted,
        }
        gap_lengths[start:stop] = gap_length
        if accepted:
            duration = int(timestamps_ns[stop] - timestamps_ns[start - 1])
            if duration <= 0:
                raise ValueError("timestamps must be strictly increasing")
            for frame in range(start, stop):
                alpha = float((timestamps_ns[frame] - timestamps_ns[start - 1]) / duration)
                quaternions[frame] = slerp_quaternion(
                    quaternions[start - 1], quaternions[stop], alpha
                )
                valid[frame] = True
                measurement_distances[frame] = min(frame - start + 1, stop - frame)
                states[frame] = (
                    "isolated_anomaly_slerp" if rejected[frame] else "internal_gap_slerp"
                )
        else:
            reason = (
                "edge_gap_not_filled"
                if not bounded
                else "gap_exceeds_limit"
                if gap_length > config.maximum_internal_gap_frames
                else "gap_endpoint_rotation_rate_exceeds_limit"
            )
            for frame in range(start, stop):
                states[frame] = reason
        gap_events.append(event)
    return quaternions, valid, states, gap_events, rejected, gap_lengths, measurement_distances


def _statistics(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def build_temporal_root_pose(
    canonical_joints: dict[str, Any],
    temporal: dict[str, np.ndarray],
    world_records: list[dict[str, Any]],
    config: TemporalRootPoseConfig | None = None,
    *,
    complete_rotations: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = config or TemporalRootPoseConfig()
    config.validate()
    canonical_before = canonical_sha256(canonical_joints)
    records = canonical_joints.get("records")
    if not isinstance(records, list) or not records:
        raise RuntimeError("temporal root pose received no canonical records")
    if len(world_records) != len(records):
        raise RuntimeError("temporal root pose inputs have different frame counts")
    if [record.get("episode_frame_index") for record in records] != list(range(len(records))):
        raise RuntimeError("temporal root pose requires a contiguous zero-based timeline")
    timestamps = np.asarray([record.get("source_timestamp_ns") for record in records])
    if timestamps.dtype.kind not in "iu" or np.any(np.diff(timestamps) <= 0):
        raise RuntimeError("temporal root pose timestamps must be strictly increasing")
    frame_count = len(records)
    expected_shapes = {
        "valid": (2, frame_count),
        "direct_valid": (2, frame_count),
        "filled": (2, frame_count),
        "root": (2, frame_count, 3),
        "identity": (2, frame_count),
    }
    for name, shape in expected_shapes.items():
        if name not in temporal or temporal[name].shape != shape:
            raise RuntimeError(f"temporal root pose {name} shape differs from {shape}")

    side_work: dict[str, dict[str, Any]] = {}
    for side_index, side in enumerate(SIDES):
        contexts: list[str | None] = []
        quaternions = np.full((frame_count, 4), np.nan, dtype=np.float64)
        valid = np.zeros(frame_count, dtype=np.bool_)
        raw_valid = np.zeros(frame_count, dtype=np.bool_)
        states = ["temporal_root_unavailable"] * frame_count
        source_states = ["temporal_root_unavailable"] * frame_count
        failure_reasons = ["temporal_root_unavailable"] * frame_count
        for frame, record in enumerate(records):
            context = _orientation_context(record, side)
            if context is None:
                contexts.append(None)
                states[frame] = "missing_orientation_context"
                failure_reasons[frame] = "missing_orientation_context"
                continue
            temporal_identity = str(temporal["identity"][side_index, frame])
            if temporal_identity != context:
                contexts.append(None)
                states[frame] = "temporal_context_mismatch"
                failure_reasons[frame] = "temporal_context_mismatch"
                continue
            contexts.append(context)
            direct = bool(temporal["direct_valid"][side_index, frame])
            filled = bool(temporal["filled"][side_index, frame])
            if not bool(temporal["valid"][side_index, frame]):
                continue
            if direct == filled:
                states[frame] = "temporal_root_source_invalid"
                failure_reasons[frame] = "temporal_root_source_invalid"
                continue
            root = np.asarray(temporal["root"][side_index, frame], dtype=np.float64)
            if root.shape != (3,) or not np.isfinite(root).all():
                states[frame] = "temporal_root_nonfinite"
                failure_reasons[frame] = "temporal_root_nonfinite"
                continue
            rotation = Rotation.from_rotvec(root).as_matrix() @ MANO_ROOT_TO_PROJECT_AXES[side]
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(
                np.linalg.det(rotation), 1.0, atol=1e-6
            ):
                states[frame] = "mapped_rotation_invalid"
                failure_reasons[frame] = "mapped_rotation_invalid"
                continue
            quaternions[frame] = Rotation.from_matrix(rotation).as_quat()
            valid[frame] = True
            raw_valid[frame] = True
            states[frame] = "temporal_mano_direct" if direct else "temporal_mano_filled"
            source_states[frame] = states[frame]
            failure_reasons[frame] = ""

        rejected = np.zeros(frame_count, dtype=np.bool_)
        gap_lengths = np.zeros(frame_count, dtype=np.int64)
        measurement_distances = np.zeros(frame_count, dtype=np.int64)
        gap_events = []
        for start, stop in (_context_runs(contexts) if complete_rotations else []):
            result = _complete_rotation_run(
                quaternions[start:stop],
                valid[start:stop],
                states[start:stop],
                timestamps[start:stop],
                config,
            )
            run_quaternions, run_valid, run_states, events, run_rejected, run_gaps, run_distances = result
            quaternions[start:stop] = run_quaternions
            valid[start:stop] = run_valid
            states[start:stop] = run_states
            rejected[start:stop] = run_rejected
            gap_lengths[start:stop] = run_gaps
            measurement_distances[start:stop] = run_distances
            gap_events.extend(
                {**event, "start": event["start"] + start, "end": event["end"] + start}
                for event in events
            )
        side_work[side] = {
            "contexts": contexts,
            "quaternions": quaternions,
            "valid": valid,
            "raw_valid": raw_valid,
            "states": states,
            "source_states": source_states,
            "failure_reasons": failure_reasons,
            "rejected": rejected,
            "gap_lengths": gap_lengths,
            "measurement_distances": measurement_distances,
            "gap_events": gap_events,
        }

    output_records = []
    audit_records = []
    metrics_sides = {}
    for frame, record in enumerate(records):
        formal_hands = {}
        audit_hands = {}
        world_from_camera2 = _matrix(world_records[frame].get("T_W_C2"))
        for side in SIDES:
            hand = record["hands"][side]
            work = side_work[side]
            wrist_c2 = _wrist(hand, "j_c2_m", "valid")
            wrist_world = _wrist(hand, "j_w_m", "world_valid")
            rotation_valid = bool(work["valid"][frame])
            pose_valid = rotation_valid and wrist_c2 is not None
            local = None
            world = None
            if pose_valid:
                local = np.eye(4, dtype=np.float64)
                local[:3, :3] = Rotation.from_quat(work["quaternions"][frame]).as_matrix()
                local[:3, 3] = wrist_c2
                if world_from_camera2 is not None and wrist_world is not None:
                    world = np.eye(4, dtype=np.float64)
                    world[:3, :3] = world_from_camera2[:3, :3] @ local[:3, :3]
                    world[:3, 3] = wrist_world
            formal_hands[side] = {
                "state": work["states"][frame] if pose_valid else "invalid",
                "c2": {"valid": pose_valid, "T": local.tolist() if local is not None else None},
                "world": {"valid": world is not None, "T": world.tolist() if world is not None else None},
            }
            failure_reasons = []
            if not rotation_valid:
                failure_reasons.append(work["states"][frame])
                base_reason = work["failure_reasons"][frame]
                if base_reason and base_reason not in failure_reasons:
                    failure_reasons.append(base_reason)
            if wrist_c2 is None:
                failure_reasons.append("canonical_wrist_invalid")
            state = work["states"][frame] if pose_valid else failure_reasons[0]
            audit_hands[side] = {
                "valid": pose_valid,
                "state": state,
                "source_state": work["source_states"][frame],
                "failure_reasons": failure_reasons,
                "T_C2_H": local.tolist() if local is not None else None,
                "measurement_used": bool(work["raw_valid"][frame]),
                "measurement_distance_frames": int(work["measurement_distances"][frame]),
                "completion_gap_length_frames": int(work["gap_lengths"][frame]),
                "uncertainty": (
                    "low"
                    if work["states"][frame] == "temporal_mano_direct"
                    else "medium"
                    if work["states"][frame] == "temporal_mano_filled"
                    else "high"
                ),
                "context": _audit_context(record, side),
            }
        common = {
            key: deepcopy(record[key])
            for key in (
                "episode_frame_index",
                "episode_id",
                "slam_segment_id",
                "source_frame_id",
                "source_timestamp_ns",
            )
        }
        output_records.append({**common, "hands": formal_hands})
        audit_records.append({**common, "hands": audit_hands})

    for side in SIDES:
        work = side_work[side]
        steps = []
        events = {str(value): [] for value in (30, 60, 90)}
        for frame in range(1, frame_count):
            if work["contexts"][frame] is None or work["contexts"][frame] != work["contexts"][frame - 1]:
                continue
            if not (work["valid"][frame - 1] and work["valid"][frame]):
                continue
            step = _angle_deg(work["quaternions"][frame - 1], work["quaternions"][frame])
            steps.append(step)
            for threshold in events:
                if step > float(threshold):
                    events[threshold].append(frame)
        audit_hands = [record["hands"][side] for record in audit_records]
        metrics_sides[side] = {
            "numeric_valid_frame_count": sum(item["valid"] for item in audit_hands),
            "numeric_invalid_frame_count": sum(not item["valid"] for item in audit_hands),
            "state_counts": dict(Counter(item["state"] for item in audit_hands)),
            "invalid_reason_counts": dict(
                Counter(reason for item in audit_hands for reason in item["failure_reasons"])
            ),
            "raw_temporal_direct_count": sum(
                state == "temporal_mano_direct" for state in work["source_states"]
            ),
            "raw_temporal_filled_count": sum(
                state == "temporal_mano_filled" for state in work["source_states"]
            ),
            "isolated_anomaly_rejected_count": int(work["rejected"].sum()),
            "gap_events": work["gap_events"],
            "C2_so3_step_deg": _statistics(steps),
            "events_above_deg": events,
        }

    output = {
        "schema": FINAL_POSE_SCHEMA,
        "profile_id": PROFILE_ID,
        "profile": asdict(config),
        "implementation": {
            "origin_source": "canonical_anatomical_wrist_joint_0",
            "rotation_source": "official_hawor_temporal_mano_root_orient",
            "rotation_mapping": "fixed_side_proper_rotation",
            "rotation_completion": "bounded_shortest_arc_slerp",
            "joint_derived_rotation_fallback": False,
            "rpy_filtering": False,
        },
        "canonical_joints_semantic_sha256": canonical_before,
        "single_final_pose_sequence": True,
        "records": output_records,
    }
    audit = {
        "schema": "node3_production_track_gap_continuity_pose_audit_sidecar_v2",
        "final_pose_semantic_sha256": canonical_sha256(output),
        "profile_id": PROFILE_ID,
        "records": audit_records,
    }
    metrics = {
        "schema": "node3_hawor_temporal_root_pose_metrics_v1",
        "frame_count": frame_count,
        "profile_id": PROFILE_ID,
        "sides": metrics_sides,
        "canonical_joints_immutable": True,
        "joint_derived_rotation_fallback": False,
        "claims": {"pose_accuracy_validated": False},
    }
    return output, audit, metrics
