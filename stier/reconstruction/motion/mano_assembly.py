from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from typing import Callable
import numpy as np
from scipy.spatial.transform import Rotation
from stier.reconstruction.stereo.contracts import canonical_sha256
from stier.reconstruction.stereo.geometry import StereoThresholds
from stier.reconstruction.stereo.stereo_hand_joints import wrist_pose_from_joints
from .final_pose import MANO_ROOT_TO_PROJECT_AXES, TemporalRootPoseConfig, _complete_rotation_run, _matrix, build_temporal_root_pose
from .fusion import MAX_METRIC_DEPTH_M, MIN_METRIC_DEPTH_M, _apply_translation_correction, _filled_gate_reasons, _model_candidate, _scale_profiles, _stereo_alignment_gate_reasons, _stereo_context_matches
from .temporal import SIDES, _asset_layout, _verify_mano_joint_order, owner_identity_id
from .translation import TranslationConfig, smooth_translation


PROFILE_ID = "mano_assembly_mano_consistent_v1"


FK_TOLERANCE_M = 1e-5


ManoFK = Callable[[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


@contextmanager
def official_mano_fk(output_dir: Path, source_root: Path, assets: dict[str, Path]):
    # Torch and the official MANO wrapper are optional on non-model test hosts.
    import torch

    with _asset_layout(output_dir, source_root, assets):
        from hawor.utils.process import run_mano, run_mano_left

        _verify_mano_joint_order()

        def forward(side, trans, root, pose, betas):
            runner = run_mano_left if side == "left" else run_mano
            batches = []
            with torch.no_grad():
                for start in range(0, len(trans), 256):
                    values = [torch.from_numpy(np.asarray(value[start:start + 256], dtype=np.float32))[None]
                              for value in (trans, root, pose, betas)]
                    result = runner(values[0], values[1], values[2].reshape(1, -1, 15, 3),
                                    betas=values[3], use_cuda=False)
                    batches.append(result["joints"][0].cpu().numpy().astype(np.float64))
            return np.concatenate(batches)

        yield forward


def _segments(canonical, temporal, world_records, measurements, config):
    records = canonical["records"]
    timestamps = np.asarray([record["source_timestamp_ns"] for record in records], dtype=np.int64)
    if len(world_records) != len(records):
        raise ValueError("H world timeline length mismatch")
    sources = [record.get("source_frame_id") for record in records]
    if any(not ((isinstance(value, str) and value) or (type(value) is int and value >= 0)) for value in sources) or len(set(sources)) != len(sources):
        raise ValueError("H needs unique real source frame identities")
    segments = []
    for hand_index, side in enumerate(SIDES):
        current = []
        prior_context = None
        for frame, record in enumerate(records):
            identity = owner_identity_id(record, side)
            measurement = measurements.get((frame, side))
            context = None
            if identity and str(temporal["identity"][hand_index, frame]) == identity:
                if measurement is None or measurement.get("owner_identity_id") == identity:
                    world = world_records[frame]
                    world_valid = world.get("valid") is not False and _matrix(world.get("T_W_C2")) is not None
                    context = (identity, world_valid, world.get("slam_segment_id", record.get("slam_segment_id")))
            delta = (int(timestamps[frame]) - int(timestamps[frame - 1])) / 1e9 if frame else 0
            if current and (context != prior_context or not 0 < delta <= config.maximum_time_step_s):
                segments.append((hand_index, current))
                current = []
            if context is not None:
                current.append(frame)
            prior_context = context
        if current:
            segments.append((hand_index, current))
    return timestamps, segments


def _observation_variance(candidate, measurement, profile, config):
    if candidate.get("current_frame_stereo_corrected"):
        indices = candidate["current_frame_stereo_joint_indices"]
        quality = measurement["stereo_quality"]
        thresholds = StereoThresholds()
        variances = []
        for joint in indices:
            item = quality[joint]
            reprojection = float(item["max_reprojection_error_px"])
            residual = float(item["ray_residual_m"])
            angle = np.deg2rad(float(item["triangulation_angle_deg"]))
            distance = float(item["range_c2_m"])
            # Geometry gate ran before this. No invented detector/joint confidence.
            geometric_sigma = residual / max(np.sin(angle), 1e-6)
            sigma = max(config.stereo_sigma_floor_m, geometric_sigma)
            sigma *= 1 + reprojection / thresholds.max_reprojection_error_px
            sigma *= max(1.0, distance)
            variances.append(sigma ** 2)
        return float(np.median(variances) / len(indices))
    if candidate["source"] == "filled":
        return float("inf")
    residual = float(profile["depth"]["residual_p95_m"])
    return max(config.depth_sigma_floor_m, residual) ** 2


def build_mano_assembly(
    canonical, joint_source, pre_continuity, temporal, world_records, measurements,
    *, mano_fk: ManoFK, model_metadata: dict, translation_filter: bool = True,
    translation_config: TranslationConfig | None = None, max_fill_gap_frames: int = 20,
    observation_audit=None,
):
    config = translation_config or TranslationConfig()
    config.validate()
    if type(max_fill_gap_frames) is not int or not 0 <= max_fill_gap_frames <= 20:
        raise ValueError("手部重建 gap limit must be an integer between zero and twenty frames")
    records = canonical["records"]
    count = len(records)
    expected = {"valid": (2, count), "direct_valid": (2, count), "filled": (2, count),
                "identity": (2, count), "root": (2, count, 3), "pose": (2, count, 45),
                "betas": (2, count, 10), "trans": (2, count, 3), "joints": (2, count, 21, 3)}
    for name, shape in expected.items():
        if name not in temporal or temporal[name].shape != shape:
            raise ValueError(f"H temporal {name} shape differs from {shape}")
    output, source, pre = deepcopy(canonical), deepcopy(joint_source), deepcopy(pre_continuity)
    # Production's pre-continuity contract retains identity even at partial joints.
    for record, pose_record in zip(output["records"], pre["records"], strict=True):
        for side in SIDES:
            for name in ("owner_epoch_id", "physical_track_ids"):
                record["hands"][side][name] = deepcopy(pose_record["hands"][side].get(name))
            context = pose_record["hands"][side].get("completion_identity_context")
            if context is not None:
                record["hands"][side]["completion_identity_context"] = deepcopy(context)
    timestamps, segments = _segments(output, temporal, world_records, measurements, config)
    prepared = {name: value.copy() for name, value in temporal.items()}
    prepared["valid"][:] = False
    prepared["direct_valid"][:] = False
    prepared["filled"][:] = False
    root_states = np.full((2, count), "invalid", dtype=object)
    segment_ids = np.full((2, count), -1, dtype=int)
    root_config = TemporalRootPoseConfig(maximum_internal_gap_frames=max_fill_gap_frames)
    for segment_id, (hand_index, frames) in enumerate(segments):
        idx = np.asarray(frames)
        segment_ids[hand_index, idx] = segment_id
        valid = temporal["valid"][hand_index, idx].copy()
        valid &= temporal["direct_valid"][hand_index, idx] ^ temporal["filled"][hand_index, idx]
        for name in ("trans", "root", "pose", "betas"):
            valid &= np.isfinite(temporal[name][hand_index, idx]).all(axis=1)
        direct = valid & temporal["direct_valid"][hand_index, idx]
        if not direct.any():
            continue
        # Shape is fixed using direct predicted beta only, without scoring labels.
        beta = np.median(temporal["betas"][hand_index, idx[direct]], axis=0)
        prepared["betas"][hand_index, idx] = beta
        quaternions = np.full((len(idx), 4), np.nan)
        quaternions[valid] = Rotation.from_rotvec(temporal["root"][hand_index, idx[valid]]).as_quat()
        initial_states = [
            "temporal_mano_direct" if d else ("temporal_mano_filled" if v else "invalid")
            for d, v in zip(direct, valid)
        ]
        result = _complete_rotation_run(quaternions, valid, initial_states, timestamps[idx], root_config)
        quaternions, rotation_valid, states = result[:3]
        # Rotation interpolation cannot promote a slot without reliable MANO parameters.
        valid &= rotation_valid
        prepared["root"][hand_index, idx[valid]] = Rotation.from_quat(quaternions[valid]).as_rotvec()
        prepared["valid"][hand_index, idx] = valid
        prepared["direct_valid"][hand_index, idx] = valid & temporal["direct_valid"][hand_index, idx]
        prepared["filled"][hand_index, idx] = valid & temporal["filled"][hand_index, idx]
        root_states[hand_index, idx] = states
    for hand_index, side in enumerate(SIDES):
        idx = np.flatnonzero(prepared["valid"][hand_index])
        if len(idx):
            # Official FK applies root and translation internally. Subtract its
            # anatomical joint0 below; never rotate these camera-oriented joints twice.
            prepared["joints"][hand_index, idx] = mano_fk(
                side, prepared["trans"][hand_index, idx], prepared["root"][hand_index, idx],
                prepared["pose"][hand_index, idx], prepared["betas"][hand_index, idx])

    candidates, rejections, profiles_audit = {}, {}, []
    variances = np.full((2, count), np.inf)
    for segment_id, (hand_index, frames) in enumerate(segments):
        side = SIDES[hand_index]
        idx = np.asarray(frames)
        segment_temporal = {name: value[:, idx] for name, value in prepared.items()}
        calibration = {"records": deepcopy([output["records"][i] for i in frames])}
        for frame, record in zip(frames, calibration["records"], strict=True):
            identity = str(prepared["identity"][hand_index, frame])
            measurement = measurements.get((frame, side))
            # Scale uses independent observed bones; palm support still gates positioning below.
            if not _stereo_context_matches(identity, measurement):
                record["hands"][side]["joints"] = []
        profiles = _scale_profiles(calibration, segment_temporal)
        identity = str(prepared["identity"][hand_index, frames[0]])
        profile = profiles.get((side, identity), {})
        profiles_audit.append({"segment_id": segment_id, "side": side, "start": frames[0], "stop": frames[-1],
                               **{key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in profile.items()}})
        for frame in frames:
            if not prepared["direct_valid"][hand_index, frame]:
                continue
            candidate, reason = _model_candidate(prepared, profiles, frame, hand_index, "direct", measurements.get((frame, side)))
            if candidate is None:
                rejections[hand_index, frame] = [reason]
            else:
                candidates[hand_index, frame] = candidate
                variances[hand_index, frame] = _observation_variance(candidate, measurements.get((frame, side)), profile, config)
        for local_index, frame in enumerate(frames):
            if not prepared["filled"][hand_index, frame]:
                continue
            left, right = local_index - 1, local_index + 1
            while left >= 0 and prepared["filled"][hand_index, frames[left]]:
                left -= 1
            while right < len(frames) and prepared["filled"][hand_index, frames[right]]:
                right += 1
            if left < 0 or right >= len(frames) or right - left - 1 > max_fill_gap_frames:
                rejections[hand_index, frame] = ["filled_endpoints_or_gap_invalid"]
                continue
            first, last = candidates.get((hand_index, frames[left])), candidates.get((hand_index, frames[right]))
            if first is None or last is None or first["source"] != "direct" or last["source"] != "direct":
                rejections[hand_index, frame] = ["filled_mano_endpoints_unavailable"]
                continue
            duration = (int(timestamps[frames[right]]) - int(timestamps[frames[left]])) / 1e9
            alpha = (int(timestamps[frame]) - int(timestamps[frames[left]])) / 1e9 / duration
            translation = (1 - alpha) * first["translation_c2_m"] + alpha * last["translation_c2_m"]
            measurement = measurements.get((frame, side))
            candidate, reason = _model_candidate(prepared, profiles, frame, hand_index, "filled", measurement, translation)
            if candidate is None:
                rejections[hand_index, frame] = [reason]
                continue
            if measurement and measurement.get("stereo_joints") and not _stereo_alignment_gate_reasons(candidate, measurement):
                candidate = _apply_translation_correction(candidate, measurement["stereo_joints"])
            reasons = _filled_gate_reasons(candidate, profile, first["joints_c2_m"], last["joints_c2_m"], alpha, duration, measurement)
            if reasons:
                rejections[hand_index, frame] = reasons
                continue
            candidates[hand_index, frame] = candidate
            variances[hand_index, frame] = _observation_variance(candidate, measurement, profile, config)

    covariance = {}
    # Both H0 and H start with this exact candidate set. No filter-created validity.
    for hand_index, frames in segments:
        run = []
        runs = []
        for frame in frames:
            if (hand_index, frame) in candidates:
                run.append(frame)
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
        for run in runs:
            # Rejected filled frames may strand a model-filled tail. It cannot
            # become a one-endpoint trajectory, even when the filter is disabled.
            while run and not np.isfinite(variances[hand_index, run[0]]):
                candidates.pop((hand_index, run.pop(0)))
            while run and not np.isfinite(variances[hand_index, run[-1]]):
                candidates.pop((hand_index, run.pop()))
            if not run or not translation_filter:
                continue
            observations = np.stack([candidates[hand_index, i]["translation_c2_m"] for i in run])
            if observation_audit is not None:
                observation_audit.append({"side": SIDES[hand_index], "frames": list(run),
                    "source_frame_ids": [records[i]["source_frame_id"] for i in run],
                    "timestamps_ns": timestamps[run].tolist(), "translation_m": observations.tolist(),
                    "variance_m2": [float(v) if np.isfinite(v) else None for v in variances[hand_index, run]]})
            result = smooth_translation((timestamps[run] - timestamps[run[0]]) / 1e9,
                                        observations, variances[hand_index, run], config)
            for local_index, frame in enumerate(run):
                candidate = candidates[hand_index, frame]
                candidate["translation_c2_m"] = result["position_m"][local_index]
                candidate["joints_c2_m"] = candidate["local_joints_c2_m"] + candidate["translation_c2_m"]
                if not np.isfinite(candidate["joints_c2_m"]).all():
                    candidates.pop((hand_index, frame))
                    rejections[hand_index, frame] = ["smoothed_translation_nonfinite"]
                    continue
                z = candidate["joints_c2_m"][:, 2]
                if np.any(z < MIN_METRIC_DEPTH_M) or np.any(z > MAX_METRIC_DEPTH_M):
                    candidates.pop((hand_index, frame))
                    rejections[hand_index, frame] = ["smoothed_translation_physical_range"]
                    continue
                covariance[hand_index, frame] = {
                    "state_covariance": result["state_covariance"][local_index].tolist(),
                    "effective_variance_m2": float(result["effective_variance_m2"][local_index]) if np.isfinite(variances[hand_index, frame]) else None,
                }
    counts = {side: Counter() for side in SIDES}
    for frame, record in enumerate(output["records"]):
        world_record = world_records[frame]
        world = _matrix(world_record.get("T_W_C2")) if world_record.get("valid") is not False else None
        for hand_index, side in enumerate(SIDES):
            hand = record["hands"][side]
            candidate = candidates.get((hand_index, frame))
            valid = candidate is not None
            state = "invalid"
            if valid:
                state = "temporal_mano_filled" if candidate["source"] == "filled" else (
                    "temporal_mano_direct_stereo_aligned" if candidate.get("current_frame_stereo_corrected") else "temporal_mano_direct_metric_fallback")
            hand.update(state="valid" if valid else "invalid", valid_joint_count=21 if valid else 0, all_21_valid=valid)
            for joint_index, joint in enumerate(hand["joints"]):
                point = candidate["joints_c2_m"][joint_index] if valid else None
                joint.update(valid=valid, world_valid=valid and world is not None,
                             j_c2_m=point.tolist() if valid else None,
                             j_w_m=(world[:3, :3] @ point + world[:3, 3]).tolist() if valid and world is not None else None,
                             failure_reasons=[] if valid else rejections.get((hand_index, frame), ["mano_assembly_mano_evidence_unavailable"]))
            if valid:
                raw_root = np.asarray(candidate["root_orient"])
                hand["mano_assembly_mano"] = {
                    "profile_id": PROFILE_ID, "segment_id": int(segment_ids[hand_index, frame]),
                    "side": side, "coordinate_frame": "camera2_optical", "unit": "metre",
                    "root_axis_angle": raw_root.tolist(), "pose_axis_angle": candidate["hand_pose"].tolist(),
                    "betas": candidate["betas"].tolist(), "scale": candidate["scale"],
                    "translation_wrist_c2_m": candidate["translation_c2_m"].tolist(),
                    "project_root_matrix": Rotation.from_matrix(Rotation.from_rotvec(raw_root).as_matrix() @ MANO_ROOT_TO_PROJECT_AXES[side]).as_matrix().tolist(),
                    "root_state": str(root_states[hand_index, frame]), "parameter_source": candidate["source"],
                    "translation_state": "estimated_ukf_rts" if translation_filter else ("filled" if not np.isfinite(variances[hand_index, frame]) else "direct"),
                    "observation_source": state, "observation_variance_m2": float(variances[hand_index, frame]) if np.isfinite(variances[hand_index, frame]) else None,
                    **covariance.get((hand_index, frame), {}),
                }
            else:
                prepared["valid"][hand_index, frame] = False
                prepared["direct_valid"][hand_index, frame] = False
                prepared["filled"][hand_index, frame] = False
            source["records"][frame]["hands"][side]["joint_source"] = state
            counts[side][state] += 1
            for coordinate, key in (("c2", "j_c2_m"), ("world", "j_w_m")):
                pre["records"][frame]["hands"][side][coordinate] = wrist_pose_from_joints(hand["joints"], key, side)
    output["joint_contract"] = "final MANO FK with segment-fixed beta and scale; translation UKF/RTS when enabled; no stereo per-joint writeback"
    output["mano_assembly"] = {
        "profile_id": PROFILE_ID, "model": model_metadata, "translation_filter": translation_filter,
        "translation_config": asdict(config), "offline_noncausal": translation_filter,
        "fk_convention": "J=t+s*(official_fk(trans=0,root,pose,beta)-official_fk_joint0); root already applied by runner",
        "project_axes": {side: matrix.tolist() for side, matrix in MANO_ROOT_TO_PROJECT_AXES.items()},
        "serialization": "JSON float64; official FK float32; max absolute coordinate error <=1e-5 metre",
        "local_pose_shape_reprojection_optimization": "not_implemented_v1",
    }
    digest = canonical_sha256(output)
    source["canonical_semantic_sha256"] = pre["canonical_semantic_sha256"] = digest
    # The final root has already passed anomaly rejection/SLERP before FK.
    final = build_temporal_root_pose(output, prepared, world_records, complete_rotations=False)
    for document in final:
        document["profile_id"] = PROFILE_ID
    final[0]["implementation"]["rotation_completion"] = "before_final_mano_fk"
    final[1]["final_pose_semantic_sha256"] = canonical_sha256(final[0])
    detail = {"profile_id": PROFILE_ID, "counts_by_side": {s: dict(v) for s, v in counts.items()},
              "scale_profiles": profiles_audit, "translation_filter": translation_filter,
              "translation_config": asdict(config), "fk_tolerance_m": FK_TOLERANCE_M,
    }
    return output, source, pre, final, detail


def verify_serialized_mano(canonical_path: Path, mano_fk: ManoFK) -> dict:
    with canonical_path.open(encoding="utf-8") as stream:
        document = json.load(stream)
    maximum = 0.0
    count = 0
    for side in SIDES:
        hands = [record["hands"][side] for record in document["records"] if record["hands"][side]["all_21_valid"]]
        if not hands:
            continue
        parameters = [hand["mano_assembly_mano"] for hand in hands]
        roots = np.asarray([p["root_axis_angle"] for p in parameters])
        poses = np.asarray([p["pose_axis_angle"] for p in parameters])
        betas = np.asarray([p["betas"] for p in parameters])
        fk = mano_fk(side, np.zeros_like(roots), roots, poses, betas)
        translations = np.asarray([p["translation_wrist_c2_m"] for p in parameters])
        scales = np.asarray([p["scale"] for p in parameters])
        reconstructed = translations[:, None] + scales[:, None, None] * (fk - fk[:, :1])
        saved = np.asarray([[joint["j_c2_m"] for joint in hand["joints"]] for hand in hands])
        if not np.isfinite(reconstructed).all() or not np.isfinite(saved).all():
            raise RuntimeError("Serialized MANO reconstruction contains nonfinite coordinates")
        error = float(np.max(np.abs(reconstructed - saved)))
        maximum = max(maximum, error)
        count += len(hands)
    if maximum > FK_TOLERANCE_M:
        raise RuntimeError(f"Serialized MANO reconstruction error {maximum} m exceeds {FK_TOLERANCE_M}")
    return {"valid_hand_frames": count, "max_absolute_coordinate_error_m": maximum, "tolerance_m": FK_TOLERANCE_M}
