"""Run calibrated WiLoR, stereo geometry and official HaWoR on STIER tracks."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from .input import read_json, write_json


VIEWS = {"primary": "camera2", "secondary": "camera3"}
SIDES = ("left", "right")


def _rigid_world_pose(frame, body_from_primary):
    value = frame.get("camera_to_world")
    if value is None:
        pose = frame.get("pose") or {}
        if pose.get("valid") is False or pose.get("status") == "missing" or not pose:
            return None
        value = np.eye(4)
        value[:3, 3] = pose["translation_xyz"]
        value[:3, :3] = Rotation.from_quat(pose["rotation_xyzw"]).as_matrix()
        value = value @ body_from_primary
    transform = np.asarray(value, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("camera_to_world must be a finite 4×4 rigid transform")
    rotation = transform[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8)):
        raise ValueError("camera_to_world must be a rigid transform in metres")
    return transform.tolist()


def _inputs(sequence_dir, tracks_dir):
    timeline = read_json(sequence_dir / "stereo.json")
    timeline["records"] = timeline.pop("frames")
    records = timeline["records"]
    if not records:
        raise ValueError("Stereo sequence is empty")
    for camera in timeline["camera"].values():
        K = np.asarray(camera["K"], dtype=float).reshape(3, 3)
        camera.update(K=K.ravel().tolist(), fx=float(K[0, 0]), fy=float(K[1, 1]),
                      cx=float(K[0, 2]), cy=float(K[1, 2]))
    primary = timeline["camera"]["primary"]
    extrinsic = primary["T_b_c"]
    body_from_primary = np.eye(4)
    body_from_primary[:3, 3] = extrinsic[:3]
    body_from_primary[:3, :3] = Rotation.from_quat(extrinsic[3:]).as_matrix()

    track_rows = {view: read_json(tracks_dir / f"{name}.json")["records"]
                  for name, view in VIEWS.items()}
    if any(len(rows) != len(records) for rows in track_rows.values()):
        raise ValueError("Both tracking outputs must cover the complete stereo timeline")
    world, delivery = [], []
    for index, frame in enumerate(records):
        if frame["episode_frame_index"] != index:
            raise ValueError("Stereo timeline must be contiguous and zero-based")
        frame["episode_id"] = timeline["episode_id"]
        pose = _rigid_world_pose(frame, body_from_primary)
        world.append({"T_W_C2": pose, "valid": pose is not None,
                      "slam_segment_id": frame["slam_segment_id"]})
        row = {"frame": index, "source_frame_id": frame["source_frame_id"],
               "source_timestamp_ns": frame["source_timestamp_ns"], "cameras": {}}
        for view in VIEWS.values():
            source = frame["camera_frames"][view]
            track = track_rows[view][index]
            if (source["source_frame_id"], source["timestamp_ns"]) != (
                    track["source_frame_id"], track["timestamp_ns"]):
                raise ValueError(f"{view} tracking source differs from stereo frame {index}")
            path = (sequence_dir / source["rgb_frame"]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            source["rgb_frame"] = str(path)
            hands = track["hands"]
            for side in SIDES:
                roi = hands[side]
                if roi is None:
                    continue
                box = np.asarray(roi["bbox_xyxy"], dtype=float)
                if box.shape != (4,) or not np.isfinite(box).all() or not (box[2:] > box[:2]).all():
                    raise ValueError(f"{view} {side} bounding box is invalid at frame {index}")
                if not all(isinstance(roi[key], str) and roi[key] for key in (
                        "candidate_id", "physical_track_id", "owner_epoch_id")):
                    raise ValueError(f"{view} {side} bounding box has no stable tracking identity at frame {index}")
            row["cameras"][view] = hands
        delivery.append(row)
    for key in ("source_frame_id", "source_timestamp_ns"):
        if len({frame[key] for frame in records}) != len(records):
            raise ValueError(f"Stereo timeline repeats {key}")
    for view in VIEWS.values():
        if len({frame["camera_frames"][view]["source_frame_id"] for frame in records}) != len(records):
            raise ValueError(f"{view} timeline repeats a source frame")
    return timeline, world, {"records": delivery}


def _predictions(canonical):
    records = []
    for frame in canonical["records"]:
        hands = {}
        for side in SIDES:
            hand = frame["hands"][side]
            mano = hand.get("mano_assembly_mano")
            if mano is None:
                hands[side] = None
                continue
            joints = hand["joints"]
            hands[side] = {
                "joints_camera_m": [joint["j_c2_m"] for joint in joints],
                "joints_world_m": [joint["j_w_m"] for joint in joints] if all(joint["world_valid"] for joint in joints) else None,
                "mano": mano,
            }
        records.append({"source_frame_id": frame["source_frame_id"],
                        "source_timestamp_ns": frame["source_timestamp_ns"], "hands": hands})
    return {"schema": "stier.predictions.v1", "coordinate_frame": "primary_camera_optical",
            "unit": "metre", "records": records}


def _reconstruct(timeline, world, delivery, work, runtime, *, secondary_view):
    from .reconstruction.motion import mano_assembly
    from .reconstruction.motion.fusion import collect_current_stereo_measurements
    from .reconstruction.motion.rectification import prepare_rectified_camera2
    from .reconstruction.motion.secondary_view import recover_secondary
    from .reconstruction.motion.temporal import run_official_temporal_backend
    from .reconstruction.motion.translation import TranslationConfig
    from .reconstruction.stereo.association import build_canonical_joints
    from .reconstruction.stereo.crops import reconstruct_crops
    from .reconstruction.stereo.geometry import StereoThresholds

    contract, completion, crops, wilor_metrics = reconstruct_crops(timeline, delivery, runtime)
    canonical, sources, pose, geometry = build_canonical_joints(
        contract, completion, timeline, crops, StereoThresholds(), world_records=world,
    )

    source_root = Path(runtime["hawor_root"]).resolve(strict=True)
    mano_root = Path(runtime["mano_root"]).resolve(strict=True)
    assets = {
        "direct_checkpoint": Path(runtime["hawor_checkpoint"]),
        "infiller_checkpoint": Path(runtime["hawor_infiller"]),
        "model_config": Path(runtime["hawor_config"]),
        "mano_left": mano_root / "MANO_LEFT.pkl",
        "mano_right": mano_root / "MANO_RIGHT.pkl",
        "mano_mean": mano_root / "mano_mean_params.npz",
    }
    rectification = timeline["camera"]["primary"]
    max_fill_gap = 10
    rectified, _ = prepare_rectified_camera2(
        timeline, completion, work / "rectified",
        K=np.asarray(rectification["K"], dtype=float).reshape(3, 3),
        width=rectification["width"], height=rectification["height"],
    )
    temporal, temporal_metrics = run_official_temporal_backend(
        rectified, world, work / "hawor", official_source_root=source_root, assets=assets,
        max_fill_gap_frames=max_fill_gap, window_optimization=True,
    )
    measurements = collect_current_stereo_measurements(timeline, completion, crops)
    model = {"frontend": "qwen_efficienttam_stereo"}
    with mano_assembly.official_mano_fk(work / "fk", source_root, assets) as fk:
        final, _, _, bundle, _ = mano_assembly.build_mano_assembly(
            canonical, sources, pose, temporal, world, measurements, mano_fk=fk, model_metadata=model,
            translation_config=TranslationConfig(),
            max_fill_gap_frames=max_fill_gap,
        )
        if secondary_view:
            secondary_metrics = recover_secondary(
                timeline, completion, canonical, final, bundle[0], world, work / "secondary",
                source_root, assets, fk, max_fill_gap,
            )
        serialized = work / "canonical_joints.json"
        write_json(serialized, final)
        verify = mano_assembly.verify_serialized_mano(serialized, fk)
    receipt = {"frames": len(timeline["records"]), "world_pose_frames": sum(row["valid"] for row in world),
               "wilor": wilor_metrics,
               "ha_wor": temporal_metrics, "stereo": geometry, "mano_fk": verify}
    if secondary_view:
        receipt["secondary_ha_wor"] = secondary_metrics
    return final, bundle[0], receipt


def run(sequence_dir: Path, tracks_dir: Path, output: Path, runtime: dict, *, secondary_view: bool = False):
    timeline, world, delivery = _inputs(sequence_dir, tracks_dir)
    output.mkdir()
    with TemporaryDirectory(prefix=".backend-", dir=output) as work:
        final, final_pose, receipt = _reconstruct(
            timeline, world, delivery, Path(work), runtime, secondary_view=secondary_view,
        )
    write_json(output / "canonical_joints.json", final)
    write_json(output / "predictions.json", _predictions(final))
    write_json(output / "final_pose.json", final_pose)
    write_json(output / "receipt.json", receipt)
    return receipt
