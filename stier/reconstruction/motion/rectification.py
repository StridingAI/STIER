from __future__ import annotations
import hashlib
from pathlib import Path
import shutil
from typing import Any
import numpy as np
from stier.reconstruction.camera import Camera, Fisheye624Camera, camera_from_calibration, project_camera, rectification_map_sha256, unproject_camera
from stier.reconstruction.stereo.selection import completion_identity_hand
from .temporal import owner_identity_id, stereo_pair_identity_id


VIRTUAL_VIEW_SIZE = 512


MODEL_BOX_DILATION = 1.2


VIRTUAL_VIEW_GUARD_PX = 2.0


MIN_VIRTUAL_FOCAL_PX = 16.0


class VirtualViewError(ValueError):
    pass


def _bbox_perimeter(value: Any, samples_per_edge: int = 17) -> np.ndarray:
    box = np.asarray(value, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        raise ValueError("camera2 ROI must be a finite positive-area bbox")
    x0, y0, x1, y1 = box
    x, y = np.linspace(x0, x1, samples_per_edge), np.linspace(y0, y1, samples_per_edge)
    return np.concatenate(
        (
            np.stack((x, np.full_like(x, y0)), axis=1),
            np.stack((np.full_like(y, x1), y), axis=1),
            np.stack((x[::-1], np.full_like(x, y1)), axis=1),
            np.stack((np.full_like(y, x0), y[::-1]), axis=1),
        )
    )


def _bbox_samples(value: Any) -> np.ndarray:
    box = np.asarray(value, dtype=np.float64)
    perimeter = _bbox_perimeter(box)
    x = np.linspace(box[0], box[2], 5)
    y = np.linspace(box[1], box[3], 5)
    grid_x, grid_y = np.meshgrid(x, y)
    return np.concatenate((perimeter, np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)))


def source_roi_support(value: Any, camera: Camera) -> dict[str, Any]:
    box = np.asarray(value, dtype=np.float64)
    _bbox_perimeter(box)
    visible = np.maximum(box[:2], [0.0, 0.0]).tolist() + np.minimum(
        box[2:], [camera.width - 1.0, camera.height - 1.0]).tolist()
    visible = np.asarray(visible)
    if np.any(visible[2:] <= visible[:2]):
        raise VirtualViewError("source_roi_has_no_image_support")
    rays, valid = unproject_camera(_bbox_samples(visible), camera)
    if not bool(valid.all()) and not (isinstance(camera, Fisheye624Camera) and valid.sum() >= 3):
        raise VirtualViewError("source_roi_outside_double_sphere_domain")
    return dict(source_bbox_xyxy=box.tolist(), source_visible_bbox_xyxy=visible.tolist(),
        source_bbox_clipped=not np.array_equal(box, visible),
        calibrated_sample_fraction=float(valid.mean()),
        source_visible_area_fraction=float(np.prod(visible[2:] - visible[:2]) / np.prod(box[2:] - box[:2])),
        support_convention="intersection with source pixel-centre extent; raw bbox unchanged")


def _camera_basis(rays_c2: np.ndarray) -> np.ndarray:
    optical_axis = np.mean(rays_c2, axis=0)
    norm = float(np.linalg.norm(optical_axis))
    if not np.isfinite(norm) or norm <= 1e-9:
        raise VirtualViewError("virtual_view_ray_cluster_degenerate")
    z_axis = optical_axis / norm
    x_axis = np.cross(np.asarray([0.0, 1.0, 0.0]), z_axis)
    if np.linalg.norm(x_axis) <= 1e-6:
        x_axis = np.cross(np.asarray([0.0, 0.0, 1.0]), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.stack((x_axis, y_axis, z_axis), axis=1)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-8
    ):
        raise VirtualViewError("virtual_view_rotation_invalid")
    return rotation


def _project_rays_to_virtual(rays_c2: np.ndarray, rotation_c2_from_virtual: np.ndarray) -> np.ndarray:
    rays_virtual = rays_c2 @ rotation_c2_from_virtual
    if not np.isfinite(rays_virtual).all() or np.any(rays_virtual[:, 2] <= 1e-6):
        raise VirtualViewError("virtual_view_projection_domain_unavailable")
    return rays_virtual[:, :2] / rays_virtual[:, 2:]


def _map_bbox_to_virtual(
    value: Any,
    camera: Camera,
    rotation_c2_from_virtual: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    support = source_roi_support(value, camera)
    rays, valid = unproject_camera(_bbox_samples(support['source_visible_bbox_xyxy']), camera)
    if isinstance(camera, Fisheye624Camera):
        rays = rays[valid]
    elif not bool(valid.all()):
        raise VirtualViewError("source_roi_outside_double_sphere_domain")
    normalized = _project_rays_to_virtual(rays, rotation_c2_from_virtual)
    pixels = normalized * np.asarray([K[0, 0], K[1, 1]]) + K[:2, 2]
    return np.concatenate((pixels.min(axis=0), pixels.max(axis=0))), pixels


def virtual_window_geometry(
    camera: Camera,
    boxes: list[Any],
    *,
    view_size: int = VIRTUAL_VIEW_SIZE,
    dilation: float = MODEL_BOX_DILATION,
) -> dict[str, Any]:
    if not boxes:
        raise VirtualViewError("virtual_view_window_has_no_roi")
    if type(view_size) is not int or view_size <= 0 or not np.isfinite(dilation) or dilation < 1.0:
        raise ValueError("virtual view dimensions and dilation are invalid")
    all_rays = []
    for value in boxes:
        box = source_roi_support(value, camera)['source_visible_bbox_xyxy']
        rays, valid = unproject_camera(_bbox_samples(box), camera)
        if isinstance(camera, Fisheye624Camera):
            rays = rays[valid]
        elif not bool(valid.all()):
            raise VirtualViewError("source_roi_outside_double_sphere_domain")
        all_rays.append(rays)
    rotation = _camera_basis(np.concatenate(all_rays, axis=0))
    normalized_boxes = []
    required_extent = 0.0
    for rays in all_rays:
        normalized = _project_rays_to_virtual(rays, rotation)
        box = np.concatenate((normalized.min(axis=0), normalized.max(axis=0)))
        size = float(np.max(box[2:] - box[:2]))
        center = (box[:2] + box[2:]) / 2.0
        required_extent = max(required_extent, float(np.max(np.abs(center) + 0.5 * dilation * size)))
        normalized_boxes.append(box)
    if not np.isfinite(required_extent) or required_extent <= 1e-9:
        raise VirtualViewError("virtual_view_angular_extent_invalid")
    focal = (view_size / 2.0 - 1.0 - VIRTUAL_VIEW_GUARD_PX) / required_extent
    if not np.isfinite(focal) or focal < MIN_VIRTUAL_FOCAL_PX:
        raise VirtualViewError("virtual_view_angular_extent_too_wide")
    center = view_size / 2.0
    K = np.asarray([[focal, 0.0, center], [0.0, focal, center], [0.0, 0.0, 1.0]])
    mapped_boxes = [
        np.concatenate((box[:2] * focal + center, box[2:] * focal + center))
        for box in normalized_boxes
    ]
    for box in mapped_boxes:
        size = float(np.max(box[2:] - box[:2])) * dilation
        crop_min = (box[:2] + box[2:]) / 2.0 - size / 2.0
        crop_max = crop_min + size
        if np.any(crop_min < 0.0) or np.any(crop_max > view_size - 1.0):
            raise VirtualViewError("model_crop_leaves_virtual_view")
    fingerprint = hashlib.sha256(
        np.ascontiguousarray(rotation, dtype="<f8").tobytes()
        + np.ascontiguousarray(K, dtype="<f8").tobytes()
        + np.asarray([view_size], dtype="<i8").tobytes()
    ).hexdigest()
    return {
        "K": K,
        "R_C2_from_V": rotation,
        "bbox_xyxy": mapped_boxes,
        "fingerprint": fingerprint,
        "view_size": view_size,
        "dilation": dilation,
    }


def _virtual_remap(
    camera: Camera,
    geometry: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = geometry["view_size"]
    K = geometry["K"]
    grid_x, grid_y = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    rays_virtual = np.stack(
        (
            (grid_x.ravel() - K[0, 2]) / K[0, 0],
            (grid_y.ravel() - K[1, 2]) / K[1, 1],
            np.ones(size * size),
        ),
        axis=1,
    )
    rays_c2 = rays_virtual @ geometry["R_C2_from_V"].T
    pixels, valid = project_camera(rays_c2, camera)
    valid &= (
        (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] <= camera.width - 1.0)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] <= camera.height - 1.0)
    )
    map_x = pixels[:, 0].reshape(size, size).astype(np.float32)
    map_y = pixels[:, 1].reshape(size, size).astype(np.float32)
    valid_mask = valid.reshape(size, size)
    map_x[~valid_mask] = -1.0
    map_y[~valid_mask] = -1.0
    return map_x, map_y, valid_mask


def render_virtual_window(
    records: list[dict[str, Any]],
    frames: list[int],
    side: str,
    camera: Camera,
    output_root: Path,
) -> dict[str, Any]:
    import cv2

    boxes = [records[index]["hands"][side]["bbox_xyxy"] for index in frames]
    geometry = virtual_window_geometry(camera, boxes)
    map_x, map_y, valid_mask = _virtual_remap(camera, geometry)
    directory = output_root / side / (
        f"{frames[0]:06d}_{frames[-1]:06d}_{geometry['fingerprint'][:12]}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    image_paths, diagnostics = [], []
    try:
        for local_index, (frame_index, source_box, box) in enumerate(
            zip(frames, boxes, geometry["bbox_xyxy"], strict=True)
        ):
            source_path = Path(records[frame_index]["source_rgb"])
            image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (camera.height, camera.width):
                raise RuntimeError(f"camera2 source RGB is missing or has wrong size: {source_path}")
            virtual = cv2.remap(
                image,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            size = float(np.max(box[2:] - box[:2])) * geometry["dilation"]
            crop_min = np.floor((box[:2] + box[2:]) / 2.0 - size / 2.0).astype(int)
            crop_max = np.ceil((box[:2] + box[2:]) / 2.0 + size / 2.0).astype(int)
            crop_min = np.clip(crop_min, 0, geometry["view_size"] - 1)
            crop_max = np.clip(crop_max, 1, geometry["view_size"])
            crop_valid = valid_mask[crop_min[1] : crop_max[1], crop_min[0] : crop_max[0]]
            source_fraction = float(crop_valid.mean()) if crop_valid.size else 0.0
            _, roi_pixels = _map_bbox_to_virtual(
                source_box,
                camera,
                geometry["R_C2_from_V"],
                geometry["K"],
            )
            roi_indices = np.rint(roi_pixels).astype(int)
            roi_in_view = (
                (roi_indices[:, 0] >= 0)
                & (roi_indices[:, 0] < geometry["view_size"])
                & (roi_indices[:, 1] >= 0)
                & (roi_indices[:, 1] < geometry["view_size"])
            )
            roi_valid = np.zeros(len(roi_indices), dtype=np.bool_)
            roi_valid[roi_in_view] = valid_mask[
                roi_indices[roi_in_view, 1], roi_indices[roi_in_view, 0]
            ]
            # Nearest virtual pixel centres can lie outside the source image
            # even when a continuous boundary ray is retained by the view.
            roi_raster_retained_fraction = float(roi_valid.mean())
            roi_retained_fraction = float(((roi_pixels >= 0.0) & (roi_pixels <= geometry['view_size'] - 1.0)).all(axis=1).mean())
            if roi_retained_fraction < 1.0:
                raise VirtualViewError("source_roi_truncated_by_virtual_view")
            frame_path = directory / f"{local_index:02d}_{frame_index:06d}.jpg"
            if not cv2.imwrite(str(frame_path), virtual, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f"failed to write virtual camera2 frame {frame_index}")
            image_paths.append(str(frame_path))
            diagnostics.append(
                {
                    "episode_frame_index": frame_index,
                    "source_frame_id": records[frame_index]["source_frame_id"],
                    "model_bbox_xyxy": box.tolist(),
                    "roi_retained_fraction": roi_retained_fraction,
                    "roi_raster_retained_fraction": roi_raster_retained_fraction,
                    **source_roi_support(source_box, camera),
                    "model_crop_source_fraction": source_fraction,
                    "effective_bbox_size_px": float(np.max(box[2:] - box[:2])),
                }
            )
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return {
        "frames": list(frames),
        "side": side,
        "projection_fingerprint": geometry["fingerprint"],
        "K": geometry["K"].tolist(),
        "R_C2_from_V": geometry["R_C2_from_V"].tolist(),
        "view_size": geometry["view_size"],
        "map_sha256": rectification_map_sha256(map_x, map_y, valid_mask),
        "valid_source_fraction": float(valid_mask.mean()),
        "records": diagnostics,
        "images": image_paths,
        "boxes": [box.tolist() for box in geometry["bbox_xyxy"]],
    }


def release_virtual_window_images(view: dict[str, Any], output_root: Path) -> None:
    root = output_root.resolve()
    directories = {Path(path).resolve().parent for path in view["images"]}
    for directory in directories:
        if directory == root or root not in directory.parents:
            raise RuntimeError(f"virtual window image directory leaves its output root: {directory}")
        shutil.rmtree(directory)


def prepare_rectified_camera2(
    timeline: dict[str, Any],
    completion: dict[str, Any],
    output_dir: Path,
    *,
    K: Any,
    width: int,
    height: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import cv2

    records, completion_records = timeline.get("records"), completion.get("records")
    if not isinstance(records, list) or not isinstance(completion_records, list) or len(records) != len(completion_records):
        raise RuntimeError("rectification timeline/completion records differ")
    primary = (timeline.get("camera") or {}).get("primary") or {}
    camera = camera_from_calibration(primary)
    matrix = np.asarray(K, dtype=np.float64)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_records = []
    digest = hashlib.sha256()
    failure_counts: dict[str, dict[str, int]] = {side: {} for side in ("left", "right")}
    for frame_index, (record, completion_record) in enumerate(zip(records, completion_records, strict=True)):
        if record.get("episode_frame_index") != frame_index or completion_record.get("episode_frame_index") != frame_index:
            raise RuntimeError("rectification frame order is not canonical")
        source_frame_id = record.get("source_frame_id")
        if completion_record.get("source_frame_id") != source_frame_id:
            raise RuntimeError("rectification source identity mismatch")
        source_path = Path(record["camera_frames"]["camera2"]["rgb_frame"])
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (camera.height, camera.width):
            raise RuntimeError(f"camera2 source RGB is missing or has wrong size: {source_path}")
        source_hash = record["camera_frames"]["camera2"].get("image_sha256")
        digest.update(f"{frame_index}:{source_frame_id}:{source_hash}\n".encode("utf-8"))
        hands = {}
        for side in ("left", "right"):
            delivered = completion_record["hands"][side]
            roi, failure, support = None, "production_camera2_roi_unavailable", None
            identity_hand = completion_identity_hand(timeline, completion, frame_index, side)
            identity_record = {
                "episode_id": record.get("episode_id", timeline.get("episode_id")),
                "slam_segment_id": record.get("slam_segment_id", timeline.get("slam_segment_id")),
                "hands": {side: identity_hand},
            }
            owner_identity = owner_identity_id(identity_record, side)
            delivered_camera2 = (delivered.get("delivered_bboxes") or {}).get("camera2")
            if owner_identity is not None and isinstance(delivered_camera2, dict):
                try:
                    value = np.asarray(delivered_camera2["bbox_xyxy"], dtype=np.float64)
                    support = source_roi_support(value, camera)
                    roi, failure = value.tolist(), None
                except (KeyError, TypeError, ValueError) as error:
                    failure = str(error)
            if failure:
                failure_counts[side][failure] = failure_counts[side].get(failure, 0) + 1
            hands[side] = {
                "valid": roi is not None,
                "bbox_xyxy": roi,
                "owner_epoch_id": identity_hand.get("owner_epoch_id"),
                "completion_parent_owner_epoch_ids": identity_hand.get("completion_parent_owner_epoch_ids"),
                "completion_identity_context": identity_hand.get("completion_identity_context"),
                "physical_track_ids": delivered.get("physical_track_ids"),
                "owner_identity_id": owner_identity,
                "stereo_pair_identity_id": stereo_pair_identity_id(identity_record, side),
                "failure_reason": failure,
                "source_roi_support": support,
            }
        output_records.append(
            {
                "episode_frame_index": frame_index,
                "episode_id": record.get("episode_id", timeline.get("episode_id")),
                "slam_segment_id": record.get("slam_segment_id", timeline.get("slam_segment_id")),
                "source_frame_id": source_frame_id,
                "source_timestamp_ns": record.get("source_timestamp_ns"),
                "source_rgb": str(source_path),
                "source_rgb_sha256": source_hash,
                "hands": hands,
            }
        )
    document = {
        "schema": "node3_hawor_window_camera2_v1",
        "frame_count": len(output_records),
        "camera": primary,
        "rectification": {
            "source_model": "double_sphere" if primary["distortion_model"] == "ds" else primary["distortion_model"],
            "target_model": "window_fixed_virtual_pinhole",
            "view_size": VIRTUAL_VIEW_SIZE,
            "principal_point": [VIRTUAL_VIEW_SIZE / 2.0, VIRTUAL_VIEW_SIZE / 2.0],
            "focal_policy": "fit_identity_window_roi_with_single_model_dilation",
            "model_box_dilation": MODEL_BOX_DILATION,
            "model_crop_source_fraction_policy": "audit_only_black_context_allowed",
            "legacy_contract_K": matrix.tolist(),
            "legacy_contract_size": [width, height],
            "virtual_windows_root": str(output_dir / "virtual_windows"),
        },
        "frame_digest": digest.hexdigest(),
        "records": output_records,
    }
    metrics = {
        "source_roi_valid_count": {
            side: sum(record["hands"][side]["valid"] for record in output_records)
            for side in ("left", "right")
        },
        "source_roi_failure_counts": failure_counts,
    }
    return document, metrics
