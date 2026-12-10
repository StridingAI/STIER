from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import numpy as np


def infer_native_fisheye(runtime, observation, bbox, side, calibration):
    import cv2
    from stier.reconstruction.camera import camera_from_calibration, project_camera
    from stier.reconstruction.motion.rectification import (
        _virtual_remap,
        virtual_window_geometry,
    )

    camera = camera_from_calibration(calibration)
    image, decode_seconds = runtime._decode_image(Path(observation["rgb_path"]))
    runtime.detected_rgb_decode_seconds += decode_seconds
    geometry = virtual_window_geometry(camera, [bbox], dilation=runtime.rescale_factor)
    mx, my, support = _virtual_remap(camera, geometry)
    virtual = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    box = geometry["bbox_xyxy"][0].tolist()
    (hand,) = runtime._infer_boxes(
        virtual, [box], [float(side == "right")], [1.0], completed=False
    )
    K, rotation = geometry["K"], geometry["R_C2_from_V"]
    names = list(hand["joints_2d"])
    local_pixels = np.asarray(list(hand["joints_2d"].values()))
    rays = (
        np.column_stack((local_pixels, np.ones(len(names))))
        @ np.linalg.inv(K).T
        @ rotation.T
    )
    pixels, valid = project_camera(rays, camera)
    local_quality = deepcopy(hand["quality"])
    if not valid.all():
        hand["quality"]["native_projection_valid"] = dict(zip(names, valid.tolist()))
        hand["quality"]["original_local_joints_2d"] = deepcopy(hand["joints_2d"])
    hand["joints_2d"] = {
        name: pixel if good else None
        for name, pixel, good in zip(names, pixels.tolist(), valid, strict=True)
    }
    hand["joints_3d"] = dict(
        zip(
            hand["joints_3d"],
            (np.asarray(list(hand["joints_3d"].values())) @ rotation.T).tolist(),
        )
    )
    hand.update(person_id=0, detection_index=0, detector_bbox_xyxy=deepcopy(bbox))
    hand["quality"].update(
        camera_translation=(
            np.asarray(local_quality["camera_translation"]) @ rotation.T
        ).tolist(),
        focal_length_px=None,
        image_size=[camera.width, camera.height],
        box_center=((np.asarray(bbox[:2]) + bbox[2:]) / 2).tolist(),
        box_size=float(max(np.subtract(bbox[2:], bbox[:2]))),
        original_local_quality=local_quality,
        local_K=K.tolist(),
        R_C2_from_V=rotation.tolist(),
        source_model="fisheye624",
        source_image_path=observation["rgb_path"],
        virtual_source_fraction=float(support.mean()),
    )
    return hand
