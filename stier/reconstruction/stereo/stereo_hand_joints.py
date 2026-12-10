from __future__ import annotations
import math
from typing import Any
import numpy as np
from stier.reconstruction.stereo_geometry import JOINT_NAMES
from .geometry import StereoThresholds, triangulate_diagnostic
from .wrist_pose_estimation import construct_physical_frame


def triangulate_hand_pair(
    camera2_hand: dict[str, Any] | None,
    camera3_hand: dict[str, Any] | None,
    camera2: dict[str, Any],
    camera3: dict[str, Any],
    world_from_camera2: np.ndarray | None,
    thresholds: StereoThresholds,
) -> list[dict[str, Any]]:
    if camera2_hand is None or camera3_hand is None:
        return [
            {
                "name": name,
                "valid": False,
                "source": "invalid",
                "j_c2_m": None,
                "j_w_m": None,
                "max_reprojection_error_px": None,
                "ray_residual_m": None,
                "triangulation_angle_deg": None,
                "failure_reasons": ["crop_inference_failed"],
            }
            for name in JOINT_NAMES
        ]
    return [
        triangulate_diagnostic(
            name,
            camera2_hand,
            camera3_hand,
            camera2,
            camera3,
            world_from_camera2,
            thresholds,
        )
        for name in JOINT_NAMES
    ]


def hand_pair_gate(joints: list[dict[str, Any]], minimum: int) -> tuple[bool, tuple[Any, ...]]:
    palm_names = {"wrist", "thumb_mcp", "index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp"}
    palm = [joint for joint in joints if joint["name"] in palm_names and joint.get("valid") is True]
    wrist_valid = joints[0]["name"] == "wrist" and joints[0].get("valid") is True
    reprojection = [float(joint["max_reprojection_error_px"]) for joint in palm]
    residual = [float(joint["ray_residual_m"]) for joint in palm]
    valid = wrist_valid and len(palm) >= minimum
    return (
        valid,
        (
            0 if valid else 1,
            -len(palm),
            max(reprojection, default=math.inf),
            max(residual, default=math.inf),
        ),
    )


def wrist_pose_from_joints(
    joints: list[dict[str, Any]],
    coordinate: str,
    side: str,
) -> dict[str, Any]:
    validity = "valid" if coordinate == "j_c2_m" else "world_valid"
    points = {
        joint["name"]: np.asarray(joint[coordinate], dtype=np.float64)
        for joint in joints
        if joint.get(validity) is True and joint.get(coordinate) is not None
    }
    frame = construct_physical_frame(points, side)
    if frame.get("valid") is not True:
        return {
            "valid": False,
            "T": None,
            "failure_reasons": list(frame.get("failure_reasons") or []),
        }
    matrix = np.asarray(frame["T_C2_H"], dtype=np.float64)
    if not np.array_equal(matrix[:3, 3], points["wrist"]):
        raise RuntimeError("pre-continuity pose root is not the canonical wrist")
    return {"valid": True, "T": matrix.tolist(), "failure_reasons": []}
