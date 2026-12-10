from __future__ import annotations
import math
from typing import Any
import numpy as np


LOCAL_BASIS_CONTRACT = "physical_parallel_gripper_left_basis_fixed_v2"


MCP_NAMES = ("index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp")


ROOT_NAMES = ("wrist",) + MCP_NAMES


SIDES = ("left", "right")


SIDE_MULTIPLIERS = {"left": -1.0, "right": -1.0}


def _proper_rotation(rotation: np.ndarray) -> bool:
    return bool(
        rotation.shape == (3, 3)
        and np.isfinite(rotation).all()
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        and math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-6)
    )


def construct_physical_frame(points: dict[str, np.ndarray], side: str) -> dict[str, Any]:
    if side not in SIDES:
        raise ValueError(f"unsupported side: {side}")
    missing = [name for name in ROOT_NAMES if name not in points]
    if missing:
        return {"valid": False, "failure_reasons": [f"missing_required_joint:{name}" for name in missing]}
    values = {name: np.asarray(points[name], dtype=np.float64) for name in ROOT_NAMES}
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in values.values()):
        return {"valid": False, "failure_reasons": ["required_joint_nonfinite"]}
    wrist = values["wrist"]
    forward = np.mean(np.stack([values[name] for name in MCP_NAMES]), axis=0) - wrist
    lateral = values["index_mcp"] - values["pinky_mcp"]
    forward_norm = float(np.linalg.norm(forward))
    lateral_norm = float(np.linalg.norm(lateral))
    if forward_norm < 1e-5 or lateral_norm < 1e-5:
        return {"valid": False, "failure_reasons": ["direct_physical_geometry_degenerate"]}
    forward /= forward_norm
    lateral /= lateral_norm
    cross = np.cross(lateral, forward)
    conditioning = float(np.linalg.norm(cross))
    if conditioning < 1e-6:
        return {"valid": False, "failure_reasons": ["direct_physical_normal_degenerate"]}
    x_axis = SIDE_MULTIPLIERS[side] * cross / conditioning
    z_axis = forward - float(np.dot(forward, x_axis)) * x_axis
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    rotation = np.column_stack((x_axis, y_axis, z_axis))
    if not _proper_rotation(rotation):
        return {"valid": False, "failure_reasons": ["direct_physical_basis_not_proper"]}
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = wrist
    return {
        "valid": True,
        "source": "observed_stereo_direct_physical_root",
        "local_basis_contract": LOCAL_BASIS_CONTRACT,
        "side_multiplier": SIDE_MULTIPLIERS[side],
        "axis_semantics": {
            "x": "right dorsum-outward normal / left palm-inward normal",
            "y": "palm-plane lateral; legacy down label is not gravity",
            "z": "wrist to four-MCP center",
        },
        "conditioning_sin_angle": conditioning,
        "R_C2_H": rotation.tolist(),
        "T_C2_H": transform.tolist(),
        "failure_reasons": [],
    }
