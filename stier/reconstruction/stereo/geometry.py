from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any
import numpy as np
from stier.reconstruction.stereo_geometry import JOINT_NAMES, finite_point, line_midpoint, project_body, ray_from_pixel, transform_from_t_b_c


@dataclass(frozen=True)
class StereoThresholds:
    max_reprojection_error_px: float = 12.0
    max_ray_residual_m: float = 0.04
    min_triangulation_angle_deg: float = 1.0
    min_range_m: float = 0.05
    max_range_m: float = 3.0
    soft_quality_gates: bool = False

    def validate(self) -> None:
        values = (
            self.max_reprojection_error_px,
            self.max_ray_residual_m,
            self.min_triangulation_angle_deg,
            self.min_range_m,
            self.max_range_m,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("triangulation thresholds must be finite and non-negative")
        if self.max_range_m <= self.min_range_m:
            raise ValueError("max_range_m must exceed min_range_m")


def _nullable_point(point: np.ndarray | None) -> list[float] | None:
    if point is None or point.shape != (3,) or not np.isfinite(point).all():
        return None
    return [float(value) for value in point]


def _point_c2_from_body(point_body: np.ndarray, camera2: dict[str, Any]) -> np.ndarray:
    translation, rotation = transform_from_t_b_c(camera2)
    return rotation.T @ (point_body - translation)


def _transform_point(transform: np.ndarray | None, point: np.ndarray) -> np.ndarray | None:
    if transform is None:
        return None
    return transform[:3, :3] @ point + transform[:3, 3]


def _joint_2d(hand: dict[str, Any], name: str) -> list[float] | None:
    joints = hand.get("joints_2d")
    if isinstance(joints, dict):
        return finite_point(joints.get(name), 2)
    if isinstance(joints, list):
        try:
            index = JOINT_NAMES.index(name)
        except ValueError:
            return None
        return finite_point(joints[index] if index < len(joints) else None, 2)
    return None


def triangulate_diagnostic(
    name: str,
    camera2_hand: dict[str, Any],
    camera3_hand: dict[str, Any],
    camera2: dict[str, Any],
    camera3: dict[str, Any],
    T_W_C2: np.ndarray | None,
    thresholds: StereoThresholds,
) -> dict[str, Any]:
    uv2 = _joint_2d(camera2_hand, name)
    uv3 = _joint_2d(camera3_hand, name)
    detail: dict[str, Any] = {
        "name": name,
        "camera2_xy_px": uv2,
        "camera3_xy_px": uv3,
        "raw_candidate_b_m": None,
        "raw_candidate_c2_m": None,
        "raw_candidate_w_m": None,
        "j_b_m": None,
        "j_c2_m": None,
        "j_w_m": None,
        "valid": False,
        "source": "invalid",
        "failure_reasons": [],
        "quality_flags": [],
    }
    if uv2 is None or uv3 is None:
        detail["failure_reasons"].append("missing_2d")
        return detail

    t2, r2 = transform_from_t_b_c(camera2)
    t3, r3 = transform_from_t_b_c(camera3)
    try:
        ray2_b = r2 @ ray_from_pixel(uv2, camera2)
        ray3_b = r3 @ ray_from_pixel(uv3, camera3)
        point_b, residual, angle_deg, minimum_depth = line_midpoint(t2, ray2_b, t3, ray3_b)
    except (RuntimeError, ValueError) as error:
        detail["failure_reasons"].append(f"triangulation_failed:{error}")
        return detail

    point_c2 = _point_c2_from_body(point_b, camera2)
    point_w = _transform_point(T_W_C2, point_c2)
    point_c3 = r3.T @ (point_b - t3)
    projection2 = project_body(point_b, camera2)
    projection3 = project_body(point_b, camera3)
    error2 = math.dist(uv2, projection2) if projection2 is not None else None
    error3 = math.dist(uv3, projection3) if projection3 is not None else None
    maximum_error = max(error2, error3) if error2 is not None and error3 is not None else None

    detail.update(
        {
            "raw_candidate_b_m": _nullable_point(point_b),
            "raw_candidate_c2_m": _nullable_point(point_c2),
            "raw_candidate_w_m": _nullable_point(point_w),
            "camera2_reprojected_xy_px": projection2,
            "camera3_reprojected_xy_px": projection3,
            "camera2_reprojection_error_px": error2,
            "camera3_reprojection_error_px": error3,
            "max_reprojection_error_px": maximum_error,
            "ray_residual_m": float(residual),
            "triangulation_angle_deg": float(angle_deg),
            "minimum_ray_depth_m": float(minimum_depth),
            "camera2_depth_m": float(point_c2[2]),
            "camera3_depth_m": float(point_c3[2]),
            "range_c2_m": float(np.linalg.norm(point_c2)),
        }
    )
    finite_values = np.concatenate(
        (point_b, point_c2, point_c3, [residual, angle_deg, minimum_depth])
    )
    if not np.isfinite(finite_values).all():
        detail["failure_reasons"].append("non_finite_geometry")
    if minimum_depth <= 0.0 or point_c2[2] <= 0.0 or point_c3[2] <= 0.0:
        detail["failure_reasons"].append("non_positive_depth")
    range_c2_m = float(np.linalg.norm(point_c2))
    quality_flags = []
    if range_c2_m < thresholds.min_range_m or range_c2_m > thresholds.max_range_m:
        quality_flags.append("range_outside_gate")
    if angle_deg < thresholds.min_triangulation_angle_deg:
        quality_flags.append("triangulation_angle_below_minimum")
    if residual > thresholds.max_ray_residual_m:
        quality_flags.append("ray_residual_above_maximum")
    if maximum_error is None:
        detail["failure_reasons"].append("reprojection_unavailable")
    elif maximum_error > thresholds.max_reprojection_error_px:
        quality_flags.append("reprojection_error_above_maximum")
    detail["quality_flags"] = quality_flags
    if not thresholds.soft_quality_gates:
        detail["failure_reasons"].extend(quality_flags)
    if not detail["failure_reasons"]:
        detail["valid"] = True
        detail["source"] = "observed_stereo"
        detail["j_b_m"] = detail["raw_candidate_b_m"]
        detail["j_c2_m"] = detail["raw_candidate_c2_m"]
        detail["j_w_m"] = detail["raw_candidate_w_m"]
    return detail
