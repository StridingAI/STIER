from __future__ import annotations
import math
from typing import Any
import numpy as np
from stier.reconstruction.camera import camera_from_calibration, project_camera, unproject_camera


JOINT_NAMES = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)


SIDES = ("left", "right")


def finite_point(value: Any, dims: int) -> list[float] | None:
    if not isinstance(value, list) or len(value) < dims:
        return None
    try:
        out = [float(item) for item in value[:dims]]
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(item) for item in out) else None


def quat_to_matrix_xyzw(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 0.0 or not math.isfinite(norm):
        raise RuntimeError("Invalid quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def transform_from_t_b_c(calibration: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    values = finite_point(calibration.get("T_b_c"), 7)
    if values is None:
        raise RuntimeError(f"Calibration {calibration.get('topic')} missing T_b_c")
    return np.array(values[:3], dtype=float), quat_to_matrix_xyzw(values[3:7])


def intrinsics(calibration: dict[str, Any]) -> tuple[float, float, float, float]:
    k = finite_point(calibration.get("K"), 9)
    if k is None:
        raise RuntimeError(f"Calibration {calibration.get('topic')} missing K")
    return float(k[0]), float(k[4]), float(k[2]), float(k[5])


def ray_from_pixel(xy: list[float], calibration: dict[str, Any]) -> np.ndarray:
    if calibration.get("distortion_model") == "fisheye624":
        rays, valid = unproject_camera([xy], camera_from_calibration(calibration))
        if not valid[0]:
            raise RuntimeError("Pixel outside fisheye624 sensor support")
        return rays[0]
    fx, fy, cx, cy = intrinsics(calibration)
    mx = (xy[0] - cx) / fx
    my = (xy[1] - cy) / fy
    if calibration.get("distortion_model") == "ds":
        d = finite_point(calibration.get("D"), 6)
        if d is None:
            raise RuntimeError(f"Calibration {calibration.get('topic')} missing ds D")
        xi = float(d[4])
        alpha = float(d[5])
        r2 = mx * mx + my * my
        mz_num = 1.0 - alpha * alpha * r2
        mz_sqrt_arg = 1.0 - (2.0 * alpha - 1.0) * r2
        if mz_sqrt_arg < 0.0:
            raise RuntimeError("Pixel outside ds unprojection domain")
        mz_den = alpha * math.sqrt(mz_sqrt_arg) + (1.0 - alpha)
        if abs(mz_den) < 1e-12:
            raise RuntimeError("Invalid ds unprojection denominator")
        mz = mz_num / mz_den
        scale_sqrt_arg = mz * mz + (1.0 - xi * xi) * r2
        scale_den = mz * mz + r2
        if scale_sqrt_arg < 0.0 or abs(scale_den) < 1e-12:
            raise RuntimeError("Pixel outside ds unprojection domain")
        scale = (mz * xi + math.sqrt(scale_sqrt_arg)) / scale_den
        ray = np.array([scale * mx, scale * my, scale * mz - xi], dtype=float)
    else:
        ray = np.array([mx, my, 1.0], dtype=float)
    norm = np.linalg.norm(ray)
    if norm <= 0.0:
        raise RuntimeError("Degenerate pixel ray")
    return ray / norm


def line_midpoint(origin_a: np.ndarray, dir_a: np.ndarray, origin_b: np.ndarray, dir_b: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    w0 = origin_a - origin_b
    a = float(np.dot(dir_a, dir_a))
    b = float(np.dot(dir_a, dir_b))
    c = float(np.dot(dir_b, dir_b))
    d = float(np.dot(dir_a, w0))
    e = float(np.dot(dir_b, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-9:
        raise RuntimeError("Rays nearly parallel")
    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    point_a = origin_a + s * dir_a
    point_b = origin_b + t * dir_b
    midpoint = (point_a + point_b) * 0.5
    residual = float(np.linalg.norm(point_a - point_b))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(dir_a, dir_b))))))
    return midpoint, residual, angle, min(s, t)


def project_body(point_body: np.ndarray, calibration: dict[str, Any]) -> list[float] | None:
    translation, rotation = transform_from_t_b_c(calibration)
    point_camera = rotation.T @ (point_body - translation)
    if calibration.get("distortion_model") == "fisheye624":
        pixels, valid = project_camera([point_camera], camera_from_calibration(calibration))
        return pixels[0].tolist() if valid[0] else None
    fx, fy, cx, cy = intrinsics(calibration)
    if calibration.get("distortion_model") == "ds":
        d = finite_point(calibration.get("D"), 6)
        if d is None:
            raise RuntimeError(f"Calibration {calibration.get('topic')} missing ds D")
        xi = float(d[4])
        alpha = float(d[5])
        x, y, z = [float(value) for value in point_camera[:3]]
        d1 = math.sqrt(x * x + y * y + z * z)
        z_xi = xi * d1 + z
        d2 = math.sqrt(x * x + y * y + z_xi * z_xi)
        denom = alpha * d2 + (1.0 - alpha) * z_xi
        if abs(denom) <= 1e-12:
            return None
        return [float(fx * x / denom + cx), float(fy * y / denom + cy)]
    if point_camera[2] <= 1e-8:
        return None
    return [float(point_camera[0] / point_camera[2] * fx + cx), float(point_camera[1] / point_camera[2] * fy + cy)]
