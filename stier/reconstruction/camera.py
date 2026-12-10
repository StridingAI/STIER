from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
import hashlib
import math
from typing import Any
import numpy as np
from stier.reconstruction.double_sphere import projection_denominator_and_domain


def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(shape)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must have shape {shape}") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def quaternion_xyzw_to_matrix(value: Any) -> np.ndarray:
    quaternion = _finite_array(value, (4,), "quaternion_xyzw")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("quaternion_xyzw must have non-zero norm")
    x, y, z, w = quaternion / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def transform_from_translation_quaternion(translation_xyz: Any, rotation_xyzw: Any) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_xyzw_to_matrix(rotation_xyzw)
    transform[:3, 3] = _finite_array(translation_xyz, (3,), "translation_xyz")
    return transform


def validate_transform(value: Any, name: str = "transform") -> np.ndarray:
    transform = _finite_array(value, (4, 4), name)
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError(f"{name} must be homogeneous")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError(f"{name} rotation must be orthonormal")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-6):
        raise ValueError(f"{name} rotation must have determinant +1")
    return transform


@dataclass(frozen=True)
class DoubleSphereCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    xi: float
    alpha: float
    D: tuple[float, ...]
    T_B_C2: np.ndarray

    @classmethod
    def from_calibration(cls, calibration: dict[str, Any]) -> "DoubleSphereCamera":
        if calibration.get("distortion_model") != "ds":
            raise ValueError("camera2 distortion_model must be 'ds'")
        width = calibration.get("width")
        height = calibration.get("height")
        if type(width) is not int or width <= 0 or type(height) is not int or height <= 0:
            raise ValueError("camera2 width and height must be positive integers")
        K = _finite_array(calibration.get("K"), (3, 3), "camera2 K")
        D = np.asarray(calibration.get("D"), dtype=np.float64).reshape(-1)
        if D.shape != (6,) or not np.all(np.isfinite(D)):
            raise ValueError("camera2 D must contain six finite values")
        if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            raise ValueError("camera2 focal lengths must be positive")
        alpha = float(D[5])
        if not 0.0 < alpha < 1.0:
            raise ValueError("camera2 double-sphere alpha must be in (0, 1)")
        T_b_c = _finite_array(calibration.get("T_b_c"), (7,), "camera2 T_b_c")
        T_B_C2 = transform_from_translation_quaternion(T_b_c[:3], T_b_c[3:])
        return cls(
            width=width,
            height=height,
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            xi=float(D[4]),
            alpha=alpha,
            D=tuple(float(value) for value in D),
            T_B_C2=T_B_C2,
        )

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def to_document(self, rectified_K: Any, *, profile: str = "stier_rectified_pinhole_v1") -> dict[str, Any]:
        rectified = _finite_array(rectified_K, (3, 3), "rectified_K")
        map_x, map_y, valid = rectification_map(self, rectified)
        return {
            "schema": "stier.camera.v1",
            "camera_id": "camera2",
            "source_model": "double_sphere",
            "source_image_size": [self.width, self.height],
            "K": self.K.tolist(),
            "D": list(self.D),
            "xi": self.xi,
            "alpha": self.alpha,
            "T_B_C2": self.T_B_C2.tolist(),
            "rectified_model": "pinhole",
            "rectified_image_size": [self.width, self.height],
            "rectified_K": rectified.tolist(),
            "rectification_profile": profile,
            "rectification_map_sha256": rectification_map_sha256(map_x, map_y, valid),
            "transform_rule": "T_W_C2 = T_W_B @ T_B_C2",
        }


@dataclass(frozen=True)
class PinholeCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    T_B_C2: np.ndarray

    @classmethod
    def from_calibration(cls, calibration: dict[str, Any]) -> "PinholeCamera":
        if calibration.get("distortion_model") != "pinhole":
            raise ValueError("pinhole camera requires explicit distortion_model='pinhole'")
        width, height = calibration.get("width"), calibration.get("height")
        if type(width) is not int or width <= 0 or type(height) is not int or height <= 0:
            raise ValueError("pinhole width and height must be positive integers")
        K = _finite_array(calibration.get("K"), (3, 3), "pinhole K")
        if (K[0, 0] <= 0.0 or K[1, 1] <= 0.0 or K[0, 1] != 0.0
                or K[1, 0] != 0.0 or not np.array_equal(K[2], [0.0, 0.0, 1.0])):
            raise ValueError("pinhole K must have positive focal lengths and zero skew")
        distortion = np.asarray(calibration.get("D", []), dtype=np.float64)
        if not np.isfinite(distortion).all() or np.any(distortion != 0.0):
            raise ValueError("pinhole images must already be undistorted")
        T_b_c = _finite_array(calibration.get("T_b_c"), (7,), "pinhole T_b_c")
        return cls(width, height, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]),
                   float(K[1, 2]), transform_from_translation_quaternion(T_b_c[:3], T_b_c[3:]))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Fisheye624Camera:
    width: int
    height: int
    projection_params: tuple[float, ...]
    R_camera_from_native: np.ndarray
    T_B_C2: np.ndarray

    @classmethod
    def from_calibration(cls, calibration: dict[str, Any]) -> "Fisheye624Camera":
        width, height = calibration["width"], calibration["height"]
        if type(width) is not int or type(height) is not int or min(width, height) <= 0:
            raise ValueError("fisheye624 image dimensions must be positive integers")
        params = _finite_array(calibration["projection_params"], (15,), "fisheye624 parameters")
        if params[0] <= 0:
            raise ValueError("fisheye624 focal length must be positive")
        rotation = _finite_array(calibration["R_camera_from_native"], (3, 3), "native ray rotation")
        transform = np.eye(4)
        transform[:3, :3] = rotation
        validate_transform(transform, "native ray rotation")
        extrinsics = _finite_array(calibration["T_b_c"], (7,), "fisheye624 T_b_c")
        return cls(width, height, tuple(params), rotation,
                   transform_from_translation_quaternion(extrinsics[:3], extrinsics[3:]))

    @property
    def K(self) -> np.ndarray:
        f, cx, cy = self.projection_params[:3]
        return np.array([[f, 0., cx], [0., f, cy], [0., 0., 1.]])

    @cached_property
    def official(self):
        # Project Aria Tools handles Fisheye624 projection.
        from projectaria_tools.core import calibration, sophus

        return calibration.CameraCalibration("quest", calibration.FISHEYE624,
            np.asarray(self.projection_params), sophus.SE3(), self.width, self.height,
            None, math.pi / 2, "")

    @cached_property
    def forward(self):
        # The official toolkit vectorizes the dense virtual-view remapping.
        from hand_tracking_toolkit.camera import model_by_name

        p = self.projection_params
        return model_by_name["CameraModelType.FISHEYE624"](
            self.width, self.height, (p[0], p[0]), p[1:3], p[3:], np.eye(4))

    def project(self, points: Any) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        native = points @ self.R_camera_from_native
        valid = np.isfinite(native).all(axis=1) & (native[:, 2] > 1e-12)
        pixels = np.full((len(points), 2), np.nan)
        if valid.any():
            pixels[valid] = self.forward.eye_to_window(native[valid])
        valid &= np.isfinite(pixels).all(axis=1)
        return pixels, valid

    def unproject(self, pixels: Any) -> tuple[np.ndarray, np.ndarray]:
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
        valid = (np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= 0)
                 & (pixels[:, 0] <= self.width - 1) & (pixels[:, 1] >= 0)
                 & (pixels[:, 1] <= self.height - 1))
        rays = np.full((len(pixels), 3), np.nan)
        if valid.any():
            rays[valid] = np.array([self.official.unproject_no_checks(p) for p in pixels[valid]])
        valid &= np.isfinite(rays).all(axis=1) & (rays[:, 2] > 0)
        rays = rays @ self.R_camera_from_native.T
        recovered, projected = self.project(rays)
        valid &= projected & (np.linalg.norm(recovered - pixels, axis=1) <= 1e-4)
        rays[valid] /= np.linalg.norm(rays[valid], axis=1, keepdims=True)
        rays[~valid] = np.nan
        return rays, valid


Camera = DoubleSphereCamera | PinholeCamera | Fisheye624Camera


def camera_from_calibration(calibration: dict[str, Any]) -> Camera:
    model = calibration.get("distortion_model")
    if model == "ds":
        return DoubleSphereCamera.from_calibration(calibration)
    if model == "pinhole":
        return PinholeCamera.from_calibration(calibration)
    if model == "fisheye624":
        return Fisheye624Camera.from_calibration(calibration)
    raise ValueError(f"unsupported explicit camera distortion_model: {model!r}")


def project_camera(points_camera: Any, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(camera, Fisheye624Camera):
        return camera.project(points_camera)
    if isinstance(camera, DoubleSphereCamera):
        return project_double_sphere(points_camera, camera)
    points = np.asarray(points_camera, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_camera must have shape (N, 3)")
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-12)
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    pixels[valid] = points[valid, :2] / points[valid, 2:3] * [camera.fx, camera.fy] + [camera.cx, camera.cy]
    return pixels, valid


def unproject_camera(pixels: Any, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(camera, Fisheye624Camera):
        return camera.unproject(pixels)
    if isinstance(camera, DoubleSphereCamera):
        return unproject_double_sphere(pixels, camera)
    values = np.asarray(pixels, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("pixels must have shape (N, 2)")
    rays = np.column_stack(((values - [camera.cx, camera.cy]) / [camera.fx, camera.fy], np.ones(len(values))))
    valid = np.isfinite(values).all(axis=1)
    rays[valid] /= np.linalg.norm(rays[valid], axis=1, keepdims=True)
    rays[~valid] = np.nan
    return rays, valid


def project_double_sphere(points_camera: Any, camera: DoubleSphereCamera) -> tuple[np.ndarray, np.ndarray]:
    """Project points with the double-sphere model."""
    points = np.asarray(points_camera, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_camera must have shape (N, 3)")
    x, y = points[:, 0], points[:, 1]
    denominator, valid = projection_denominator_and_domain(
        points,
        xi=camera.xi,
        alpha=camera.alpha,
    )
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = camera.fx * x[valid] / denominator[valid] + camera.cx
    pixels[valid, 1] = camera.fy * y[valid] / denominator[valid] + camera.cy
    valid &= np.isfinite(pixels).all(axis=1)
    return pixels, valid


def unproject_double_sphere(pixels: Any, camera: DoubleSphereCamera) -> tuple[np.ndarray, np.ndarray]:
    """Return unit camera rays from image pixels."""
    values = np.asarray(pixels, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("pixels must have shape (N, 2)")
    mx = (values[:, 0] - camera.cx) / camera.fx
    my = (values[:, 1] - camera.cy) / camera.fy
    r2 = mx * mx + my * my
    sqrt_arg = 1.0 - (2.0 * camera.alpha - 1.0) * r2
    valid = np.isfinite(values).all(axis=1) & (sqrt_arg >= 0.0)
    sqrt_term = np.sqrt(np.maximum(sqrt_arg, 0.0))
    mz_den = camera.alpha * sqrt_term + (1.0 - camera.alpha)
    valid &= np.abs(mz_den) > 1e-12
    mz = np.divide(1.0 - camera.alpha * camera.alpha * r2, mz_den, out=np.zeros_like(r2), where=np.abs(mz_den) > 1e-12)
    scale_arg = mz * mz + (1.0 - camera.xi * camera.xi) * r2
    scale_den = mz * mz + r2
    valid &= (scale_arg >= 0.0) & (np.abs(scale_den) > 1e-12)
    scale = np.divide(
        mz * camera.xi + np.sqrt(np.maximum(scale_arg, 0.0)),
        scale_den,
        out=np.zeros_like(r2),
        where=np.abs(scale_den) > 1e-12,
    )
    rays = np.stack([scale * mx, scale * my, scale * mz - camera.xi], axis=1)
    norms = np.linalg.norm(rays, axis=1)
    valid &= np.isfinite(rays).all(axis=1) & (norms > 1e-12)
    rays = np.divide(rays, norms[:, None], out=np.full_like(rays, np.nan), where=(norms > 1e-12)[:, None])
    rays[~valid] = np.nan
    return rays, valid


def rectification_map(
    camera: DoubleSphereCamera,
    rectified_K: Any,
    width: int | None = None,
    height: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic destination-to-source maps for ``cv2.remap``."""
    K = _finite_array(rectified_K, (3, 3), "rectified_K")
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0 or not np.allclose(K[2], [0.0, 0.0, 1.0]):
        raise ValueError("rectified_K must be a pinhole intrinsic matrix")
    width = camera.width if width is None else width
    height = camera.height if height is None else height
    if type(width) is not int or width <= 0 or type(height) is not int or height <= 0:
        raise ValueError("rectified map dimensions must be positive integers")
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays = np.stack(
        [
            (grid_x.ravel() - K[0, 2]) / K[0, 0],
            (grid_y.ravel() - K[1, 2]) / K[1, 1],
            np.ones(width * height, dtype=np.float64),
        ],
        axis=1,
    )
    pixels, valid = project_double_sphere(rays, camera)
    valid &= (
        (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] <= camera.width - 1.0)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] <= camera.height - 1.0)
    )
    map_x = pixels[:, 0].reshape(height, width).astype(np.float32)
    map_y = pixels[:, 1].reshape(height, width).astype(np.float32)
    valid_map = valid.reshape(height, width)
    map_x[~valid_map] = -1.0
    map_y[~valid_map] = -1.0
    return map_x, map_y, valid_map


def rectification_map_sha256(map_x: Any, map_y: Any, valid: Any) -> str:
    arrays = (
        np.ascontiguousarray(map_x, dtype="<f4"),
        np.ascontiguousarray(map_y, dtype="<f4"),
        np.ascontiguousarray(valid, dtype=np.uint8),
    )
    if arrays[0].shape != arrays[1].shape or arrays[0].shape != arrays[2].shape:
        raise ValueError("rectification map arrays must share a shape")
    digest = hashlib.sha256()
    digest.update(f"stier_rectification_map_v1:{arrays[0].shape[0]}x{arrays[0].shape[1]}\n".encode("ascii"))
    for array in arrays:
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()
