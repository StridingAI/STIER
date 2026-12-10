from __future__ import annotations
import math
from typing import Any
import numpy as np


def _normalize_quaternion(value: Any) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("quaternion norm must be positive")
    return quaternion / norm


def slerp_quaternion(left: Any, right: Any, alpha: float) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("SLERP alpha must be in [0, 1]")
    a = _normalize_quaternion(left)
    b = _normalize_quaternion(right)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return _normalize_quaternion(a + alpha * (b - a))
    angle = math.acos(dot)
    denominator = math.sin(angle)
    return (
        math.sin((1.0 - alpha) * angle) * a
        + math.sin(alpha * angle) * b
    ) / denominator
