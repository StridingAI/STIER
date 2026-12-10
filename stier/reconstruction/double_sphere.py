from __future__ import annotations
import math
import numpy as np


def projection_denominator_and_domain(
    points: np.ndarray,
    *,
    xi: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    d1 = np.sqrt(x * x + y * y + z * z)
    z_xi = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + z_xi * z_xi)
    denominator = alpha * d2 + (1.0 - alpha) * z_xi
    w1 = alpha / (1.0 - alpha) if alpha <= 0.5 else (1.0 - alpha) / alpha
    w2 = (w1 + xi) / math.sqrt(2.0 * w1 * xi + xi * xi + 1.0)
    valid = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(denominator)
        & (d1 > 1e-12)
        & (z > -w2 * d1)
        & (denominator > 1e-12)
    )
    return denominator, valid
