from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class TranslationConfig:
    acceleration_spectral_density_m2_s3: float = 1.0
    stereo_sigma_floor_m: float = 0.003
    depth_sigma_floor_m: float = 0.03
    initial_velocity_sigma_m_s: float = 1.0
    innovation_soft_limit_sigma: float = 4.0
    maximum_time_step_s: float = 0.05

    def validate(self) -> None:
        if any(not np.isfinite(value) or value <= 0 for value in asdict(self).values()):
            raise ValueError("H translation configuration values must be finite and positive")


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    matrix = (matrix + matrix.T) * 0.5
    if np.linalg.eigvalsh(matrix).min() < -1e-10:
        raise RuntimeError("H translation covariance lost positive semidefiniteness")
    return matrix + np.eye(len(matrix)) * 1e-12


def smooth_translation(
    times_s: np.ndarray,
    observations_m: np.ndarray,
    variance_m2: np.ndarray,
    config: TranslationConfig,
) -> dict[str, np.ndarray]:
    """Position/velocity UKF and offline RTS in one fixed metric coordinate frame.

    Sigma-point prediction/update and cross covariance follow Wuji MINT's
    ukf_cam_smoothing at 0075b8ce88fe4efa71da9df8bfbd4f5ebec33eec.
    Q integrates continuous white acceleration: q*[dt^3/3,dt^2/2;dt^2/2,dt].
    State units are metres and metres/second; R is a position variance in m^2.
    Missing observations use infinite variance. The caller owns segmentation
    and bounded-gap eligibility; this routine does not create validity.
    """
    config.validate()
    times = np.asarray(times_s, dtype=np.float64)
    observations = np.asarray(observations_m, dtype=np.float64)
    variance = np.asarray(variance_m2, dtype=np.float64)
    count = len(times)
    if times.shape != (count,) or observations.shape != (count, 3) or variance.shape != (count,):
        raise ValueError("H translation input shapes differ")
    dt = np.diff(times)
    if not count or not np.isfinite(times).all() or np.any(dt <= 0) or np.any(dt > config.maximum_time_step_s):
        raise ValueError("H translation requires a nonempty continuous increasing timeline")
    measured = np.isfinite(variance)
    if np.any(variance <= 0) or np.isnan(variance).any() or not measured[0] or not measured[-1]:
        raise ValueError("H translation needs positive variances and measured endpoints")
    if not np.isfinite(observations[measured]).all():
        raise ValueError("H measured translation is nonfinite")
    # alpha=1, beta=2, kappa=0: nonnegative UT weights for six state dimensions.
    dimension = 6
    wm = np.full(13, 1.0 / 12.0)
    wm[0] = 0.0
    wc = wm.copy()
    wc[0] = 2.0

    def sigma(mean, covariance):
        columns = np.linalg.cholesky(dimension * _symmetric(covariance)).T
        return np.concatenate((mean[None], mean + columns, mean - columns))

    filtered = np.zeros((count, 6))
    predicted = np.zeros_like(filtered)
    covariance = np.zeros((count, 6, 6))
    predicted_covariance = np.zeros_like(covariance)
    cross = np.zeros_like(covariance)
    effective_variance = variance.copy()
    mean = np.r_[observations[0], np.zeros(3)]
    cov = np.diag([variance[0]] * 3 + [config.initial_velocity_sigma_m_s ** 2] * 3)
    filtered[0], covariance[0] = mean, cov
    for frame in range(1, count):
        delta = dt[frame - 1]
        transition = np.eye(6)
        transition[:3, 3:] = np.eye(3) * delta
        process = config.acceleration_spectral_density_m2_s3 * np.kron(
            np.array([[delta ** 3 / 3, delta ** 2 / 2], [delta ** 2 / 2, delta]]), np.eye(3)
        )
        points = sigma(mean, cov)
        propagated = points @ transition.T
        prior = wm @ propagated
        deviations = propagated - prior
        prior_cov = _symmetric((deviations.T * wc) @ deviations + process)
        cross[frame] = ((points - mean).T * wc) @ deviations
        predicted[frame], predicted_covariance[frame] = prior, prior_cov
        mean, cov = prior, prior_cov
        if measured[frame]:
            points = sigma(prior, prior_cov)
            projected = points[:, :3]
            expected = wm @ projected
            residual = observations[frame] - expected
            dz = projected - expected
            innovation_cov = (dz.T * wc) @ dz + np.eye(3) * variance[frame]
            standardized = float(residual @ np.linalg.solve(innovation_cov, residual)) / 3.0
            inflation = max(1.0, standardized / config.innovation_soft_limit_sigma ** 2)
            effective_variance[frame] *= inflation
            innovation_cov += np.eye(3) * (effective_variance[frame] - variance[frame])
            gain = np.linalg.solve(innovation_cov, ((points - prior).T * wc @ dz).T).T
            mean = prior + gain @ residual
            cov = _symmetric(prior_cov - gain @ innovation_cov @ gain.T)
        filtered[frame], covariance[frame] = mean, cov
    smoothed, smoothed_covariance = filtered.copy(), covariance.copy()
    for frame in range(count - 2, -1, -1):
        gain = np.linalg.solve(predicted_covariance[frame + 1], cross[frame + 1].T).T
        smoothed[frame] += gain @ (smoothed[frame + 1] - predicted[frame + 1])
        smoothed_covariance[frame] = _symmetric(
            covariance[frame] + gain @ (smoothed_covariance[frame + 1] - predicted_covariance[frame + 1]) @ gain.T
        )
    return {"position_m": smoothed[:, :3], "state_covariance": smoothed_covariance,
            "forward_position_m": filtered[:, :3], "effective_variance_m2": effective_variance}
