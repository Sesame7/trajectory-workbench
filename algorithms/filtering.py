"""Transparent constant-velocity Kalman filter with a continuous acceleration model."""

import numpy as np
import pandas as pd

from core.result import AlgorithmResult
from core.track import position_rmse, validate_track


def initialize_cv(measurement: np.ndarray, measurement_std: float) -> tuple[np.ndarray, np.ndarray]:
    """Initialize validated XY: measured position, zero velocity, 10 m/s velocity std."""
    state = np.array([*measurement, 0.0, 0.0])
    covariance = np.diag([measurement_std**2, measurement_std**2, 100.0, 100.0])
    return state, covariance


def predict_cv(
    state: np.ndarray, covariance: np.ndarray, dt: float, acceleration_std: float
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate validated [x,y,vx,vy] and covariance over dt seconds; do not mutate inputs."""
    transition = np.eye(4)
    transition[0, 2] = transition[1, 3] = dt
    q = acceleration_std**2 * np.array(
        [
            [dt**3 / 3, 0, dt**2 / 2, 0],
            [0, dt**3 / 3, 0, dt**2 / 2],
            [dt**2 / 2, 0, dt, 0],
            [0, dt**2 / 2, 0, dt],
        ]
    )
    return transition @ state, transition @ covariance @ transition.T + q


def update_position(
    state: np.ndarray, covariance: np.ndarray, measurement: np.ndarray, measurement_std: float
) -> tuple[np.ndarray, np.ndarray]:
    """Update the first two state components with an XY measurement."""
    h = np.eye(2, len(state))
    r = np.eye(2) * measurement_std**2
    innovation = measurement - h @ state
    innovation_covariance = h @ covariance @ h.T + r
    gain = np.linalg.solve(innovation_covariance, h @ covariance).T
    state = state + gain @ innovation
    # Joseph form retains symmetry and positive semidefiniteness under round-off.
    residual = np.eye(len(state)) - gain @ h
    covariance = residual @ covariance @ residual.T + gain @ r @ gain.T
    return state, covariance


def kalman_cv(
    track: pd.DataFrame, *, measurement_std: float = 3.0, acceleration_std: float = 0.2
) -> AlgorithmResult:
    """Filter [x, y, vx, vy] using actual timestamp intervals.

    measurement_std is in metres. acceleration_std is the square root of the
    continuous white-acceleration spectral density, in m/s^(3/2). Position is
    initialized from the first sample, velocity at zero with a 10 m/s prior std.
    """
    seconds = validate_track(track)
    if not np.isfinite(measurement_std) or measurement_std <= 0:
        raise ValueError("measurement_std must be finite and positive.")
    if not np.isfinite(acceleration_std) or acceleration_std < 0:
        raise ValueError("acceleration_std must be finite and non-negative.")
    output = track.copy()
    states = np.empty((len(track), 4))
    uncertainty = np.empty((len(track), 2))
    measurements = track[["x", "y"]].to_numpy(float)
    if len(track):
        state, covariance = initialize_cv(measurements[0], measurement_std)
        states[0] = state
        uncertainty[0] = np.sqrt(np.diag(covariance)[:2])
        for index, dt in enumerate(np.diff(seconds), start=1):
            state, covariance = predict_cv(state, covariance, dt, acceleration_std)
            state, covariance = update_position(
                state, covariance, measurements[index], measurement_std
            )
            states[index] = state
            uncertainty[index] = np.sqrt(np.maximum(np.diag(covariance)[:2], 0))
    output[["x", "y", "vx", "vy"]] = states
    output[["sigma_x", "sigma_y"]] = uncertainty
    output["speed"] = np.linalg.norm(states[:, 2:], axis=1)
    metrics: dict[str, float | int | str] = {"Measurements": len(track)}
    if len(track) and {"x_true", "y_true"}.issubset(track.columns):
        truth = track[["x_true", "y_true"]].to_numpy(float)
        if not np.isfinite(truth).all():
            raise ValueError("Ground-truth coordinates must be finite.")
        metrics["Measurement RMSE (m)"] = position_rmse(measurements, truth)
        metrics["Filtered RMSE (m)"] = position_rmse(states[:, :2], truth)
    return AlgorithmResult(
        tracks=output,
        metrics=metrics,
        metadata={
            "state": "[x, y, vx, vy]; positions in m, velocity in m/s, sigma_x/sigma_y in m",
            "initialization": "First measurement; zero velocity; velocity prior std 10 m/s.",
            "process_noise": "Continuous white acceleration; actual elapsed seconds per step.",
        },
    )
