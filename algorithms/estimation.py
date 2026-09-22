"""XY state estimators sharing timestamps and Euclidean ground-truth metrics."""

from time import perf_counter

import numpy as np
import pandas as pd

from algorithms.filtering import kalman_cv
from core.result import AlgorithmResult
from core.track import REQUIRED_COLUMNS, validate_track

ESTIMATORS = ("Alpha-Beta", "Kalman CV", "Kalman CA")


def _with_state_metrics(track: pd.DataFrame, result: AlgorithmResult) -> AlgorithmResult:
    """Score all samples, including initialization, against explicit analytical truth.

    Missing truth pairs yield N/A independently; present pairs must be finite.
    Truth is never inferred from measured positions or used in state updates.
    """
    output = result.tracks
    assert output is not None
    metrics: dict[str, float | int | str] = {
        "Measurements": len(track),
        "Position RMSE (m)": "N/A",
        "Velocity RMSE (m/s)": "N/A",
        "Mean position error (m)": "N/A",
        "Max position error (m)": "N/A",
    }
    for columns, label in (
        (["x", "y"], "Position RMSE (m)"),
        (["vx", "vy"], "Velocity RMSE (m/s)"),
    ):
        truth_columns = [f"{column}_true" for column in columns]
        if not len(track) or not set(truth_columns).issubset(track.columns):
            continue
        try:
            truth = track[truth_columns].to_numpy(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Ground-truth state values must be finite numbers.") from exc
        if not np.isfinite(truth).all():
            raise ValueError("Ground-truth state values must be finite numbers.")
        errors = np.linalg.norm(output[columns].to_numpy(float) - truth, axis=1)
        metrics[label] = float(np.sqrt(np.mean(errors**2)))
        if columns == ["x", "y"]:
            metrics["Mean position error (m)"] = float(errors.mean())
            metrics["Max position error (m)"] = float(errors.max())
    result.metrics = metrics
    result.metadata["metrics"] = (
        "Euclidean position/velocity errors against explicit truth, over all samples including "
        "initialization. Missing truth pairs: N/A. Runtime is measured by the calling workflow."
    )
    return result


def compare_estimators(
    track: pd.DataFrame,
    *,
    alpha: float = 0.35,
    beta: float = 0.08,
    measurement_std: float = 3.0,
    acceleration_std: float = 0.2,
    jerk_std: float = 0.02,
) -> dict[str, AlgorithmResult]:
    """Run the existing estimators on the same unmodified measurements, in fixed order.

    Both Kalman filters share the measurement-noise setting already used by the
    single-estimator UI; process noises and Alpha-Beta gains retain their meanings.
    Runtime covers each estimator call, including validation and full-run metrics.
    No ranking, preprocessing, regeneration or warm-up exclusion is performed.
    """
    results = {}
    for name, estimator, parameters in (
        ("Alpha-Beta", alpha_beta, {"alpha": alpha, "beta": beta}),
        (
            "Kalman CV",
            estimate_kalman_cv,
            {"measurement_std": measurement_std, "acceleration_std": acceleration_std},
        ),
        ("Kalman CA", kalman_ca, {"measurement_std": measurement_std, "jerk_std": jerk_std}),
    ):
        started = perf_counter()
        result = estimator(track, **parameters)
        result.metrics["Runtime (ms)"] = (perf_counter() - started) * 1000
        results[name] = result
    return results


def estimator_comparison_table(results: dict[str, AlgorithmResult]) -> pd.DataFrame:
    """Full-run scores in fixed estimator order, with units and no automatic ranking."""
    columns = [
        "Position RMSE (m)",
        "Velocity RMSE (m/s)",
        "Mean position error (m)",
        "Max position error (m)",
        "Runtime (ms)",
    ]
    return pd.DataFrame(
        [
            {"Estimator": name, **{column: results[name].metrics[column] for column in columns}}
            for name in ESTIMATORS
        ],
        columns=["Estimator", *columns],
    )


def alpha_beta(track: pd.DataFrame, *, alpha: float = 0.35, beta: float = 0.08) -> AlgorithmResult:
    """Causal fixed-gain filter with actual dt; initialize at first XY, zero velocity.

    Predict p + v*dt, then correct position by alpha*residual and velocity by
    beta*residual/dt. Gains lie in (0, 1]; no truth or future sample is used.
    Empty inputs return empty states; one sample has zero estimated velocity.
    """
    seconds = validate_track(track)
    for name, value in (("alpha", alpha), ("beta", beta)):
        if isinstance(value, bool) or not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be finite and in (0, 1].")
    states = np.empty((len(track), 4))
    measurements = track[["x", "y"]].to_numpy(float)
    if len(track):
        states[0] = [*measurements[0], 0.0, 0.0]
        for index, dt in enumerate(np.diff(seconds), start=1):
            previous = states[index - 1]
            predicted = previous[:2] + previous[2:] * dt
            residual = measurements[index] - predicted
            states[index, :2] = predicted + alpha * residual
            states[index, 2:] = previous[2:] + beta * residual / dt
    output = track.loc[:, list(REQUIRED_COLUMNS)].copy()
    output[["x", "y", "vx", "vy"]] = states
    output["speed"] = np.linalg.norm(states[:, 2:], axis=1)
    return _with_state_metrics(
        track,
        AlgorithmResult(
            tracks=output,
            metadata={
                "estimator": "Alpha-Beta",
                "state": "[x, y, vx, vy]; position in m, velocity/speed in m/s",
                "initialization": "First measurement; zero velocity. No lookahead.",
                "gains": {"alpha": alpha, "beta": beta},
                "update": "p_pred = p + v*dt; p = p_pred + alpha*r; v = v + beta*r/dt. Actual dt.",
            },
        ),
    )


def estimate_kalman_cv(
    track: pd.DataFrame, *, measurement_std: float = 3.0, acceleration_std: float = 0.2
) -> AlgorithmResult:
    """Adapt the unchanged legacy CV filter to the common state-estimation metrics.

    State values, covariance, initialization and output columns are unchanged.
    The original kalman_cv API and Filtering workflow retain their legacy metrics.
    """
    result = kalman_cv(track, measurement_std=measurement_std, acceleration_std=acceleration_std)
    result.metadata["estimator"] = "Kalman CV"
    return _with_state_metrics(track, result)


def kalman_ca(
    track: pd.DataFrame, *, measurement_std: float = 3.0, jerk_std: float = 0.02
) -> AlgorithmResult:
    """Filter [x, y, vx, vy, ax, ay] with continuous white jerk and actual dt.

    measurement_std: metres; jerk_std: sqrt(jerk spectral density), m/s^(5/2).
    Start at the first measurement, with zero velocity and acceleration, prior
    stds 10 m/s and 1 m/s². Empty/single tracks follow the same policy as CV.
    """
    seconds = validate_track(track)
    if (
        isinstance(measurement_std, bool)
        or not np.isfinite(measurement_std)
        or measurement_std <= 0
    ):
        raise ValueError("measurement_std must be finite and positive.")
    if isinstance(jerk_std, bool) or not np.isfinite(jerk_std) or jerk_std < 0:
        raise ValueError("jerk_std must be finite and non-negative.")
    states = np.empty((len(track), 6))
    uncertainty = np.empty((len(track), 2))
    measurements = track[["x", "y"]].to_numpy(float)
    h = np.eye(2, 6)
    r = np.eye(2) * measurement_std**2
    if len(track):
        state = np.array([*measurements[0], 0.0, 0.0, 0.0, 0.0])
        covariance = np.diag([measurement_std**2, measurement_std**2, 100.0, 100.0, 1.0, 1.0])
        states[0] = state
        uncertainty[0] = measurement_std
        for index, dt in enumerate(np.diff(seconds), start=1):
            transition = np.eye(6)
            transition[0, 2] = transition[1, 3] = dt
            transition[2, 4] = transition[3, 5] = dt
            transition[0, 4] = transition[1, 5] = dt**2 / 2
            # Integral of [t²/2, t, 1] outer product, independently on each axis.
            q = jerk_std**2 * np.kron(
                np.array(
                    [
                        [dt**5 / 20, dt**4 / 8, dt**3 / 6],
                        [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                        [dt**3 / 6, dt**2 / 2, dt],
                    ]
                ),
                np.eye(2),
            )
            state = transition @ state
            covariance = transition @ covariance @ transition.T + q
            innovation = measurements[index] - h @ state
            gain = np.linalg.solve(h @ covariance @ h.T + r, h @ covariance).T
            state = state + gain @ innovation
            residual = np.eye(6) - gain @ h
            covariance = residual @ covariance @ residual.T + gain @ r @ gain.T
            states[index] = state
            uncertainty[index] = np.sqrt(np.maximum(np.diag(covariance)[:2], 0))
    output = track.loc[:, list(REQUIRED_COLUMNS)].copy()
    output[["x", "y", "vx", "vy", "ax", "ay"]] = states
    output[["sigma_x", "sigma_y"]] = uncertainty
    output["speed"] = np.linalg.norm(states[:, 2:4], axis=1)
    return _with_state_metrics(
        track,
        AlgorithmResult(
            tracks=output,
            metadata={
                "estimator": "Kalman CA",
                "state": "[x, y, vx, vy, ax, ay]; position/sigma in m, velocity in m/s, "
                "acceleration in m/s²",
                "initialization": "First measurement; zero velocity/acceleration; "
                "prior stds 10 m/s and 1 m/s².",
                "process_noise": "Continuous white jerk; actual dt; Joseph covariance update.",
                "measurement_std_m": measurement_std,
                "jerk_std_m_per_s_2_5": jerk_std,
            },
        ),
    )
