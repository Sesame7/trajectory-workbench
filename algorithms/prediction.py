"""Causal CV/CA propagation of estimated state, independent of measurements and UI."""

from math import isfinite

import numpy as np
import pandas as pd

from core.playback import Timestamp, history_until
from core.result import AlgorithmResult
from core.track import elapsed_seconds, validate_track


def propagate_motion(state: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    """Propagate one or many [x, y, vx, vy, (ax, ay)] states to the given lags."""
    dt = seconds[:, None]
    velocity = state[..., 2:4]
    with np.errstate(over="ignore", invalid="ignore"):
        xy = state[..., :2] + dt * velocity
        if state.shape[-1] == 6:
            acceleration = state[..., 4:6]
            xy += 0.5 * dt**2 * acceleration
            velocity = velocity + dt * acceleration
        result = np.column_stack((xy, np.broadcast_to(velocity, xy.shape)))
    if not np.isfinite(result).all():
        raise ValueError("Prediction exceeds coordinate or timestamp precision/range.")
    return result


def predict_state(
    states: pd.DataFrame,
    *,
    estimator: str,
    horizon: float = 10.0,
    reference_time: Timestamp | None = None,
) -> AlgorithmResult:
    """Propagate the latest estimate at/before reference_time, without lookahead.

    Default reference is the final state timestamp. Between observations, advance
    the last available state to the exact reference time with the same CV/CA model;
    never interpolate between estimates. Then sample 51 display points including
    origin and horizon endpoint. Alpha-Beta and Kalman CV hold velocity constant;
    Kalman CA holds acceleration constant. No covariance forecast is provided.
    """
    if estimator not in {"Alpha-Beta", "Kalman CV", "Kalman CA"}:
        raise ValueError("Prediction requires Alpha-Beta, Kalman CV or Kalman CA state.")
    if isinstance(horizon, bool) or not isfinite(horizon) or horizon <= 0:
        raise ValueError("Prediction horizon must be finite and positive (seconds).")
    if states.empty:
        raise ValueError("Prediction requires at least one estimated state.")
    if not states.columns.is_unique or "timestamp" not in states:
        raise ValueError("Prediction requires one timestamp column.")
    timestamps = states["timestamp"]
    assert isinstance(timestamps, pd.Series)
    dated = pd.api.types.is_datetime64_any_dtype(timestamps)
    if reference_time is None:
        reference_time = timestamps.iloc[-1] if dated else float(timestamps.iloc[-1])
    if dated != isinstance(reference_time, pd.Timestamp):
        raise ValueError("Prediction reference and state timestamps must use the same time type.")
    if bool(pd.isna(reference_time)) or (
        not isinstance(reference_time, pd.Timestamp) and not isfinite(reference_time)
    ):
        raise ValueError("Prediction reference time must be finite.")
    try:
        history = history_until(states, reference_time)
    except TypeError as exc:
        raise ValueError("Prediction reference timezone must match the state timestamps.") from exc
    validate_track(history)
    if history.empty:
        raise ValueError("No estimated state is available at or before the prediction reference.")
    columns = ["x", "y", "vx", "vy"]
    if estimator == "Kalman CA":
        columns += ["ax", "ay"]
    if not set(columns).issubset(history.columns):
        raise ValueError(f"Prediction state requires columns: {', '.join(columns)}.")
    try:
        state = history[columns].iloc[-1].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Prediction state values must be finite numbers.") from exc
    if not np.isfinite(state).all():
        raise ValueError("Prediction state values must be finite numbers.")
    sample_time = history["timestamp"].iloc[-1]
    origin = sample_time if isinstance(sample_time, pd.Timestamp) else float(sample_time)
    lag = float(elapsed_seconds(pd.Series([reference_time]), origin)[0])
    offsets = np.linspace(0.0, horizon, 51)
    motion = propagate_motion(state, lag + offsets)
    try:
        stamps = (
            reference_time + pd.to_timedelta(offsets, unit="s")
            if isinstance(reference_time, pd.Timestamp)
            else float(reference_time) + offsets
        )
        output = pd.DataFrame(
            {
                "track_id": history["track_id"].iloc[-1],
                "timestamp": stamps,
                "x": motion[:, 0],
                "y": motion[:, 1],
                "vx": motion[:, 2],
                "vy": motion[:, 3],
            }
        )
        validate_track(output)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Prediction exceeds coordinate or timestamp precision/range.") from exc
    if estimator == "Kalman CA":
        output["ax"], output["ay"] = state[4:6]
    return AlgorithmResult(
        tracks=output,
        metrics={"Prediction horizon (s)": float(horizon)},
        metadata={
            "estimator": estimator,
            "model": "Constant acceleration" if estimator == "Kalman CA" else "Constant velocity",
            "state_timestamp": sample_time,
            "reference_timestamp": reference_time,
        },
    )


def prediction_endpoint_error(prediction: pd.DataFrame, truth: pd.DataFrame | None) -> float | None:
    """Endpoint XY error (m), using sampled truth only for scoring, never propagation.

    Linearly interpolate x_true/y_true between truth timestamps; use exact truth
    at recorded times. Return None outside the truth interval or without matching
    track/time-type truth. This approximation is not analytical truth evaluation.
    """
    if truth is None or truth.empty or prediction.empty:
        return None
    if not {"x_true", "y_true"}.issubset(truth.columns):
        return None
    if prediction["track_id"].iloc[-1] != truth["track_id"].iloc[0]:
        return None
    dated = pd.api.types.is_datetime64_any_dtype(truth["timestamp"])
    if dated != pd.api.types.is_datetime64_any_dtype(prediction["timestamp"]):
        return None
    seconds = validate_track(truth)
    endpoint = prediction["timestamp"].iloc[-1]
    if endpoint < truth["timestamp"].iloc[0] or endpoint > truth["timestamp"].iloc[-1]:
        return None
    start = truth["timestamp"].iloc[0]
    origin = start if isinstance(start, pd.Timestamp) else float(start)
    elapsed = float(elapsed_seconds(pd.Series([endpoint]), origin)[0])
    xy = truth[["x_true", "y_true"]].to_numpy(float)
    if not np.isfinite(xy).all():
        raise ValueError("Ground-truth coordinates must be finite.")
    expected = np.array([np.interp(elapsed, seconds, xy[:, axis]) for axis in (0, 1)])
    return float(np.linalg.norm(prediction[["x", "y"]].iloc[-1].to_numpy(float) - expected))
