"""Single-track coasting on an explicit expected-update timeline, without fake observations."""

from time import perf_counter

import numpy as np
import pandas as pd

from algorithms.estimation import alpha_beta, estimate_kalman_cv, kalman_ca
from algorithms.prediction import prediction_endpoint_error, propagate_motion
from core.result import AlgorithmResult
from core.track import REQUIRED_COLUMNS, validate_track


def coast_track(
    measurements: pd.DataFrame,
    expected_timestamps: pd.Series,
    *,
    estimator: str = "Kalman CV",
    truth: pd.DataFrame | None = None,
    alpha: float = 0.35,
    beta: float = 0.08,
    measurement_std: float = 3.0,
    acceleration_std: float = 0.2,
    jerk_std: float = 0.02,
) -> AlgorithmResult:
    """Estimate observations and predict at missing times on a supplied schedule.

    Coast age is time since the last observation. With truth, score the last
    prediction before the returning update and the resulting updated state.
    """
    started = perf_counter()
    validate_track(measurements)
    if measurements.empty:
        raise ValueError("Coasting requires an initial measurement.")
    schedule = pd.DataFrame(
        {
            "track_id": measurements["track_id"].iloc[0],
            "timestamp": expected_timestamps.reset_index(drop=True),
            "x": 0.0,
            "y": 0.0,
        }
    )
    seconds = validate_track(schedule)
    if schedule.empty:
        raise ValueError("Coasting requires an expected-update timeline.")
    if pd.api.types.is_datetime64_any_dtype(
        schedule["timestamp"]
    ) != pd.api.types.is_datetime64_any_dtype(measurements["timestamp"]):
        raise ValueError("Measurement and expected timestamps must use the same time type.")
    measurement_times = measurements["timestamp"]
    assert isinstance(measurement_times, pd.Series)
    if (
        schedule["timestamp"].iloc[0] != measurements["timestamp"].iloc[0]
        or not measurement_times.isin(schedule["timestamp"]).all()
    ):
        raise ValueError("Timeline must start with an observation and include every measurement.")
    # Drop truth before estimation: it cannot influence updates or gap state generation.
    observed = measurements.loc[:, list(REQUIRED_COLUMNS)]
    if estimator == "Alpha-Beta":
        estimate = alpha_beta(observed, alpha=alpha, beta=beta)
    elif estimator == "Kalman CV":
        estimate = estimate_kalman_cv(
            observed, measurement_std=measurement_std, acceleration_std=acceleration_std
        )
    elif estimator == "Kalman CA":
        estimate = kalman_ca(observed, measurement_std=measurement_std, jerk_std=jerk_std)
    else:
        raise ValueError("Choose Alpha-Beta, Kalman CV or Kalman CA for coasting.")
    assert estimate.tracks is not None
    # Covariance remains internal to the existing filters, not a fabricated gap output.
    columns = [*REQUIRED_COLUMNS, "vx", "vy"]
    if estimator == "Kalman CA":
        columns += ["ax", "ay"]
    states = estimate.tracks.loc[:, columns].reset_index(drop=True)
    observation_indices = pd.Index(states["timestamp"]).get_indexer(pd.Index(schedule["timestamp"]))
    available = observation_indices >= 0
    missing = ~available
    reacquired = available & np.r_[False, missing[:-1]]
    starts = missing & np.r_[False, available[:-1]]
    last = np.maximum.accumulate(np.where(available, np.arange(len(seconds)), 0))
    age = seconds - seconds[last]

    # Each unobserved scan is propagated directly from its last measured state.
    # Keep the filter updates exactly as estimated on the sparse measurement timeline.
    output = states.iloc[observation_indices[last]].reset_index(drop=True)
    output["timestamp"] = schedule["timestamp"]
    motion = ["x", "y", "vx", "vy"]
    state_columns = columns[2:]
    if missing.any():
        output.loc[missing, motion] = propagate_motion(
            output.loc[missing, state_columns].to_numpy(float), age[missing]
        )
    output["status"] = np.select([missing, reacquired], ["Coasting", "Reacquired"], "Tracked")
    output["coast_age_s"] = age
    output["measurement_available"] = available

    # On the first returning scan the event records the age BEFORE the update.
    event_age = age.copy()
    returns = np.flatnonzero(reacquired)
    previous = last[returns - 1]
    event_age[returns] = seconds[returns] - seconds[previous]
    transitions = starts | reacquired
    events = output.loc[transitions, ["timestamp", "track_id", "x", "y"]].reset_index(drop=True)
    events.insert(
        0, "event", np.where(starts[transitions], "Coast start", "Reacquired / coast end")
    )
    events["coast_age_s"] = event_age[transitions]

    endpoint_errors, reacquisition_errors = [], []
    if truth is not None:
        projected = output.iloc[returns].copy()
        projected.loc[:, motion] = propagate_motion(
            output.iloc[previous][state_columns].to_numpy(float), event_age[returns]
        )
        for i, index in enumerate(returns):
            error = prediction_endpoint_error(projected.iloc[[i]], truth)
            if error is not None:
                endpoint_errors.append(error)
            error = prediction_endpoint_error(output.iloc[[index]], truth)
            if error is not None:
                reacquisition_errors.append(error)
        if missing[-1]:
            error = prediction_endpoint_error(output.iloc[[-1]], truth)
            if error is not None:
                endpoint_errors.append(error)
    return AlgorithmResult(
        tracks=output,
        events=events,
        metrics={
            "Missing duration (s)": float(np.diff(seconds)[missing[:-1]].sum()),
            "Missed updates": int(missing.sum()),
            "Max coast age (s)": float(event_age.max()),
            "Coasting endpoint error (m)": max(endpoint_errors, default="N/A"),
            "Reacquisition error (m)": max(reacquisition_errors, default="N/A"),
            "Runtime (ms)": (perf_counter() - started) * 1000,
        },
        metadata={
            "estimator": estimator,
            "coasting": True,
            "coast_age_s": "Time since the last observation, reset at reacquisition.",
            "missing_duration": "From the first missing scan to reacquisition or run end.",
            "errors": "Worst endpoint error before update and reacquisition error after update.",
        },
    )
