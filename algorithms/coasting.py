"""Single-track coasting on an explicit expected-update timeline, without fake observations."""

from time import perf_counter

import numpy as np
import pandas as pd

from algorithms.estimation import alpha_beta, estimate_kalman_cv, kalman_ca
from algorithms.prediction import predict_state, prediction_endpoint_error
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
    """Estimate actual observations and expose predicted states at missing update times.

    The schedule is supplied explicitly, never inferred from future observations.
    It must start with an observation and contain every measurement timestamp.
    Existing filters update ONLY on measurements, using the full elapsed dt across
    gaps (including Kalman process covariance). Missing-time state means reuse the
    prediction helper. Thus adding display/schedule times cannot alter reacquisition.
    Alpha-Beta keeps its existing beta residual / observation-dt convention.

    Coast age is time since the last observation, zero on updates. Reacquired lasts
    one scheduled update. Endpoint error is the prediction immediately BEFORE the
    returning update; reacquisition error is immediately AFTER it. Truth only scores.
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
    rows: list[pd.DataFrame] = []
    events: list[dict[str, object]] = []
    last_observation = 0
    coast_start: int | None = None
    max_age = 0.0
    missing_duration = 0.0
    endpoint_errors: list[float] = []
    reacquisition_errors: list[float] = []

    def predicted(index: int) -> pd.DataFrame:
        stamp = schedule["timestamp"].iloc[index]
        reference = stamp if isinstance(stamp, pd.Timestamp) else float(stamp)
        available = states.iloc[[int(observation_indices[last_observation])]]
        projected = predict_state(available, estimator=estimator, reference_time=reference).tracks
        assert projected is not None
        return projected.iloc[[0]].loc[:, columns].copy()

    def event(name: str, row: pd.DataFrame, age: float) -> None:
        events.append(
            {
                "event": name,
                "timestamp": row["timestamp"].iloc[0],
                "track_id": row["track_id"].iloc[0],
                "x": float(row["x"].iloc[0]),
                "y": float(row["y"].iloc[0]),
                "coast_age_s": age,
            }
        )

    for index, observation_index in enumerate(observation_indices):
        observation = int(observation_index)
        age = float(seconds[index] - seconds[last_observation])
        if observation < 0:
            row = predicted(index)
            status = "Coasting"
            if coast_start is None:
                coast_start = index
                event("Coast start", row, age)
            max_age = max(max_age, age)
        else:
            row = states.iloc[[observation]].copy()
            status = "Tracked"
            if coast_start is not None:
                # Exclude the returning state itself when scoring the pre-update endpoint.
                prior = states.iloc[[observation - 1]]
                stamp = row["timestamp"].iloc[0]
                endpoint = predict_state(prior, estimator=estimator, reference_time=stamp).tracks
                assert endpoint is not None
                error = prediction_endpoint_error(endpoint.iloc[[0]], truth)
                if error is not None:
                    endpoint_errors.append(error)
                error = prediction_endpoint_error(row, truth)
                if error is not None:
                    reacquisition_errors.append(error)
                missing_duration += float(seconds[index] - seconds[coast_start])
                max_age = max(max_age, age)
                event("Reacquired / coast end", row, age)
                status = "Reacquired"
                coast_start = None
            last_observation = index
            age = 0.0
        row["status"] = status
        row["coast_age_s"] = age
        row["measurement_available"] = observation >= 0
        rows.append(row)
    if coast_start is not None:
        missing_duration += float(seconds[-1] - seconds[coast_start])
        error = prediction_endpoint_error(rows[-1], truth)
        if error is not None:
            endpoint_errors.append(error)
    output = pd.concat(rows, ignore_index=True)
    # Keep the supplied timestamps' exact dtype/resolution as well as their values.
    output["timestamp"] = schedule["timestamp"]
    return AlgorithmResult(
        tracks=output,
        events=pd.DataFrame(
            events, columns=["event", "timestamp", "track_id", "x", "y", "coast_age_s"]
        ),
        metrics={
            "Missing duration (s)": missing_duration,
            "Missed updates": int(np.count_nonzero(observation_indices < 0)),
            "Max coast age (s)": max_age,
            "Coasting endpoint error (m)": max(endpoint_errors, default="N/A"),
            "Reacquisition error (m)": max(reacquisition_errors, default="N/A"),
            "Runtime (ms)": (perf_counter() - started) * 1000,
        },
        metadata={
            "estimator": estimator,
            "coasting": True,
            "updates": "Only actual measurements update the estimator. Full observation dt "
            "across gaps; Kalman covariance propagates over that same interval.",
            "schedule": "Explicit expected timestamps, starting with an observation.",
            "coast_age": "Seconds since last observation; resets at reacquisition. Maximum "
            "includes the instant before reacquisition, events retain that pre-update age.",
            "metrics": "Missing duration: first missed update to return (or timeline end). "
            "Endpoint error before returning update; reacquisition error after update. "
            "Maximum error across gaps; N/A without truth. No extrapolated truth.",
        },
    )
