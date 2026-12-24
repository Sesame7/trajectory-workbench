"""CV prior prediction and inclusive Euclidean candidates, without association."""

from time import perf_counter

import numpy as np
import pandas as pd

from core.result import AlgorithmResult
from core.track import REQUIRED_COLUMNS, elapsed_seconds, validate_track

MEASUREMENT_COLUMNS = ("timestamp", "measurement_id", "x", "y")
PAIR_COLUMNS = ["timestamp", "track_id", "measurement_id", "distance_m"]


def euclidean_gate(
    predicted: pd.DataFrame,
    measurements: pd.DataFrame,
    *,
    radius: float,
) -> AlgorithmResult:
    """Return every pair within the inclusive radius for one scan."""
    started = perf_counter()
    if isinstance(radius, bool) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Gate radius must be finite and positive.")
    if set(measurements.columns) != set(MEASUREMENT_COLUMNS):
        raise ValueError("Gating measurements require only timestamp, measurement_id, x, y.")
    xy = scan_coordinates(predicted, "track_id")
    observed = scan_coordinates(measurements, "measurement_id")
    validate_scan_timestamps(predicted, measurements)
    distances = np.linalg.norm(xy[:, None, :] - observed[None, :, :], axis=2)
    track_indices, measurement_indices = np.nonzero(distances <= radius)
    pairs = pd.DataFrame(
        {
            "timestamp": predicted["timestamp"].iloc[track_indices].to_numpy(),
            "track_id": predicted["track_id"].iloc[track_indices].to_numpy(),
            "measurement_id": measurements["measurement_id"].iloc[measurement_indices].to_numpy(),
            "distance_m": distances[track_indices, measurement_indices],
        },
        columns=PAIR_COLUMNS,
    )
    return AlgorithmResult(
        tracks=predicted.copy(),
        events=pairs,
        metrics={
            "Predicted tracks": len(predicted),
            "Measurements this scan": len(measurements),
            "Candidate pairs": len(pairs),
            "Ungated measurements": len(measurements) - len(np.unique(measurement_indices)),
            "Tracks with no candidate": len(predicted) - len(np.unique(track_indices)),
            "Runtime (ms)": (perf_counter() - started) * 1000,
        },
        metadata={"gate_radius_m": float(radius)},
    )


def scan_coordinates(frame: pd.DataFrame, identity: str) -> np.ndarray:
    """Validate shared scan columns and return finite XY values."""
    if not frame.columns.is_unique:
        raise ValueError("Scan columns must be unique.")
    if not {identity, "timestamp", "x", "y"}.issubset(frame.columns):
        raise ValueError(f"Missing scan columns for {identity}.")
    ids = frame[identity]
    assert isinstance(ids, pd.Series)
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"Scan {identity} values must be unique and non-null.")
    try:
        xy = frame[["x", "y"]].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Scan coordinates must be finite numbers.") from exc
    if not np.isfinite(xy).all():
        raise ValueError("Scan coordinates must be finite numbers.")
    return xy


def validate_scan_timestamps(*frames: pd.DataFrame) -> None:
    times = [frame["timestamp"] for frame in frames if not frame.empty]
    if not times:
        return
    stamps = pd.concat(times)
    assert isinstance(stamps, pd.Series)
    stamps = stamps.drop_duplicates()
    if len(stamps) > 1:
        raise ValueError("Inputs must belong to the same scan timestamp.")
    if not stamps.empty:
        stamp = stamps.iloc[0]
        if not isinstance(stamp, pd.Timestamp) and (
            not isinstance(stamp, (int, float, np.integer, np.floating, np.bool_))
            or not np.isfinite(stamp)
        ):
            raise ValueError("Scan timestamp must be finite numeric seconds or a datetime.")


def predict_gate_timeline(
    initial_states: pd.DataFrame,
    timestamps: pd.Series,
    measurements: pd.DataFrame,
    *,
    radius: float,
) -> AlgorithmResult:
    """Predict fixed CV priors and show the gates at each scheduled scan."""
    started = perf_counter()
    schedule = pd.DataFrame({"track_id": "schedule", "timestamp": timestamps, "x": 0, "y": 0})
    seconds = validate_track(schedule)
    if schedule.empty or initial_states.empty:
        raise ValueError("Provide a non-empty scan timeline and initial track states.")
    positions = scan_coordinates(initial_states, "track_id")
    if not {"vx", "vy"}.issubset(initial_states.columns):
        raise ValueError("Initial states require vx and vy.")
    velocity = initial_states[["vx", "vy"]].to_numpy(dtype=float)
    if not np.isfinite(velocity).all():
        raise ValueError("Initial velocity must be finite.")
    initial_times = initial_states["timestamp"]
    assert isinstance(initial_times, pd.Series)
    dated = pd.api.types.is_datetime64_any_dtype(timestamps)
    if dated != pd.api.types.is_datetime64_any_dtype(initial_times):
        raise ValueError("Initial states and scans must use the same timestamp type.")
    if not dated and not pd.api.types.is_numeric_dtype(initial_times):
        raise ValueError("Initial timestamps must be numeric seconds or datetimes.")
    first = timestamps.iloc[0]
    origin = first if isinstance(first, pd.Timestamp) else float(first)
    try:
        lag = -elapsed_seconds(initial_times, origin)
    except TypeError as exc:
        raise ValueError("Initial states and scans need compatible timestamp timezones.") from exc
    if not np.isfinite(lag).all() or (lag < 0).any():
        raise ValueError("Initial state timestamps must be finite and at or before the first scan.")
    measurement_times = measurements["timestamp"]
    assert isinstance(measurement_times, pd.Series)
    if not measurement_times.isin(timestamps).all():
        raise ValueError("Measurements must belong to the supplied scan timeline.")
    if measurements["measurement_id"].duplicated().any():
        raise ValueError("Observation IDs must be unique across scans.")
    states, events, metrics = [], [], []
    priors = initial_states[[*REQUIRED_COLUMNS, "vx", "vy"]].reset_index(drop=True)
    priors[["vx", "vy"]] = velocity
    for stamp, elapsed in zip(timestamps, seconds, strict=True):
        scan = priors.assign(timestamp=stamp)
        scan[["x", "y"]] = positions + (lag + elapsed)[:, None] * velocity
        result = euclidean_gate(scan, measurements.loc[measurement_times == stamp], radius=radius)
        states.append(scan)
        assert result.events is not None
        events.append(result.events)
        metrics.append({"timestamp": stamp, **result.metrics})
    return AlgorithmResult(
        tracks=pd.concat(states, ignore_index=True),
        events=pd.concat(events, ignore_index=True),
        metrics={"Runtime (ms)": (perf_counter() - started) * 1000},
        metadata={
            "gate_radius_m": float(radius),
            "scan_metrics": pd.DataFrame(metrics),
            "prediction": "Constant velocity from fixed prior states.",
            "gate": "All pairs within the radius.",
        },
    )
