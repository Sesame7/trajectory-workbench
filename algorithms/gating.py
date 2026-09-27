"""CV prior prediction and inclusive Euclidean candidates, without association."""

from time import perf_counter

import numpy as np
import pandas as pd

from algorithms.prediction import predict_state
from core.playback import Timestamp
from core.result import AlgorithmResult
from core.track import validate_track

MEASUREMENT_COLUMNS = ("timestamp", "measurement_id", "x", "y")
PAIR_COLUMNS = ["timestamp", "track_id", "measurement_id", "distance_m"]


def euclidean_gate(
    predicted: pd.DataFrame,
    measurements: pd.DataFrame,
    *,
    radius: float,
) -> AlgorithmResult:
    """One scan, inclusive radius in metres. All qualifying pairs are retained.

    Inputs contain one state per track and anonymous observations from that scan.
    Strict measurement schema prevents accidentally passing evaluator labels.
    Empty sets are valid. Neither input is modified, and candidates never update states.
    """
    started = perf_counter()
    if isinstance(radius, bool) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Gate radius must be finite and positive.")
    if set(measurements.columns) != set(MEASUREMENT_COLUMNS):
        raise ValueError("Gating measurements require only timestamp, measurement_id, x, y.")
    for frame, identity in ((predicted, "track_id"), (measurements, "measurement_id")):
        if not frame.columns.is_unique:
            raise ValueError("Gating scan columns must be unique.")
        if not {identity, "timestamp", "x", "y"}.issubset(frame.columns):
            raise ValueError(f"Missing scan columns for {identity}.")
        ids = frame[identity]
        assert isinstance(ids, pd.Series)
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError(f"Scan {identity} values must be unique and non-null.")
        # Validate timestamp type/finite coordinates without treating a scan as a trajectory.
        for _, row in frame.iterrows():
            validate_track(
                pd.DataFrame(
                    {
                        "track_id": [row[identity]],
                        "timestamp": [row["timestamp"]],
                        "x": [row["x"]],
                        "y": [row["y"]],
                    }
                )
            )
    stamps = pd.concat([predicted["timestamp"], measurements["timestamp"]], ignore_index=True)
    if stamps.nunique() > 1:
        raise ValueError("Gating inputs must belong to the same scan timestamp.")
    xy = predicted[["x", "y"]].to_numpy(float)
    observed = measurements[["x", "y"]].to_numpy(float)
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
            "Ungated measurements": len(measurements) - pairs["measurement_id"].nunique(),
            "Tracks with no candidate": len(predicted) - pairs["track_id"].nunique(),
            "Runtime (ms)": (perf_counter() - started) * 1000,
        },
        metadata={"gate_radius_m": float(radius), "association": "None; all candidates retained."},
    )


def predict_gate_timeline(
    initial_states: pd.DataFrame,
    timestamps: pd.Series,
    measurements: pd.DataFrame,
    *,
    radius: float,
) -> AlgorithmResult:
    """Propagate supplied priors with existing causal CV math, then gate each scan.

    No truth input, initiation, measurement update, or candidate selection. A supplied
    schedule includes empty scans; numeric and datetime times follow prediction rules.
    """
    started = perf_counter()
    schedule = pd.DataFrame({"track_id": "schedule", "timestamp": timestamps, "x": 0, "y": 0})
    validate_track(schedule)
    if schedule.empty or initial_states.empty:
        raise ValueError("Provide a non-empty scan timeline and initial track states.")
    initial_ids = initial_states["track_id"]
    assert isinstance(initial_ids, pd.Series)
    if initial_ids.isna().any() or initial_ids.duplicated().any():
        raise ValueError("Provide one initial state per non-null track ID.")
    measurement_times = measurements["timestamp"]
    assert isinstance(measurement_times, pd.Series)
    if not measurement_times.isin(timestamps).all():
        raise ValueError("Measurements must belong to the supplied scan timeline.")
    if measurements["measurement_id"].duplicated().any():
        raise ValueError("Observation IDs must be unique across scans.")
    states, events, metrics = [], [], []
    for stamp in timestamps:
        rows = []
        for _, initial in initial_states.groupby("track_id", sort=False):
            predicted = predict_state(initial, estimator="Kalman CV", reference_time=stamp).tracks
            assert predicted is not None
            rows.append(predicted.iloc[[0]])
        scan = pd.concat(rows, ignore_index=True)
        result = euclidean_gate(
            scan, measurements.loc[measurements["timestamp"] == stamp], radius=radius
        )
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
            "initialization": "Supplied prior states; no initiation or truth-based updates.",
            "prediction": "CV propagation only. Measurements do not update these priors.",
            "gating": "Distance <= radius. All candidate pairs retained; no association.",
        },
    )


def scan_timestamp(result: AlgorithmResult, current_time: Timestamp | None) -> Timestamp:
    """Hold the latest complete scan; static view shows the final scan."""
    assert result.tracks is not None
    stamps = result.tracks["timestamp"]
    available = stamps if current_time is None else stamps.loc[stamps <= current_time]
    if available.empty:
        raise ValueError("No scan available at this time.")
    value = available.iloc[-1]
    return value if isinstance(value, pd.Timestamp) else float(value)
