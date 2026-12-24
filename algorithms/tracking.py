"""Anonymous-measurement multi-target CV tracker, independent of UI and simulator truth."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from algorithms.association import ASSOCIATION_METHODS, associate_scan
from algorithms.filtering import initialize_cv, predict_cv, update_position
from algorithms.gating import MEASUREMENT_COLUMNS, PAIR_COLUMNS, euclidean_gate
from algorithms.lifecycle import LifecycleManager, TrackState
from core.result import AlgorithmResult
from core.track import validate_track

STATE_COLUMNS = ["track_id", "timestamp", "x", "y", "vx", "vy"]
HISTORY_COLUMNS = [
    *STATE_COLUMNS,
    "scan_index",
    "state",
    "measurement_id",
    "measurement_updated",
    "update_kind",
    "consecutive_hits",
    "consecutive_misses",
    "covariance",
]
EVENT_COLUMNS = [
    "timestamp",
    "scan_index",
    "track_id",
    "event",
    "previous_state",
    "state",
    "consecutive_hits",
    "consecutive_misses",
    "measurement_id",
]


def track_measurements(
    measurements: pd.DataFrame,
    timestamps: pd.Series,
    *,
    method: str = ASSOCIATION_METHODS[1],
    gate_radius: float = 8.0,
    measurement_std: float = 3.0,
    acceleration_std: float = 0.2,
) -> AlgorithmResult:
    """Track anonymous XY observations at each scheduled scan, including empty scans.

    New tracks start on unmatched measurements and enter association on the next
    scan. Deleted tracks retain their final predicted state. The result includes
    lifecycle events, covariance snapshots, predictions, candidates and assignments.
    """
    if not measurements.columns.is_unique or set(measurements.columns) != set(MEASUREMENT_COLUMNS):
        raise ValueError("Tracker accepts only timestamp, measurement_id, x, y; no truth labels.")
    if method not in ASSOCIATION_METHODS:
        raise ValueError("Choose Greedy Nearest Neighbor or Hungarian / Global Nearest Neighbor.")
    for name, value, allow_zero in (
        ("gate_radius", gate_radius, False),
        ("measurement_std", measurement_std, False),
        ("acceleration_std", acceleration_std, True),
    ):
        if (
            isinstance(value, bool)
            or not np.isfinite(value)
            or (value < 0 if allow_zero else value <= 0)
        ):
            bound = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{name} must be finite and {bound}.")
    schedule = pd.DataFrame({"track_id": "schedule", "timestamp": timestamps, "x": 0.0, "y": 0.0})
    seconds = validate_track(schedule)
    observation_ids = measurements["measurement_id"]
    observation_times = measurements["timestamp"]
    assert isinstance(observation_ids, pd.Series) and isinstance(observation_times, pd.Series)
    if any(not isinstance(value, str) or not value for value in observation_ids):
        raise ValueError("Measurement IDs must be non-empty strings.")
    if observation_ids.duplicated().any():
        raise ValueError("Measurement IDs must be unique across scans.")
    if not np.isfinite(measurements[["x", "y"]].to_numpy(float)).all():
        raise ValueError("Measurement coordinates must be finite.")
    if not observation_times.isin(timestamps).all():
        raise ValueError("Every measurement timestamp must belong to the scan schedule.")
    if not measurements.empty and pd.api.types.is_datetime64_any_dtype(
        observation_times
    ) != pd.api.types.is_datetime64_any_dtype(timestamps):
        raise ValueError("Measurement and scan timestamps must use the same time type.")

    lifecycle = LifecycleManager()
    motion: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    history: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    scan_rows: list[dict[str, object]] = []
    predictions, candidates, assignments = [], [], []
    scan_rows_by_time = measurements.groupby("timestamp", sort=False).indices
    for scan_index, timestamp in enumerate(timestamps):
        scan = measurements.iloc[scan_rows_by_time.get(timestamp, [])].sort_values("measurement_id")
        observed = dict(zip(scan["measurement_id"], scan[["x", "y"]].to_numpy(float), strict=True))
        dt = float(seconds[scan_index] - seconds[scan_index - 1]) if scan_index else 0.0
        step_states = {
            track_id: predict_cv(state, covariance, dt, acceleration_std)
            for track_id, (state, covariance) in motion.items()
        }
        predicted = pd.DataFrame(
            [(track_id, timestamp, *state) for track_id, (state, _) in step_states.items()],
            columns=STATE_COLUMNS,
        )
        gate = euclidean_gate(predicted, scan, radius=gate_radius)
        assert gate.events is not None
        association = associate_scan(predicted, scan, gate.events, method=method)
        assert association.events is not None
        matched = dict(
            zip(association.events["track_id"], association.events["measurement_id"], strict=True)
        )
        for track_id, measurement_id in matched.items():
            state, covariance = step_states[track_id]
            step_states[track_id] = update_position(
                state, covariance, observed[measurement_id], measurement_std
            )
        unmatched = association.metadata["unmatched_measurements"]
        assert isinstance(unmatched, pd.DataFrame)
        events = lifecycle.update(matched, unmatched["measurement_id"])
        births: dict[str, str] = {}
        for event in events:
            if event.name == "created":
                assert event.measurement_id is not None
                births[event.track_id] = event.measurement_id
                step_states[event.track_id] = initialize_cv(
                    observed[event.measurement_id], measurement_std
                )
            event_rows.append(
                {
                    **asdict(event),
                    "timestamp": timestamp,
                    "event": event.name,
                    "previous_state": event.previous_state.value if event.previous_state else None,
                    "state": event.state.value,
                }
            )
        for track in lifecycle.updated_tracks:
            state, covariance = step_states[track.track_id]
            if not np.isfinite(state).all() or not np.isfinite(covariance).all():
                raise ValueError("Tracking exceeds finite state/covariance range.")
            measurement_id = births.get(track.track_id, matched.get(track.track_id))
            history.append(
                {
                    **dict(zip(STATE_COLUMNS[2:], state, strict=True)),
                    "track_id": track.track_id,
                    "timestamp": timestamp,
                    "scan_index": scan_index,
                    "state": track.state.value,
                    "measurement_id": measurement_id,
                    "measurement_updated": measurement_id is not None,
                    "update_kind": (
                        "initialized"
                        if track.track_id in births
                        else "updated"
                        if measurement_id is not None
                        else "prediction_only"
                    ),
                    "consecutive_hits": track.consecutive_hits,
                    "consecutive_misses": track.consecutive_misses,
                    "covariance": tuple(tuple(float(value) for value in row) for row in covariance),
                }
            )
        motion = {track.track_id: step_states[track.track_id] for track in lifecycle.active_tracks}
        if not predicted.empty:
            predictions.append(predicted.assign(scan_index=scan_index))
        if not gate.events.empty:
            candidates.append(gate.events.assign(scan_index=scan_index))
        if not association.events.empty:
            assignments.append(association.events.assign(scan_index=scan_index))
        scan_rows.append(
            {
                "timestamp": timestamp,
                "scan_index": scan_index,
                "Measurements": len(scan),
                "Predicted tracks": len(predicted),
                "Matched pairs": len(matched),
                "Created tracks": len(births),
                "Active tracks": len(motion),
            }
        )
    output = pd.DataFrame(history, columns=HISTORY_COLUMNS)
    # pandas 3 infers string dtype and replaces None with NaN unless made explicit.
    output["measurement_id"] = pd.Series([row["measurement_id"] for row in history], dtype=object)
    return AlgorithmResult(
        tracks=output,
        events=pd.DataFrame(event_rows, columns=EVENT_COLUMNS),
        metrics={
            "Scans": len(timestamps),
            "Created tracks": len(lifecycle.tracks),
            "Active tracks": len(lifecycle.active_tracks),
            "Deleted tracks": sum(track.state == TrackState.DELETED for track in lifecycle.tracks),
        },
        metadata={
            "association_method": method,
            "gate_radius_m": gate_radius,
            "measurement_std_m": measurement_std,
            "acceleration_std_m_per_s_1_5": acceleration_std,
            "predictions": (
                pd.concat(predictions, ignore_index=True)
                if predictions
                else pd.DataFrame(columns=[*STATE_COLUMNS, "scan_index"])
            ),
            "candidate_pairs": (
                pd.concat(candidates, ignore_index=True)
                if candidates
                else pd.DataFrame(columns=[*PAIR_COLUMNS, "scan_index"])
            ),
            "association_pairs": (
                pd.concat(assignments, ignore_index=True)
                if assignments
                else pd.DataFrame(columns=[*PAIR_COLUMNS, "scan_index"])
            ),
            "scans": pd.DataFrame(
                scan_rows,
                columns=[
                    "timestamp",
                    "scan_index",
                    "Measurements",
                    "Predicted tracks",
                    "Matched pairs",
                    "Created tracks",
                    "Active tracks",
                ],
            ),
        },
    )
