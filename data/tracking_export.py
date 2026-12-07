"""Build full-run CSV downloads from the complete tracker's recorded outputs."""

from datetime import datetime

import pandas as pd

from core.result import AlgorithmResult

_TRACK_STATE_COLUMNS = [
    "timestamp",
    "scan_index",
    "track_id",
    "state",
    "x",
    "y",
    "vx",
    "vy",
    "measurement_id",
    "update_kind",
]
_LIFECYCLE_EVENT_COLUMNS = [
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
_ASSOCIATION_COLUMNS = ["timestamp", "scan_index", "track_id", "measurement_id", "distance_m"]


def _csv_bytes(frame: pd.DataFrame, columns: list[str]) -> bytes:
    selected = frame.loc[:, columns]
    timestamps = selected["timestamp"]
    assert isinstance(timestamps, pd.Series)
    # Association history can have object dtype after concatenating empty scans.
    if not timestamps.empty and isinstance(timestamps.iat[0], datetime):
        utc = pd.to_datetime(timestamps, utc=True)
        assert isinstance(utc, pd.Series)
        timespec = "nanoseconds" if utc.dt.nanosecond.to_numpy().any() else "microseconds"
        selected = selected.assign(
            timestamp=utc.map(lambda stamp: stamp.isoformat(timespec=timespec))
        )
    # A fixed line ending also keeps embedded CR or LF characters in IDs quoted.
    return selected.to_csv(index=False, na_rep="", lineterminator="\r\n").encode("utf-8")


def build_tracker_exports(result: AlgorithmResult) -> dict[str, bytes]:
    """Export complete histories in tracker order with fixed schemas and no evaluation fields."""
    tracks, events = result.tracks, result.events
    matches = result.metadata.get("association_pairs")
    if tracks is None or events is None or not isinstance(matches, pd.DataFrame):
        raise ValueError("CSV export requires a complete tracker result.")
    return {
        "track_states.csv": _csv_bytes(tracks, _TRACK_STATE_COLUMNS),
        "lifecycle_events.csv": _csv_bytes(events, _LIFECYCLE_EVENT_COLUMNS),
        "associations.csv": _csv_bytes(matches, _ASSOCIATION_COLUMNS),
    }
