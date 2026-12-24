"""Build full-run CSV downloads from the complete tracker's recorded outputs."""

import pandas as pd

from core.result import AlgorithmResult
from data.csv_export import csv_bytes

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


def build_tracker_exports(result: AlgorithmResult) -> dict[str, bytes]:
    """Export complete histories in tracker order with fixed schemas and no evaluation fields."""
    tracks, events = result.tracks, result.events
    matches = result.metadata.get("association_pairs")
    if tracks is None or events is None or not isinstance(matches, pd.DataFrame):
        raise ValueError("CSV export requires a complete tracker result.")
    return {
        "track_states.csv": csv_bytes(tracks, _TRACK_STATE_COLUMNS),
        "lifecycle_events.csv": csv_bytes(events, _LIFECYCLE_EVENT_COLUMNS),
        "associations.csv": csv_bytes(matches, _ASSOCIATION_COLUMNS),
    }
