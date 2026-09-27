"""Read-only scan views of a completed anonymous-measurement tracker replay."""

from dataclasses import dataclass

import pandas as pd

from core.playback import Timestamp
from core.result import AlgorithmResult


@dataclass(frozen=True)
class TrackerView:
    timestamp: Timestamp
    scan_index: int
    active: pd.DataFrame
    history: pd.DataFrame
    events: pd.DataFrame
    measurements: pd.DataFrame
    matches: pd.DataFrame
    unmatched_measurements: pd.DataFrame
    predictions: pd.DataFrame
    metrics: dict[str, int]


def tracker_view(
    result: AlgorithmResult,
    measurements: pd.DataFrame,
    current_time: Timestamp | None = None,
) -> TrackerView:
    """Hold the latest completed scan, including empty scans and deleted history.

    State counts describe this scan; created/deleted counts and events describe its
    prefix. Unmatched measurements are those that initialized new tracks this scan.
    No tracking or lifecycle mutations occur while seeking.
    """
    assert result.tracks is not None and result.events is not None
    scans = result.metadata["scans"]
    assert isinstance(scans, pd.DataFrame)
    available = scans if current_time is None else scans.loc[scans["timestamp"] <= current_time]
    if available.empty:
        raise ValueError("No tracker scan at or before the requested time.")
    last = available.iloc[-1]
    stamp = last["timestamp"]
    stamp = stamp if isinstance(stamp, pd.Timestamp) else float(stamp)
    index = int(last["scan_index"])
    history = result.tracks.loc[result.tracks["scan_index"] <= index].copy()
    active = history.loc[(history["scan_index"] == index) & (history["state"] != "Deleted")].copy()
    events = result.events.loc[result.events["scan_index"] <= index].copy()
    scan = measurements.loc[measurements["timestamp"] == stamp].copy()
    matches = result.metadata["association_pairs"]
    predictions = result.metadata["predictions"]
    assert isinstance(matches, pd.DataFrame) and isinstance(predictions, pd.DataFrame)
    matches = matches.loc[matches["scan_index"] == index].copy()
    metrics = {"Active tracks": len(active)}
    for state in ("Tentative", "Confirmed", "Coasting"):
        metrics[f"{state} tracks"] = int((active["state"] == state).to_numpy().sum())
    metrics["Created tracks"] = int((events["event"] == "created").to_numpy().sum())
    metrics["Deleted tracks"] = int((events["event"] == "deleted").to_numpy().sum())
    return TrackerView(
        stamp,
        index,
        active,
        history,
        events,
        scan,
        matches,
        scan.loc[~scan["measurement_id"].isin(matches["measurement_id"])].copy(),
        predictions.loc[predictions["scan_index"] == index].copy(),
        metrics,
    )
