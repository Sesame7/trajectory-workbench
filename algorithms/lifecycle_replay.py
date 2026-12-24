"""Lifecycle-only replay of fixed-prior association decisions; no motion feedback."""

from dataclasses import asdict, dataclass

import pandas as pd

from algorithms.lifecycle import LifecycleManager, TrackState
from core.playback import Timestamp, scan_timestamp
from core.result import AlgorithmResult

RECORD_COLUMNS = [
    "track_id",
    "prior_track_id",
    "state",
    "consecutive_hits",
    "consecutive_misses",
    "created_scan",
    "last_scan",
]
EVENT_COLUMNS = [
    "timestamp",
    "scan_index",
    "track_id",
    "prior_track_id",
    "event",
    "previous_state",
    "state",
    "consecutive_hits",
    "consecutive_misses",
    "measurement_id",
]


@dataclass(frozen=True)
class LifecycleView:
    timestamp: Timestamp
    records: pd.DataFrame
    events: pd.DataFrame
    metrics: dict[str, int]

    @property
    def active_tracks(self) -> pd.DataFrame:
        return self.records.loc[self.records["state"] != TrackState.DELETED].copy()


def replay_association_lifecycle(
    result: AlgorithmResult,
    current_time: Timestamp | None = None,
    *,
    confirmation_hits: int = 3,
    max_misses: int = 5,
) -> LifecycleView:
    """Show lifecycle records for fixed priors that have received an assignment.

    Replay through the selected scan. Each prior can start one record, and its
    lifecycle is independent of the supplied motion states.
    """
    pairs = result.metadata.get("association_pairs")
    if result.tracks is None or result.tracks.empty or not isinstance(pairs, pd.DataFrame):
        raise ValueError("Lifecycle replay requires a predicted timeline and association pairs.")
    if not {"timestamp", "track_id", "measurement_id"}.issubset(pairs.columns):
        raise ValueError("Association pairs need timestamp, track_id and measurement_id.")
    stamp = scan_timestamp(result.tracks, current_time)
    timestamps = result.tracks["timestamp"]
    assert isinstance(timestamps, pd.Series)
    schedule = timestamps.drop_duplicates().sort_values()
    schedule = schedule.loc[schedule <= stamp]
    visible_pairs = pairs.loc[pairs["timestamp"] <= stamp]
    if (
        visible_pairs.duplicated(["timestamp", "track_id"]).any()
        or visible_pairs.duplicated(["timestamp", "measurement_id"]).any()
    ):
        raise ValueError("Lifecycle replay requires one-to-one association decisions per scan.")

    manager = LifecycleManager(confirmation_hits=confirmation_hits, max_misses=max_misses)
    prior_to_lifecycle: dict[str, str] = {}
    lifecycle_to_prior: dict[str, str] = {}
    event_rows = []
    assignments: dict[Timestamp, list[tuple[str, str]]] = {}
    for time, prior, observation in visible_pairs[
        ["timestamp", "track_id", "measurement_id"]
    ].itertuples(index=False, name=None):
        if not isinstance(prior, str) or not isinstance(observation, str):
            raise ValueError("Association IDs must be strings.")
        assignments.setdefault(time, []).append((prior, observation))
    for timestamp in schedule:
        active_ids = {track.track_id for track in manager.active_tracks}
        hits: dict[str, str] = {}
        births: dict[str, str] = {}
        for prior_id, measurement_id in assignments.get(timestamp, ()):
            lifecycle_id = prior_to_lifecycle.get(prior_id)
            if lifecycle_id is None:
                births[measurement_id] = prior_id
            elif lifecycle_id in active_ids:
                hits[lifecycle_id] = measurement_id
        events = manager.update(hits, births)
        for event in events:
            if event.name == "created":
                assert event.measurement_id is not None
                prior_id = births[event.measurement_id]
                prior_to_lifecycle[prior_id] = event.track_id
                lifecycle_to_prior[event.track_id] = prior_id
            event_rows.append(
                {
                    **asdict(event),
                    "timestamp": timestamp,
                    "prior_track_id": lifecycle_to_prior[event.track_id],
                    "event": event.name,
                    "previous_state": event.previous_state.value if event.previous_state else None,
                    "state": event.state.value,
                }
            )
    records = pd.DataFrame(
        [
            {
                **asdict(track),
                "prior_track_id": lifecycle_to_prior[track.track_id],
                "state": track.state.value,
            }
            for track in manager.tracks
        ],
        columns=RECORD_COLUMNS,
    )
    counts = {state: sum(track.state == state for track in manager.tracks) for state in TrackState}
    return LifecycleView(
        timestamp=stamp,
        records=records,
        events=pd.DataFrame(event_rows, columns=EVENT_COLUMNS),
        metrics={
            "Active tracks": len(manager.active_tracks),
            "Tentative": counts[TrackState.TENTATIVE],
            "Confirmed": counts[TrackState.CONFIRMED],
            "Coasting": counts[TrackState.COASTING],
            "Deleted so far": counts[TrackState.DELETED],
        },
    )
