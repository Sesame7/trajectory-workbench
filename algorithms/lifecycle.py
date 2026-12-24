"""Scan-count lifecycle metadata, independent of motion state and association math."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal


class TrackState(StrEnum):
    TENTATIVE = "Tentative"
    CONFIRMED = "Confirmed"
    COASTING = "Coasting"
    DELETED = "Deleted"


@dataclass(frozen=True)
class TrackLifecycle:
    track_id: str
    created_scan: int
    last_scan: int
    state: TrackState = TrackState.TENTATIVE
    consecutive_hits: int = 1
    consecutive_misses: int = 0


type EventName = Literal["created", "confirmed", "entered coasting", "reacquired", "deleted"]


@dataclass(frozen=True)
class LifecycleEvent:
    scan_index: int
    track_id: str
    name: EventName
    previous_state: TrackState | None
    state: TrackState
    consecutive_hits: int
    consecutive_misses: int
    measurement_id: str | None = None


class LifecycleManager:
    """Advance one scan from its assignments and unassigned measurements.

    Existing records update in creation order. New identities follow sorted
    observation IDs, and deleted records remain in history.
    """

    def __init__(self, *, confirmation_hits: int = 3, max_misses: int = 5) -> None:
        for name, value in (("confirmation_hits", confirmation_hits), ("max_misses", max_misses)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self._confirmation_hits = confirmation_hits
        self._max_misses = max_misses
        self._next_id = 1
        self._scan_index = -1
        self._tracks: dict[str, TrackLifecycle] = {}
        self._updated: tuple[TrackLifecycle, ...] = ()
        self._events: list[LifecycleEvent] = []

    @property
    def tracks(self) -> tuple[TrackLifecycle, ...]:
        """All final/current records in creation order, including deleted tracks."""
        return tuple(self._tracks.values())

    @property
    def active_tracks(self) -> tuple[TrackLifecycle, ...]:
        return tuple(track for track in self._updated if track.state != TrackState.DELETED)

    @property
    def updated_tracks(self) -> tuple[TrackLifecycle, ...]:
        """Records touched on the last scan, including tracks deleted on that scan."""
        return self._updated

    @property
    def events(self) -> tuple[LifecycleEvent, ...]:
        return tuple(self._events)

    def _transition(
        self,
        track: TrackLifecycle,
        state: TrackState,
        name: EventName,
        measurement_id: str | None = None,
    ) -> TrackLifecycle:
        self._events.append(
            LifecycleEvent(
                scan_index=self._scan_index,
                track_id=track.track_id,
                name=name,
                previous_state=None if name == "created" else track.state,
                state=state,
                consecutive_hits=track.consecutive_hits,
                consecutive_misses=track.consecutive_misses,
                measurement_id=measurement_id,
            )
        )
        return replace(track, state=state)

    def update(
        self,
        matches: Mapping[str, str],
        unmatched_measurement_ids: Iterable[str] = (),
    ) -> tuple[LifecycleEvent, ...]:
        """Return this scan's events; reject invalid decisions before changing state.

        Matches must reference active tracks and use each observation at most once,
        including initiation. A deleted/unknown track ID is an error, never a birth
        or revival. Creation counts as hit one; confirmation_hits=1 emits created
        then confirmed. max_misses=1 emits entered coasting then deleted on a miss.
        """
        matched = dict(matches)
        new_ids = list(unmatched_measurement_ids)
        observation_ids = [*matched.values(), *new_ids]
        if any(not isinstance(value, str) or not value for value in observation_ids):
            raise ValueError("Measurement IDs must be non-empty strings.")
        if len(set(observation_ids)) != len(observation_ids):
            raise ValueError("Each measurement may be used only once per scan.")
        active = self.active_tracks
        if not set(matched).issubset(track.track_id for track in active):
            raise ValueError("Matches must reference active tracks; deleted tracks cannot revive.")

        self._scan_index += 1
        event_start = len(self._events)
        updated: list[TrackLifecycle] = []
        for track in active:
            measurement_id = matched.get(track.track_id)
            if measurement_id is not None:
                track = replace(
                    track,
                    last_scan=self._scan_index,
                    consecutive_hits=track.consecutive_hits + 1,
                    consecutive_misses=0,
                )
                if (
                    track.state == TrackState.TENTATIVE
                    and track.consecutive_hits >= self._confirmation_hits
                ):
                    track = self._transition(
                        track, TrackState.CONFIRMED, "confirmed", measurement_id
                    )
                elif track.state == TrackState.COASTING:
                    track = self._transition(
                        track, TrackState.CONFIRMED, "reacquired", measurement_id
                    )
            else:
                track = replace(
                    track,
                    last_scan=self._scan_index,
                    consecutive_hits=0,
                    consecutive_misses=track.consecutive_misses + 1,
                )
                if track.state == TrackState.TENTATIVE:
                    track = self._transition(track, TrackState.DELETED, "deleted")
                else:
                    if track.state == TrackState.CONFIRMED:
                        track = self._transition(track, TrackState.COASTING, "entered coasting")
                    if track.consecutive_misses >= self._max_misses:
                        track = self._transition(track, TrackState.DELETED, "deleted")
            updated.append(track)

        for measurement_id in sorted(new_ids):
            track_id = f"track-{self._next_id}"
            self._next_id += 1
            track = TrackLifecycle(track_id, self._scan_index, self._scan_index)
            track = self._transition(track, TrackState.TENTATIVE, "created", measurement_id)
            if self._confirmation_hits == 1:
                track = self._transition(track, TrackState.CONFIRMED, "confirmed", measurement_id)
            updated.append(track)
        self._updated = tuple(updated)
        self._tracks.update((track.track_id, track) for track in updated)
        return tuple(self._events[event_start:])
