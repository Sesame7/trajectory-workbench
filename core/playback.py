"""Timestamp-based playback primitives, independent of Streamlit and Plotly."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

import pandas as pd

from core.track import elapsed_seconds, validate_track

type Timestamp = float | pd.Timestamp


@dataclass(frozen=True)
class Timeline:
    """One shared clock for one or more tracks, in seconds from the first timestamp."""

    origin: Timestamp
    samples: tuple[float, ...]
    timestamps: tuple[Timestamp, ...] = ()

    @classmethod
    def from_tracks(cls, tracks: pd.DataFrame) -> Timeline:
        if tracks.empty:
            raise ValueError("Playback requires at least one trajectory sample.")
        if "track_id" not in tracks:
            raise ValueError("Missing trajectory column: track_id")
        for _, track in tracks.groupby("track_id", sort=False, dropna=False):
            validate_track(track)
        stamps = tracks["timestamp"]
        assert isinstance(stamps, pd.Series)
        stamps = stamps.drop_duplicates().sort_values()
        first = stamps.iloc[0]
        origin = first if isinstance(first, pd.Timestamp) else float(first)
        seconds = elapsed_seconds(stamps, origin)
        return cls(origin, tuple(float(value) for value in seconds), tuple(stamps))

    @property
    def duration(self) -> float:
        return self.samples[-1]

    def timestamp_at(self, seconds: float) -> Timestamp:
        seconds = min(max(seconds, 0.0), self.duration)
        # Reconstructing a stepped timestamp from elapsed seconds can round down
        # by one nanosecond or one float, hiding the sample we just stepped to.
        index = bisect_left(self.samples, seconds)
        if self.timestamps and self.samples[index] == seconds:
            return self.timestamps[index]
        if isinstance(self.origin, pd.Timestamp):
            result = self.origin + pd.Timedelta(seconds=seconds)
            if not isinstance(result, pd.Timestamp):
                raise ValueError("Timestamp arithmetic produced NaT.")
            return result
        return self.origin + seconds

    def step(self, seconds: float, direction: Literal[-1, 1]) -> float:
        """Seek the previous/next recorded timestamp, including irregular gaps."""
        index = (
            bisect_left(self.samples, seconds) - 1
            if direction == -1
            else bisect_right(self.samples, seconds)
        )
        return self.samples[min(max(index, 0), len(self.samples) - 1)]


def history_until(tracks: pd.DataFrame, timestamp: Timestamp) -> pd.DataFrame:
    """Include only recorded samples at/before a shared absolute timestamp; no interpolation."""
    return tracks.loc[tracks["timestamp"] <= timestamp].copy()


def planned_history(waypoints: pd.DataFrame, seconds: float) -> pd.DataFrame:
    """Follow a single constant-speed plan between its numeric waypoint times."""
    times = waypoints["timestamp"].to_numpy(float)
    stop = int(times.searchsorted(seconds, side="right"))
    if not 0 < stop < len(times) or times[stop - 1] == seconds:
        return waypoints.iloc[:stop].copy()
    fraction = (seconds - times[stop - 1]) / (times[stop] - times[stop - 1])
    # The incoming pass ID is the same for this partial segment and its endpoint.
    history = waypoints.iloc[: stop + 1].copy()
    row = history.index[-1]
    history.at[row, "timestamp"] = seconds
    for axis in ("x", "y"):
        start, end = waypoints[axis].iloc[stop - 1 : stop + 1]
        history.at[row, axis] = start + fraction * (end - start)
    return history


def scan_timestamp(scans: pd.DataFrame, current_time: Timestamp | None) -> Timestamp:
    """Hold the latest recorded scan at or before the selected time."""
    stamps = scans["timestamp"]
    assert isinstance(stamps, pd.Series)
    available = stamps if current_time is None else stamps.loc[stamps <= current_time]
    if available.empty:
        raise ValueError("No scan available at this time.")
    value = available.iloc[-1]
    return value if isinstance(value, pd.Timestamp) else float(value)


def current_positions(history: pd.DataFrame) -> pd.DataFrame:
    """Latest available sample of each track; a target appears only once it starts."""
    return history.groupby("track_id", sort=False).tail(1).copy()


def format_timestamp(timestamp: Timestamp) -> str:
    if isinstance(timestamp, pd.Timestamp):
        return timestamp.isoformat(sep=" ")
    whole, fraction = f"{timestamp:.9f}".split(".")
    return f"{whole}.{fraction.rstrip('0').ljust(2, '0')} s"


@dataclass(frozen=True)
class PlaybackState:
    """A deterministic clock: callers supply monotonic wall time, never a frame count."""

    duration: float
    position: float = 0.0
    speed: float = 1.0
    playing: bool = False
    last_tick: float | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.duration) or self.duration < 0:
            raise ValueError("Duration must be finite and non-negative.")
        if not isfinite(self.position) or not 0 <= self.position <= self.duration:
            raise ValueError("Position must be within the timeline.")
        if not isfinite(self.speed) or self.speed <= 0:
            raise ValueError("Playback speed must be finite and positive.")
        if self.playing and (self.last_tick is None or not isfinite(self.last_tick)):
            raise ValueError("Playing requires a finite clock anchor.")

    def advance(self, now: float) -> PlaybackState:
        if not self.playing:
            return self
        assert self.last_tick is not None
        if not isfinite(now) or now < self.last_tick:
            raise ValueError("Playback requires a finite, monotonic clock.")
        position = min(self.duration, self.position + (now - self.last_tick) * self.speed)
        return replace(self, position=position, playing=position < self.duration, last_tick=now)

    def seek(self, seconds: float) -> PlaybackState:
        if not isfinite(seconds):
            raise ValueError("Seek time must be finite.")
        return replace(
            self, position=min(max(seconds, 0.0), self.duration), playing=False, last_tick=None
        )

    def play(self, now: float) -> PlaybackState:
        if self.duration == 0:
            return self
        position = 0.0 if self.position == self.duration else self.position
        return replace(self, position=position, playing=True, last_tick=now)

    def pause(self, now: float) -> PlaybackState:
        return replace(self.advance(now), playing=False, last_tick=None)

    def change_speed(self, speed: float, now: float) -> PlaybackState:
        # Settle elapsed time at the old speed before changing it.
        return replace(self.advance(now), speed=speed)
