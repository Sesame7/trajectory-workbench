"""Descriptive statistics for one validated Cartesian trajectory."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.playback import Timestamp
from core.track import validate_track


@dataclass(frozen=True)
class TrajectoryStatistics:
    point_count: int
    start_time: Timestamp | None
    end_time: Timestamp | None
    duration: float
    path_length: float
    net_displacement: float
    mean_interval: float | None
    min_interval: float | None
    max_interval: float | None
    mean_speed: float | None
    max_speed: float | None


def trajectory_statistics(track: pd.DataFrame) -> TrajectoryStatistics:
    """Return seconds, metres and m/s; unavailable interval/speed values are None.

    Mean speed is total path length / elapsed time (time-weighted segment speed).
    Maximum speed is the largest distance / time between consecutive samples.
    Optional speed columns are not used. Empty/single-point tracks have no speeds.
    """
    seconds = validate_track(track)
    count = len(track)
    start = end = None
    if count:
        stamps = track["timestamp"]
        if pd.api.types.is_datetime64_any_dtype(stamps):
            start, end = pd.Timestamp(stamps.iloc[0]), pd.Timestamp(stamps.iloc[-1])
            # validate_track has already rejected missing/non-finite timestamps.
            assert isinstance(start, pd.Timestamp) and isinstance(end, pd.Timestamp)
        else:
            start, end = float(stamps.iloc[0]), float(stamps.iloc[-1])
    xy = track[["x", "y"]].to_numpy(float)
    distances = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    intervals = np.diff(seconds)
    duration = float(seconds[-1]) if count else 0.0
    length = float(distances.sum())
    return TrajectoryStatistics(
        point_count=count,
        start_time=start,
        end_time=end,
        duration=duration,
        path_length=length,
        net_displacement=float(np.linalg.norm(xy[-1] - xy[0])) if count else 0.0,
        mean_interval=float(intervals.mean()) if count > 1 else None,
        min_interval=float(intervals.min()) if count > 1 else None,
        max_interval=float(intervals.max()) if count > 1 else None,
        mean_speed=length / duration if count > 1 else None,
        max_speed=float((distances / intervals).max()) if count > 1 else None,
    )
