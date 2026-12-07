"""The shared, explicit single-track contract for trajectory algorithms."""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("track_id", "timestamp", "x", "y")


def elapsed_seconds(stamps: pd.Series, origin: float | pd.Timestamp) -> np.ndarray:
    """Measure numeric or datetime timestamps relative to an origin in seconds."""
    if isinstance(origin, pd.Timestamp):
        return (stamps - origin).dt.total_seconds().to_numpy(dtype=float)
    return stamps.to_numpy(dtype=float) - origin


def validate_track(track: pd.DataFrame) -> np.ndarray:
    """Validate one time-ordered track; return elapsed seconds without changing input.

    Numeric timestamps are seconds. Datetime timestamps are also accepted. Empty
    tracks are valid if they have the required columns. Multiple tracks must be
    processed separately so algorithms never connect unrelated objects.
    """
    if not track.columns.is_unique:
        raise ValueError("Trajectory columns must be unique.")
    missing = set(REQUIRED_COLUMNS) - set(track.columns)
    if missing:
        raise ValueError(f"Missing trajectory columns: {', '.join(sorted(missing))}")
    if track.empty:
        return np.empty(0)
    ids = track["track_id"]
    assert isinstance(ids, pd.Series)
    if ids.isna().any() or ids.nunique() != 1:
        raise ValueError("Provide exactly one non-null track_id per algorithm call.")
    try:
        xy = track[["x", "y"]].to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Coordinates must be finite numbers.") from exc
    if not np.isfinite(xy).all():
        raise ValueError("Coordinates must be finite numbers.")
    stamps = track["timestamp"]
    assert isinstance(stamps, pd.Series)
    if pd.api.types.is_datetime64_any_dtype(stamps):
        origin = stamps.iloc[0]
        if not isinstance(origin, pd.Timestamp):
            raise ValueError("Timestamps must be finite and strictly increasing.")
    elif pd.api.types.is_numeric_dtype(stamps):
        origin = float(stamps.iloc[0])
    else:
        raise ValueError("Timestamps must be numeric seconds or pandas datetimes.")
    seconds = elapsed_seconds(stamps, origin)
    if not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing.")
    return seconds


def path_length(track: pd.DataFrame) -> float:
    """Polyline length in metres for the demonstration's Cartesian coordinates."""
    return float(np.linalg.norm(np.diff(track[["x", "y"]].to_numpy(float), axis=0), axis=1).sum())


def position_rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Root mean squared Euclidean position error, in coordinate units."""
    return float(np.sqrt(np.mean(np.sum((estimate - truth) ** 2, axis=1))))
