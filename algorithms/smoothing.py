"""Offline, sample-index XY smoothing with fixed timestamps and endpoints."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from core.result import AlgorithmResult
from core.statistics import trajectory_statistics
from core.track import REQUIRED_COLUMNS, validate_track


def _validate_window(track: pd.DataFrame, window_size: int) -> None:
    validate_track(track)
    if isinstance(window_size, bool) or not isinstance(window_size, Integral):
        raise ValueError("Window size must be a positive odd integer (samples).")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("Window size must be a positive odd integer (samples).")
    if window_size > len(track):
        raise ValueError(f"Window size must not exceed the track's {len(track)} points.")


def _result(track: pd.DataFrame, xy: np.ndarray, method: str, window_size: int) -> AlgorithmResult:
    original = track[["x", "y"]].to_numpy(float)
    # Pin measured endpoints after filtering; do not invent a different start/end.
    xy[[0, -1]] = original[[0, -1]]
    output = track.loc[:, list(REQUIRED_COLUMNS)].copy()
    output["x"], output["y"] = xy[:, 0], xy[:, 1]
    validate_track(output)
    before, after = trajectory_statistics(track), trajectory_statistics(output)
    return AlgorithmResult(
        tracks=output,
        metrics={
            "Input points": len(track),
            "Output points": len(output),
            "Path length before (m)": before.path_length,
            "Path length after (m)": after.path_length,
            "Mean displacement (m)": float(np.linalg.norm(xy - original, axis=1).mean()),
        },
        metadata={
            "method": method,
            "window_size": int(window_size),
            "endpoints": "Original first/last XY restored after smoothing.",
            "timestamps": "All timestamps, track IDs and row order are unchanged.",
            "sampling": "Centered offline smoothing by sample index, not elapsed time; "
            "irregular timestamps are accepted without resampling or time weighting.",
            "fields": "Only track_id, timestamp, x, y; optional derived fields are omitted.",
        },
    )


def smooth_moving_average(track: pd.DataFrame, window_size: int = 5) -> AlgorithmResult:
    """Average X/Y independently in centered windows, truncated at track boundaries.

    Restore both original XY endpoints. Keep timestamps/IDs exactly, including
    datetime timezones. Require an odd window no larger than the track; window 1
    is identity. Empty tracks are rejected. Optional fields are not propagated.
    """
    _validate_window(track, window_size)
    xy = (
        track[["x", "y"]]
        .rolling(window_size, center=True, min_periods=1)
        .mean()
        .to_numpy(copy=True)
    )
    result = _result(track, xy, "Moving Average", window_size)
    result.metadata["edges"] = "Centered windows use only available samples at boundaries."
    return result


def smooth_savgol(
    track: pd.DataFrame, window_size: int = 5, polynomial_order: int = 2
) -> AlgorithmResult:
    """Savitzky–Golay X/Y filter in sample-index space, with fixed XY endpoints.

    SciPy mode='interp' fits the first/last window at edges; original first/last
    XY are then restored. Odd window <= track length; 0 <= order < window.
    Window 1/order 0 is identity, including single points. Empty tracks are rejected.
    """
    _validate_window(track, window_size)
    if (
        isinstance(polynomial_order, bool)
        or not isinstance(polynomial_order, Integral)
        or not 0 <= polynomial_order < window_size
    ):
        raise ValueError("Polynomial order must be an integer >= 0 and less than window size.")
    xy = np.asarray(
        savgol_filter(
            track[["x", "y"]].to_numpy(float),
            window_length=window_size,
            polyorder=polynomial_order,
            axis=0,
            mode="interp",
        ),
        dtype=float,
    )
    result = _result(track, xy, "Savitzky–Golay", window_size)
    result.metadata.update(
        polynomial_order=int(polynomial_order),
        edges="Polynomial fit to the first/last window (SciPy mode='interp').",
    )
    return result
