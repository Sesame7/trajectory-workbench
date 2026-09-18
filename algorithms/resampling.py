"""Linear XY interpolation on a time grid anchored at the first observation."""

from math import floor, isclose, isfinite

import numpy as np
import pandas as pd

from core.result import AlgorithmResult
from core.track import REQUIRED_COLUMNS, validate_track

MAX_OUTPUT_POINTS = 100_000


def resample_uniform(track: pd.DataFrame, interval: float = 1.0) -> AlgorithmResult:
    """Resample one valid track without modifying it or repairing invalid input.

    Keep both endpoints exactly. If duration is not a multiple of interval, append
    the original end with a shorter final interval. No extrapolation is performed.
    Empty/single-point inputs retain their core rows; optional fields are omitted
    because their interpolation rules are unspecified. Numeric times are seconds;
    datetime times retain their timezone. Output is bounded for this local demo.
    """
    seconds = validate_track(track)
    if isinstance(interval, bool) or not isfinite(interval) or interval <= 0:
        raise ValueError("Resampling interval must be finite and positive (seconds).")
    output = track.loc[:, list(REQUIRED_COLUMNS)].copy()
    if len(track) > 1:
        duration = float(seconds[-1])
        ratio = duration / interval
        if not isfinite(ratio) or ratio > MAX_OUTPUT_POINTS - 1:
            raise ValueError(
                f"Choose a larger interval: output is limited to {MAX_OUTPUT_POINTS:,} points."
            )
        # Avoid an extra nearly coincident endpoint from floating-point division.
        aligned = round(ratio) > 0 and isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-10)
        steps = round(ratio) if aligned else floor(ratio)
        count = steps + 1 if aligned else steps + 2
        if count > MAX_OUTPUT_POINTS:
            raise ValueError(
                f"Choose a larger interval: output is limited to {MAX_OUTPUT_POINTS:,} points."
            )
        grid = np.arange(steps + 1, dtype=float) * interval
        if aligned and steps > 0:
            grid[-1] = duration
        else:
            grid = np.append(grid, duration)
        stamps = track["timestamp"]
        if pd.api.types.is_datetime64_any_dtype(stamps):
            timestamps = pd.Timestamp(stamps.iloc[0]) + pd.to_timedelta(grid, unit="s")
        else:
            timestamps = float(stamps.iloc[0]) + grid
        output = pd.DataFrame(
            {
                "track_id": [track["track_id"].iloc[0]] * len(grid),
                "timestamp": timestamps,
                "x": np.interp(grid, seconds, track["x"].to_numpy(float)),
                "y": np.interp(grid, seconds, track["y"].to_numpy(float)),
            }
        )
        output.loc[0, "timestamp"] = stamps.iloc[0]
        output.loc[len(output) - 1, "timestamp"] = stamps.iloc[-1]
    try:
        output_seconds = validate_track(output)
    except ValueError as exc:
        raise ValueError("Resampling interval is too small for the timestamp precision.") from exc
    intervals = np.diff(output_seconds)
    return AlgorithmResult(
        tracks=output,
        metrics={
            "Input points": len(track),
            "Output points": len(output),
            "Target interval (s)": float(interval),
            "Mean output interval (s)": float(intervals.mean()) if len(intervals) else "N/A",
            "Min output interval (s)": float(intervals.min()) if len(intervals) else "N/A",
            "Max output interval (s)": float(intervals.max()) if len(intervals) else "N/A",
        },
        metadata={
            "method": "Piecewise linear interpolation of X/Y in elapsed time; no extrapolation.",
            "endpoints": "Both retained; the final interval can be shorter than the target.",
            "fields": "Only track_id, timestamp, x, y; optional fields are not interpolated.",
            "short_tracks": "Empty and single-point tracks retain their core rows.",
        },
    )
