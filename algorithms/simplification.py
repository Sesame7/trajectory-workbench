"""XY LTTB with standard sample buckets and a project-specific time-balanced variant."""

from heapq import heappop, heappush
from itertools import pairwise

import numpy as np
import pandas as pd

from core.result import AlgorithmResult
from core.track import path_length, validate_track

BUCKET_STRATEGIES = ("Equal sample count", "Equal time span (exact count)")


def _largest_triangle(xy: np.ndarray, start: int, stop: int, a: np.ndarray, b: np.ndarray) -> int:
    """Return the first maximum-area original sample in [start, stop)."""
    candidates = xy[start:stop]
    areas = np.abs(
        (a[0] - b[0]) * (candidates[:, 1] - a[1]) - (a[0] - candidates[:, 0]) * (b[1] - a[1])
    )
    return start + int(np.argmax(areas))


def _time_balanced_indices(xy: np.ndarray, seconds: np.ndarray, target: int) -> np.ndarray:
    """One choice per occupied time bucket, then fill candidate-bearing time gaps."""
    count = len(seconds)
    edges = np.linspace(seconds[1], seconds[-2], target - 1)
    # Interior buckets are left-closed/right-open, except the last is closed.
    bounds = [1, *np.searchsorted(seconds, edges[1:-1], side="left").tolist(), count - 1]
    buckets = [(start, stop) for start, stop in pairwise(bounds) if start < stop]
    indices = [0]
    for position, (start, stop) in enumerate(buckets):
        if position + 1 < len(buckets):
            next_start, next_stop = buckets[position + 1]
            average = xy[next_start:next_stop].mean(axis=0)
        else:
            average = xy[-1]
        indices.append(_largest_triangle(xy, start, stop, xy[indices[-1]], average))
    indices.append(count - 1)

    # Only gaps containing unselected rows compete. Ties favor the earlier gap;
    # triangle-area ties favor the earlier row. Keep all initial bucket choices.
    gaps: list[tuple[float, int, int]] = []

    def add_gap(left: int, right: int) -> None:
        if right - left > 1:
            heappush(gaps, (-float(seconds[right] - seconds[left]), left, right))

    for left, right in pairwise(indices):
        add_gap(left, right)
    while len(indices) < target:
        _, left, right = heappop(gaps)
        chosen = _largest_triangle(xy, left + 1, right, xy[left], xy[right])
        indices.append(chosen)
        add_gap(left, chosen)
        add_gap(chosen, right)
    return np.array(sorted(indices))


def simplify_lttb(
    track: pd.DataFrame, target_points: int = 60, *, bucket_strategy: str = "Equal sample count"
) -> AlgorithmResult:
    """Select original rows by XY triangle area, preserving time order and endpoints.

    The trajectory variant uses XY area, rather than time/value area. X need not
    be monotonic. The default retains standard equal-sample-count buckets.
    The project-specific time-balanced variant divides the first-to-last interior
    timestamp span into target_points - 2 buckets. Each occupied bucket uses the
    next occupied bucket's XY centroid (or the final endpoint) as its reference.
    Empty-bucket quota is filled in the largest candidate-bearing selected time
    gap, using its two selected endpoints for XY area. No interpolation occurs.
    Ties favor the earliest gap/sample. Both strategies return exactly the smaller
    of target_points and input size, preserving all original columns and endpoints.
    """
    seconds = validate_track(track)
    if isinstance(target_points, bool) or not isinstance(target_points, int) or target_points < 2:
        raise ValueError("target_points must be an integer of at least 2.")
    if bucket_strategy not in BUCKET_STRATEGIES:
        raise ValueError(f"Bucket strategy must be one of: {', '.join(BUCKET_STRATEGIES)}.")
    count = len(track)
    if count <= target_points:
        selected = np.arange(count)
    elif target_points == 2:
        selected = np.array([0, count - 1])
    elif bucket_strategy == "Equal time span (exact count)":
        selected = _time_balanced_indices(track[["x", "y"]].to_numpy(float), seconds, target_points)
    else:
        xy = track[["x", "y"]].to_numpy(float)
        width = (count - 2) / (target_points - 2)
        indices = [0]
        for bucket in range(target_points - 2):
            start = int(np.floor(bucket * width)) + 1
            stop = int(np.floor((bucket + 1) * width)) + 1
            next_start = stop
            next_stop = min(int(np.floor((bucket + 2) * width)) + 1, count)
            average = xy[next_start:next_stop].mean(axis=0)
            a = xy[indices[-1]]
            candidates = xy[start:stop]
            areas = np.abs(
                (a[0] - average[0]) * (candidates[:, 1] - a[1])
                - (a[0] - candidates[:, 0]) * (average[1] - a[1])
            )
            indices.append(start + int(np.argmax(areas)))
        indices.append(count - 1)
        selected = np.array(indices)
    output = track.iloc[selected].copy()
    intervals = np.diff(seconds[selected])
    return AlgorithmResult(
        tracks=output,
        metrics={
            "Input points": count,
            "Output points": len(output),
            "Reduction (%)": 100 * (1 - len(output) / count) if count else 0.0,
            "Original length (m)": path_length(track),
            "Simplified length (m)": path_length(output),
            "Mean selected interval (s)": float(intervals.mean()) if intervals.size else "N/A",
            "Max selected interval (s)": float(intervals.max()) if intervals.size else "N/A",
        },
        metadata={
            "method": "Time-ordered buckets; largest triangle area in XY; no interpolation.",
            "bucket_strategy": bucket_strategy,
            **(
                {
                    "time_balancing": "Project-specific LTTB variant: equal interior-time buckets; "
                    "next occupied bucket centroid (or final endpoint) as reference. Empty-bucket "
                    "quota fills the largest candidate-bearing time gap using its endpoints for "
                    "XY area. Ties select the earliest gap/sample; original rows only."
                }
                if bucket_strategy == "Equal time span (exact count)"
                else {}
            ),
        },
    )
