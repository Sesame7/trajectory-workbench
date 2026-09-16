"""Largest Triangle Three Buckets in physical XY space, bucketed in time order."""

import numpy as np
import pandas as pd

from core.result import AlgorithmResult
from core.track import path_length, validate_track


def simplify_lttb(track: pd.DataFrame, target_points: int = 60) -> AlgorithmResult:
    """Select original rows by XY triangle area, preserving time order and endpoints.

    The trajectory variant uses XY area, rather than time/value area. X need not
    be monotonic. Ties select the first candidate deterministically.
    """
    validate_track(track)
    if isinstance(target_points, bool) or not isinstance(target_points, int) or target_points < 2:
        raise ValueError("target_points must be an integer of at least 2.")
    count = len(track)
    if count <= target_points:
        selected = np.arange(count)
    elif target_points == 2:
        selected = np.array([0, count - 1])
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
    return AlgorithmResult(
        tracks=output,
        metrics={
            "Input points": count,
            "Output points": len(output),
            "Reduction (%)": 100 * (1 - len(output) / count) if count else 0.0,
            "Original length (m)": path_length(track),
            "Simplified length (m)": path_length(output),
        },
        metadata={"method": "Time-ordered buckets; largest triangle area in XY; no interpolation."},
    )
