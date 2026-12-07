"""Single-pass threshold checks on original timestamped XY observations."""

from math import isfinite

import numpy as np
import pandas as pd

from core.result import AlgorithmResult
from core.track import REQUIRED_COLUMNS, validate_track


def detect_outliers(
    track: pd.DataFrame,
    *,
    jump_threshold: float | None = None,
    speed_threshold: float | None = None,
    acceleration_threshold: float | None = None,
    clean: bool = False,
) -> AlgorithmResult:
    """Flag the later sample when an enabled threshold is strictly exceeded.

    Jump = segment length; speed = length/dt. Acceleration at sample i >= 2
    is |v[i]-v[i-1]| / ((dt[i]+dt[i-1])/2), including changes in direction.
    All rules use original segments, never newly connected retained rows. A spike
    can affect adjacent samples; flags locate violations, not proven bad readings.
    First sample is untested; first two have no acceleration. Last can be flagged.
    Empty/single tracks return no events; None disables a rule. At least one rule
    must be enabled. Cleaning only selects unchanged rows; it performs no repair.
    """
    seconds = validate_track(track)
    thresholds = {
        "Position jump": jump_threshold,
        "Speed": speed_threshold,
        "Acceleration": acceleration_threshold,
    }
    if all(value is None for value in thresholds.values()):
        raise ValueError("Enable at least one outlier detection rule.")
    for name, value in thresholds.items():
        if value is not None and (isinstance(value, bool) or not isfinite(value) or value < 0):
            raise ValueError(f"{name} threshold must be finite and non-negative.")

    count = len(track)
    jump = np.full(count, np.nan)
    speed = np.full(count, np.nan)
    acceleration = np.full(count, np.nan)
    dt = np.diff(seconds)
    deltas = np.diff(track[["x", "y"]].to_numpy(float), axis=0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        velocity = deltas / dt[:, None]
        jump[1:] = np.linalg.norm(deltas, axis=1)
        speed[1:] = jump[1:] / dt
        acceleration[2:] = np.linalg.norm(np.diff(velocity, axis=0), axis=1) / (
            dt[:-1] / 2 + dt[1:] / 2
        )
    if not all(np.isfinite(values).all() for values in (jump[1:], speed[1:], acceleration[2:])):
        raise ValueError("Coordinate/time magnitudes exceed numerical precision for detection.")

    values = {"Position jump": jump, "Speed": speed, "Acceleration": acceleration}
    hits = {
        name: observed > thresholds[name]
        if thresholds[name] is not None
        else np.zeros(count, dtype=bool)
        for name, observed in values.items()
    }
    flagged = np.logical_or.reduce(list(hits.values()))
    positions = np.flatnonzero(flagged)
    events = track.iloc[positions].loc[:, list(REQUIRED_COLUMNS)].copy()
    events.insert(0, "sample_position", positions)
    events["rules"] = [
        "; ".join(name for name, mask in hits.items() if mask[position]) for position in positions
    ]
    events["jump_m"] = jump[flagged]
    events["speed_m_s"] = speed[flagged]
    events["acceleration_m_s2"] = acceleration[flagged]
    metrics: dict[str, float | int | str] = {
        "Input points": count,
        "Detected anomalies": len(events),
        "Retained points": count - len(events),
    }
    if speed_threshold is not None or acceleration_threshold is not None:
        metrics["Max observed speed (m/s)"] = float(speed[1:].max()) if count >= 2 else "N/A"
    if acceleration_threshold is not None:
        metrics["Max observed acceleration (m/s²)"] = (
            float(acceleration[2:].max()) if count >= 3 else "N/A"
        )
    return AlgorithmResult(
        tracks=track.iloc[np.flatnonzero(~flagged)].copy() if clean else None,
        events=events,
        metrics=metrics,
        metadata={
            "thresholds": thresholds,
            "assignment": "Flag the later sample when an enabled threshold is exceeded.",
            "acceleration": "Change in segment velocity divided by elapsed time between midpoints.",
            "cleaned": clean,
        },
    )
