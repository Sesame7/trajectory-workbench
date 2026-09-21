"""Synthetic XY coordinates in metres and timestamps in seconds."""

import numpy as np
import pandas as pd
from shapely.geometry import Polygon, box

TRACK_DATASETS = (
    "Figure eight",
    "Noisy constant velocity",
    "Circle",
    "Open wave",
    "Position spike",
    "Irregular sampling",
)
AREA_DATASETS = ("Rectangle", "Concave area", "Area with obstacle")


def generate_track(
    kind: str = "Figure eight", *, points: int = 401, noise_std: float = 0.0, seed: int = 7
) -> pd.DataFrame:
    """One complete loop (where applicable), with optional seeded Gaussian noise."""
    if isinstance(points, bool) or not isinstance(points, int) or points < 2:
        raise ValueError("points must be an integer of at least 2.")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and non-negative.")
    time = np.linspace(0.0, 120.0, points)
    if kind == "Irregular sampling":
        # Dense 0–20 s, sparse 20–45 s, then 80–120 s; no observations in (45, 80).
        fraction = np.linspace(0.0, 1.0, points)
        time = np.where(
            fraction <= 0.7,
            fraction * (20 / 0.7),
            np.where(
                fraction <= 0.8,
                np.clip(20 + (fraction - 0.7) * 250, 20, 45),
                80 + (fraction - 0.8) * 200,
            ),
        )
    phase = 2.0 * np.pi * time / time[-1]
    if kind == "Figure eight":
        truth = np.column_stack((60 * np.sin(phase), 35 * np.sin(2 * phase)))
    elif kind in {"Noisy constant velocity", "Position spike"}:
        truth = np.column_stack((1.5 * time, 20 + 0.65 * time))
    elif kind == "Circle":
        truth = np.column_stack((50 * np.cos(phase), 50 * np.sin(phase)))
    elif kind in {"Open wave", "Irregular sampling"}:
        truth = np.column_stack((time, 25 * np.sin(2 * phase)))
    else:
        raise ValueError(f"Unknown trajectory dataset: {kind}")
    measured = truth + np.random.default_rng(seed).normal(0.0, noise_std, truth.shape)
    if kind == "Position spike":
        measured[points // 2] += (50.0, -40.0)
    return pd.DataFrame(
        {
            "track_id": kind.lower().replace(" ", "-"),
            "timestamp": time,
            "x": measured[:, 0],
            "y": measured[:, 1],
            "x_true": truth[:, 0],
            "y_true": truth[:, 1],
        }
    )


def generate_area(kind: str = "Rectangle") -> Polygon:
    """Small fixed polygons, including concavity and an excluded interior obstacle."""
    if kind == "Rectangle":
        return box(0, 0, 120, 80)
    if kind == "Concave area":
        return Polygon(
            [(0, 0), (120, 0), (120, 80), (75, 80), (75, 35), (45, 35), (45, 80), (0, 80)]
        )
    if kind == "Area with obstacle":
        return Polygon(
            [(0, 0), (120, 0), (120, 80), (0, 80)],
            holes=[[(45, 25), (75, 25), (75, 55), (45, 55)]],
        )
    raise ValueError(f"Unknown area dataset: {kind}")
