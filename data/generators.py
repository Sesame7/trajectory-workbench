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
    "Constant acceleration",
    "Piecewise maneuver",
)
AREA_DATASETS = (
    "Rectangle",
    "Irregular site",
    "L-shaped site",
    "Concave area",
    "Area with obstacle",
)
MISSED_DATASET = "Missed detections"


def generate_missed_detections(
    *,
    points: int = 401,
    noise_std: float = 3.0,
    seed: int = 7,
    missing_start: float = 45.0,
    missing_end: float = 65.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CV observations absent on [start,end); separate complete analytical truth.

    Changing the gap preserves the original seeded noise outside it. Expected
    updates retain the original 0–120 s timeline; truth XY is always noise-free.
    """
    if not (
        np.isfinite(missing_start)
        and np.isfinite(missing_end)
        and 0 < missing_start < missing_end < 120
    ):
        raise ValueError("Missing interval must satisfy 0 < start < end < 120 seconds.")
    full = generate_track("Noisy constant velocity", points=points, noise_std=noise_std, seed=seed)
    full["track_id"] = "missed-detections"
    times = full["timestamp"].to_numpy(float)
    missing = (times >= missing_start) & (times < missing_end)
    if not missing.any():
        raise ValueError("Missing interval must contain at least one expected update.")
    measurements = full.loc[~missing, ["track_id", "timestamp", "x", "y"]].reset_index(drop=True)
    truth = full.copy()
    truth[["x", "y"]] = truth[["x_true", "y_true"]].to_numpy()
    return measurements, truth


def _maneuver_state(time: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytical state on [0,120]; continuous XY/velocity, right-continuous acceleration.

    Each segment starts at the exact end state of its predecessor, independent
    of sample spacing. The final acceleration is opposite the 90 s velocity,
    reducing speed without reversing direction.
    """
    position = np.empty((len(time), 2))
    velocity = np.empty_like(position)
    acceleration = np.empty_like(position)
    start_position = np.array([0.0, 20.0])
    start_velocity = np.array([2.0, 1.0])
    for start, a in (
        (0.0, np.array([0.0, 0.0])),
        (30.0, np.array([0.1, -0.1])),
        (60.0, np.array([0.0, 0.0])),
        (90.0, np.array([-0.1, 0.04])),
    ):
        mask = (time >= start) & ((time < start + 30) if start < 90 else (time <= 120))
        elapsed = (time[mask] - start)[:, None]
        position[mask] = start_position + elapsed * start_velocity + 0.5 * elapsed**2 * a
        velocity[mask] = start_velocity + elapsed * a
        acceleration[mask] = a
        start_position = start_position + 30 * start_velocity + 0.5 * 30**2 * a
        start_velocity = start_velocity + 30 * a
    return position, velocity, acceleration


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
    omega = 2.0 * np.pi / time[-1]
    if kind == "Figure eight":
        truth = np.column_stack((60 * np.sin(phase), 35 * np.sin(2 * phase)))
        velocity = np.column_stack((60 * omega * np.cos(phase), 70 * omega * np.cos(2 * phase)))
        acceleration = np.column_stack(
            (-60 * omega**2 * np.sin(phase), -140 * omega**2 * np.sin(2 * phase))
        )
    elif kind in {"Noisy constant velocity", "Position spike"}:
        truth = np.column_stack((1.5 * time, 20 + 0.65 * time))
        velocity = np.tile([1.5, 0.65], (points, 1))
        acceleration = np.zeros((points, 2))
    elif kind == "Constant acceleration":
        acceleration = np.tile([0.04, -0.02], (points, 1))
        velocity = np.array([1.5, 0.65]) + time[:, None] * acceleration
        truth = (
            np.array([0.0, 20.0])
            + time[:, None] * np.array([1.5, 0.65])
            + 0.5 * time[:, None] ** 2 * acceleration
        )
    elif kind == "Piecewise maneuver":
        truth, velocity, acceleration = _maneuver_state(time)
    elif kind == "Circle":
        truth = np.column_stack((50 * np.cos(phase), 50 * np.sin(phase)))
        velocity = np.column_stack((-50 * omega * np.sin(phase), 50 * omega * np.cos(phase)))
        acceleration = -(omega**2) * truth
    elif kind in {"Open wave", "Irregular sampling"}:
        truth = np.column_stack((time, 25 * np.sin(2 * phase)))
        velocity = np.column_stack((np.ones(points), 50 * omega * np.cos(2 * phase)))
        acceleration = np.column_stack((np.zeros(points), -100 * omega**2 * np.sin(2 * phase)))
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
            "vx_true": velocity[:, 0],
            "vy_true": velocity[:, 1],
            "ax_true": acceleration[:, 0],
            "ay_true": acceleration[:, 1],
        }
    )


def generate_area(kind: str = "Rectangle") -> Polygon:
    """Local Cartesian sites with concavities and excluded obstacles."""
    if kind == "Rectangle":
        return box(0, 0, 120, 80)
    if kind == "L-shaped site":
        return Polygon([(0, 0), (140, 0), (140, 40), (40, 40), (40, 140), (0, 140)])
    if kind == "Irregular site":
        return Polygon(
            [
                (0, 14),
                (20, 0),
                (153, 0),
                (180, 18),
                (180, 86),
                (156, 110),
                (115, 110),
                (115, 85),
                (91, 85),
                (78, 110),
                (20, 110),
                (0, 93),
            ],
            holes=[
                [(19, 32), (44, 32), (44, 79), (19, 79)],
                [(70, 19), (93, 28), (84, 54), (60, 46)],
                [(116, 18), (152, 18), (152, 38), (116, 38)],
                [(133, 62), (146, 53), (163, 64), (153, 81), (135, 78)],
            ],
        )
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
