"""Seeded scan simulation. Evaluation labels never enter measurement rows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

MULTI_TARGET_DATASET = "Three-target crossing"
MEASUREMENT_COLUMNS = ["timestamp", "measurement_id", "x", "y"]


@dataclass(frozen=True)
class MultiTargetScenario:
    truth: pd.DataFrame
    measurements: pd.DataFrame
    labels: pd.DataFrame
    initial_states: pd.DataFrame
    timestamps: pd.Series


def demo_track_truth() -> pd.DataFrame:
    """Evaluator-only identity of the three supplied priors; not tracking input."""
    return pd.DataFrame(
        {
            "track_id": ["track-1", "track-2", "track-3"],
            "target_id": ["target-1", "target-2", "target-3"],
        }
    )


def generate_multi_target(
    *,
    noise_std: float = 2.0,
    detection_probability: float = 0.85,
    clutter_rate: float = 1.0,
    seed: int = 7,
) -> MultiTargetScenario:
    """Three CV targets, 0..60 s at 2 Hz; the first two cross at (0, 0), t=30 s.

    Detections are independent Bernoulli trials; clutter count is Poisson per scan
    in a fixed [-80,80] x [-50,110] m window. Shuffle every scan BEFORE assigning
    opaque sequential observation IDs, so an ID contains no source identity.
    Priors are explicitly supplied demo states with small position/velocity offsets,
    not initiated or updated using truth labels or measurement associations.
    """
    for name, value in (("noise_std", noise_std), ("clutter_rate", clutter_rate)):
        if isinstance(value, bool) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    if not np.isfinite(detection_probability) or not 0 <= detection_probability <= 1:
        raise ValueError("Detection probability must be in [0, 1].")
    rng = np.random.default_rng(seed)
    times = np.arange(121, dtype=float) / 2
    positions = np.array([[-60.0, -30.0], [60.0, -30.0], [-60.0, 85.0]])
    velocities = np.array([[2.0, 1.0], [-2.0, 1.0], [1.0, 0.15]])
    truth_rows = []
    measurement_rows = []
    label_rows = []
    for stamp in times:
        scan: list[tuple[float, float, str | None]] = []
        for index, (position, velocity) in enumerate(zip(positions, velocities, strict=True)):
            xy = position + stamp * velocity
            target_id = f"target-{index + 1}"
            truth_rows.append((stamp, target_id, *xy, *velocity))
            if rng.random() < detection_probability:
                observed = xy + rng.normal(0, noise_std, 2)
                scan.append((float(observed[0]), float(observed[1]), target_id))
        for _ in range(rng.poisson(clutter_rate)):
            xy = rng.uniform([-80, -50], [80, 110])
            scan.append((float(xy[0]), float(xy[1]), None))
        for index in rng.permutation(len(scan)):
            x, y, target_id = scan[index]
            observation_id = f"obs-{len(measurement_rows):06d}"
            measurement_rows.append((stamp, observation_id, x, y))
            label_rows.append((observation_id, target_id, target_id is None))
    # These are scenario-configured prior states, deliberately distinct from truth.
    initial = pd.DataFrame(
        {
            "track_id": ["track-1", "track-2", "track-3"],
            "timestamp": 0.0,
            "x": [-59.0, 59.0, -59.0],
            "y": [-31.0, -29.0, 84.0],
            "vx": [2.01, -2.01, 1.01],
            "vy": [1.01, 0.99, 0.16],
        }
    )
    return MultiTargetScenario(
        truth=pd.DataFrame(
            truth_rows, columns=["timestamp", "target_id", "x_true", "y_true", "vx_true", "vy_true"]
        ),
        measurements=pd.DataFrame(measurement_rows, columns=MEASUREMENT_COLUMNS),
        labels=pd.DataFrame(
            label_rows, columns=["measurement_id", "truth_target_id", "is_clutter"]
        ),
        initial_states=initial,
        timestamps=pd.Series(times, name="timestamp"),
    )
