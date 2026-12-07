from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1] / "app.py"
NUMERIC = "timestamp,x,y\n10,0,0\n10,100,10\n10.5,1,0\n10.5,99,10\n12,2,0\n"
DATED = (
    "timestamp,x,y\n2026-01-01T01:00:00+01:00,0,0\n"
    "2026-01-01T00:00:00Z,100,10\n2026-01-01 00:00:00.5,1,0\n"
    "2026-01-01T00:00:00.500Z,99,10\n2026-01-01T00:00:02Z,2,0\n"
)


def widget(elements, label):
    return next(element for element in elements if element.label == label)


def track(x, *, y=None, timestamps=None):
    return pd.DataFrame(
        {
            "track_id": ["001"] * len(x),
            "timestamp": np.arange(len(x), dtype=float) if timestamps is None else timestamps,
            "x": x,
            "y": np.zeros(len(x)) if y is None else y,
        }
    )


def stream(scans):
    rows = [
        (time, identity, x, y) for time, observations in scans for identity, x, y in observations
    ]
    return (
        pd.DataFrame(rows, columns=["timestamp", "measurement_id", "x", "y"]),
        pd.Series([time for time, _ in scans]),
    )
