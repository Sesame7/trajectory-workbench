"""Shared output for trajectory algorithms and coverage planning; no UI dependencies."""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from shapely.geometry.base import BaseGeometry


@dataclass(slots=True)
class AlgorithmResult:
    tracks: pd.DataFrame | None = None
    events: pd.DataFrame | None = None
    metrics: dict[str, float | int | str] = field(default_factory=dict)
    geometry: dict[str, BaseGeometry] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
