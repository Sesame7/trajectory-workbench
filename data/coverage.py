"""Local polygon input and planned survey routes in Cartesian metres."""

import pandas as pd
import shapely
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from algorithms.coverage_evaluation import validate_area
from core.track import REQUIRED_COLUMNS
from data.csv_export import csv_bytes


def load_polygon_wkt(text: str) -> Polygon:
    """Read a single, explicitly closed XY polygon, preserving any interior rings."""
    try:
        geometry = shapely.from_wkt(text)
    except GEOSException as exc:
        raise ValueError(
            "Enter a WKT Polygon in metres. End each ring with its starting XY pair."
        ) from exc
    return validate_area(geometry)


def coverage_route_csv(route: pd.DataFrame) -> bytes:
    """Keep pass labels on the samples ending each survey segment."""
    return csv_bytes(route, [*REQUIRED_COLUMNS, "pass_id"])
