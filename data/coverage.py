"""Local polygon input and planned survey routes in Cartesian metres."""

import math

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


def polygon_from_rings(rings: object) -> Polygon:
    """Accept the open XY vertex lists drawn in the site editor."""
    if not isinstance(rings, list) or not rings:
        raise ValueError("Draw an outer boundary before applying the area.")
    for ring in rings:
        if not isinstance(ring, list) or len(ring) < 3:
            raise ValueError("Each boundary needs at least three vertices.")
        for point in ring:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
            ):
                raise ValueError("Use finite XY coordinates in metres.")
    return validate_area(Polygon(rings[0], rings[1:]))


def coverage_route_csv(route: pd.DataFrame) -> bytes:
    """Keep pass labels on the samples ending each survey segment."""
    return csv_bytes(route, [*REQUIRED_COLUMNS, "pass_id"])
