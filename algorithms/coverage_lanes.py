"""Parallel lanes in an aligned centre domain and optional physical edge passes."""

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry
from shapely.ops import linemerge

from algorithms.coverage_evaluation import coordinate_tolerance
from algorithms.coverage_routing import Pass


@dataclass
class LaneGrid:
    domain: Polygon
    passes: list[Pass]
    pitch: float


def _line_parts(geometry: BaseGeometry) -> list[LineString]:
    if isinstance(geometry, LineString):
        return [geometry] if geometry.length > 0 else []
    if isinstance(geometry, BaseMultipartGeometry):
        return [line for part in geometry.geoms for line in _line_parts(part)]
    return []


def _align_lane_edges(area: Polygon, first_y: float, spacing: float) -> Polygon:
    """Keep a coincident obstacle edge on its lane after rotation."""
    xy = shapely.get_coordinates(area)
    y = xy[:, 1]
    nearest = first_y + np.rint((y - first_y) / spacing) * spacing
    close = np.abs(y - nearest) <= coordinate_tolerance(area)
    if not close.any():
        return area
    y[close] = nearest[close]
    aligned = shapely.set_coordinates(area, xy)
    return aligned if isinstance(aligned, Polygon) and aligned.is_valid else area


def _lane_grid(area: Polygon, spacing: float, inset: bool) -> tuple[float, float, int]:
    """Use fixed pitch normally. Inside an inset, fit the outer lanes to flat edges."""
    _, ymin, _, ymax = area.bounds
    height = ymax - ymin
    tolerance = coordinate_tolerance(area)
    intervals = (height - tolerance) / spacing
    if intervals > 2000:
        raise ValueError("Spacing creates over 2,000 lanes. Increase the lane spacing.")
    if not inset:
        rows = max(1, math.ceil(intervals))
        return (ymin + ymax - (rows - 1) * spacing) / 2, spacing, rows

    # A lane at a pointed extremum would be a single point. Leave half a pitch
    # there. At a flat edge the disc can work right up to the target boundary.
    y = np.asarray(area.exterior.coords)[:, 1]

    def margin(edge: float) -> float:
        on_edge = np.abs(y - edge) <= tolerance
        return 0.0 if np.any(on_edge[:-1] & on_edge[1:]) else 0.5

    lower, upper = margin(ymin), margin(ymax)
    gaps = math.ceil(intervals - lower - upper)
    if gaps <= 0:
        return (ymin + ymax) / 2, spacing, 1
    if gaps >= 2000:
        raise ValueError("Spacing creates over 2,000 lanes. Increase the lane spacing.")
    pitch = height / (gaps + lower + upper)
    return ymin + lower * pitch, pitch, gaps + 1


def parallel_lanes(domain: Polygon, spacing: float, *, inset: bool) -> LaneGrid:
    """Clip a single horizontal grid. The caller supplies any physical clearance."""
    xmin, _, xmax, _ = domain.bounds
    first_y, pitch, rows = _lane_grid(domain, spacing, inset)
    domain = _align_lane_edges(domain, first_y, pitch)
    margin = max(xmax - xmin, 1.0)
    tolerance = coordinate_tolerance(domain)
    passes: list[Pass] = []
    for row in range(rows):
        y = first_y + row * pitch
        scan = LineString([(xmin - margin, y), (xmax + margin, y)])
        parts = _line_parts(domain.intersection(scan))
        # A lane coincident with an obstacle edge may be split at its vertices.
        # Boundary travel is permitted, so merge touching collinear pieces.
        if len(parts) > 1:
            parts = _line_parts(linemerge(MultiLineString(parts)))
        reverse = bool(row % 2)
        segments = sorted(parts, key=lambda part: part.bounds[0], reverse=reverse)
        for segment in segments:
            left, _, right, _ = segment.bounds
            # A corner contact can turn into a tiny line after a rotation.
            if right - left <= tolerance:
                continue
            start, end = ((right, y), (left, y)) if reverse else ((left, y), (right, y))
            passes.append((start, end))
    if not passes:
        raise ValueError("No survey passes intersect the area at this spacing and angle.")
    return LaneGrid(domain, passes, pitch)


def boundary_passes(domain: Polygon, lanes: list[Pass]) -> list[Pass]:
    """Follow centre limits once, skipping stretches already driven as lanes."""
    remaining = domain.boundary.difference(MultiLineString(lanes))
    # Join fragments split at lane endpoints. One continuous contour is one
    # pass, so its own bends do not count as repeated coverage.
    edges = shapely.line_merge(remaining)
    tolerance = coordinate_tolerance(domain)
    return [
        tuple((x, y) for x, y in line.coords)
        for line in _line_parts(edges.simplify(tolerance))
        if line.length > tolerance
    ]
