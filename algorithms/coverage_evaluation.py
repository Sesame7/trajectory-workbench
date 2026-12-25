"""Measure the area swept by survey passes and compare a recording with a plan."""

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import replace
from itertools import groupby

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.result import AlgorithmResult
from core.track import validate_track


def validate_area(area: BaseGeometry) -> Polygon:
    if not isinstance(area, Polygon) or area.is_empty:
        raise ValueError("Provide one non-empty Polygon, with optional holes.")
    if area.has_z or area.has_m or not np.isfinite(shapely.get_coordinates(area)).all():
        raise ValueError("Polygon coordinates must be finite XY pairs in metres.")
    if not area.is_valid:
        raise ValueError(f"Invalid Polygon. {shapely.is_valid_reason(area)}")
    if not math.isfinite(area.area) or area.area <= 0:
        raise ValueError("Polygon area must be finite and positive.")
    return area


def coordinate_tolerance(area: Polygon) -> float:
    """Allow roundoff from clipping and rotating XY on a boundary, including holes."""
    return 64 * math.ulp(max(map(abs, area.bounds)))


def navigable_area(area: Polygon) -> Polygon:
    return area.buffer(coordinate_tolerance(area), join_style="mitre")


def _polygons(geometry: BaseGeometry) -> BaseGeometry:
    """Discard collapsed lines before the next polygon overlay."""
    if isinstance(geometry, Polygon | MultiPolygon):
        return geometry
    return unary_union([part for part in shapely.get_parts(geometry) if part.area > 0])


def _area_only(geometry: BaseGeometry, target: Polygon) -> BaseGeometry:
    """Drop boundary contacts and roundoff slivers from polygon overlays."""
    # Hundreds of abutting swaths can accumulate many sub-ulp cracks. Bound their
    # total area using the affected perimeter as well as the site's perimeter.
    resolution = math.ulp(max(map(abs, target.bounds)))
    tolerance = max(
        64 * math.ulp(target.area), 4 * resolution * max(target.length, geometry.length)
    )
    if geometry.area <= min(tolerance, 1e-9 * target.area):
        return Polygon()
    return _polygons(geometry)


def working_width(swath_width: float | None, working_radius: float | None) -> float:
    """Resolve one square-ended strip width or one circular tool radius."""
    if (swath_width is None) == (working_radius is None):
        raise ValueError("Specify either swath_width or working_radius.")
    if working_radius is not None:
        if (
            isinstance(working_radius, bool)
            or not math.isfinite(2 * working_radius)
            or working_radius <= 0
        ):
            raise ValueError("working_radius must be finite and positive.")
        return 2 * working_radius
    assert swath_width is not None
    if isinstance(swath_width, bool) or not math.isfinite(swath_width) or swath_width <= 0:
        raise ValueError("swath_width must be finite and positive.")
    return swath_width


def pass_footprint(line: LineString, width: float, radius: float | None) -> Polygon:
    """Use the same tool shape for a partial pass and the final evaluation."""
    if radius is None:
        return line.buffer(width / 2, cap_style="square")
    return line.buffer(radius, quad_segs=64, cap_style="round")


def evaluate_coverage(
    area: Polygon,
    survey_passes: Iterable[LineString],
    *,
    swath_width: float | None = None,
    working_radius: float | None = None,
) -> AlgorithmResult:
    """Sweep a square-ended strip or a disc along each moving pass once."""
    validate_area(area)
    width = working_width(swath_width, working_radius)

    swaths: deque[BaseGeometry] = deque()
    for line in survey_passes:
        if (
            not isinstance(line, LineString)
            or line.has_z
            or line.has_m
            or not line.is_valid
            or not math.isfinite(line.length)
            or line.length <= 0
        ):
            raise ValueError("Each survey pass must be a finite XY LineString of positive length.")
        swaths.append(pass_footprint(line, width, working_radius))

    # Merge neighboring groups in pairs instead of overlaying each new pass on
    # an ever larger polygon. A location covered by both groups is a repeat.
    # Snap only at coordinate roundoff scale. The nearly coincident sides of
    # rotated, abutting capsules can otherwise swallow an entire neighbouring pass.
    grid = coordinate_tolerance(area) / 8
    overlaps: list[BaseGeometry] = []
    while len(swaths) > 1:
        first, second = swaths.popleft(), swaths.popleft()
        overlap = first.intersection(second, grid_size=grid)
        if overlap.area > 0:
            overlaps.append(_polygons(overlap))
        swaths.append(_polygons(first.union(second, grid_size=grid)))

    footprint = swaths[0] if swaths else Polygon()
    covered = _area_only(footprint.intersection(area), area)
    uncovered = _area_only(area.difference(covered), area)
    if uncovered.is_empty:
        covered = area
    # Union overlaps so an area visited by three or more passes still counts once.
    repeated = _area_only(shapely.union_all(overlaps, grid_size=grid).intersection(area), area)
    covered_area = min(covered.area, area.area)
    repeated_area = min(repeated.area, covered_area)
    return AlgorithmResult(
        metrics={
            "Swath coverage (%)": 100 * (covered_area / area.area),
            "Covered area (m²)": covered_area,
            "Uncovered area (m²)": min(uncovered.area, area.area),
            "Repeated coverage area (m²)": repeated_area,
            "Repeated coverage (%)": 100 * (repeated_area / area.area),
        },
        geometry={"swath": covered, "uncovered": uncovered, "repeated": repeated},
        metadata={"swath_width_m": width, "working_radius_m": working_radius},
    )


def _route_parts(xy: np.ndarray, labels: list[str]) -> tuple[MultiLineString, MultiLineString]:
    """Labels describe incoming segments. Adjacent runs share one endpoint."""
    surveys, transits = [], []
    start = 0
    for label, group in groupby(labels):
        end = start + len(list(group))
        line = LineString(xy[start : end + 1])
        if line.length > 0:
            (surveys if label else transits).append(line)
        start = end
    return MultiLineString(surveys), MultiLineString(transits)


def segment_pass_ids(route: pd.DataFrame) -> list[str]:
    """Return one label per leg, with an empty string for transit."""
    if len(route) < 2:
        raise ValueError("Coverage needs at least two samples from one track.")
    if "pass_id" not in route:
        return ["1"] * (len(route) - 1)
    labels = route["pass_id"].tolist()
    if any(not isinstance(label, str) or (label and not label.strip()) for label in labels):
        raise ValueError("Use text pass_id values or an empty field for transit.")
    if labels[0]:
        raise ValueError("Leave the first pass_id blank. The first sample has no incoming leg.")
    return labels[1:]


def evaluate_coverage_route(
    area: Polygon,
    route: pd.DataFrame,
    *,
    swath_width: float | None = None,
    working_radius: float | None = None,
) -> AlgorithmResult:
    """Use the same full-run distance, timing and footprint model for plan and log."""
    seconds = validate_track(route)
    labels = segment_pass_ids(route)
    xy = route[["x", "y"]].to_numpy(float)
    survey, transit = _route_parts(xy, labels)
    survey_length, transit_length = survey.length, transit.length
    distance = survey_length + transit_length
    if not math.isfinite(distance):
        raise ValueError("Route length must be finite. Check the XY coordinates in metres.")
    coverage = evaluate_coverage(
        area, survey.geoms, swath_width=swath_width, working_radius=working_radius
    )
    path = LineString(xy) if distance else LineString()
    if working_radius is not None:
        centre = path if distance else Point(xy[0])
        coverage.metrics["Minimum clearance (m)"] = (
            centre.distance(area.boundary) if area.covers(centre) else 0.0
        )
    if "pass_id" not in route:
        coverage.metrics["Repeated coverage area (m²)"] = "N/A"
        coverage.metrics["Repeated coverage (%)"] = "N/A"
    return AlgorithmResult(
        tracks=route.copy(),
        metrics={
            "Survey passes": len(survey.geoms),
            "Path length (m)": distance,
            "Survey length (m)": survey_length,
            "Transit length (m)": transit_length,
            "Survey distance ratio (%)": 100 * (survey_length / distance) if distance else "N/A",
            "Duration (s)": float(seconds[-1]),
            "Covered area rate (m²/s)": coverage.geometry["swath"].area / float(seconds[-1]),
            "Area (m²)": area.area,
            **coverage.metrics,
        },
        geometry={
            "area": area,
            "path": path,
            "sweeps": survey,
            "transits": transit,
            **coverage.geometry,
        },
        metadata={
            **coverage.metadata,
            "coverage": "Survey passes clipped to the target. Transit is excluded.",
            "repeated_coverage": "Area swept by two or more passes, counted once.",
            "percentage_bases": "Target area for coverage. Full route length for survey distance.",
        },
    )


def _outside_segments(area: Polygon, route: pd.DataFrame) -> tuple[pd.DataFrame, MultiLineString]:
    """Measure legs separately so retracing an excursion counts both directions."""
    xy = route[["x", "y"]].to_numpy(float)
    starts = np.flatnonzero(np.any(xy[:-1] != xy[1:], axis=1))
    legs = shapely.linestrings(np.stack((xy[starts], xy[starts + 1]), axis=1))
    outside = np.asarray(shapely.difference(legs, navigable_area(area)))
    lengths = np.asarray(shapely.length(outside))
    mask = lengths > 0
    indices = starts[mask]
    times = route["timestamp"]
    events = pd.DataFrame(
        {
            "track_id": route["track_id"].iloc[indices].array,
            "start_timestamp": times.iloc[indices].array,
            "end_timestamp": times.iloc[indices + 1].array,
            "outside_m": lengths[mask],
        }
    )
    if "pass_id" in route:
        events["pass_id"] = route["pass_id"].iloc[indices + 1].array
    return events, MultiLineString(shapely.get_parts(outside[mask]).tolist())


def _comparison_area(plan: AlgorithmResult) -> Polygon:
    area = plan.geometry.get("area")
    if (
        not isinstance(area, Polygon)
        or not {"sweeps", "swath", "uncovered"} <= plan.geometry.keys()
        or "swath_width_m" not in plan.metadata
    ):
        raise ValueError("Comparison requires a completed polygon coverage plan.")
    return area


def compare_coverage(plan: AlgorithmResult, recording: pd.DataFrame) -> AlgorithmResult:
    """Compare full footprints in the same XY frame, independent of the two clocks."""
    area = _comparison_area(plan)
    radius = plan.metadata.get("working_radius_m")
    actual = evaluate_coverage_route(
        area,
        recording,
        swath_width=plan.metadata["swath_width_m"] if radius is None else None,
        working_radius=radius,
    )
    actual.events, outside = _outside_segments(area, recording)
    actual.geometry["outside"] = outside
    actual.metrics["Outside target (m)"] = outside.length
    return compare_footprints(plan, actual)


def compare_footprints(plan: AlgorithmResult, actual: AlgorithmResult) -> AlgorithmResult:
    """Reuse a measured recording when switching plans for the same site and tool."""
    area = _comparison_area(plan)
    measured_area = _comparison_area(actual)
    if (area is not measured_area and not area.equals(measured_area)) or any(
        plan.metadata.get(key) != actual.metadata.get(key)
        for key in ("swath_width_m", "working_radius_m")
    ):
        raise ValueError("Both routes must use the same target area and working footprint.")
    actual = replace(
        actual,
        geometry=actual.geometry.copy(),
        metrics=actual.metrics.copy(),
        metadata=actual.metadata.copy(),
    )
    planned, recorded = plan.geometry["swath"], actual.geometry["swath"]
    actual.geometry.update(
        planned_sweeps=plan.geometry["sweeps"],
        both=_area_only(planned.intersection(recorded), area),
        missed=_area_only(planned.difference(recorded), area),
        added=_area_only(recorded.difference(planned), area),
        neither=_area_only(plan.geometry["uncovered"].difference(recorded), area),
    )
    actual.metadata.pop("clearance_met", None)
    if clearance := plan.metadata.get("clearance_m"):
        measured = float(actual.metrics["Minimum clearance (m)"])
        actual.metadata["clearance_met"] = measured + coordinate_tolerance(area) >= clearance
    actual.metrics.update(
        {
            "Plan only (m²)": actual.geometry["missed"].area,
            "Recorded only (m²)": actual.geometry["added"].area,
        }
    )
    return actual
