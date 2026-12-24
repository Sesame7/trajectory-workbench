"""Clipped parallel survey passes and their coverage footprint."""

import heapq
import math

import numpy as np
import pandas as pd
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry
from shapely.ops import linemerge

from algorithms.coverage_evaluation import (
    coordinate_tolerance,
    evaluate_coverage,
    evaluate_coverage_route,
    navigable_area,
    validate_area,
    working_width,
)
from core.result import AlgorithmResult

__all__ = [
    "disc_centre_area",
    "evaluate_coverage",
    "optimize_sweep_angle",
    "plan_lawn_mower_coverage",
]

type XY = tuple[float, float]


def _line_parts(geometry: BaseGeometry) -> list[LineString]:
    if isinstance(geometry, LineString):
        return [geometry] if geometry.length > 0 else []
    if isinstance(geometry, BaseMultipartGeometry):
        return [line for part in geometry.geoms for line in _line_parts(part)]
    return []


class _TransitRouter:
    """Shortest in-polygon turns, reusing vertex visibility within one plan."""

    def __init__(self, area: Polygon):
        self.navigable = navigable_area(area)
        shapely.prepare(self.navigable)
        self.vertices = [
            (x, y) for ring in (area.exterior, *area.interiors) for x, y in ring.coords[:-1]
        ]
        self.edges: dict[XY, list[tuple[int, float]]] = {}

    def _visible_vertices(self, point: XY) -> list[tuple[int, float]]:
        lines = shapely.linestrings([[point, vertex] for vertex in self.vertices])
        visible = shapely.covers(self.navigable, lines)
        # Indices 0 and 1 are reserved for the endpoints of the current turn.
        return [
            (i + 2, math.dist(point, self.vertices[i]))
            for i in np.flatnonzero(visible).tolist()
            if point != self.vertices[i]
        ]

    def connect(self, start: XY, end: XY) -> list[XY]:
        if start == end:
            return [start]
        if self.navigable.covers(LineString([start, end])):
            return [start, end]

        # Dijkstra on the visibility graph. Only visit vertices needed by a blocked turn.
        nodes = [start, end, *self.vertices]
        distances = [math.inf] * len(nodes)
        distances[0] = 0.0
        previous: dict[int, int] = {}
        queue = [(0.0, 0)]
        while queue:
            distance, current = heapq.heappop(queue)
            if distance > distances[current]:
                continue
            if current == 1:
                route = [1]
                while route[-1] != 0:
                    route.append(previous[route[-1]])
                return [nodes[i] for i in reversed(route)]
            point = nodes[current]
            if current == 0:
                neighbors = self._visible_vertices(start)
            elif self.navigable.covers(LineString([point, end])):
                neighbors = [(1, math.dist(point, end))]
            else:
                if point not in self.edges:
                    self.edges[point] = self._visible_vertices(point)
                neighbors = self.edges[point]
            for neighbor, weight in neighbors:
                candidate = distance + weight
                if candidate < distances[neighbor]:
                    distances[neighbor] = candidate
                    previous[neighbor] = current
                    heapq.heappush(queue, (candidate, neighbor))
        raise ValueError("Could not connect survey passes within the polygon.")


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


def disc_centre_area(area: Polygon, radius: float) -> Polygon:
    """Conservative centre limits with straight edges around re-entrant corners."""
    validate_area(area)
    working_width(None, radius)
    # Mitred corners avoid chords cutting into the required radius around holes.
    inset = area.buffer(-radius, join_style="mitre")
    if inset.is_empty:
        raise ValueError("No room for the disc centre. Reduce the working radius.")
    if not isinstance(inset, Polygon):
        raise ValueError(
            "The disc cannot pass between disconnected regions. Reduce the working radius."
        )
    return inset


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


def _validate_planning(
    area: Polygon,
    spacing: float,
    swath_width: float | None,
    working_radius: float | None,
    angle_degrees: float,
    speed: float,
    keep_disc_inside: bool,
    return_to_start: bool,
) -> float | None:
    validate_area(area)
    for name, value in (("spacing", spacing), ("speed", speed)):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if isinstance(angle_degrees, bool) or not math.isfinite(angle_degrees):
        raise ValueError("angle_degrees must be finite.")
    if not isinstance(keep_disc_inside, bool) or not isinstance(return_to_start, bool):
        raise ValueError("keep_disc_inside and return_to_start must be booleans.")
    if swath_width is None and working_radius is None:
        return spacing
    working_width(swath_width, working_radius)
    return swath_width


def plan_lawn_mower_coverage(
    area: Polygon,
    *,
    spacing: float = 10.0,
    swath_width: float | None = None,
    working_radius: float | None = None,
    keep_disc_inside: bool = True,
    return_to_start: bool = False,
    angle_degrees: float = 0.0,
    speed: float = 5.0,
) -> AlgorithmResult:
    """Plan alternating survey lanes, optionally returning along a transit route.

    Strip width defaults to spacing. A contained disc instead uses spacing as
    an upper bound and restricts all travel to the inset polygon.
    """
    swath_width = _validate_planning(
        area,
        spacing,
        swath_width,
        working_radius,
        angle_degrees,
        speed,
        keep_disc_inside,
        return_to_start,
    )
    clearance = working_radius if keep_disc_inside else None
    domain = disc_centre_area(area, clearance) if clearance is not None else area
    centroid = area.centroid
    origin = (centroid.x, centroid.y)
    angle = angle_degrees % 180
    rotated = affinity.rotate(domain, -angle, origin=origin)
    xmin, _, xmax, _ = rotated.bounds
    first_y, pitch, rows = _lane_grid(rotated, spacing, clearance is not None)
    rotated = _align_lane_edges(rotated, first_y, pitch)
    router = _TransitRouter(rotated)
    margin = max(xmax - xmin, 1.0)
    pass_ids: list[str] = []
    pass_count = 0
    route: list[XY] = []
    lane_positions = []
    for row in range(rows):
        y = first_y + row * pitch
        scan = LineString([(xmin - margin, y), (xmax + margin, y)])
        parts = _line_parts(rotated.intersection(scan))
        # A lane coincident with an obstacle edge may be split at its vertices.
        # Boundary travel is permitted, so merge touching collinear pieces.
        if len(parts) > 1:
            parts = _line_parts(linemerge(MultiLineString(parts)))
        reverse = bool(row % 2)
        segments = sorted(parts, key=lambda part: part.bounds[0], reverse=reverse)
        for segment in segments:
            left, _, right, _ = segment.bounds
            start, end = ((right, y), (left, y)) if reverse else ((left, y), (right, y))
            if route:
                connection = router.connect(route[-1], start)
                route.extend(connection[1:])
                pass_ids.extend([""] * (len(connection) - 1))
            else:
                route.append(start)
                pass_ids.append("")
            pass_count += 1
            route.append(end)
            pass_ids.append(str(pass_count))
        if segments:
            lane_positions.append(y)
    if not route:
        raise ValueError("No survey passes intersect the area at this spacing and angle.")
    last_pass_end = len(route) - 1
    if return_to_start:
        connection = router.connect(route[-1], route[0])
        route.extend(connection[1:])
        pass_ids.extend([""] * (len(connection) - 1))
    path = affinity.rotate(LineString(route), angle, origin=origin)
    xy = np.asarray(path.coords)
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    tracks = pd.DataFrame(
        {
            "track_id": "coverage-route",
            "timestamp": distances / speed,
            "x": xy[:, 0],
            "y": xy[:, 1],
            "pass_id": pass_ids,
        }
    )
    plan = evaluate_coverage_route(
        area, tracks, swath_width=swath_width, working_radius=working_radius
    )
    if clearance is not None:
        measured = float(plan.metrics["Minimum clearance (m)"])
        if measured + coordinate_tolerance(area) < clearance:
            raise ValueError("Route comes too close to a boundary. Try another sweep angle.")
    if return_to_start and last_pass_end < len(route) - 1:
        plan.geometry["return_path"] = LineString(xy[last_pass_end:])
    plan.metadata.update(
        lane_positions_m=lane_positions,
        spacing_m=pitch,
        requested_spacing_m=spacing,
        clearance_m=clearance or 0.0,
        return_to_start=return_to_start,
        angle_degrees=angle,
        speed_m_s=speed,
        assumptions="Constant speed. Instant heading changes. No turn radius.",
    )
    return plan


def _candidate_angles(area: Polygon, requested: float) -> list[float]:
    """Include the user's direction and both axes of the minimum-area rectangle."""
    # Work near the origin to retain the orientation of small projected sites.
    xmin, ymin, _, _ = area.bounds
    rectangle = affinity.translate(area, -xmin, -ymin).minimum_rotated_rectangle
    assert isinstance(rectangle, Polygon)
    (x0, y0), (x1, y1) = rectangle.exterior.coords[:2]
    axis = round(math.degrees(math.atan2(y1 - y0, x1 - x0)) % 90, 10) % 90
    return sorted({*range(0, 180, 15), requested % 180, axis, axis + 90})


def optimize_sweep_angle(
    area: Polygon,
    *,
    spacing: float = 10.0,
    swath_width: float | None = None,
    working_radius: float | None = None,
    keep_disc_inside: bool = True,
    return_to_start: bool = False,
    angle_degrees: float = 0.0,
    speed: float = 5.0,
    minimum_coverage: float = 98.0,
) -> AlgorithmResult:
    """Select a short route subject to a target coverage percentage.

    Evaluate a bounded set of directions with the same planner. If none reaches
    the target, minimise the shortfall first. Never tune against a recording.
    """
    swath_width = _validate_planning(
        area,
        spacing,
        swath_width,
        working_radius,
        angle_degrees,
        speed,
        keep_disc_inside,
        return_to_start,
    )
    if isinstance(minimum_coverage, bool) or not 0 <= minimum_coverage <= 100:
        raise ValueError("Minimum coverage must be between 0 and 100 percent.")

    best = None
    best_rank = None
    candidates, skipped = [], []
    for angle in _candidate_angles(area, angle_degrees):
        try:
            plan = plan_lawn_mower_coverage(
                area,
                spacing=spacing,
                swath_width=swath_width,
                working_radius=working_radius,
                keep_disc_inside=keep_disc_inside,
                return_to_start=return_to_start,
                angle_degrees=angle,
                speed=speed,
            )
        except ValueError as exc:
            # The lane limit and clipping depend on the direction.
            skipped.append({"Angle (°)": angle, "Reason": str(exc)})
            continue
        metrics = plan.metrics
        coverage = float(metrics["Swath coverage (%)"])
        length = float(metrics["Path length (m)"])
        transit = float(metrics["Transit length (m)"])
        shortfall = max(0.0, minimum_coverage - coverage)
        # Ignore machine noise when resolving symmetric or exactly aligned cases.
        rank = (
            round(shortfall, 9),
            round(length, 9),
            round(transit, 9),
            -round(coverage, 9),
            angle,
        )
        if best_rank is None or rank < best_rank:
            best, best_rank = plan, rank
        candidates.append(
            {
                "Angle (°)": angle,
                "Coverage (%)": coverage,
                "Path (m)": length,
                "Transit (m)": transit,
                "Passes": metrics["Survey passes"],
                "Duration (s)": metrics["Duration (s)"],
                "Meets target": rank[0] == 0,
            }
        )
    if best is None or best_rank is None:
        raise ValueError(f"No candidate route could be planned. {skipped[0]['Reason']}")
    best.metadata["angle_search"] = {
        "requested_angle": angle_degrees % 180,
        "minimum_coverage": minimum_coverage,
        "met_target": best_rank[0] == 0,
        "candidates": candidates,
        "skipped": skipped,
    }
    return best
