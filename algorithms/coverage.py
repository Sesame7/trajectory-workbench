"""Clipped parallel survey passes, connected by in-polygon transit segments."""

import heapq
import math

import numpy as np
import pandas as pd
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry
from shapely.ops import linemerge, unary_union

from core.result import AlgorithmResult


def _line_parts(geometry: BaseGeometry) -> list[LineString]:
    if isinstance(geometry, LineString):
        return [geometry] if geometry.length > 0 else []
    if isinstance(geometry, BaseMultipartGeometry):
        return [line for part in geometry.geoms for line in _line_parts(part)]
    return []


def _connector(
    start: tuple[float, float], end: tuple[float, float], area: Polygon
) -> list[tuple[float, float]]:
    """Shortest visible-vertex route when a direct turn would leave the polygon.

    Boundary travel is allowed for this point-vehicle demo, including obstacle
    boundaries. There is no vehicle footprint, turn radius, or obstacle clearance.
    """
    if start == end:
        return [start]
    # Intersection/rotation can put a boundary endpoint a few ulps outside its
    # source edge. Use a scale-aware numerical tolerance, not vehicle clearance.
    tolerance = 64 * np.finfo(float).eps * max(1.0, *map(abs, area.bounds))
    navigable = area.buffer(tolerance, join_style="mitre")
    direct = LineString([start, end])
    if navigable.covers(direct):
        return [start, end]
    vertices = [(point[0], point[1]) for point in area.exterior.coords[:-1]]
    for ring in area.interiors:
        vertices.extend((point[0], point[1]) for point in ring.coords[:-1])
    nodes = [start, end, *vertices]
    graph: list[list[tuple[int, float]]] = [[] for _ in nodes]
    # Only construct this tiny visibility graph for a blocked connection.
    for i, a in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            if a == b or navigable.covers(LineString([a, b])):
                length = math.dist(a, b)
                graph[i].append((j, length))
                graph[j].append((i, length))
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
        for neighbor, weight in graph[current]:
            candidate = distance + weight
            if candidate < distances[neighbor]:
                distances[neighbor] = candidate
                previous[neighbor] = current
                heapq.heappush(queue, (candidate, neighbor))
    raise ValueError("Could not connect survey passes within the polygon.")


def plan_lawn_mower_coverage(
    area: Polygon, *, spacing: float = 10.0, angle_degrees: float = 0.0, speed: float = 5.0
) -> AlgorithmResult:
    """Plan a continuous route in one valid Polygon, including concavities/holes.

    Lane centres are spaced by `spacing` and centered across the rotated bounds.
    Sweep swaths have width `spacing`; the reported swath area excludes transit.
    Thin protrusions can remain uncovered, so this demo reports actual coverage.
    """
    if not isinstance(area, Polygon) or area.is_empty or not area.is_valid or area.area <= 0:
        raise ValueError("area must be one non-empty, valid Polygon with positive area.")
    if not np.isfinite(np.asarray(area.bounds)).all():
        raise ValueError("Polygon coordinates must be finite.")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be finite and positive.")
    if not np.isfinite(angle_degrees):
        raise ValueError("angle_degrees must be finite.")
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be finite and positive.")
    centroid = area.centroid
    origin = (centroid.x, centroid.y)
    angle = angle_degrees % 180
    rotated = affinity.rotate(area, -angle, origin=origin)
    xmin, ymin, xmax, ymax = rotated.bounds
    rows = max(1, math.ceil((ymax - ymin) / spacing))
    if rows > 2000:
        raise ValueError("Spacing creates over 2,000 lanes; increase it for this demonstration.")
    first_y = (ymin + ymax - (rows - 1) * spacing) / 2
    margin = max(xmax - xmin, 1.0)
    sweeps: list[LineString] = []
    route: list[tuple[float, float]] = []
    transits: list[LineString] = []
    lane_positions = []
    for row in range(rows):
        y = first_y + row * spacing
        scan = LineString([(xmin - margin, y), (xmax + margin, y)])
        parts = _line_parts(rotated.intersection(scan))
        # A lane coincident with an obstacle edge may be split at its vertices.
        # Boundary travel is permitted, so merge touching collinear pieces.
        if len(parts) > 1:
            parts = _line_parts(linemerge(MultiLineString(parts)))
        segments = sorted(parts, key=lambda part: part.bounds[0])
        if row % 2:
            segments.reverse()
        for segment in segments:
            coordinates = sorted(
                ((point[0], point[1]) for point in segment.coords),
                key=lambda point: point[0],
                reverse=bool(row % 2),
            )
            start, end = coordinates[0], coordinates[-1]
            if route:
                connection = _connector(route[-1], start, rotated)
                route.extend(connection[1:])
                if len(connection) > 1:
                    transits.append(LineString(connection))
            else:
                route.append(start)
            route.append(end)
            sweeps.append(LineString([start, end]))
        if segments:
            lane_positions.append(y)
    if not sweeps:
        raise ValueError("No survey passes intersect the area at this spacing and angle.")
    path = affinity.rotate(LineString(route), angle, origin=origin)
    survey = affinity.rotate(MultiLineString(sweeps), angle, origin=origin)
    transit = affinity.rotate(MultiLineString(transits), angle, origin=origin)
    swath = unary_union([line.buffer(spacing / 2, cap_style="square") for line in survey.geoms])
    covered = swath.intersection(area)
    xy = np.asarray(path.coords)
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    tracks = pd.DataFrame(
        {"track_id": "coverage-route", "timestamp": distances / speed, "x": xy[:, 0], "y": xy[:, 1]}
    )
    return AlgorithmResult(
        tracks=tracks,
        metrics={
            "Survey passes": len(sweeps),
            "Path length (m)": path.length,
            "Survey length (m)": survey.length,
            "Transit length (m)": transit.length,
            "Area (m²)": area.area,
            "Swath coverage (%)": 100 * covered.area / area.area,
            "Duration (s)": path.length / speed,
        },
        geometry={
            "area": area,
            "path": path,
            "sweeps": survey,
            "transits": transit,
            "swath": covered,
        },
        metadata={
            "lane_positions_m": lane_positions,
            "spacing_m": spacing,
            "angle_degrees": angle,
            "speed_m_s": speed,
            "assumptions": "Point vehicle; boundary travel allowed; no turn radius or clearance.",
            "coverage": "Square-ended swaths of width spacing, clipped to area; excludes transit.",
        },
    )
