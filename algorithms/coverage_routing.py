"""Order independent survey passes and connect them without crossing excluded areas."""

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from algorithms.coverage_evaluation import coordinate_tolerance, navigable_area

type XY = tuple[float, float]
type Pass = tuple[XY, ...]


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


@dataclass
class _Route:
    points: list[XY]
    pass_ids: list[str]
    order: list[int]
    transit_m: float = 0.0
    last_pass_end: int = 0

    def travel(self, path: list[XY]) -> None:
        self.points.extend(path[1:])
        self.pass_ids.extend([""] * (len(path) - 1))
        self.transit_m += _length(path)

    def survey(self, index: int, path: Pass) -> None:
        self.order.append(index)
        self.points.extend(path[1:])
        self.pass_ids.extend([str(len(self.order))] * (len(path) - 1))
        self.last_pass_end = len(self.points) - 1


def _length(path: list[XY]) -> float:
    return math.fsum(math.dist(a, b) for a, b in pairwise(path))


def _nearest(
    router: _TransitRouter, start: XY, endpoints: np.ndarray
) -> tuple[list[XY], int, bool]:
    """Choose the nearest unvisited end by in-polygon travel, in scan order on ties."""
    bounds = np.hypot(endpoints[:, 0] - start[0], endpoints[:, 1] - start[1])
    index = int(bounds.argmin())
    chosen = index
    connection = router.connect(start, tuple(endpoints[index]))
    best = _length(connection)
    path = connection
    # Straight-line distance bounds the cost of any detour. Stop at the
    # first visible endpoint or when no remaining endpoint can improve it.
    while len(path) > 2:
        bounds[index] = math.inf
        index = int(bounds.argmin())
        if bounds[index] >= best:
            break
        path = router.connect(start, tuple(endpoints[index]))
        cost = _length(path)
        if cost < best:
            chosen, connection, best = index, path, cost
    segment, side = divmod(chosen, 2)
    endpoints[2 * segment : 2 * segment + 2] = math.inf
    return connection, segment, bool(side)


def _assemble(
    router: _TransitRouter, passes: Sequence[Pass], *, nearest: bool, closed: bool
) -> _Route:
    # Keep the first pass fixed for a like-for-like comparison.
    route = _Route([passes[0][0]], [""], [])
    route.survey(0, passes[0])
    endpoints = None
    if nearest:
        endpoints = np.array([(p[0], p[-1]) for p in passes], dtype=float).reshape(-1, 2)
        endpoints[:2] = math.inf
    for i in range(1, len(passes)):
        if endpoints is None:
            index, reverse = i, False
            link = router.connect(route.points[-1], passes[i][0])
        else:
            link, index, reverse = _nearest(router, route.points[-1], endpoints)
        route.travel(link)
        route.survey(index, passes[index][::-1] if reverse else passes[index])
    if closed:
        route.travel(router.connect(route.points[-1], route.points[0]))
    return route


def route_passes(
    area: Polygon, passes: Sequence[Pass], *, return_to_start: bool, reduce_transit: bool
) -> tuple[_Route, dict | None]:
    """Keep row order unless rearranging the same survey passes saves travel."""
    router = _TransitRouter(area)
    baseline = _assemble(router, passes, nearest=False, closed=return_to_start)
    if not reduce_transit:
        return baseline, None
    nearby = _assemble(router, passes, nearest=True, closed=return_to_start)
    shorter = nearby.transit_m + coordinate_tolerance(area) < baseline.transit_m
    return (nearby if shorter else baseline), {
        "row_order_m": baseline.transit_m,
        "nearest_pass_m": nearby.transit_m,
        "selected": "Nearest pass" if shorter else "Row order",
    }
