"""Order independent survey passes and connect them without crossing excluded areas."""

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import shapely
from scipy.spatial.distance import cdist
from shapely.geometry import LineString, Polygon

from algorithms.coverage_evaluation import coordinate_tolerance, navigable_area

type XY = tuple[float, float]
type Pass = tuple[XY, ...]

# Limit quadratic search storage and work independently of the lane count.
SEARCH_LIMIT = 256
_MOVES_PER_START = 64
_GROUP_LIMIT = 16


class _TransitRouter:
    """Shortest in-polygon turns, reusing vertex visibility within one plan."""

    def __init__(self, area: Polygon):
        self.tolerance = coordinate_tolerance(area)
        self.navigable = navigable_area(area)
        shapely.prepare(self.navigable)
        self.vertices = [
            (x, y) for ring in (area.exterior, *area.interiors) for x, y in ring.coords[:-1]
        ]
        self.edges: dict[XY, list[tuple[int, float]]] = {}
        self.paths: dict[tuple[XY, XY], list[XY]] = {}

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
        # The row, greedy and refined routes often use the same connection.
        if (start, end) in self.paths:
            return self.paths[start, end]
        path = self._shortest(start, end)
        if len(self.paths) < 4 * SEARCH_LIMIT:
            self.paths[start, end] = path
        return path

    def _shortest(self, start: XY, end: XY) -> list[XY]:
        # Two layouts or a contour can refer to the same endpoint after
        # independent rotations. Such a link need not advance the clock.
        if math.dist(start, end) <= self.tolerance:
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
    entries: list[int]
    transit_m: float = 0.0
    last_pass_end: int = 0

    @property
    def order(self) -> list[int]:
        return [entry // 2 for entry in self.entries]

    def travel(self, path: list[XY]) -> None:
        self.points.extend(path[1:])
        self.pass_ids.extend([""] * (len(path) - 1))
        self.transit_m += _length(path)

    def survey(self, entry: int, path: Pass) -> None:
        self.entries.append(entry)
        self.points.extend(path[1:])
        self.pass_ids.extend([str(len(self.entries))] * (len(path) - 1))
        self.last_pass_end = len(self.points) - 1


def _length(path: list[XY]) -> float:
    return math.fsum(math.dist(a, b) for a, b in pairwise(path))


def _nearest(router: _TransitRouter, start: XY, endpoints: np.ndarray) -> tuple[list[XY], int]:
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
    endpoints[[chosen, chosen ^ 1]] = math.inf
    return connection, chosen


def _assemble(
    router: _TransitRouter,
    passes: Sequence[Pass],
    entries: Sequence[int] | None,
    closed: bool,
    departure: XY | None,
) -> _Route:
    """Entry 2*i starts pass i forwards, 2*i+1 backwards. None chooses the nearest end."""
    route = _Route([departure or passes[0][0]], [""], [])
    if departure is None:
        route.survey(0, passes[0])
    endpoints = None
    if entries is None:
        endpoints = np.array([(p[0], p[-1]) for p in passes], dtype=float).reshape(-1, 2)
        if departure is None:
            endpoints[:2] = math.inf
    for i in range(len(route.entries), len(passes)):
        if entries is None:
            assert endpoints is not None
            link, entry = _nearest(router, route.points[-1], endpoints)
        else:
            entry = entries[i]
            start = passes[entry // 2][-1 if entry % 2 else 0]
            link = router.connect(route.points[-1], start)
        route.travel(link)
        path = passes[entry // 2]
        route.survey(entry, path[::-1] if entry % 2 else path)
    if closed:
        route.travel(router.connect(route.points[-1], route.points[0]))
        route.points[-1] = route.points[0]
    return route


def _best_move(order: np.ndarray, distances: np.ndarray, closed: bool) -> np.ndarray:
    """Reverse a block or move one pass. Only the links at the cuts change."""
    # Link k runs from the exit of pass k to the next entry. A free finish
    # uses the last (zero) column. No move can change the first pass.
    exits = order ^ 1
    following = np.r_[order[1:], 0 if closed else len(distances) - 1]
    links = distances[exits, following]
    i, j = np.triu_indices(len(order), 1)
    savings = (
        links[i] + links[j] - distances[exits[i], exits[j]] - distances[following[i], following[j]]
    )
    best = int(savings.argmax())
    gain = savings[best]
    lo, hi = int(i[best]) + 1, int(j[best]) + 1
    candidate = order.copy()
    candidate[lo:hi] = order[lo:hi][::-1] ^ 1

    # Removing a pass joins its two neighbours. Insert it in any other
    # link, considering both directions even on open routes.
    removed = links[:-1] + links[1:] - distances[exits[:-1], following[1:]]
    for flip in (0, 1):
        entry = order[1:, None] ^ flip
        savings = (
            removed[:, None] + links - distances[exits, entry] - distances[entry ^ 1, following]
        )
        np.fill_diagonal(savings, -math.inf)
        np.fill_diagonal(savings[:, 1:], -math.inf)
        row, after = divmod(int(savings.argmax()), len(order))
        if savings[row, after] > gain:
            gain = savings[row, after]
            candidate = np.insert(
                np.delete(order, row + 1), after + int(after < row), entry[row, 0]
            )
    return candidate


def _refine(
    router: _TransitRouter,
    passes: Sequence[Pass],
    route: _Route,
    closed: bool,
    tolerance: float,
    departure: XY | None,
) -> _Route:
    """Bound the local search. Resolve obstacle detours only on promising moves."""
    points = [v for p in passes for v in (p[0], p[-1])]
    seed = np.array(route.entries)
    if departure is not None:
        # Anchor a replaced first lane at its original start. The zero-length
        # anchor participates in the cost only and never becomes a pass.
        points[:0] = [departure, departure]
        seed = np.r_[0, seed + 2]
    distances = np.zeros((len(points) + 1, len(points) + 1))
    distances[:-1, :-1] = cdist(points, points)
    known: set[tuple[int, int]] = set()
    finish = 0 if closed else len(points)

    def measure(order: np.ndarray, *, exact: bool) -> float:
        exits = order ^ 1
        following = np.r_[order[1:], finish]
        if exact:
            for i, j in zip(exits.tolist(), following.tolist(), strict=True):
                if j == len(points) or (i, j) in known:
                    continue
                distances[i, j] = distances[j, i] = _length(router.connect(points[i], points[j]))
                known.update(((i, j), (j, i)))
        return float(distances[exits, following].sum())

    best, shortest = seed, route.transit_m
    # Reversing the tail gives the other end of the tour a chance to connect
    # to the fixed first pass, without changing any internal transition cost.
    starts = [seed, np.r_[seed[0], seed[:0:-1] ^ 1]]
    if len(passes) <= _GROUP_LIMIT:
        # Group fragments in the same wing, starting on the side where the
        # first row ends. On larger sites this adds many costly detour queries.
        tail = seed[1:]
        x = np.asarray(points)[:, 0]
        grouped = tail[np.argsort(-(x[tail] + x[tail ^ 1]), stable=True)]
        if not np.array_equal(grouped, tail):
            starts.append(np.r_[seed[0], grouped])
    for order in starts:
        length = measure(order, exact=True)
        for _ in range(_MOVES_PER_START):
            candidate = _best_move(order, distances, closed)
            if measure(candidate, exact=False) + tolerance >= length:
                break
            cost = measure(candidate, exact=True)
            if cost + tolerance < length:
                order, length = candidate, cost
        if length + tolerance < shortest:
            best, shortest = order, length
    if best is seed:
        return route
    entries = best if departure is None else best[1:] - 2
    improved = _assemble(router, passes, entries.tolist(), closed, departure)
    return improved if improved.transit_m + tolerance < route.transit_m else route


def route_passes(
    area: Polygon,
    passes: Sequence[Pass],
    *,
    return_to_start: bool,
    reduce_transit: bool,
    departure: XY | None = None,
) -> tuple[_Route, dict | None]:
    """Keep the best of row order, nearest end and local search, including the return."""
    router = _TransitRouter(area)
    tolerance = router.tolerance
    if departure is not None and math.dist(departure, passes[0][0]) <= tolerance:
        departure = None
    baseline = _assemble(router, passes, range(0, 2 * len(passes), 2), return_to_start, departure)
    if not reduce_transit:
        return baseline, None
    nearby = _assemble(router, passes, None, return_to_start, departure)
    seed = nearby if nearby.transit_m + tolerance < baseline.transit_m else baseline
    # Keep dense surveys on the streaming route builders, without quadratic storage.
    selected = "Row order" if seed is baseline else "Nearest pass"
    comparison = {
        "row_order_m": baseline.transit_m,
        "nearest_pass_m": nearby.transit_m,
        "selected": selected,
    }
    if 2 <= len(passes) <= SEARCH_LIMIT:
        best = _refine(router, passes, seed, return_to_start, tolerance, departure)
        comparison["local_search_m"] = best.transit_m
        if best is not seed:
            comparison["selected"] = "Local search"
        return best, comparison
    return seed, comparison
