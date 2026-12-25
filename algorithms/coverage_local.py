"""Try alternate sweeps at inward corners without partitioning transit space."""

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box

from algorithms.coverage_evaluation import coordinate_tolerance, navigable_area
from algorithms.coverage_lanes import LaneGrid, parallel_lanes
from algorithms.coverage_routing import Pass


@dataclass
class LocalSweep:
    """One pocket in the base grid frame. Its boundary never limits transit."""

    replaced: tuple[int, ...]
    passes: list[Pass]
    angle: float
    pitch: float
    cell: Polygon
    seam: MultiLineString

    @property
    def saved(self) -> int:
        return len(self.replaced) - len(self.passes)


def _cuts(domain: Polygon) -> list[float]:
    """Only split at reflex vertices, including corners of holes."""
    levels: list[float] = []
    for i, ring in enumerate((domain.exterior, *domain.interiors)):
        xy = np.asarray(ring.coords)[:-1]
        prev = xy - np.roll(xy, 1, axis=0)
        nxt = np.roll(xy, -1, axis=0) - xy
        turns = prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0]
        if ring.is_ccw != (i == 0):
            turns = -turns
        levels.extend(xy[turns < 0, 1].tolist())
    levels.sort()
    tol = coordinate_tolerance(domain)
    levels = [v for i, v in enumerate(levels) if i == 0 or v > levels[i - 1] + tol]
    if len(levels) > 16:
        return [levels[i] for i in np.linspace(0, len(levels) - 1, 16, dtype=int)]
    return levels


def _directions(cell: Polygon) -> list[float]:
    xmin, ymin, _, _ = cell.bounds
    rectangle = affinity.translate(cell, -xmin, -ymin).minimum_rotated_rectangle
    assert isinstance(rectangle, Polygon)
    a, b = max(pairwise(rectangle.exterior.coords), key=lambda p: math.dist(*p))
    along = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180
    return [90, along] if 5 < along < 175 and abs(along - 90) > 5 else [90]


def _alternative(
    cell: Polygon,
    seam: MultiLineString,
    angle: float,
    spacing: float,
    count: int,
    inset: bool,
    trim: float,
) -> tuple[list[Pass], float] | None:
    origin = (0.0, 0.0) if angle == 90 else cell.bounds[:2]
    rotated = affinity.rotate(cell, -angle, origin=origin)
    # A connected cell needs at least this many rows, before clipping around holes.
    if rotated.bounds[3] - rotated.bounds[1] > count * spacing:
        return None
    local = parallel_lanes(rotated, spacing, inset=inset)
    if len(local.passes) >= count:
        return None
    lanes = affinity.rotate(MultiLineString(local.passes), angle, origin=origin)
    result = []
    for line in lanes.geoms:
        pts = list(line.coords)
        if trim and angle == 90 and line.length > trim:
            for i, (x, y) in enumerate(pts):
                if seam.contains(Point(x, y)):
                    sign = math.copysign(1, pts[1 - i][1] - y)
                    pts[i] = (x, y + sign * trim)
        result.append(tuple(pts))
    return result, local.pitch


def local_layouts(
    grid: LaneGrid, spacing: float, inset: bool, strip_width: float | None
) -> list[list[LocalSweep]]:
    """Replace whole runs on one side of a cut, retaining lanes on the seam."""
    domain = grid.domain
    xmin, ymin, xmax, ymax = domain.bounds
    xs, ys = np.asarray(grid.passes).mean(axis=1).T
    tol = coordinate_tolerance(domain)
    allowed = navigable_area(domain)
    found: list[LocalSweep] = []
    for cut in _cuts(domain):
        line = LineString([(xmin, cut), (xmax, cut)])
        for lo, hi in [(ymin, cut), (cut, ymax)]:
            if hi - lo < spacing:
                continue
            # A square cap reaches half a width past the endpoint. Leave enough
            # overhang to meet the last retained row even on an off-grid cut.
            trim = 0.0
            if strip_width:
                other = ys[ys <= cut + tol] if lo == cut else ys[ys >= cut - tol]
                if other.size:
                    gap = float(np.min(np.abs(other - cut)))
                    trim = max(0.0, min(strip_width / 2, strip_width - gap))
            section = domain.intersection(box(xmin, lo, xmax, hi))
            for cell in shapely.get_parts(section):
                if not isinstance(cell, Polygon) or cell.area < spacing**2:
                    continue
                inside = shapely.intersects_xy(cell, xs, ys) & (np.abs(ys - cut) > tol)
                ids = tuple(np.flatnonzero(inside).tolist())
                if len(ids) < 2 or len(ids) == len(grid.passes):
                    continue
                shared = cell.intersection(line).difference(domain.boundary)
                segments = [
                    part
                    for part in shapely.get_parts(shared)
                    if isinstance(part, LineString) and part.length > tol
                ]
                if not segments:
                    continue
                seam = MultiLineString(segments)
                for angle in _directions(cell):
                    alternative = _alternative(cell, seam, angle, spacing, len(ids), inset, trim)
                    if alternative is None:
                        continue
                    passes, pitch = alternative
                    if not allowed.covers(MultiLineString(passes)):
                        continue
                    found.append(LocalSweep(ids, passes, angle, pitch, cell, seam))
    # Try high-yield pockets separately and as one non-overlapping layout.
    # A pass count is a cheap proposal filter. The caller scores complete routes.
    found.sort(key=lambda x: (-x.saved, x.seam.length, x.cell.bounds, x.angle))
    combined: list[LocalSweep] = []
    for item in found:
        if all(item.cell.relate_pattern(c.cell, "F********") for c in combined):
            combined.append(item)
    layouts = [[item] for item in found[:4]]
    if len(combined) > 1:
        layouts.insert(0, combined)
    return layouts[:4]
