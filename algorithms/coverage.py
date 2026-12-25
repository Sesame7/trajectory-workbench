"""Plan polygon surveys, rank sweep angles and evaluate complete routes."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from shapely import affinity
from shapely.errors import GEOSException
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from algorithms.coverage_evaluation import (
    coordinate_tolerance,
    evaluate_coverage,
    evaluate_coverage_route,
    validate_area,
    working_width,
)
from algorithms.coverage_lanes import LaneGrid, boundary_passes, parallel_lanes
from algorithms.coverage_local import LocalSweep, local_layouts
from algorithms.coverage_routing import SEARCH_LIMIT, XY, route_passes
from core.result import AlgorithmResult

__all__ = [
    "compare_sweep_angles",
    "disc_centre_area",
    "evaluate_coverage",
    "optimize_sweep_angle",
    "plan_lawn_mower_coverage",
]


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


@dataclass
class _Survey:
    """Use the same centre limits, cost model and evaluation for every candidate."""

    area: Polygon
    spacing: float
    swath_width: float | None
    working_radius: float | None
    angle_degrees: float
    speed: float
    keep_disc_inside: bool
    return_to_start: bool
    reduce_transit: bool
    edge_passes: bool

    def __post_init__(self) -> None:
        validate_area(self.area)
        for name, value in (("spacing", self.spacing), ("speed", self.speed)):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if isinstance(self.angle_degrees, bool) or not math.isfinite(self.angle_degrees):
            raise ValueError("angle_degrees must be finite.")
        flags = (self.keep_disc_inside, self.return_to_start, self.reduce_transit, self.edge_passes)
        if not all(isinstance(flag, bool) for flag in flags):
            raise ValueError("Coverage options must be booleans.")
        if self.edge_passes and (self.working_radius is None or not self.keep_disc_inside):
            raise ValueError("Edge passes require a working disc kept inside the target.")
        if self.swath_width is None and self.working_radius is None:
            self.swath_width = self.spacing
        working_width(self.swath_width, self.working_radius)
        self.clearance = self.working_radius if self.keep_disc_inside else None
        self.domain = disc_centre_area(self.area, self.clearance) if self.clearance else self.area
        centroid = self.area.centroid
        self.origin = (centroid.x, centroid.y)

    def grid(self, angle: float) -> LaneGrid:
        rotated = affinity.rotate(self.domain, -angle, origin=self.origin)
        return parallel_lanes(rotated, self.spacing, inset=self.clearance is not None)

    def evaluate(
        self,
        angle: float,
        grid: LaneGrid,
        regions: tuple[LocalSweep, ...] = (),
        departure: XY | None = None,
    ) -> AlgorithmResult:
        replaced = {i for region in regions for i in region.replaced}
        base = [p for i, p in enumerate(grid.passes) if i not in replaced]
        passes = base + [p for region in regions for p in region.passes]
        lane_count = len(passes)
        if self.edge_passes:
            passes = passes + boundary_passes(grid.domain, passes)
        route, comparison = route_passes(
            grid.domain,
            passes,
            return_to_start=self.return_to_start,
            reduce_transit=self.reduce_transit,
            departure=departure,
        )
        path = affinity.rotate(LineString(route.points), angle, origin=self.origin)
        xy = np.asarray(path.coords)
        distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        tracks = pd.DataFrame(
            {
                "track_id": "coverage-route",
                "timestamp": distances / self.speed,
                "x": xy[:, 0],
                "y": xy[:, 1],
                "pass_id": route.pass_ids,
            }
        )
        plan = evaluate_coverage_route(
            self.area, tracks, swath_width=self.swath_width, working_radius=self.working_radius
        )
        if self.clearance is not None:
            measured = float(plan.metrics["Minimum clearance (m)"])
            if measured + coordinate_tolerance(self.area) < self.clearance:
                raise ValueError("Route comes too close to a boundary. Try another sweep angle.")
        if route.last_pass_end < len(route.points) - 1:
            plan.geometry["return_path"] = LineString(xy[route.last_pass_end :])
        if comparison is not None:
            plan.metadata["transit_comparison"] = comparison
        if self.edge_passes:
            plan.metadata["edge_pass_numbers"] = [
                n for n, index in enumerate(route.order, 1) if index >= lane_count
            ]
        if regions:
            seams = MultiLineString([line for region in regions for line in region.seam.geoms])
            plan.geometry["sweep_seams"] = affinity.rotate(seams, angle, origin=self.origin)
            plan.metadata["starts_in_transit"] = route.pass_ids[1] == ""
            plan.metadata["local_pass_numbers"] = [
                n for n, index in enumerate(route.order, 1) if len(base) <= index < lane_count
            ]
            plan.metadata["regions"] = [
                {
                    "angle_degrees": (angle + region.angle) % 180,
                    "spacing_m": region.pitch,
                    "replaced": len(region.replaced),
                    "passes": len(region.passes),
                }
                for region in regions
            ]
        plan.metadata.update(
            lane_positions_m=sorted({line[0][1] for line in base}),
            spacing_m=grid.pitch,
            requested_spacing_m=self.spacing,
            clearance_m=self.clearance or 0.0,
            return_to_start=self.return_to_start,
            angle_degrees=angle,
            speed_m_s=self.speed,
            assumptions="Constant speed. Instant heading changes. No turn radius.",
        )
        return plan


def plan_lawn_mower_coverage(
    area: Polygon,
    *,
    spacing: float = 10.0,
    swath_width: float | None = None,
    working_radius: float | None = None,
    keep_disc_inside: bool = True,
    return_to_start: bool = False,
    reduce_transit: bool = False,
    edge_passes: bool = False,
    angle_degrees: float = 0.0,
    speed: float = 5.0,
) -> AlgorithmResult:
    """Plan alternating survey lanes, optionally returning along a transit route.

    Strip width defaults to spacing. A contained disc instead uses spacing as
    an upper bound and restricts all travel to the inset polygon. Optional
    edge passes follow its contours. Reordering includes any return cost.
    """
    survey = _Survey(
        area,
        spacing,
        swath_width,
        working_radius,
        angle_degrees,
        speed,
        keep_disc_inside,
        return_to_start,
        reduce_transit,
        edge_passes,
    )
    angle = angle_degrees % 180
    grid = survey.grid(angle)
    return survey.evaluate(angle, grid)


def _candidate_angles(area: Polygon, requested: float) -> list[float]:
    """Include the user's direction and both axes of the minimum-area rectangle."""
    # Work near the origin to retain the orientation of small projected sites.
    xmin, ymin, _, _ = area.bounds
    rectangle = affinity.translate(area, -xmin, -ymin).minimum_rotated_rectangle
    assert isinstance(rectangle, Polygon)
    (x0, y0), (x1, y1) = rectangle.exterior.coords[:2]
    axis = round(math.degrees(math.atan2(y1 - y0, x1 - x0)) % 90, 10) % 90
    return sorted({*range(0, 180, 15), requested % 180, axis, axis + 90})


def _rank(plan: AlgorithmResult, minimum_coverage: float) -> tuple[float, ...]:
    metrics = plan.metrics
    coverage = float(metrics["Swath coverage (%)"])
    length = float(metrics["Path length (m)"])
    transit = float(metrics["Transit length (m)"])
    shortfall = max(0.0, minimum_coverage - coverage)
    # Rotating projected coordinates can add several nanometres to a route.
    # A numerical tie must not change the departure point for local sweeps.
    area = plan.geometry["area"]
    assert isinstance(area, Polygon)
    digits = min(9, -math.ceil(math.log10(coordinate_tolerance(area))))
    return (
        round(shortfall, 9),
        round(length, digits),
        round(transit, digits),
        -round(coverage, 9),
    )


def optimize_sweep_angle(
    area: Polygon,
    *,
    spacing: float = 10.0,
    swath_width: float | None = None,
    working_radius: float | None = None,
    keep_disc_inside: bool = True,
    return_to_start: bool = False,
    reduce_transit: bool = False,
    edge_passes: bool = False,
    angle_degrees: float = 0.0,
    speed: float = 5.0,
    minimum_coverage: float = 98.0,
    local_sweeps: bool = False,
) -> AlgorithmResult:
    """Select the shortest qualifying plan, or the one closest to the target."""
    best, _ = compare_sweep_angles(
        area,
        spacing=spacing,
        swath_width=swath_width,
        working_radius=working_radius,
        keep_disc_inside=keep_disc_inside,
        return_to_start=return_to_start,
        reduce_transit=reduce_transit,
        edge_passes=edge_passes,
        angle_degrees=angle_degrees,
        speed=speed,
        minimum_coverage=minimum_coverage,
        local_sweeps=local_sweeps,
    )
    return best


def compare_sweep_angles(
    area: Polygon,
    *,
    spacing: float = 10.0,
    swath_width: float | None = None,
    working_radius: float | None = None,
    keep_disc_inside: bool = True,
    return_to_start: bool = False,
    reduce_transit: bool = False,
    edge_passes: bool = False,
    angle_degrees: float = 0.0,
    speed: float = 5.0,
    minimum_coverage: float = 98.0,
    local_sweeps: bool = False,
) -> tuple[AlgorithmResult, AlgorithmResult | None]:
    """Return the winning plan and, when different, the best single-angle plan.

    Evaluate a bounded set of directions with the same planner. If none reaches
    the target, minimise the shortfall first. Optionally compare local sweeps
    with the same start as the best single direction.
    """
    survey = _Survey(
        area,
        spacing,
        swath_width,
        working_radius,
        angle_degrees,
        speed,
        keep_disc_inside,
        return_to_start,
        reduce_transit,
        edge_passes,
    )
    if not isinstance(local_sweeps, bool):
        raise ValueError("local_sweeps must be a boolean.")
    if isinstance(minimum_coverage, bool) or not 0 <= minimum_coverage <= 100:
        raise ValueError("Minimum coverage must be between 0 and 100 percent.")

    best_grid = None
    best = None
    best_rank = None
    candidates, skipped = [], []
    for angle in _candidate_angles(area, angle_degrees):
        try:
            grid = survey.grid(angle)
            plan = survey.evaluate(angle, grid)
        except ValueError as exc:
            # The lane limit and clipping depend on the direction.
            skipped.append({"Angle (°)": angle, "Reason": str(exc)})
            continue
        metrics = plan.metrics
        coverage = float(metrics["Swath coverage (%)"])
        length = float(metrics["Path length (m)"])
        transit = float(metrics["Transit length (m)"])
        rank = _rank(plan, minimum_coverage)
        if best_rank is None or rank < best_rank:
            best, best_rank, best_grid = plan, rank, grid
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
    if best is None or best_rank is None or best_grid is None:
        raise ValueError(f"No candidate route could be planned. {skipped[0]['Reason']}")
    global_angle = best.metadata["angle_degrees"]
    best.metadata["angle_search"] = {
        "global_angle": global_angle,
        "requested_angle": angle_degrees % 180,
        "minimum_coverage": minimum_coverage,
        "met_target": best_rank[0] == 0,
        "candidates": candidates,
        "skipped": skipped,
    }
    if local_sweeps:
        winner = _compare_local(survey, best, best_grid, minimum_coverage)
        if winner is not best:
            winner.metadata["angle_search"] = {
                **best.metadata["angle_search"],
                "met_target": _rank(winner, minimum_coverage)[0] == 0,
            }
            return winner, best
    return best, None


def _layout_row(plan: AlgorithmResult, meets_target: bool) -> dict:
    regions = plan.metadata.get("regions", [])
    angles = sorted({region["angle_degrees"] for region in regions})
    m = plan.metrics
    return {
        "Base (°)": plan.metadata["angle_degrees"],
        "Local": ", ".join(f"{angle:.4g}°" for angle in angles) or "—",
        "Regions": len(regions),
        "Passes": m["Survey passes"],
        "Coverage (%)": m["Swath coverage (%)"],
        "Repeat (%)": m["Repeated coverage (%)"],
        "Path (m)": m["Path length (m)"],
        "Transit (m)": m["Transit length (m)"],
        "Meets target": meets_target,
    }


def _compare_local(
    survey: _Survey, baseline: AlgorithmResult, grid: LaneGrid, target: float
) -> AlgorithmResult:
    """Test local sweeps from the best global direction and its perpendicular."""
    base_angle = baseline.metadata["angle_degrees"]
    start = Point(grid.passes[0][0])
    best = baseline
    best_rank = _rank(baseline, target)
    rows = [_layout_row(baseline, best_rank[0] == 0)]
    selected = 0
    skipped = []
    for angle in (base_angle, (base_angle + 90) % 180):
        try:
            layout = grid if angle == base_angle else survey.grid(angle)
            if len(layout.passes) > SEARCH_LIMIT:
                skipped.append(f"{angle:g}° exceeds the {SEARCH_LIMIT}-pass local search limit.")
                continue
            options = local_layouts(
                layout, survey.spacing, bool(survey.clearance), survey.swath_width
            )
        except (ValueError, GEOSException) as exc:
            skipped.append(f"{angle:g}°: {exc}")
            continue
        home = affinity.rotate(start, base_angle - angle, origin=survey.origin)
        departure = (home.x, home.y)
        for regions in options:
            try:
                plan = survey.evaluate(angle, layout, tuple(regions), departure)
            except (ValueError, GEOSException) as exc:
                skipped.append(f"{angle:g}°: {exc}")
                continue
            rank = _rank(plan, target)
            rows.append(_layout_row(plan, rank[0] == 0))
            if rank < best_rank:
                best, best_rank = plan, rank
                selected = len(rows) - 1
    best.metadata["local_search"] = {"candidates": rows, "selected": selected, "skipped": skipped}
    return best
