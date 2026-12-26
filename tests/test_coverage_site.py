"""Routes through irregular sites, including boundary work and obstacles."""

import math

import numpy as np
import pytest
from pandas.testing import assert_frame_equal
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Polygon, box

from algorithms.coverage import disc_centre_area, optimize_sweep_angle, plan_lawn_mower_coverage
from algorithms.coverage_evaluation import compare_coverage
from algorithms.coverage_routing import route_passes
from data.coverage import coverage_route_csv, load_polygon_wkt, polygon_from_rings
from data.csv_import import load_coverage_csv
from data.generators import generate_area


def _paths(sweeps):
    assert isinstance(sweeps, MultiLineString)
    return sorted(line.normalize().wkb for line in sweeps.geoms)


@pytest.mark.parametrize(
    ("angle", "radius", "edges", "closed"),
    [(0, None, False, False), (23, 5, True, True), (90, 5, False, True), (137, 3, True, False)],
)
def test_reordering_preserves_every_pass_and_does_not_increase_total_travel(
    angle, radius, edges, closed
):
    site = generate_area("Irregular site")
    settings = dict(
        angle_degrees=angle, working_radius=radius, edge_passes=edges, return_to_start=closed
    )
    baseline = plan_lawn_mower_coverage(site, **settings)
    shorter = plan_lawn_mower_coverage(site, **settings, reduce_transit=True)
    assert _paths(shorter.geometry["sweeps"]) == _paths(baseline.geometry["sweeps"])
    for name in ("swath", "uncovered", "repeated"):
        delta = baseline.geometry[name].symmetric_difference(shorter.geometry[name])
        assert delta.area < 1e-7
    comparison = shorter.metadata["transit_comparison"]
    assert comparison["row_order_m"] == pytest.approx(baseline.metrics["Transit length (m)"])
    assert shorter.metrics["Transit length (m)"] == pytest.approx(comparison["local_search_m"])
    assert comparison["local_search_m"] < min(
        comparison["row_order_m"], comparison["nearest_pass_m"]
    )
    path = shorter.geometry["path"]
    assert site.buffer(1e-8).covers(path)
    assert path.distance(site.boundary) >= (radius or 0) - 1e-8
    assert path.length <= baseline.geometry["path"].length + 1e-8
    if closed:
        assert path.coords[0] == path.coords[-1]
    assert shorter.tracks is not None
    assert np.all(np.diff(shorter.tracks["timestamp"]) > 0)
    assert shorter.tracks["timestamp"].iloc[-1] == pytest.approx(path.length / 5)


def test_four_obstacles_detour_savings_are_real_and_deterministic():
    site = generate_area("Irregular site")
    assert len(site.interiors) == 4 and site.area == 15044
    plan = plan_lawn_mower_coverage(
        site, working_radius=5, return_to_start=True, reduce_transit=True
    )
    comparison = plan.metadata["transit_comparison"]
    assert plan.metrics["Survey passes"] == 31
    assert plan.metrics["Swath coverage (%)"] == pytest.approx(88.4749, abs=0.001)
    assert comparison["selected"] == "Local search"
    assert comparison["row_order_m"] - comparison["nearest_pass_m"] > 850
    assert comparison["nearest_pass_m"] - comparison["local_search_m"] > 8
    repeat = plan_lawn_mower_coverage(
        site, working_radius=5, return_to_start=True, reduce_transit=True
    )
    assert plan.tracks is not None and repeat.tracks is not None
    assert_frame_equal(plan.tracks, repeat.tracks, check_exact=True)


def test_nearest_uses_reachable_distance_instead_of_crossing_a_wall():
    site = Polygon(box(0, 0, 20, 20).exterior, [box(9, 2, 11, 18).exterior])
    passes = [((1, 10), (9, 10)), ((11, 10), (19, 10)), ((9, 14), (9, 18))]
    route, comparison = route_passes(site, passes, return_to_start=False, reduce_transit=True)
    assert comparison and comparison["selected"] == "Nearest pass"
    assert route.order == [0, 2, 1]
    assert route.points[2] == (9, 14)
    assert site.covers(LineString(route.points))


def test_longer_greedy_route_refines_row_order_including_the_return():
    site = generate_area("Area with obstacle")
    baseline = plan_lawn_mower_coverage(site, spacing=14, angle_degrees=20, return_to_start=True)
    best = plan_lawn_mower_coverage(
        site, spacing=14, angle_degrees=20, return_to_start=True, reduce_transit=True
    )
    comparison = best.metadata["transit_comparison"]
    assert comparison["nearest_pass_m"] > comparison["row_order_m"]
    assert comparison["selected"] == "Local search"
    assert best.geometry["path"].length < baseline.geometry["path"].length
    assert best.geometry["path"].is_closed
    assert _paths(best.geometry["sweeps"]) == _paths(baseline.geometry["sweeps"])


def test_edge_passes_omit_coincident_lanes_and_leave_only_round_corner_gaps():
    site = generate_area()
    result = plan_lawn_mower_coverage(site, working_radius=5, edge_passes=True)
    assert result.metadata["edge_pass_numbers"] == [9, 10]
    assert result.metrics["Survey length (m)"] == 8 * 110 + 2 * 70
    assert result.metrics["Uncovered area (m²)"] == pytest.approx((4 - math.pi) * 25, abs=0.01)
    limits = disc_centre_area(site, 5)
    assert limits.boundary.difference(result.geometry["sweeps"]).is_empty


@pytest.mark.parametrize("angle", [0, 37])
def test_contours_reach_all_four_holes_and_survive_csv_round_trip(angle):
    area = affinity.rotate(generate_area("Irregular site"), angle)
    area = affinity.translate(area, 480000, 6400000)
    plan = plan_lawn_mower_coverage(
        area,
        angle_degrees=angle,
        working_radius=5,
        edge_passes=True,
        reduce_transit=True,
        return_to_start=True,
    )
    assert len(plan.metadata["edge_pass_numbers"]) == 7
    assert float(plan.metrics["Swath coverage (%)"]) > 99.9
    assert plan.metrics["Minimum clearance (m)"] == pytest.approx(5)
    limits = disc_centre_area(area, 5)
    # Construct the micrometre-wide check near the origin. Buffering thin
    # lines directly at a large northing can drop pieces of the test band.
    edges = affinity.translate(limits.boundary, -480000, -6400000)
    sweeps = affinity.translate(plan.geometry["sweeps"], -480000, -6400000)
    assert edges.difference(sweeps.buffer(1e-6)).is_empty
    assert plan.tracks is not None
    log = load_coverage_csv(coverage_route_csv(plan.tracks))
    assert_frame_equal(log, plan.tracks, check_exact=True)
    assert (log["pass_id"].value_counts().drop("") > 1).any()
    actual = compare_coverage(plan, log)
    assert actual.metadata["clearance_met"]
    for key in ("missed", "added", "outside"):
        assert actual.geometry[key].is_empty
    for key in ("Survey passes", "Repeated coverage area (m²)", "Duration (s)"):
        assert actual.metrics[key] == plan.metrics[key]


def test_angle_search_measures_the_selected_edge_and_transit_options():
    area = generate_area("Area with obstacle")
    settings = dict(reduce_transit=True, edge_passes=True, return_to_start=True)
    best = optimize_sweep_angle(area, working_radius=5, minimum_coverage=99, **settings)
    assert best.metadata["angle_search"]["met_target"]
    direct = plan_lawn_mower_coverage(
        area, working_radius=5, angle_degrees=best.metadata["angle_degrees"], **settings
    )
    assert best.tracks is not None and direct.tracks is not None
    assert_frame_equal(best.tracks, direct.tracks)
    assert best.metadata["edge_pass_numbers"] == direct.metadata["edge_pass_numbers"]
    assert best.metadata["transit_comparison"] == direct.metadata["transit_comparison"]


@pytest.mark.parametrize("options", [{"edge_passes": 1}, {"reduce_transit": "yes"}])
def test_new_options_require_booleans(options):
    with pytest.raises(ValueError, match="booleans"):
        plan_lawn_mower_coverage(generate_area(), **options)


@pytest.mark.parametrize("options", [{}, {"working_radius": 2, "keep_disc_inside": False}])
def test_edge_passes_require_an_inset(options):
    with pytest.raises(ValueError, match="Edge passes"):
        optimize_sweep_angle(generate_area(), edge_passes=True, **options)


def test_drawn_rings_preserve_submetre_vertices_and_holes():
    site = generate_area("Irregular site")
    rings = [[list(xy) for xy in ring.coords[:-1]] for ring in (site.exterior, *site.interiors)]
    rings[1][0] = [19.125, 32.01]
    edited = polygon_from_rings(rings)
    assert len(edited.interiors) == 4
    assert edited.interiors[0].coords[0] == (19.125, 32.01)
    assert load_polygon_wkt(edited.wkt).equals_exact(edited, 0)


@pytest.mark.parametrize(
    "rings",
    [
        None,
        [],
        [[[0, 0], [5, 5]]],
        [[[0, 0], [5, 5], [0, 5], [5, 0]]],
        [[[0, 0], [5, 0], [0, 5]], [[3, 3], [4, 3], [3, 4]]],
        [[[0, 0], [5, 0], [0, math.inf]]],
        [[[0, 0], [5, 0], [True, 5]]],
        [[[0, 0], [5, 0], [0, 5, 1]]],
    ],
)
def test_invalid_editor_input_is_rejected(rings):
    with pytest.raises(ValueError):
        polygon_from_rings(rings)
