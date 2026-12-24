import math

import numpy as np
import pytest
from pandas.testing import assert_frame_equal
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from algorithms.coverage import evaluate_coverage, optimize_sweep_angle, plan_lawn_mower_coverage
from algorithms.coverage_evaluation import compare_coverage
from data.coverage import coverage_route_csv
from data.csv_import import load_coverage_csv
from data.generators import generate_area


def test_disc_sweeps_round_ends_and_repeats_only_between_passes():
    area = box(0, 0, 60, 40)
    line = LineString([(10, 10), (30, 10), (40, 10)])
    expected = 30 * 10 + math.pi * 5**2
    result = evaluate_coverage(area, [line, line, line], working_radius=5)
    footprint = result.geometry["swath"]
    assert footprint.bounds == pytest.approx((5, 5, 45, 15))
    assert not footprint.covers(Point(6, 6))
    assert footprint.area == pytest.approx(expected, abs=0.01)
    assert result.geometry["repeated"].area == pytest.approx(footprint.area)


def test_contained_disc_reaches_flat_sides_but_leaves_gaps_at_pass_ends():
    area = generate_area()
    plan = plan_lawn_mower_coverage(area, working_radius=5)
    assert plan.tracks is not None
    assert plan.geometry["path"].bounds == (5, 5, 115, 75)
    assert list(plan.geometry["path"].coords)[:3] == [(5, 5), (115, 5), (115, 15)]
    assert plan.metadata["lane_positions_m"] == list(range(5, 76, 10))
    assert plan.metrics["Survey passes"] == 8
    assert plan.metrics["Path length (m)"] == 950
    assert plan.metrics["Area (m²)"] == area.area
    assert plan.metrics["Covered area (m²)"] == pytest.approx(8 * (1100 + 25 * math.pi), abs=0.07)
    assert plan.geometry["uncovered"].covers(Point(1, 10))
    assert plan.geometry["repeated"].is_empty

    overhang = plan_lawn_mower_coverage(area, working_radius=5, keep_disc_inside=False)
    original = plan_lawn_mower_coverage(area)
    assert overhang.tracks is not None and original.tracks is not None
    assert_frame_equal(overhang.tracks, original.tracks)
    assert overhang.metrics["Swath coverage (%)"] == 100


def test_contained_grid_fits_nonmultiple_height_and_avoids_point_passes():
    plan = plan_lawn_mower_coverage(box(0, 0, 100, 53), working_radius=4, spacing=10)
    assert plan.metadata["requested_spacing_m"] == 10
    assert plan.metadata["spacing_m"] == 9
    assert plan.metadata["lane_positions_m"] == [4, 13, 22, 31, 40, 49]
    diamond = Polygon([(0, 10), (10, 20), (20, 10), (10, 0)])
    single = plan_lawn_mower_coverage(diamond, working_radius=2, spacing=30)
    assert single.metrics["Survey passes"] == 1
    assert single.metadata["lane_positions_m"] == [10]


@pytest.mark.parametrize("radius", [None, 5])
def test_closed_plan_returns_around_a_hole_without_adding_coverage(radius):
    area = generate_area("Area with obstacle")
    start = plan_lawn_mower_coverage(area, working_radius=radius, spacing=12)
    closed = plan_lawn_mower_coverage(area, working_radius=radius, spacing=12, return_to_start=True)
    assert start.tracks is not None and closed.tracks is not None
    assert_frame_equal(closed.tracks.iloc[: len(start.tracks)], start.tracks)
    home = closed.geometry["return_path"]
    assert isinstance(home, LineString) and len(home.coords) >= 3
    assert home.coords[0] == start.geometry["path"].coords[-1]
    assert home.coords[-1] == start.geometry["path"].coords[0]
    assert not area.covers(LineString([home.coords[0], home.coords[-1]]))
    assert area.covers(home)
    assert closed.geometry["path"].distance(area.boundary) == pytest.approx(radius or 0)
    assert (closed.tracks["pass_id"].iloc[len(start.tracks) :] == "").all()
    assert np.all(np.diff(closed.tracks["timestamp"]) > 0)
    for name in ("Path length (m)", "Transit length (m)"):
        assert closed.metrics[name] == pytest.approx(float(start.metrics[name]) + home.length)
    assert closed.metrics["Duration (s)"] == pytest.approx(closed.geometry["path"].length / 5)
    for key in ("swath", "uncovered", "repeated"):
        assert closed.geometry[key].equals(start.geometry[key])
    assert float(closed.metrics["Covered area rate (m²/s)"]) < float(
        start.metrics["Covered area rate (m²/s)"]
    )

    logged = load_coverage_csv(coverage_route_csv(closed.tracks))
    actual = compare_coverage(closed, logged)
    assert actual.metadata["working_radius_m"] == radius
    if radius is not None:
        assert actual.metadata["clearance_met"]
        assert actual.metrics["Minimum clearance (m)"] == pytest.approx(radius)
    assert actual.metrics["Transit length (m)"] == closed.metrics["Transit length (m)"]
    for key in ("added", "missed", "outside"):
        assert actual.geometry[key].is_empty


def test_clearance_checks_entire_legs_including_transit_without_moving_recorded_points():
    site = generate_area("Area with obstacle")
    plan = plan_lawn_mower_coverage(site, working_radius=5)
    # Both transit endpoints have ample clearance. The line passes 1 m below the hole.
    log = load_coverage_csv(
        b"track_id,timestamp,x,y,pass_id\na,0,20,20,\na,1,20,24,A\na,5,100,24,\n"
    )
    actual = compare_coverage(plan, log)
    assert actual.metrics["Outside target (m)"] == 0
    assert actual.metrics["Minimum clearance (m)"] == 1
    assert not actual.metadata["clearance_met"]
    assert actual.tracks is not None
    assert_frame_equal(actual.tracks, log)

    stopped = log.iloc[:2].assign(x=20.0, y=20.0)
    assert compare_coverage(plan, stopped).metrics["Minimum clearance (m)"] == 20
    outside = compare_coverage(plan, stopped.assign(x=-20.0))
    assert outside.metrics["Minimum clearance (m)"] == 0
    assert not outside.metadata["clearance_met"]


@pytest.mark.parametrize(
    ("obstacle", "angle", "scale", "offset"),
    [
        (True, 142.25474677195857, 11, 0),
        (False, 139.95208096418375, 11, 0),
        (False, 77.90516029053944, 1, 6_400_000),
    ],
)
def test_rotated_tangent_passes_keep_every_disc_and_have_no_repeat(obstacle, angle, scale, offset):
    site = generate_area("Area with obstacle" if obstacle else "Rectangle")
    area = affinity.translate(affinity.rotate(affinity.scale(site, scale, scale), angle), 0, offset)
    radius = scale * 5
    plan = plan_lawn_mower_coverage(
        area, spacing=2 * radius, working_radius=radius, angle_degrees=angle, return_to_start=True
    )
    path = plan.geometry["path"]
    assert area.covers(path)
    assert path.distance(area.boundary) == pytest.approx(radius)
    assert plan.metrics["Survey passes"] == (12 if obstacle else 8)
    length = float(plan.metrics["Survey length (m)"])
    ideal = 2 * radius * length + float(plan.metrics["Survey passes"]) * math.pi * radius**2
    assert plan.metrics["Covered area (m²)"] == pytest.approx(ideal, rel=2e-5)
    assert plan.geometry["repeated"].is_empty


def test_rotated_strips_at_projected_coordinates_keep_only_areal_overlay_parts():
    angle = 77.90516029053944
    area = affinity.translate(affinity.rotate(generate_area(), angle), 450000, 6400000)
    plan = plan_lawn_mower_coverage(area, angle_degrees=angle)
    assert plan.metrics["Swath coverage (%)"] == pytest.approx(100)
    assert plan.geometry["repeated"].is_empty


def test_search_ranks_the_actual_closed_routes_at_the_requested_radius():
    area = generate_area()
    best = optimize_sweep_angle(
        area, working_radius=5, return_to_start=True, speed=4, minimum_coverage=98
    )
    search = best.metadata["angle_search"]
    assert search["met_target"] and best.metadata["angle_degrees"] == 0
    assert best.metrics["Path length (m)"] == 1020
    assert best.metrics["Duration (s)"] == 255
    for candidate in search["candidates"]:
        plan = plan_lawn_mower_coverage(
            area,
            working_radius=5,
            return_to_start=True,
            speed=4,
            angle_degrees=candidate["Angle (°)"],
        )
        assert candidate["Path (m)"] == plan.metrics["Path length (m)"]
        assert candidate["Coverage (%)"] == plan.metrics["Swath coverage (%)"]


def test_inset_rejects_empty_or_split_regions_instead_of_dropping_part_of_a_site():
    area = box(0, 0, 20, 10)
    with pytest.raises(ValueError, match="No room"):
        plan_lawn_mower_coverage(area, working_radius=5)
    narrow = Polygon(area.exterior, [box(8, 2, 12, 8).exterior])
    with pytest.raises(ValueError, match="disconnected"):
        plan_lawn_mower_coverage(narrow, working_radius=1.5)
    with pytest.raises(ValueError, match="2,000 lanes"):
        plan_lawn_mower_coverage(box(0, 0, 20, 2002), spacing=1, working_radius=1)


@pytest.mark.parametrize("radius", [True, -5, 0, np.inf, np.nan])
def test_invalid_working_radius(radius):
    with pytest.raises(ValueError, match="working_radius"):
        plan_lawn_mower_coverage(generate_area(), working_radius=radius)


def test_strip_and_disc_parameters_are_mutually_exclusive():
    with pytest.raises(ValueError, match="either"):
        plan_lawn_mower_coverage(generate_area(), working_radius=2, swath_width=4)


@pytest.mark.parametrize("invalid", [1, "False", None])
def test_return_option_requires_a_boolean(invalid):
    with pytest.raises(ValueError, match="booleans"):
        optimize_sweep_angle(generate_area(), return_to_start=invalid)
