from pathlib import Path

import numpy as np
import pytest
from pandas.testing import assert_frame_equal
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import unary_union

from algorithms.coverage import evaluate_coverage, plan_lawn_mower_coverage
from algorithms.coverage_evaluation import (
    compare_coverage,
    compare_footprints,
    evaluate_coverage_route,
)
from core.result import AlgorithmResult
from data.coverage import coverage_route_csv, load_polygon_wkt
from data.csv_import import load_coverage_csv, load_csv_trajectory
from data.generators import generate_area
from tests.helpers import track

HOLED = "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (4 3, 6 3, 6 7, 4 7, 4 3))"


def test_reusing_a_recording_only_replaces_plan_dependent_overlays():
    area = generate_area()
    inside = plan_lawn_mower_coverage(area, working_radius=5)
    outside = plan_lawn_mower_coverage(area, working_radius=5, keep_disc_inside=False)
    assert outside.tracks is not None
    recording = compare_coverage(inside, outside.tracks)
    compared = compare_footprints(outside, recording)
    assert compared.tracks is recording.tracks and compared.events is recording.events
    assert compared.geometry["swath"] is recording.geometry["swath"]
    assert "clearance_met" not in compared.metadata
    assert recording.metadata["clearance_met"] is False
    assert compared.geometry["added"].is_empty
    assert compared.metrics["Recorded only (m²)"] == 0
    assert not recording.geometry["added"].is_empty
    assert float(recording.metrics["Recorded only (m²)"]) > 0
    for different in (
        plan_lawn_mower_coverage(area, working_radius=4),
        plan_lawn_mower_coverage(area, swath_width=10),
        plan_lawn_mower_coverage(generate_area("Concave area"), working_radius=5),
    ):
        with pytest.raises(ValueError, match="same target area and working footprint"):
            compare_footprints(different, recording)


def test_abutting_decimal_swaths_hide_only_roundoff_cracks():
    area = generate_area()
    plan = plan_lawn_mower_coverage(area, spacing=0.08)
    assert plan.metrics["Swath coverage (%)"] == 100
    assert plan.geometry["uncovered"].is_empty
    assert plan.geometry["repeated"].is_empty

    # The same lanes with a one-micrometre gap must retain every strip.
    gap = 1e-6
    sweeps = plan.geometry["sweeps"]
    assert isinstance(sweeps, MultiLineString)
    narrower = evaluate_coverage(area, sweeps.geoms, swath_width=0.08 - gap)
    assert narrower.metrics["Uncovered area (m²)"] == pytest.approx(1_000 * 120 * gap)
    assert not narrower.geometry["uncovered"].is_empty
    assert narrower.geometry["repeated"].is_empty


@pytest.mark.parametrize(
    "text",
    [
        "",
        "POLYGON EMPTY",
        "POLYGON ((0 0, 10 0, 10 10, 0 10))",
        "POLYGON ((0 0, 10 10, 10 0, 0 10, 0 0))",
        "POLYGON Z ((0 0 0, 10 0 1, 0 10 1, 0 0 0))",
        "MULTIPOLYGON (((0 0, 10 0, 0 10, 0 0)))",
        "LINESTRING (0 0, 1 1)",
    ],
)
def test_polygon_input_requires_one_valid_closed_xy_region(text):
    with pytest.raises(ValueError, match="Polygon"):
        load_polygon_wkt(text)


def test_empty_survey_is_uncovered_and_bad_geometry_cannot_create_coverage():
    area = load_polygon_wkt(HOLED)
    empty = evaluate_coverage(area, iter([]), swath_width=2)
    assert empty.geometry["uncovered"].equals(area)
    assert empty.metrics["Uncovered area (m²)"] == 92
    assert empty.geometry["swath"].is_empty and empty.geometry["repeated"].is_empty
    with pytest.raises(ValueError, match="Polygon"):
        evaluate_coverage(Polygon(), [], swath_width=2)
    for width in (0, -1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="swath_width"):
            evaluate_coverage(area, [], swath_width=width)


@pytest.mark.parametrize("line", [Point(0, 0), LineString(), LineString([(1, 1), (1, 1)])])
def test_pass_must_be_a_moving_line(line):
    with pytest.raises(ValueError, match="LineString"):
        evaluate_coverage(generate_area(), [line], swath_width=2)


def test_equal_coverage_can_hide_shifted_work_and_preserves_datetime_samples():
    area = box(0, 0, 10, 10)
    plan = plan_lawn_mower_coverage(area, spacing=5, swath_width=2)
    recording = load_coverage_csv(
        b"track_id,timestamp,x,y,pass_id\n"
        b"001,2026-01-01T01:00:00+01:00,0,3.5,\n"
        b"001,2026-01-01T00:00:01Z,7,3.5,01\n"
        b"001,2026-01-01T00:00:02Z,10,3.5,01\n"
        b"001,2026-01-01T00:00:06Z,10,7.5,\n"
        b"001,2026-01-01T00:00:08.5Z,0,7.5,02\n"
    )
    recording.index = [5, 7, 9, 20, 21]
    before = recording.copy(deep=True)
    actual = compare_coverage(plan, recording)
    assert actual.tracks is not None
    assert_frame_equal(recording, before)
    assert_frame_equal(actual.tracks, before)
    assert actual.tracks["pass_id"].tolist() == ["", "01", "01", "", "02"]
    assert actual.tracks["track_id"].unique().tolist() == ["001"]
    assert str(actual.tracks["timestamp"].dt.tz) == "UTC"
    assert actual.metrics["Duration (s)"] == 8.5
    assert actual.metrics["Survey passes"] == 2
    assert actual.metrics["Transit length (m)"] == 4
    assert actual.metrics["Repeated coverage area (m²)"] == 0
    assert plan.metrics["Swath coverage (%)"] == actual.metrics["Swath coverage (%)"] == 40
    regions = [actual.geometry[key] for key in ("both", "missed", "added", "neither")]
    assert [part.area for part in regions] == [30, 10, 10, 50]
    assert unary_union(regions).equals(area)
    assert actual.metrics["Plan only (m²)"] == actual.metrics["Recorded only (m²)"] == 10


def test_retraced_hole_crossings_and_outside_transit_count_each_leg_in_order():
    area = load_polygon_wkt(HOLED)
    plan = plan_lawn_mower_coverage(area, spacing=2)
    recording = track([0, 10, 10, 0, -2], y=[5] * 5, timestamps=[1, 4, 6, 7, 10])
    recording["pass_id"] = ["", "a", "a", "b", ""]
    recording.index = [2, 4, 9, 13, 17]
    actual = compare_coverage(plan, recording)
    assert actual.metrics["Outside target (m)"] == pytest.approx(6)
    assert actual.metrics["Survey length (m)"] == 20
    assert actual.metrics["Transit length (m)"] == 2
    assert actual.metrics["Covered area (m²)"] == 16
    assert actual.metrics["Repeated coverage area (m²)"] == 16
    assert actual.geometry["repeated"].intersection(Polygon(area.interiors[0])).area == 0
    assert actual.events is not None
    assert actual.events["track_id"].tolist() == ["001", "001", "001"]
    assert actual.events["start_timestamp"].tolist() == [1, 6, 7]
    assert actual.events["end_timestamp"].tolist() == [4, 7, 10]
    assert actual.events["pass_id"].tolist() == ["a", "b", ""]
    np.testing.assert_allclose(actual.events["outside_m"], [2, 2, 2])


def test_no_pass_labels_means_one_continuous_survey_without_a_repeat_score():
    area = box(0, 0, 10, 10)
    route = load_coverage_csv(b"track_id,timestamp,x,y\nA,0,0,2\nA,1,4,2\nA,3,10,2\n")
    result = evaluate_coverage_route(area, route, swath_width=2)
    assert result.metrics["Survey passes"] == 1
    assert result.metrics["Swath coverage (%)"] == 20
    assert result.metrics["Repeated coverage (%)"] == "N/A"
    assert result.metrics["Survey distance ratio (%)"] == 100
    transit = evaluate_coverage_route(area, route.assign(pass_id=""), swath_width=2)
    assert transit.metrics["Survey distance ratio (%)"] == 0
    assert transit.metrics["Swath coverage (%)"] == 0


def test_stationary_samples_have_duration_without_a_sweep_or_excursion():
    plan = plan_lawn_mower_coverage(generate_area())
    actual = compare_coverage(plan, track([1, 1], y=[2, 2]).assign(pass_id=["", "a"]))
    assert actual.metrics["Survey passes"] == 0
    assert actual.metrics["Duration (s)"] == 1
    assert actual.metrics["Survey distance ratio (%)"] == "N/A"
    assert actual.metrics["Swath coverage (%)"] == 0
    assert actual.geometry["path"].is_empty
    assert actual.events is not None and actual.events.empty


def test_comparison_requires_a_plan():
    with pytest.raises(ValueError, match="completed polygon coverage plan"):
        compare_coverage(AlgorithmResult(), track([1, 2]))
    with pytest.raises(ValueError, match="completed polygon coverage plan"):
        compare_footprints(plan_lawn_mower_coverage(generate_area()), AlgorithmResult())


@pytest.mark.parametrize(
    "route",
    [
        track([1]),
        track([1, 2]).assign(track_id=["x", "y"]),
        track([1, 2], timestamps=[1, 1]),
        track([1, 2]).assign(pass_id=["01", "01"]),
        track([1, 2]).assign(pass_id=["", "  "]),
        track([1, 2]).assign(pass_id=["", None]),
    ],
)
def test_recording_boundaries_are_explicit(route):
    with pytest.raises(ValueError):
        evaluate_coverage_route(generate_area(), route, swath_width=5)


@pytest.mark.parametrize("angle", [0, 23, 137])
def test_exported_plan_round_trips_passes_around_an_obstacle(angle):
    plan = plan_lawn_mower_coverage(
        generate_area("Area with obstacle"), spacing=8, swath_width=11, angle_degrees=angle
    )
    assert plan.tracks is not None
    content = coverage_route_csv(plan.tracks)
    assert content.startswith(b"track_id,timestamp,x,y,pass_id\r\n")
    assert_frame_equal(load_csv_trajectory(content), plan.tracks.drop(columns="pass_id"))
    route = load_coverage_csv(content)
    assert_frame_equal(route, plan.tracks, check_exact=True)
    actual = compare_coverage(plan, route)
    for key, value in plan.metrics.items():
        assert actual.metrics[key] == pytest.approx(value)
    for key in ("missed", "added", "outside"):
        assert actual.geometry[key].is_empty
    assert actual.events is not None and actual.events.empty


def test_rotated_spacing_multiple_avoids_a_phantom_lane_at_large_offsets():
    area = affinity.rotate(box(1e6, 1e6, 1e6 + 120, 1e6 + 80), 23)
    plan = plan_lawn_mower_coverage(area, spacing=10, angle_degrees=23)
    assert plan.metrics["Survey passes"] == 8
    assert plan.metrics["Swath coverage (%)"] == pytest.approx(100)
    assert plan.geometry["repeated"].is_empty
    assert plan.geometry["uncovered"].is_empty


@pytest.mark.parametrize("kind", ["Area with obstacle", "Concave area"])
def test_rotated_lane_along_a_boundary_remains_a_single_pass(kind):
    area = generate_area(kind)
    baseline = plan_lawn_mower_coverage(area)
    rotated = plan_lawn_mower_coverage(affinity.rotate(area, 30), angle_degrees=30)
    for key, value in baseline.metrics.items():
        assert rotated.metrics[key] == pytest.approx(value)


def test_obstacle_transits_take_a_shortest_boundary_route_and_keep_every_turn():
    area = load_polygon_wkt(HOLED)
    plan = plan_lawn_mower_coverage(area, spacing=10)
    assert plan.metrics["Survey passes"] == 2
    assert plan.metrics["Transit length (m)"] == pytest.approx(6)
    assert plan.tracks is not None
    assert plan.tracks["pass_id"].tolist() == ["", "1", "", "", "", "2"]
    assert area.covers(plan.geometry["path"])
    assert isinstance(plan.geometry["transits"], MultiLineString)


def test_example_recording_has_one_missed_lane_and_one_shifted_lane():
    content = (Path(__file__).resolve().parents[1] / "examples/coverage.csv").read_bytes()
    plan = plan_lawn_mower_coverage(generate_area())
    actual = compare_coverage(plan, load_coverage_csv(content))
    assert actual.metrics["Swath coverage (%)"] == 85
    assert actual.metrics["Repeated coverage area (m²)"] == 240
    assert actual.metrics["Plan only (m²)"] == 1440
    assert actual.metrics["Outside target (m)"] == 0
