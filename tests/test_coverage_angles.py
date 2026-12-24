import numpy as np
import pytest
from pandas.testing import assert_frame_equal
from shapely import affinity
from shapely.geometry import Polygon, box

from algorithms.coverage import optimize_sweep_angle, plan_lawn_mower_coverage
from algorithms.coverage_evaluation import compare_coverage
from data.generators import generate_area
from tests.helpers import track


def test_search_includes_manual_and_field_axes_and_reuses_the_exact_plan():
    area = affinity.rotate(affinity.translate(generate_area(), 1e6, 1e6), 23)
    result = optimize_sweep_angle(area, angle_degrees=77, minimum_coverage=100, speed=4)
    search = result.metadata["angle_search"]
    angles = [row["Angle (°)"] for row in search["candidates"]]
    assert angles == sorted({*range(0, 180, 15), 23, 77, 113})
    assert search["met_target"] and not search["skipped"]
    assert result.metadata["angle_degrees"] == 23
    direct = plan_lawn_mower_coverage(area, angle_degrees=23, speed=4)
    assert direct.tracks is not None and result.tracks is not None
    assert_frame_equal(result.tracks, direct.tracks)
    assert result.metrics == direct.metrics
    assert result.metrics["Covered area rate (m²/s)"] == pytest.approx(9600 / (1030 / 4))


def test_coverage_constraint_can_exclude_a_shorter_route():
    area = Polygon([(0, 0), (120, 0), (50, 50)])
    short = optimize_sweep_angle(area, minimum_coverage=98)
    complete = optimize_sweep_angle(area, minimum_coverage=100)
    assert short.metadata["angle_degrees"] == 0
    assert complete.metadata["angle_degrees"] == 45
    assert float(short.metrics["Path length (m)"]) < float(complete.metrics["Path length (m)"])
    assert complete.metrics["Swath coverage (%)"] == 100
    search = complete.metadata["angle_search"]
    assert search["met_target"] and not search["candidates"][0]["Meets target"]


def test_infeasible_floor_reports_highest_coverage_and_does_not_widen_swaths():
    result = optimize_sweep_angle(generate_area(), swath_width=6, minimum_coverage=99)
    search = result.metadata["angle_search"]
    assert not search["met_target"]
    assert not any(row["Meets target"] for row in search["candidates"])
    assert result.metrics["Swath coverage (%)"] == pytest.approx(
        max(row["Coverage (%)"] for row in search["candidates"])
    )
    assert result.metadata["swath_width_m"] == 6
    assert result.metrics["Swath coverage (%)"] == 60


def test_angle_search_ties_are_deterministic_and_over_limit_candidates_are_reported():
    result = optimize_sweep_angle(box(0, 0, 50, 50), angle_degrees=90)
    assert result.metadata["angle_degrees"] == 0
    long_site = optimize_sweep_angle(box(0, 0, 100_000, 10), angle_degrees=90)
    assert long_site.metadata["angle_degrees"] == 0
    assert len(long_site.metadata["angle_search"]["skipped"]) == 11
    with pytest.raises(ValueError, match="2,000 lanes"):
        optimize_sweep_angle(box(0, 0, 100_000, 100_000))


@pytest.mark.parametrize("minimum", [-1, 100.1, np.inf, np.nan, True])
def test_invalid_coverage_floor_fails_before_planning(minimum):
    with pytest.raises(ValueError, match="Minimum coverage"):
        optimize_sweep_angle(generate_area(), minimum_coverage=minimum)


def test_recorded_rate_counts_unique_area_and_includes_stops_and_transit_time():
    plan = plan_lawn_mower_coverage(box(0, 0, 10, 10), swath_width=2)
    log = track([0, 10, 10, 0, 5], y=[5] * 5, timestamps=[2, 3, 10, 11, 12])
    actual = compare_coverage(plan, log.assign(pass_id=["", "a", "", "b", ""]))
    assert actual.metrics["Repeated coverage area (m²)"] == 20
    assert actual.metrics["Covered area rate (m²/s)"] == 2
