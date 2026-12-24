import math

import pytest
from pandas.testing import assert_frame_equal
from shapely import affinity
from shapely.geometry import Polygon, box

from algorithms.coverage import plan_lawn_mower_coverage
from algorithms.coverage_turns import check_turn_radius
from core.result import AlgorithmResult
from data.generators import generate_area
from tests.helpers import track


def _plan(points, *, hole=None, clearance=0):
    area = box(-5, -5, 25, 25)
    if hole is not None:
        area = Polygon(area.exterior, [hole.exterior])
    x, y = zip(*points, strict=True)
    return AlgorithmResult(
        tracks=track(x, y=y),
        geometry={"area": area},
        metadata={"speed_m_s": 1.0, "clearance_m": clearance},
    )


def test_two_quarter_turns_can_share_a_ten_metre_leg_without_overlapping():
    plan = plan_lawn_mower_coverage(generate_area(), working_radius=5)
    assert plan.tracks is not None
    original = plan.tracks.copy(deep=True)
    fits = check_turn_radius(plan, 5)
    assert len(fits) == 14
    assert set(fits["Turn (°)"]) == {90, -90}
    assert set(fits["Issue"]) == {""}
    assert fits["Time (s)"].tolist() == original["timestamp"].tolist()[1:-1]
    too_tight = check_turn_radius(plan, 5.001)
    assert set(too_tight["Issue"]) == {"Insufficient straight length"}
    assert_frame_equal(plan.tracks, original, check_exact=True)


def test_collinear_samples_do_not_shorten_legs_and_reversals_are_explicit():
    plan = _plan([(0, 0), (9, 0), (10, 0), (10, 2), (10, 10)])
    checks = check_turn_radius(plan, 8)
    assert checks["Issue"].tolist() == [""]
    assert checks["Time (s)"].tolist() == [2]
    assert check_turn_radius(_plan([(0, 0), (1, 0)]), 5).empty
    closed = plan_lawn_mower_coverage(generate_area(), spacing=100, return_to_start=True)
    assert check_turn_radius(closed, 1)["Issue"].tolist() == ["Reversal"]


def test_turns_at_the_heading_wrap_and_at_large_coordinates():
    angle = math.radians(20)
    plan = _plan([(10, 0), (0, 0), (-10 * math.cos(angle), -10 * math.sin(angle))])
    assert plan.tracks is not None
    plan.tracks["x"] += 450000
    plan.tracks["y"] += 6400000
    plan.geometry["area"] = affinity.translate(box(-30, -30, 30, 30), 450000, 6400000)
    checks = check_turn_radius(plan, 10 / math.tan(angle / 2))
    assert checks["Turn (°)"].iloc[0] == pytest.approx(20)
    assert checks["Issue"].tolist() == [""]
    assert check_turn_radius(plan, 57)["Issue"].tolist() == ["Insufficient straight length"]


@pytest.mark.parametrize("reverse", [False, True])
def test_arc_hits_a_thin_hole_between_sample_angles_in_either_direction(reverse):
    theta = math.radians(23.37)
    x, y = 5 + 5 * math.sin(theta), 5 - 5 * math.cos(theta)
    points = [(0, 0), (10, 0), (10, 10)]
    if reverse:
        points.reverse()
    hole = box(x - 1e-5, y - 1e-5, x + 1e-5, y + 1e-5)
    plan = _plan(points, hole=hole)
    assert check_turn_radius(plan, 5)["Issue"].tolist() == ["Arc outside centre limits"]


@pytest.mark.parametrize(
    "hole",
    [
        box(7.8, 1.8, 8.1, 2.1),  # inside the circle
        box(9, 0.5, 9.5, 1),  # outside the circle
        box(8, 0.5, 8.5, 1),  # exactly tangent at (8, 1)
    ],
)
def test_holes_inside_the_turn_triangle_can_miss_or_touch_the_arc(hole):
    plan = _plan([(0, 0), (10, 0), (10, 10)], hole=hole)
    assert check_turn_radius(plan, 5)["Issue"].tolist() == [""]


def test_check_uses_disc_clearance_even_when_the_arc_misses_the_hole():
    points = [(0, 0), (10, 0), (10, 10)]
    hole = box(8.7, 1.4, 8.9, 1.55)
    assert check_turn_radius(_plan(points, hole=hole), 5)["Issue"].tolist() == [""]
    disc = _plan(points, hole=hole, clearance=1)
    assert check_turn_radius(disc, 5)["Issue"].tolist() == ["Arc outside centre limits"]


@pytest.mark.parametrize("radius", [True, 0, -1, math.inf, math.nan])
def test_turn_radius_is_finite_and_positive(radius):
    with pytest.raises(ValueError, match="Turn radius"):
        check_turn_radius(_plan([(0, 0), (1, 0)]), radius)


def test_check_requires_a_plan():
    with pytest.raises(ValueError, match="planned coverage"):
        check_turn_radius(AlgorithmResult(), 5)
