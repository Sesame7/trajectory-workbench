"""Check cumulative plan coverage independently of the UI clock."""

import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from algorithms.coverage import plan_lawn_mower_coverage
from algorithms.coverage_evaluation import evaluate_coverage_route
from algorithms.coverage_playback import PlanPlayback
from data.generators import generate_area


def test_partial_strip_stops_during_transit_and_resets_on_backwards_seek():
    plan = plan_lawn_mower_coverage(generate_area(), return_to_start=True)
    playback = PlanPlayback(plan)
    assert playback.at(0).covered.is_empty
    first = playback.at(1)
    assert first.phase == "Pass 1 of 8"
    assert first.covered.bounds == (0, 0, 10, 10)
    assert first.history.iloc[-1]["x"] == 5
    assert playback.at(24).covered.area == 1200
    transit = playback.at(25)
    assert transit.phase == "Transit"
    assert transit.covered.area == 1200
    assert playback.at(27).covered.area == 1300
    assert playback.at(210).phase == "Return"
    assert playback.at(210).covered.equals(plan.geometry["swath"])
    assert playback.at(220).phase == "Complete"
    assert playback.at(0).covered.is_empty
    assert playback.at(1).covered.equals(first.covered)


def test_edge_progress_includes_bends_and_matches_independent_prefix_evaluation():
    area = generate_area("Irregular site")
    plan = plan_lawn_mower_coverage(
        area, working_radius=5, edge_passes=True, reduce_transit=True, return_to_start=True
    )
    assert plan.tracks is not None
    original = plan.tracks.copy(deep=True)
    playback = PlanPlayback(plan)
    pass_ids = original["pass_id"].to_numpy()
    edge = next(
        n for n in plan.metadata["edge_pass_numbers"] if np.count_nonzero(pass_ids == str(n)) >= 3
    )
    times = original.loc[pass_ids == str(edge), "timestamp"].to_numpy(float)
    halfway = (times[1] + times[2]) / 2
    for t in (times[1], halfway, times[-1], times[0], halfway):
        frame = playback.at(t)
        assert "Edge" in frame.phase
        check = evaluate_coverage_route(area, frame.history, working_radius=5)
        assert check.geometry["swath"].symmetric_difference(frame.covered).area < 1e-7
    assert_frame_equal(original, plan.tracks, check_exact=True)


@pytest.mark.parametrize("edges", [False, True])
def test_progress_never_counts_repeats_twice_and_finishes_at_the_full_footprint(edges):
    plan = plan_lawn_mower_coverage(
        generate_area("Area with obstacle"),
        spacing=7,
        working_radius=5,
        angle_degrees=33,
        edge_passes=edges,
        return_to_start=True,
    )
    playback = PlanPlayback(plan)
    duration = float(plan.metrics["Duration (s)"])
    areas = [playback.at(t).covered.area for t in np.linspace(0, duration, 31)]
    assert areas[0] == 0
    assert np.min(np.diff(areas)) >= -1e-7
    assert areas[-1] == plan.metrics["Covered area (m²)"]
    assert playback.at(duration).covered.equals_exact(plan.geometry["swath"], 0)
