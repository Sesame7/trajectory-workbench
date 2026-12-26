"""Compare complete local layouts with the best global sweep."""

import math

import numpy as np
import pytest
from pandas.testing import assert_frame_equal
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Polygon, box
from shapely.ops import unary_union

from algorithms.coverage import compare_sweep_angles, disc_centre_area, optimize_sweep_angle
from algorithms.coverage_evaluation import compare_coverage
from algorithms.coverage_playback import PlanPlayback
from data.coverage import coverage_route_csv
from data.csv_import import load_coverage_csv
from data.generators import generate_area


def _compare(site, **options):
    return optimize_sweep_angle(
        site, return_to_start=True, reduce_transit=True, local_sweeps=True, **options
    )


def test_comparison_preserves_the_best_single_angle_and_its_own_target_status():
    area = generate_area("L-shaped site")
    local, single = compare_sweep_angles(
        area, working_radius=5, return_to_start=True, reduce_transit=True, local_sweeps=True
    )
    assert single is not None
    assert local.metadata["angle_search"]["met_target"]
    assert not single.metadata["angle_search"]["met_target"]
    assert "regions" not in single.metadata and "local_search" not in single.metadata
    reference = optimize_sweep_angle(
        area, working_radius=5, return_to_start=True, reduce_transit=True
    )
    assert single.metrics == reference.metrics and single.metadata == reference.metadata
    assert single.tracks is not None and reference.tracks is not None
    assert_frame_equal(single.tracks, reference.tracks, check_exact=True)
    repeat = _compare(area, working_radius=5)
    assert local.tracks is not None and repeat.tracks is not None
    assert_frame_equal(local.tracks, repeat.tracks, check_exact=True)


@pytest.mark.parametrize("angle", [0, 23])
def test_l_site_keeps_the_start_and_reaches_the_split_without_overlap(angle):
    area = generate_area("L-shaped site")
    if angle:
        area = affinity.translate(affinity.rotate(area.reverse(), angle), 480000, 6400000)
    global_plan = optimize_sweep_angle(area, return_to_start=True, reduce_transit=True)
    plan = _compare(area)
    assert global_plan.metrics["Survey passes"] == 14
    assert global_plan.metrics["Path length (m)"] == pytest.approx(1220)
    assert plan.metrics["Survey passes"] == 8
    assert plan.metrics["Path length (m)"] == pytest.approx(1064.331, abs=0.001)
    assert plan.metrics["Swath coverage (%)"] == pytest.approx(100)
    assert plan.metrics["Repeated coverage (%)"] == pytest.approx(0, abs=1e-6)
    assert plan.geometry["sweep_seams"].length == pytest.approx(40)
    assert plan.metadata["angle_degrees"] == pytest.approx(angle)
    assert plan.metadata["regions"][0]["angle_degrees"] == pytest.approx(90 + angle)
    assert len(plan.metadata["local_pass_numbers"]) == 4
    path = plan.geometry["path"]
    assert path.coords[0] == path.coords[-1]
    assert math.dist(path.coords[0], global_plan.geometry["path"].coords[0]) < 1e-6
    assert area.buffer(1e-6).covers(path)
    assert plan.metadata["local_search"]["selected"] > 0


def test_off_grid_split_leaves_enough_square_cap_to_reach_the_retained_rows():
    area = box(0, 0, 140, 41).union(box(0, 41, 40, 140))
    plan = _compare(area)
    # Last base row at 35 covers to y=40. The cut is a metre farther up.
    assert plan.geometry["sweep_seams"].bounds == (0, 41, 40, 41)
    assert plan.geometry["swath"].covers(box(0, 35, 40, 50))
    assert plan.metrics["Uncovered area (m²)"] == pytest.approx(100)
    strict = _compare(area, minimum_coverage=100)
    assert strict.metrics["Swath coverage (%)"] == 100
    assert strict.geometry["path"].length > plan.geometry["path"].length


def test_replaced_first_pass_starts_with_real_transit_and_csv_preserves_incoming_labels():
    site = box(0, 0, 40, 100).union(box(0, 100, 140, 140))
    plan = _compare(site)
    tracks = plan.tracks
    assert tracks is not None
    assert list(tracks["pass_id"].iloc[:3]) == ["", "", "1"]
    assert tracks.iloc[0][["x", "y"]].tolist() == [0, 5]
    assert np.all(np.diff(tracks["timestamp"]) > 0)
    playback = PlanPlayback(plan)
    assert playback.at(0).phase == "Transit"
    assert playback.at(tracks["timestamp"].iloc[1]).covered.is_empty
    local = playback.at(tracks["timestamp"].iloc[1] + 1)
    assert local.phase == "Pass 1 of 8 · Local" and local.covered.area > 0
    assert playback.at(tracks["timestamp"].iloc[-1]).covered.equals(site)
    assert playback.at(0).covered.is_empty
    log = load_coverage_csv(coverage_route_csv(tracks))
    assert_frame_equal(log, tracks, check_exact=True)
    compared = compare_coverage(plan, log)
    assert compared.metrics["Plan only (m²)"] == compared.metrics["Recorded only (m²)"] == 0


@pytest.mark.parametrize("edges", [False, True])
def test_disc_inset_and_optional_contours_follow_only_physical_edges(edges):
    site = generate_area("L-shaped site")
    plan = _compare(site, working_radius=5, edge_passes=edges)
    limits = disc_centre_area(site, 5)
    assert limits.covers(plan.geometry["path"])
    assert plan.metrics["Minimum clearance (m)"] == pytest.approx(5)
    assert plan.metadata["angle_search"]["met_target"]
    assert plan.geometry["sweep_seams"].bounds == (5, 35, 35, 35)
    lines = plan.geometry["sweeps"]
    assert isinstance(lines, MultiLineString)
    local = plan.metadata["local_pass_numbers"]
    assert all(lines.geoms[n - 1].bounds[1] == 35 for n in local)
    if edges:
        contours = plan.metadata["edge_pass_numbers"]
        assert contours and set(contours).isdisjoint(local)
        assert all(limits.boundary.covers(lines.geoms[n - 1]) for n in contours)
        assert limits.boundary.difference(lines).is_empty
    else:
        assert plan.metadata["local_search"]["candidates"][0]["Coverage (%)"] < 98
        assert "edge_pass_numbers" not in plan.metadata


def test_local_axis_can_follow_an_oblique_wing():
    site = box(0, 0, 180, 40).union(Polygon([(10, 40), (50, 40), (110, 160), (70, 160)]))
    plan = _compare(site)
    assert plan.metadata["regions"][0]["angle_degrees"] == pytest.approx(math.degrees(math.atan(2)))
    assert plan.metrics["Swath coverage (%)"] == 100
    assert plan.geometry["sweep_seams"].equals(LineString([(10, 40), (50, 40)]))


def test_separate_wings_can_be_combined_and_routed_together():
    site = box(0, 0, 220, 40).union(box(0, 40, 30, 140)).union(box(190, 40, 220, 140))
    plan = _compare(site)
    assert len(plan.metadata["regions"]) == 2
    assert plan.geometry["sweep_seams"].length == pytest.approx(60)
    assert plan.geometry["swath"].equals(site)
    comb = unary_union([box(0, 0, 240, 40), *(box(i, 40, i + 20, 160) for i in [0, 70, 140, 220])])
    combined = _compare(comb)
    assert len(combined.metadata["regions"]) == 4
    assert combined.metrics["Survey passes"] == 12
    assert combined.geometry["path"].length < 2380
    assert combined.geometry["swath"].equals(comb)


def test_fewer_passes_can_lose_on_whole_route_cost():
    site = box(0, 0, 150, 25).union(box(0, 25, 25, 65)).union(box(125, 25, 150, 65))
    assert isinstance(site, Polygon)
    global_plan = optimize_sweep_angle(site, return_to_start=True, reduce_transit=True)
    best, second = compare_sweep_angles(
        site, return_to_start=True, reduce_transit=True, local_sweeps=True
    )
    assert second is None
    search = best.metadata["local_search"]
    assert not search["selected"] and "regions" not in best.metadata
    assert best.metrics["Survey passes"] == 17
    assert any(
        row["Passes"] < 17
        and row["Coverage (%)"] == 100
        and row["Path (m)"] > best.geometry["path"].length
        for row in search["candidates"]
    )
    assert best.metrics == global_plan.metrics
    assert best.tracks is not None and global_plan.tracks is not None
    assert_frame_equal(best.tracks, global_plan.tracks, check_exact=True)


def test_internal_cuts_cannot_turn_holes_into_transit_space():
    site = generate_area("L-shaped site").difference(box(60, 10, 90, 30))
    plan = _compare(site)
    assert plan.metadata["regions"]
    assert site.covers(plan.geometry["path"])
    assert site.covers(plan.geometry["sweep_seams"])
    assert plan.geometry["swath"].equals(site)


def test_infeasible_target_still_prefers_coverage():
    plan = _compare(generate_area("L-shaped site"), swath_width=7)
    assert not plan.metadata["angle_search"]["met_target"]
    layouts = plan.metadata["local_search"]["candidates"]
    assert plan.metrics["Swath coverage (%)"] == max(row["Coverage (%)"] for row in layouts)
    assert plan.metadata["swath_width_m"] == 7


@pytest.mark.parametrize("invalid", [1, None])
def test_local_option_requires_a_boolean(invalid):
    with pytest.raises(ValueError, match="local_sweeps"):
        optimize_sweep_angle(generate_area(), local_sweeps=invalid)


def test_dense_grids_keep_the_single_direction(monkeypatch):
    site = generate_area("L-shaped site")
    monkeypatch.setattr("algorithms.coverage.SEARCH_LIMIT", 10)
    plan = _compare(site)
    search = plan.metadata["local_search"]
    assert not search["selected"] and len(search["skipped"]) == 2
    assert plan.metrics["Survey passes"] == 14
