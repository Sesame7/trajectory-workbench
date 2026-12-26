"""Fixed-pass routing against direct, independent cost calculations."""

from itertools import pairwise

import numpy as np
import pytest
from pandas.testing import assert_frame_equal
from scipy.spatial.distance import cdist
from shapely.geometry import box

from algorithms.coverage import plan_lawn_mower_coverage
from algorithms.coverage_routing import _best_move, route_passes
from algorithms.coverage_turns import check_turn_radius
from data.generators import generate_area


@pytest.mark.parametrize("closed", [False, True])
def test_best_move_matches_enumerating_all_reversals_and_relocations(closed):
    rng = np.random.default_rng(531)
    for size in range(2, 10):
        xy = rng.uniform(-20, 20, size=(size * 2, 2))
        distances = np.pad(cdist(xy, xy), (0, 1))
        tail = 2 * rng.permutation(np.arange(1, size)) + rng.integers(2, size=size - 1)
        order = [0, *tail.tolist()]

        def cost(entries, distances=distances):
            length = sum(distances[i ^ 1, j] for i, j in pairwise(entries))
            if closed:
                length += distances[entries[-1] ^ 1, entries[0]]
            return length

        alternatives = []
        for i in range(1, size):
            for j in range(i + 1, size + 1):
                flipped = [entry ^ 1 for entry in reversed(order[i:j])]
                alternatives.append(order[:i] + flipped + order[j:])
            rest = order[:i] + order[i + 1 :]
            for j in range(1, size):
                if i != j:
                    for entry in (order[i], order[i] ^ 1):
                        alternatives.append(rest[:j] + [entry] + rest[j:])
        result = _best_move(np.array(order), distances, closed).tolist()
        assert result in alternatives
        assert cost(result) == pytest.approx(min(map(cost, alternatives)))


@pytest.mark.parametrize(
    ("closed", "length", "greedy"), [(False, 990, 200.207973), (True, 1060, 320.985445)]
)
def test_concave_route_can_leave_the_bottom_row_group_and_return(closed, length, greedy):
    p = plan_lawn_mower_coverage(
        generate_area("Concave area"), reduce_transit=True, return_to_start=closed
    )
    assert p.metrics["Path length (m)"] == pytest.approx(length)
    assert p.metrics["Swath coverage (%)"] == 100
    assert p.metrics["Survey passes"] == 12
    assert p.metadata["transit_comparison"]["nearest_pass_m"] == pytest.approx(greedy)
    if closed:
        assert all(issue == "" for issue in check_turn_radius(p, 3)["Issue"])


@pytest.mark.parametrize("closed", [False, True])
def test_no_change_for_a_tie_or_one_pass(closed):
    for height in (10, 80):
        site = box(0, 0, 120, height)
        baseline = plan_lawn_mower_coverage(site, return_to_start=closed)
        result = plan_lawn_mower_coverage(site, return_to_start=closed, reduce_transit=True)
        assert baseline.tracks is not None and result.tracks is not None
        assert_frame_equal(baseline.tracks, result.tracks, check_exact=True)
        assert result.metadata["transit_comparison"]["selected"] == "Row order"


def test_large_orders_keep_existing_routing_without_quadratic_search(monkeypatch):
    def unexpected(*args):
        pytest.fail("search table allocated for a dense survey")

    monkeypatch.setattr("algorithms.coverage_routing.cdist", unexpected)
    passes = [((0, y), (2, y)) for y in range(300)]
    route, comparison = route_passes(
        box(0, 0, 2, 300), passes, reduce_transit=True, return_to_start=False
    )
    assert comparison and "local_search_m" not in comparison
    assert comparison["selected"] == "Nearest pass"
    assert route.transit_m == 299
    assert sorted(route.order) == list(range(300))


def test_rotated_departure_does_not_create_a_sub_ulp_return_time():
    passes = [((0.0, 0.0), (100.0, 0.0)), ((100.0, 5.0), (0.0, 5.0))]
    route, _ = route_passes(
        box(0, 0, 100, 10),
        passes,
        reduce_transit=False,
        return_to_start=True,
        departure=(0.0, float(np.nextafter(5.0, 6.0))),
    )
    assert route.points[0] == route.points[-1]
    assert route.points[0] == pytest.approx((0.0, 5.0))
    assert route.pass_ids == ["", "", "1", "", "2"]
    assert route.last_pass_end == len(route.points) - 1
