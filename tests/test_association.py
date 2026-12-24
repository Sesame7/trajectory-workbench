from itertools import product

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms.association import ASSOCIATION_METHODS, associate_scan, associate_timeline
from algorithms.gating import euclidean_gate, predict_gate_timeline
from data.multi_target import MULTI_TARGET_DATASET, demo_track_truth, generate_multi_target
from data.tracking_evaluation import evaluate_associations
from tests.helpers import APP, choose_source, widget
from visualization.gating_plot import gating_figure


def scan(track_xy, measurement_xy, radius=5):
    tracks = pd.DataFrame(track_xy, columns=["x", "y"])
    tracks["track_id"] = [f"t{i}" for i in range(len(tracks))]
    tracks["timestamp"] = 0.0
    observations = pd.DataFrame(measurement_xy, columns=["x", "y"])
    observations["measurement_id"] = [f"m{i}" for i in range(len(observations))]
    observations["timestamp"] = 0.0
    gate = euclidean_gate(tracks, observations, radius=radius)
    assert gate.events is not None
    return tracks, observations, gate.events


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
@pytest.mark.parametrize(
    ("track_xy", "measurement_xy", "expected"),
    [
        ([(0, 0), (20, 0)], [(1, 0), (19, 0)], [("t0", "m0"), ("t1", "m1")]),
        ([(0, 0), (3, 0)], [(1, 0)], [("t0", "m0")]),
        ([(0, 0)], [(2, 0), (1, 0), (30, 0)], [("t0", "m1")]),
        ([(0, 0), (30, 0)], [(1, 0), (70, 0)], [("t0", "m0")]),
        ([(0, 0)], [(5, 0), (5.001, 0)], [("t0", "m0")]),
        ([(0, 0)], [(20, 0)], []),
        ([], [], []),
        ([(0, 0)], [], []),
        ([], [(0, 0)], []),
    ],
)
def test_matching_and_unmatched_partition(method, track_xy, measurement_xy, expected):
    tracks, observations, candidates = scan(track_xy, measurement_xy)
    originals = [frame.copy(deep=True) for frame in (tracks, observations, candidates)]
    result = associate_scan(tracks, observations, candidates, method=method)
    matched = result.events
    assert matched is not None
    assert list(zip(matched.track_id, matched.measurement_id, strict=True)) == expected
    assert matched.track_id.is_unique and matched.measurement_id.is_unique
    assert result.metrics["Matched pairs"] == len(expected)
    assert result.metrics["Unmatched tracks"] == len(tracks) - len(expected)
    assert result.metrics["Unmatched measurements"] == len(observations) - len(expected)
    assert set(result.metadata["unmatched_tracks"].track_id) == set(tracks.track_id) - set(
        matched.track_id
    )
    assert set(result.metadata["unmatched_measurements"].measurement_id) == set(
        observations.measurement_id
    ) - set(matched.measurement_id)
    for track_id, measurement_id, distance in zip(
        matched.track_id, matched.measurement_id, matched.distance_m, strict=True
    ):
        a = tracks.loc[tracks.track_id == track_id, ["x", "y"]].to_numpy(float)[0]
        b = observations.loc[observations.measurement_id == measurement_id, ["x", "y"]].to_numpy(
            float
        )[0]
        assert distance == pytest.approx(np.linalg.norm(a - b))
    assert matched.distance_m.le(5).all()
    for original, frame in zip(originals, (tracks, observations, candidates), strict=True):
        assert_frame_equal(original, frame)


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_equal_distance_ties_are_deterministic_independent_of_row_order(method):
    frames = scan([(0, 0), (0, 0)], [(0, 0), (0, 0)])
    baseline = associate_scan(*frames, method=method).events
    assert baseline is not None
    reversed_rows = [frame.iloc[::-1] for frame in frames]
    result = associate_scan(*reversed_rows, method=method).events
    assert result is not None
    assert_frame_equal(baseline, result)
    assert baseline.measurement_id.tolist() == ["m0", "m1"]


def test_hungarian_minimizes_global_distance_when_greedy_is_suboptimal():
    frames = scan([(0, 0), (3, 0)], [(1, 0), (0, 2)])
    greedy = associate_scan(*frames, method=ASSOCIATION_METHODS[0]).events
    global_matches = associate_scan(*frames, method=ASSOCIATION_METHODS[1]).events
    assert greedy is not None and global_matches is not None
    assert greedy.distance_m.sum() == pytest.approx(1 + np.sqrt(13))
    assert global_matches.distance_m.sum() == pytest.approx(4)
    assert global_matches.measurement_id.tolist() == ["m1", "m0"]


def test_hungarian_dummy_choices_preserve_maximum_feasible_cardinality():
    frames = scan([(0, 0), (3, 0), (100, 0)], [(1, 0), (0, 2), (200, 0)], radius=2)
    result = associate_scan(*frames, method=ASSOCIATION_METHODS[1])
    assert result.events is not None
    assert result.events.measurement_id.tolist() == ["m1", "m0"]
    assert result.metrics["Unmatched tracks"] == result.metrics["Unmatched measurements"] == 1


def test_hungarian_matches_small_exhaustive_oracle():
    rng = np.random.default_rng(42)
    for _ in range(12):
        frames = scan(rng.uniform(0, 10, (3, 2)), rng.uniform(0, 10, (4, 2)), radius=5)
        costs = {
            (track_id, measurement_id): distance
            for track_id, measurement_id, distance in zip(
                frames[2].track_id,
                frames[2].measurement_id,
                frames[2].distance_m.to_numpy(float),
                strict=True,
            )
        }
        feasible = []
        for choices in product([None, "m0", "m1", "m2", "m3"], repeat=3):
            assigned = [(f"t{i}", m) for i, m in enumerate(choices) if m is not None]
            if len({m for _, m in assigned}) != len(assigned) or any(
                pair not in costs for pair in assigned
            ):
                continue
            feasible.append((-len(assigned), sum(costs[pair] for pair in assigned)))
        count, cost = min(feasible)
        result = associate_scan(*frames, method=ASSOCIATION_METHODS[1])
        assert result.events is not None
        assert len(result.events) == -count
        assert result.events.distance_m.sum() == pytest.approx(cost)


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_clutter_scoring_happens_only_after_association(method):
    frames = scan([(0, 0), (20, 0), (40, 0)], [(1, 0), (21, 0), (41, 0), (100, 0)])
    result = associate_scan(*frames, method=method)
    assert result.events is not None
    labels = pd.DataFrame(
        {
            "measurement_id": ["m0", "m1", "m2", "m3"],
            "truth_target_id": pd.array(["A", "A", None, None], dtype="string"),
            "is_clutter": [False, False, True, True],
        }
    )
    mapping = pd.DataFrame({"track_id": ["t0", "t1", "t2"], "target_id": ["A", "B", "C"]})
    evaluated = evaluate_associations(result.events, labels, mapping)
    assert evaluated.metrics == {
        "Correct associations": 1,
        "Incorrect associations": 2,
        "Clutter assignments": 1,
    }
    assert evaluated.events is not None
    assert evaluated.events.evaluation.tolist() == ["Correct", "Wrong target", "Clutter"]
    changed = labels.assign(truth_target_id="A", is_clutter=False)
    assert (
        evaluate_associations(result.events, changed, mapping).metrics["Clutter assignments"] == 0
    )
    repeated = associate_scan(*frames, method=method).events
    assert repeated is not None
    assert_frame_equal(result.events, repeated)
    assert result.metadata["unmatched_measurements"].measurement_id.tolist() == ["m3"]
    with pytest.raises(ValueError, match="missing a matched ID"):
        evaluate_associations(result.events, labels.iloc[1:], mapping)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_hidden_metadata_rejected_at_every_association_input(index):
    frames = list(scan([(0, 0)], [(1, 0)]))
    frames[index] = frames[index].assign(truth_target_id="secret")
    with pytest.raises(ValueError, match="only"):
        associate_scan(*frames)


@pytest.mark.parametrize(
    "change", ["foreign_id", "duplicate", "distance", "timestamp", "columns", "timestamp_type"]
)
def test_invalid_candidate_tables(change):
    tracks, observations, candidates = scan([(0, 0)], [(1, 0)])
    if change == "foreign_id":
        candidates.loc[0, "track_id"] = "foreign"
    elif change == "duplicate":
        candidates = pd.concat([candidates, candidates])
    elif change == "distance":
        candidates.loc[0, "distance_m"] = np.inf
    elif change == "timestamp":
        candidates.loc[0, "timestamp"] = 1
    elif change == "columns":
        candidates = pd.concat([candidates, candidates[["timestamp"]]], axis=1)
    else:
        tracks["timestamp"] = observations["timestamp"] = candidates["timestamp"] = "bad time"
    with pytest.raises(ValueError):
        associate_scan(tracks, observations, candidates)


@pytest.fixture(scope="module")
def demo():
    scenario = generate_multi_target()
    gated = predict_gate_timeline(
        scenario.initial_states, scenario.timestamps, scenario.measurements, radius=8
    )
    return scenario, gated


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_timeline_and_current_scan_plot_preserve_gating(demo, method):
    scenario, gated = demo
    result = associate_timeline(gated, scenario.measurements, method=method)
    assert result.events is not None and gated.events is not None
    assert result.tracks is not None and gated.tracks is not None
    assert_frame_equal(result.tracks, gated.tracks)
    assert_frame_equal(result.events, gated.events)
    assert "association_pairs" not in gated.metadata
    matches = result.metadata["association_pairs"]
    assert not matches.duplicated(["timestamp", "track_id"]).any()
    assert not matches.duplicated(["timestamp", "measurement_id"]).any()
    evaluated = evaluate_associations(matches, scenario.labels, demo_track_truth())
    correct = evaluated.metrics["Correct associations"]
    incorrect = evaluated.metrics["Incorrect associations"]
    assert isinstance(correct, int) and isinstance(incorrect, int)
    assert correct + incorrect == len(matches)
    for stamp in (0.0, 2.5, 30.0, 30.5):
        figure = gating_figure(scenario, result, stamp).to_plotly_json()
        current = matches.loc[matches.timestamp == stamp]
        assert len(figure["layout"]["shapes"]) == 3
        line = next(trace for trace in figure["data"] if trace["name"] == "Associations")
        assert len(line["x"]) == 3 * len(current)
        expected = current.merge(result.tracks, on=["timestamp", "track_id"]).merge(
            scenario.measurements,
            on=["timestamp", "measurement_id"],
            suffixes=("_track", "_measurement"),
        )
        np.testing.assert_allclose(line["x"][::3], expected.x_track)
        np.testing.assert_allclose(line["x"][1::3], expected.x_measurement)
        for identity, name, full in (
            ("track_id", "Unmatched tracks", scenario.initial_states),
            (
                "measurement_id",
                "Unmatched measurements",
                scenario.measurements.loc[scenario.measurements.timestamp == stamp],
            ),
        ):
            marker = next(trace for trace in figure["data"] if trace["name"] == name)
            assert set(marker["text"]) == set(full[identity]) - set(current[identity])


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_ui_association_and_playback(method):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, MULTI_TARGET_DATASET)
    widget(app.selectbox, "Analysis").select("Data association").run()
    widget(app.selectbox, "Assignment").select(method.split()[0]).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    widget(app.toggle, "Playback").set_value(True).run()
    for stamp, count in [(0.0, "3"), (30.0, "3"), (2.5, "1")]:
        widget(app.slider, "Timeline (elapsed seconds)").set_value(stamp).run()
        assert not app.exception and not app.error
        assert widget(app.metric, "Matched pairs").value == count
        assert widget(app.metric, "Clutter assignments")
    widget(app.selectbox, "Analysis").select("Euclidean gating").run()
    assert not app.metric
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Predicted tracks").value == "3"


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_datetime_timestamps_and_empty_evaluation(method):
    frames = scan([(0, 0), (30, 0)], [(1, 0)])
    stamp = pd.Timestamp("2026-01-01", tz="UTC")
    for frame in frames:
        frame["timestamp"] = stamp
    result = associate_scan(*frames, method=method)
    assert result.events is not None and result.events.timestamp.tolist() == [stamp]
    assert result.metadata["unmatched_tracks"].timestamp.tolist() == [stamp]
    scenario = generate_multi_target(detection_probability=0, clutter_rate=0)
    evaluation = evaluate_associations(result.events.iloc[:0], scenario.labels, demo_track_truth())
    assert evaluation.metrics == {
        "Correct associations": 0,
        "Incorrect associations": 0,
        "Clutter assignments": 0,
    }
