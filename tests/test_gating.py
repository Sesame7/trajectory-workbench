from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms.gating import euclidean_gate, predict_gate_timeline
from core.playback import scan_timestamp
from data.multi_target import MULTI_TARGET_DATASET, generate_multi_target
from tests.helpers import APP, choose_source, widget
from visualization.gating_plot import gating_figure


@pytest.fixture(scope="module")
def demo():
    scenario = generate_multi_target()
    result = predict_gate_timeline(
        scenario.initial_states, scenario.timestamps, scenario.measurements, radius=8
    )
    return scenario, result


def test_simulation_separation_truth_and_determinism():
    first, second = generate_multi_target(), generate_multi_target()
    for name in ("truth", "measurements", "labels", "initial_states"):
        assert_frame_equal(getattr(first, name), getattr(second, name))
    assert list(first.truth.columns) == [
        "timestamp",
        "target_id",
        "x_true",
        "y_true",
        "vx_true",
        "vy_true",
    ]
    assert len(first.truth) == 3 * 121
    assert first.truth.groupby("timestamp").size().eq(3).to_numpy().all()
    assert list(first.measurements.columns) == ["timestamp", "measurement_id", "x", "y"]
    assert first.measurements.measurement_id.is_unique
    assert first.measurements.measurement_id.str.fullmatch(r"obs-\d{6}").all()
    assert not set(first.measurements.measurement_id) & set(first.truth.target_id)
    for _, track in first.truth.groupby("target_id"):
        np.testing.assert_allclose(np.diff(track.x_true) / 0.5, track.vx_true.iloc[1:])
        np.testing.assert_allclose(np.diff(track.y_true) / 0.5, track.vy_true.iloc[1:])
    crossing = first.truth.loc[
        (first.truth.timestamp == 30) & (first.truth.target_id != "target-3")
    ]
    np.testing.assert_allclose(crossing[["x_true", "y_true"]], 0)
    # Shuffled scan order is not a fixed positional target identifier.
    labeled = first.measurements.merge(first.labels, on="measurement_id")
    assert labeled.groupby("timestamp").head(1).truth_target_id.nunique() == 3


def test_detection_extremes_and_clutter():
    none = generate_multi_target(detection_probability=0, clutter_rate=0)
    assert none.measurements.empty and none.labels.empty
    complete = generate_multi_target(detection_probability=1, clutter_rate=0, noise_std=0)
    assert len(complete.measurements) == len(complete.truth)
    matched = complete.measurements.merge(complete.labels, on="measurement_id").merge(
        complete.truth,
        left_on=["timestamp", "truth_target_id"],
        right_on=["timestamp", "target_id"],
    )
    np.testing.assert_allclose(matched[["x", "y"]], matched[["x_true", "y_true"]])
    clutter = generate_multi_target(detection_probability=0, clutter_rate=1)
    assert len(clutter.measurements) > 0
    assert clutter.labels.is_clutter.all() and clutter.labels.truth_target_id.isna().all()
    assert clutter.measurements.x.between(-80, 80).all()
    assert clutter.measurements.y.between(-50, 110).all()


def test_seeded_misses_and_hidden_labels(demo):
    scenario, _ = demo
    detections = scenario.labels.loc[~scenario.labels.is_clutter]
    assert 0 < len(detections) < len(scenario.truth)
    assert scenario.labels.is_clutter.any()
    scan = scenario.measurements.loc[scenario.measurements.timestamp == 0]
    with pytest.raises(ValueError, match="only timestamp"):
        euclidean_gate(scenario.initial_states, scan.merge(scenario.labels), radius=8)


def test_gate_boundary_distances_and_ambiguity():
    states = pd.DataFrame(
        {"timestamp": [0, 0, 0], "track_id": ["a", "b", "c"], "x": [0, 6, 30], "y": [0, 0, 0]}
    )
    measurements = pd.DataFrame(
        {"timestamp": [0, 0, 0], "measurement_id": ["u", "v", "w"], "x": [3, 0, 40], "y": [4, 0, 0]}
    )
    state_copy, measurement_copy = states.copy(), measurements.copy()
    result = euclidean_gate(states, measurements, radius=5)
    assert result.events is not None
    assert list(zip(result.events.track_id, result.events.measurement_id, strict=True)) == [
        ("a", "u"),
        ("a", "v"),
        ("b", "u"),
    ]
    np.testing.assert_allclose(result.events.distance_m, [5, 0, 5])
    assert result.metrics["Tracks with no candidate"] == 1
    assert result.metrics["Ungated measurements"] == 1
    assert result.metrics["Candidate pairs"] == 3
    assert_frame_equal(states, state_copy)
    assert_frame_equal(measurements, measurement_copy)
    outside = euclidean_gate(states, measurements, radius=np.nextafter(5.0, 0.0))
    assert outside.metrics["Candidate pairs"] == 1


@pytest.mark.parametrize(
    ("tracks", "observations", "pairs"), [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1)]
)
def test_empty_and_single_scan_sets(tracks, observations, pairs):
    s = generate_multi_target(detection_probability=1, clutter_rate=0, noise_std=0)
    result = euclidean_gate(
        s.initial_states.iloc[:tracks], s.measurements.iloc[:observations], radius=200
    )
    assert result.metrics["Candidate pairs"] == pairs
    assert result.metrics["Tracks with no candidate"] == tracks - pairs
    assert result.metrics["Ungated measurements"] == observations - pairs


@pytest.mark.parametrize("radius", [0, -1, np.nan, np.inf, True])
def test_invalid_radius(radius):
    s = generate_multi_target()
    with pytest.raises(ValueError, match="radius"):
        euclidean_gate(s.initial_states, s.measurements.iloc[:0], radius=radius)


@pytest.mark.parametrize("change", ["coordinates", "timestamp", "identity"])
def test_invalid_scan(change):
    scenario = generate_multi_target()
    scan = scenario.measurements.loc[scenario.measurements.timestamp == 0].copy()
    if change == "coordinates":
        scan.loc[0, "x"] = np.inf
    elif change == "timestamp":
        scan.loc[0, "timestamp"] = 0.5
    else:
        scan.loc[0, "measurement_id"] = scan.measurement_id.iloc[1]
    with pytest.raises(ValueError):
        euclidean_gate(scenario.initial_states, scan, radius=8)


@pytest.mark.parametrize("side", ["predicted", "measurements"])
@pytest.mark.parametrize("column", ["x", "timestamp"])
def test_duplicate_scan_columns_are_rejected(side, column):
    scenario = generate_multi_target()
    predicted = scenario.initial_states
    measurements = scenario.measurements.loc[scenario.measurements.timestamp == 0]
    if side == "predicted":
        predicted = pd.concat([predicted, predicted[[column]]], axis=1)
    else:
        measurements = pd.concat([measurements, measurements[[column]]], axis=1)
    with pytest.raises(ValueError, match="columns must be unique"):
        euclidean_gate(predicted, measurements, radius=8)


def test_empty_scans_preserve_predicted_tracks_and_null_prior_is_rejected():
    scenario = generate_multi_target(detection_probability=0, clutter_rate=0)
    result = predict_gate_timeline(
        scenario.initial_states, scenario.timestamps, scenario.measurements, radius=8
    )
    assert result.tracks is not None and len(result.tracks) == 363
    assert result.events is not None and result.events.empty
    metrics = result.metadata["scan_metrics"]
    assert metrics["Tracks with no candidate"].eq(3).all()
    assert metrics["Measurements this scan"].eq(0).all()
    assert len(gating_figure(scenario, result, 2.5).layout.shapes) == 3
    initial = scenario.initial_states.copy()
    initial.loc[0, "track_id"] = None
    with pytest.raises(ValueError, match="non-null"):
        predict_gate_timeline(initial, scenario.timestamps, scenario.measurements, radius=8)


@pytest.mark.parametrize(
    "parameters",
    [
        {"noise_std": -1},
        {"noise_std": np.nan},
        {"clutter_rate": -1},
        {"detection_probability": 1.1},
        {"detection_probability": np.nan},
    ],
)
def test_invalid_simulation_parameters(parameters):
    with pytest.raises(ValueError):
        generate_multi_target(**parameters)


@pytest.mark.parametrize("dated", [False, True])
def test_prediction_uses_only_priors_and_numeric_or_datetime_scans(dated):
    s = generate_multi_target()
    timestamps = s.timestamps.iloc[:3].copy()
    initial = s.initial_states.copy()
    measurements = s.measurements.loc[s.measurements.timestamp <= 1].copy()
    if dated:
        origin = pd.Timestamp("2026-01-01", tz="UTC")
        timestamps = origin + pd.to_timedelta(timestamps, unit="s")
        initial["timestamp"] = origin
        measurements["timestamp"] = origin + pd.to_timedelta(measurements.timestamp, unit="s")
    result = predict_gate_timeline(initial, timestamps, measurements, radius=8)
    changed = measurements.copy()
    changed[["x", "y"]] = 10000
    second = predict_gate_timeline(initial, timestamps, changed, radius=8)
    assert result.tracks is not None and second.tracks is not None
    assert_frame_equal(result.tracks, second.tracks)
    for _, track in result.tracks.groupby("track_id", sort=False):
        np.testing.assert_allclose(
            track.x, track.x.iloc[0] + np.array([0, 0.5, 1]) * track.vx.iloc[0]
        )
    assert result.tracks.timestamp.drop_duplicates().tolist() == timestamps.tolist()


def test_current_scan_plot_no_old_gates_or_measurements(demo):
    scenario, result = demo
    assert result.events is not None and result.tracks is not None
    for time in [0.0, 30.1, 60.0]:
        stamp = scan_timestamp(result.tracks, time)
        assert stamp == np.floor(time * 2) / 2
        fig = gating_figure(scenario, result, stamp).to_plotly_json()
        assert len(fig["layout"]["shapes"]) == 3
        assert fig["layout"]["yaxis"]["scaleanchor"] == "x"
        current = result.tracks.loc[result.tracks.timestamp == stamp]
        for circle, x in zip(fig["layout"]["shapes"], current.x, strict=True):
            assert circle["x0"] == pytest.approx(x - 8)
        ids = set(
            scenario.measurements.loc[scenario.measurements.timestamp == stamp, "measurement_id"]
        )
        shown = {
            value
            for trace in fig["data"]
            if trace["name"] in {"Measurements", "Clutter (demo)"}
            for value in trace["text"]
        }
        assert shown == ids
    crossing = result.events.loc[result.events.timestamp == 30]
    assert crossing.groupby("measurement_id").size().max() >= 2
    assert crossing.groupby("track_id").size().max() >= 2
    assert scan_timestamp(result.tracks, None) == 60
    # Changing evaluator labels affects only styling, never the computed candidates.
    relabeled = replace(
        scenario, labels=scenario.labels.assign(is_clutter=False, truth_target_id="hidden")
    )
    assert len(gating_figure(relabeled, result, 30).layout.shapes) == 3


def test_ui_gating_playback_and_existing_prediction():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, MULTI_TARGET_DATASET)
    assert widget(app.selectbox, "Analysis").value == "Complete tracker"
    widget(app.selectbox, "Analysis").select("Euclidean gating").run()
    assert not any(w.label == "Assignment" for w in app.selectbox)
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Predicted tracks").value == "3"
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(30.0).run()
    assert widget(app.metric, "Candidate pairs").value == "5"
    assert any("Scan timestamp: 30.00 s" in c.value for c in app.caption)
    widget(app.button, "Next").click().run()
    assert any("Scan timestamp: 30.50 s" in c.value for c in app.caption)
    widget(app.number_input, "Gate radius (m)").set_value(10.0).run()
    assert not app.metric
    choose_source(app, "Noisy constant velocity")
    widget(app.selectbox, "Analysis").select("State estimation").run()
    widget(app.selectbox, "Estimator").select("Kalman CV").run()
    widget(app.checkbox, "Show prediction").set_value(True).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Measurements").value == "401"
