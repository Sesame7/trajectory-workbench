import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms.coasting import coast_track
from algorithms.estimation import alpha_beta, estimate_kalman_cv, kalman_ca
from algorithms.prediction import predict_state, prediction_endpoint_error
from core.playback import Timeline
from data.generators import generate_missed_detections
from tests.helpers import APP, choose_source, widget
from visualization.trajectory_plot import trajectory_figure

METHODS = {"Alpha-Beta": alpha_beta, "Kalman CV": estimate_kalman_cv, "Kalman CA": kalman_ca}


def scenario(dated=False):
    measurements, truth = generate_missed_detections(points=121, missing_start=40, missing_end=60)
    if dated:
        for frame in (measurements, truth):
            timestamps = frame["timestamp"]
            assert isinstance(timestamps, pd.Series)
            frame["timestamp"] = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(
                timestamps, unit="s"
            )
    return measurements, truth


def test_generator_preserves_complete_analytical_truth_and_seeded_observations():
    measurements, truth = scenario()
    repeated, repeated_truth = scenario()
    assert_frame_equal(measurements, repeated)
    assert_frame_equal(truth, repeated_truth)
    assert len(truth) == 121 and len(measurements) == 101
    assert not measurements["timestamp"].between(40, 59).any()
    assert list(measurements) == ["track_id", "timestamp", "x", "y"]
    np.testing.assert_allclose(truth["x_true"], 1.5 * truth["timestamp"])
    np.testing.assert_allclose(truth["y_true"], 20 + 0.65 * truth["timestamp"])
    np.testing.assert_allclose(truth[["vx_true", "vy_true"]], np.tile([1.5, 0.65], (121, 1)))
    np.testing.assert_array_equal(truth[["ax_true", "ay_true"]], 0)
    np.testing.assert_array_equal(truth[["x", "y"]], truth[["x_true", "y_true"]])
    different_gap, same_truth = generate_missed_detections(
        points=121, missing_start=45, missing_end=65
    )
    assert_frame_equal(truth, same_truth)
    common = measurements["timestamp"].isin(different_gap["timestamp"])
    assert_frame_equal(
        measurements.loc[common].reset_index(drop=True),
        different_gap.loc[different_gap["timestamp"].isin(measurements["timestamp"])].reset_index(
            drop=True
        ),
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dated", [False, True])
def test_coasting_transitions_age_reacquisition_and_unmodified_updates(method, dated):
    measurements, truth = scenario(dated)
    before = measurements.copy(deep=True)
    timestamps = truth["timestamp"]
    assert isinstance(timestamps, pd.Series)
    result = coast_track(measurements, timestamps, estimator=method, truth=truth)
    output = result.tracks
    assert output is not None and result.events is not None
    assert len(output) == len(truth)
    assert output["timestamp"].equals(truth["timestamp"])
    assert output["track_id"].equals(truth["track_id"])
    assert output["status"].iloc[39] == "Tracked"
    assert (output["status"].iloc[40:60] == "Coasting").all()
    assert output["status"].iloc[60] == "Reacquired"
    assert output["status"].iloc[61] == "Tracked"
    np.testing.assert_array_equal(output["coast_age_s"].iloc[40:60], np.arange(1, 21))
    assert output["coast_age_s"].iloc[60] == 0
    assert result.metrics["Missed updates"] == 20
    assert result.metrics["Missing duration (s)"] == 20
    assert result.metrics["Max coast age (s)"] == 21
    assert result.events["event"].tolist() == ["Coast start", "Reacquired / coast end"]
    assert result.events["coast_age_s"].tolist() == [1, 21]
    assert result.events["timestamp"].tolist() == [
        truth["timestamp"].iloc[40],
        truth["timestamp"].iloc[60],
    ]
    # Sparse estimator updates (including covariance evolution across the gap) remain exact.
    estimate = METHODS[method](measurements).tracks
    assert estimate is not None
    columns = ["track_id", "timestamp", "x", "y", "vx", "vy"]
    if method == "Kalman CA":
        columns += ["ax", "ay"]
    assert_frame_equal(
        output.loc[output["measurement_available"], columns].reset_index(drop=True),
        estimate[columns].reset_index(drop=True),
    )
    assert_frame_equal(measurements, before)
    # Error before the returning observation is distinct from error after its update.
    endpoint = predict_state(
        estimate.iloc[:40], estimator=method, reference_time=truth["timestamp"].iloc[60]
    ).tracks
    assert endpoint is not None
    assert result.metrics["Coasting endpoint error (m)"] == pytest.approx(
        prediction_endpoint_error(endpoint.iloc[[0]], truth)
    )
    assert result.metrics["Reacquisition error (m)"] == pytest.approx(
        prediction_endpoint_error(output.iloc[[60]], truth)
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dated", [False, True])
def test_gap_is_causal_and_uses_existing_motion_propagation(method, dated):
    measurements, truth = scenario(dated)
    timestamps = truth["timestamp"]
    assert isinstance(timestamps, pd.Series)
    reference = timestamps.iloc[59]
    original = coast_track(measurements, timestamps, estimator=method).tracks
    changed = measurements.copy()
    changed.loc[changed["timestamp"] > reference, ["x", "y"]] += 10000
    altered = coast_track(changed, timestamps, estimator=method).tracks
    prefix = coast_track(measurements.iloc[:40], timestamps.iloc[:60], estimator=method).tracks
    assert original is not None and altered is not None and prefix is not None
    assert_frame_equal(original.iloc[:60], altered.iloc[:60])
    assert_frame_equal(original.iloc[:60], prefix)
    estimated = METHODS[method](measurements.iloc[:40]).tracks
    assert estimated is not None
    projected = predict_state(estimated, estimator=method, horizon=20).tracks
    assert projected is not None
    np.testing.assert_allclose(
        original[["x", "y", "vx", "vy"]].iloc[59], projected[["x", "y", "vx", "vy"]].iloc[-1]
    )


def test_irregular_timeline_no_truth_and_short_tracks():
    measurement = pd.DataFrame(
        {
            "track_id": "a",
            "timestamp": [10.0, 11.0, 15.0],
            "x": [0.0, 2.0, 10.0],
            "y": [0.0, 0.0, 0.0],
        }
    )
    result = coast_track(measurement, pd.Series([10.0, 11.0, 11.5, 13.0, 15.0]))
    assert result.tracks is not None
    assert result.tracks["coast_age_s"].tolist() == [0, 0, 0.5, 2, 0]
    assert result.metrics["Coasting endpoint error (m)"] == "N/A"
    assert result.metrics["Reacquisition error (m)"] == "N/A"
    single = coast_track(measurement.iloc[:1], pd.Series([10.0]))
    assert single.tracks is not None and single.tracks["status"].tolist() == ["Tracked"]
    assert single.events is not None and single.events.empty
    trailing = coast_track(measurement.iloc[:1], pd.Series([10.0, 12.0, 14.0]))
    assert trailing.tracks is not None
    assert trailing.tracks["status"].tolist() == ["Tracked", "Coasting", "Coasting"]
    np.testing.assert_array_equal(trailing.tracks[["x", "y"]], 0)
    assert trailing.metrics["Reacquisition error (m)"] == "N/A"


def test_invalid_schedule_parameters_and_intervals():
    measurements, truth = scenario()
    timestamps = truth["timestamp"]
    assert isinstance(timestamps, pd.Series)
    for times in [pd.Series([], dtype=float), pd.Series([1.0, 0.0]), timestamps.iloc[1:]]:
        with pytest.raises(ValueError):
            coast_track(measurements, times)
    with pytest.raises(ValueError, match="initial measurement"):
        coast_track(measurements.iloc[:0], timestamps)
    with pytest.raises(ValueError, match="same time type"):
        coast_track(measurements, pd.Series(pd.date_range("2026-01-01", periods=121)))
    for kwargs in [
        {"estimator": "unknown"},
        {"measurement_std": 0},
        {"estimator": "Alpha-Beta", "alpha": 0},
    ]:
        with pytest.raises(ValueError):
            coast_track(measurements, timestamps, **kwargs)
    for start, end in [(0, 40), (60, 40), (40, 120), (np.nan, 40), (40, 40)]:
        with pytest.raises(ValueError, match="interval"):
            generate_missed_detections(missing_start=start, missing_end=end)


def test_multiple_gaps_use_the_previous_observation_and_reset_age():
    frame = pd.DataFrame(
        {"track_id": "a", "timestamp": [1.0, 3.5, 4.0, 8.0], "x": [0, 5, 6, 14], "y": 0}
    )
    timeline = pd.Series([1.0, 1.5, 2.0, 3.5, 4.0, 4.5, 8.0, 8.1, 9.1])
    result = coast_track(frame, timeline)
    assert result.events is not None and result.tracks is not None
    np.testing.assert_allclose(result.events["coast_age_s"], [0.5, 2.5, 0.5, 4.0, 0.1])
    np.testing.assert_allclose(result.tracks["coast_age_s"], [0, 0.5, 1, 0, 0, 0.5, 0, 0.1, 1.1])
    assert result.metrics["Missing duration (s)"] == pytest.approx(6.5)
    assert result.metrics["Max coast age (s)"] == 4


def test_plot_and_timeline_reveal_coasting_and_reacquisition_without_future_markers():
    measurements, truth = scenario()
    timestamps = truth["timestamp"]
    assert isinstance(timestamps, pd.Series)
    result = coast_track(measurements, timestamps, truth=truth)
    timeline = Timeline.from_tracks(truth)
    assert timeline.step(39, 1) == 40
    for time, reacquired in [(39, 0), (50, 0), (60, 1)]:
        plot = trajectory_figure(
            measurements, result=result, truth=truth, function="State estimation", current_time=time
        ).to_plotly_json()
        traces = {t["name"]: t for t in plot["data"]}
        assert traces["Original / measurements"]["mode"] == "markers"
        assert traces["Coasting (prediction only)"]["line"]["dash"] == "dash"
        assert len(traces["Reacquired"]["customdata"]) == reacquired
        assert len(traces["Ground truth"]["customdata"]) == time + 1
        assert float(traces["Current estimated state"]["customdata"][0][1]) == time
        # The playback marker must not cover the reacquisition diamond underneath it.
        assert traces["Current estimated state"]["marker"]["symbol"] == "circle-open"
        assert plot["layout"]["yaxis"]["scaleanchor"] == "x"


def test_ui_coasting_playback_and_invalid_gap():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    choose_source(app, "Missed detections")
    assert not any(w.label == "Analysis" for w in app.selectbox)
    assert "Compare all" not in widget(app.selectbox, "Estimator").options
    assert not any(c.label == "Show prediction" for c in app.checkbox)
    widget(app.selectbox, "Estimator").select("Kalman CV").run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert len(app.metric) == 6
    widget(app.toggle, "Playback").set_value(True).run()
    for time, status in [
        (44.7, "Tracked"),
        (50.0, "Coasting"),
        (65.1, "Reacquired"),
        (66.0, "Tracked"),
    ]:
        widget(app.slider, "Timeline (elapsed seconds)").set_value(time).run()
        assert not app.exception and not app.error
        assert any(f"Track status: {status}" in c.value for c in app.caption)
    plot = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert "Reacquired" in [t["name"] for t in plot["data"]]
    widget(app.slider, "Missing interval (s)").set_value((45.0, 45.0)).run()
    assert app.error and not app.exception and widget(app.button, "Run").disabled
