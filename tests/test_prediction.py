import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms.estimation import alpha_beta, compare_estimators, estimate_kalman_cv, kalman_ca
from algorithms.prediction import predict_state, prediction_endpoint_error
from data.csv_import import load_csv_trajectory
from data.generators import generate_track
from tests.helpers import APP, widget
from visualization.trajectory_plot import trajectory_figure


def state_track(dated=False):
    stamps = [10.0, 12.0]
    if dated:
        stamps = pd.Timestamp("2026-01-01", tz="Asia/Shanghai") + pd.to_timedelta(stamps, unit="s")
    return pd.DataFrame(
        {
            "track_id": "001",
            "timestamp": stamps,
            "x": [1.0, 5.0],
            "y": [4.0, 2.0],
            "vx": [2.0, 2.0],
            "vy": [-1.0, -1.0],
            "ax": [0.5, 0.5],
            "ay": [-0.25, -0.25],
        }
    )


@pytest.mark.parametrize("estimator", ["Alpha-Beta", "Kalman CV", "Kalman CA"])
@pytest.mark.parametrize("dated", [False, True])
def test_propagation_and_numeric_datetime_timestamps(estimator, dated):
    states = state_track(dated)
    before = states.copy(deep=True)
    result = predict_state(states, estimator=estimator, horizon=5)
    output = result.tracks
    assert output is not None and len(output) == 51
    assert output["track_id"].tolist() == ["001"] * 51
    start = states["timestamp"].iloc[-1]
    elapsed = (
        (output["timestamp"] - start).dt.total_seconds().to_numpy()
        if dated
        else output["timestamp"].to_numpy() - start
    )
    np.testing.assert_allclose(elapsed, np.linspace(0, 5, 51))
    acceleration = np.array([0.5, -0.25]) if estimator == "Kalman CA" else np.zeros(2)
    expected = [5, 2] + elapsed[:, None] * [2, -1] + 0.5 * elapsed[:, None] ** 2 * acceleration
    np.testing.assert_allclose(output[["x", "y"]], expected)
    np.testing.assert_allclose(output[["vx", "vy"]], [2, -1] + elapsed[:, None] * acceleration)
    if dated:
        assert output["timestamp"].dt.tz == states["timestamp"].dt.tz
    if estimator == "Kalman CA":
        np.testing.assert_allclose(output[["ax", "ay"]], np.tile(acceleration, (51, 1)))
    assert_frame_equal(states, before)


@pytest.mark.parametrize("estimator", ["Alpha-Beta", "Kalman CV", "Kalman CA"])
def test_between_samples_uses_only_latest_state_and_advances_to_exact_reference(estimator):
    states = state_track()
    states.loc[1, ["x", "y", "vx", "vy", "ax", "ay"]] = 9999
    output = predict_state(states, estimator=estimator, horizon=2, reference_time=11).tracks
    assert output is not None
    acceleration = np.array([0.5, -0.25]) if estimator == "Kalman CA" else np.zeros(2)
    np.testing.assert_allclose(output[["x", "y"]].iloc[0], [3, 3] + 0.5 * acceleration)
    np.testing.assert_allclose(output[["x", "y"]].iloc[-1], [7, 1] + 4.5 * acceleration)
    assert [output["timestamp"].iloc[0], output["timestamp"].iloc[-1]] == [11, 13]


@pytest.mark.parametrize("estimator", [alpha_beta, estimate_kalman_cv, kalman_ca])
@pytest.mark.parametrize("dated", [False, True])
def test_prediction_is_independent_of_future_measurements(estimator, dated):
    track = generate_track("Piecewise maneuver", noise_std=3)
    if dated:
        timestamps = track["timestamp"]
        assert isinstance(timestamps, pd.Series)
        track["timestamp"] = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(
            timestamps, unit="s"
        )
    reference = track["timestamp"].iloc[100]
    altered = track.copy(deep=True)
    altered.loc[altered["timestamp"] > reference, ["x", "y"]] += 10000
    outputs = []
    for data in (track, altered, track.iloc[:101]):
        result = estimator(data)
        assert result.tracks is not None
        prediction = predict_state(
            result.tracks,
            estimator=result.metadata["estimator"],
            horizon=10,
            reference_time=reference,
        ).tracks
        assert prediction is not None
        outputs.append(prediction)
    assert_frame_equal(outputs[0], outputs[1])
    assert_frame_equal(outputs[0], outputs[2])


@pytest.mark.parametrize("dated", [False, True])
def test_endpoint_scoring_interpolates_truth_only_within_its_interval(dated):
    states = state_track(dated)
    start = states["timestamp"].iloc[0]
    truth = states.assign(x_true=[1, 9], y_true=[4, 4])
    before = truth.copy(deep=True)
    # CV endpoint at t=11 is (3,3), interpolated truth is (5,4).
    predicted = predict_state(states, estimator="Kalman CV", horizon=1, reference_time=start).tracks
    assert predicted is not None
    assert prediction_endpoint_error(predicted, truth) == pytest.approx(np.sqrt(5))
    # Exactly the last truth time is eligible, and its recorded truth is used.
    predicted = predict_state(states, estimator="Kalman CV", horizon=2, reference_time=start).tracks
    assert predicted is not None
    assert prediction_endpoint_error(predicted, truth) == pytest.approx(np.sqrt(20))
    beyond = predict_state(states, estimator="Kalman CV", horizon=0.1).tracks
    assert beyond is not None and prediction_endpoint_error(beyond, truth) is None
    assert prediction_endpoint_error(predicted, truth.drop(columns="x_true")) is None
    assert prediction_endpoint_error(predicted, truth.assign(track_id="different")) is None
    assert prediction_endpoint_error(predicted, None) is None
    assert_frame_equal(truth, before)


def test_datetime_prediction_and_truth_error_use_sub_microsecond_elapsed_time():
    start = pd.Timestamp("2026-01-01T00:00:00.000000123Z")
    reference = pd.Timestamp("2026-01-01T00:00:00.000000523Z")
    assert isinstance(reference, pd.Timestamp)
    states = state_track().iloc[[0]].assign(timestamp=start, x=0, y=0, vx=1e6, vy=0.0)
    output = predict_state(
        states, estimator="Kalman CV", reference_time=reference, horizon=1e-6
    ).tracks
    assert output is not None
    assert output["x"].iloc[0] == pytest.approx(0.4)
    truth = state_track().assign(
        timestamp=pd.to_datetime(
            ["2026-01-01T00:00:00.000000123Z", "2026-01-01T00:00:00.000002123Z"]
        ),
        x_true=[0, 2],
        y_true=[0, 0],
    )
    assert prediction_endpoint_error(output, truth) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("horizon", [0, -1, np.nan, np.inf, True])
def test_invalid_horizon(horizon):
    with pytest.raises(ValueError, match="horizon"):
        predict_state(state_track(), estimator="Kalman CV", horizon=horizon)


def test_short_invalid_states_references_and_unrepresentable_times():
    with pytest.raises(ValueError, match="at least one"):
        predict_state(state_track().iloc[:0], estimator="Kalman CV")
    assert predict_state(state_track().iloc[:1], estimator="Kalman CV").tracks is not None
    with pytest.raises(ValueError, match="requires columns"):
        predict_state(state_track().drop(columns="vx"), estimator="Kalman CV")
    with pytest.raises(ValueError, match="finite"):
        predict_state(state_track().assign(vx=np.nan), estimator="Kalman CV")
    for reference, message in [(9, "No estimated state"), (np.nan, "finite"), (np.inf, "finite")]:
        with pytest.raises(ValueError, match=message):
            predict_state(state_track(), estimator="Kalman CV", reference_time=reference)
    with pytest.raises(ValueError, match="same time type"):
        predict_state(state_track(True), estimator="Kalman CV", reference_time=11)
    with pytest.raises(ValueError, match="requires Alpha-Beta"):
        predict_state(state_track(), estimator="unknown")
    with pytest.raises(ValueError, match="precision/range"):
        predict_state(state_track().assign(timestamp=[1e16, 1e16 + 2]), estimator="Kalman CV")


def test_csv_without_truth_and_prediction_plot_integration():
    track = load_csv_trajectory(b"track_id,timestamp,x,y\na,0,0,0\na,2,4,2\na,4,8,4\n")
    result = estimate_kalman_cv(track)
    assert result.tracks is not None
    prediction = predict_state(
        result.tracks, estimator="Kalman CV", horizon=10, reference_time=2
    ).tracks
    assert prediction is not None
    assert prediction_endpoint_error(prediction, track) is None
    plot = trajectory_figure(
        track, result=result, function="State estimation", current_time=2, prediction=prediction
    ).to_plotly_json()
    traces = {trace["name"]: trace for trace in plot["data"]}
    assert len(traces["Kalman CV estimate"]["customdata"]) == 2
    assert len(traces["Prediction"]["customdata"]) == 51
    assert traces["Prediction"]["line"]["dash"] == "dash"
    assert plot["layout"]["yaxis"]["scaleanchor"] == "x"
    assert plot["layout"]["xaxis"]["range"][1] > prediction["x"].max()
    comparison = trajectory_figure(
        track,
        comparison=compare_estimators(track),
        function="State estimation",
        prediction=prediction,
    ).to_plotly_json()
    assert "Prediction" not in [trace["name"] for trace in comparison["data"]]


def prediction_trace(app):
    plot = json.loads(app.get("plotly_chart")[0].proto.spec)
    return next(trace for trace in plot["data"] if trace["name"] == "Prediction")


@pytest.mark.parametrize("method", ["Alpha-Beta", "Kalman CV", "Kalman CA"])
def test_ui_prediction_playback_controls_and_comparison_regression(method):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Piecewise maneuver").run()
    widget(app.selectbox, "Algorithm").select(method).run()
    assert not widget(app.checkbox, "Show prediction").value
    widget(app.button, "Run").click().run()
    metrics = [(m.label, m.value) for m in app.metric]
    widget(app.checkbox, "Show prediction").check().run()
    assert not app.exception and not app.error
    trace = prediction_trace(app)
    assert [float(trace["customdata"][i][1]) for i in [0, -1]] == [120, 130]
    assert any("Endpoint prediction error: N/A" in c.value for c in app.caption)
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(30.1).run()
    trace = prediction_trace(app)
    assert float(trace["customdata"][0][1]) == pytest.approx(30.1)
    assert any(
        "Endpoint prediction error:" in c.value and "N/A" not in c.value for c in app.caption
    )
    widget(app.number_input, "Prediction horizon (seconds)").set_value(5.0).run()
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 30.1
    assert float(prediction_trace(app)["customdata"][-1][1]) == pytest.approx(35.1)
    assert [(m.label, m.value) for m in app.metric] == metrics
    widget(app.checkbox, "Compare estimators").check().run()
    assert not any(c.label == "Show prediction" for c in app.checkbox)
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    plot = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert "Prediction" not in [trace["name"] for trace in plot["data"]]
    assert len(app.dataframe[0].value) == 3


def test_ui_csv_datetime_prediction_without_truth(monkeypatch):
    content = BytesIO(
        b"track_id,timestamp,x,y\na,2026-01-01T00:00:00Z,0,0\na,2026-01-01T00:00:02Z,4,2\n"
    )
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: content)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Data source").select("CSV").run()
    widget(app.selectbox, "Function").select("State estimation").run()
    widget(app.checkbox, "Show prediction").check().run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert prediction_trace(app)["customdata"][-1][1] == "2026-01-01 00:00:12+00:00"
    assert any("Endpoint prediction error: N/A" in c.value for c in app.caption)
