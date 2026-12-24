import json
from io import BytesIO

import pytest
from streamlit.testing.v1 import AppTest

from data.generators import generate_area, generate_track
from tests.helpers import APP, widget
from visualization.trajectory_plot import trajectory_figure


@pytest.mark.parametrize(
    ("dataset", "function", "metric", "value"),
    [
        ("Figure eight", "Simplification", "Output points", "60"),
        ("Noisy constant velocity", "Filtering", "Measurements", "401"),
        ("Figure eight", "Pattern detection", "Detected", "Yes"),
        ("Circle", "Pattern detection", "Detected", "No"),
        ("Rectangle", "Coverage planning", "Survey passes", "8"),
        ("Concave area", "Coverage planning", "Area (m²)", "8,250.00"),
        ("Area with obstacle", "Coverage planning", "Area (m²)", "8,700.00"),
    ],
)
def test_ui_runs_each_demo(dataset, function, metric, value):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select(dataset).run()
    widget(app.selectbox, "Function").select(function).run()
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert not app.error
    assert widget(app.metric, metric).value == value
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert chart["layout"]["yaxis"]["scaleanchor"] == "x"
    assert chart["layout"]["yaxis"]["scaleratio"] == 1
    assert len(chart["data"]) >= 2


def test_changed_controls_hide_stale_results_and_reset_defaults():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.button, "Run").click().run()
    assert app.metric
    widget(app.number_input, "Target points").set_value(20).run()
    assert not app.exception
    assert not app.metric
    assert "press Run" in app.info[0].value
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Output points").value == "20"
    widget(app.selectbox, "Synthetic dataset").select("Area with obstacle").run()
    assert not app.metric
    widget(app.button, "Reset").click().run()
    assert not app.exception
    assert widget(app.selectbox, "Synthetic dataset").value == "Figure eight"
    assert widget(app.selectbox, "Function").value == "Simplification"
    assert widget(app.number_input, "Target points").value == 60
    assert not app.metric


def test_lttb_bucket_strategy_on_irregular_dataset():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Irregular sampling").run()
    assert widget(app.selectbox, "Bucket strategy").value == "Equal sample count"
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Output points").value == "60"
    widget(app.selectbox, "Bucket strategy").select("Equal time span (exact count)").run()
    assert not app.metric
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Output points").value == "60"
    assert widget(app.metric, "Mean selected interval (s)").value == "2.03"
    assert widget(app.metric, "Max selected interval (s)")
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert chart["layout"]["yaxis"]["scaleanchor"] == "x"
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(90.0).run()
    assert not app.exception
    widget(app.button, "Reset").click().run()
    assert widget(app.selectbox, "Bucket strategy").value == "Equal sample count"


@pytest.mark.parametrize("method", ["Alpha-Beta", "Kalman CV", "Kalman CA"])
def test_state_estimation_synthetic_workflow_and_stale_results(method):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select(
        "Constant acceleration" if method == "Kalman CA" else "Noisy constant velocity"
    ).run()
    widget(app.selectbox, "Function").select("State estimation").run()
    widget(app.selectbox, "Algorithm").select(method).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Measurements").value == "401"
    for name in [
        "Position RMSE (m)",
        "Velocity RMSE (m/s)",
        "Mean position error (m)",
        "Max position error (m)",
        "Runtime (ms)",
    ]:
        assert widget(app.metric, name).value != "N/A"
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert f"{method} estimate" in [trace["name"] for trace in chart["data"]]
    assert "Ground truth" in [trace["name"] for trace in chart["data"]]
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert not app.exception
    assert any("Current timestamp: 0.30 s" in caption.value for caption in app.caption)
    widget(app.selectbox, "Algorithm").select(
        "Kalman CV" if method != "Kalman CV" else "Alpha-Beta"
    ).run()
    assert not app.metric
    assert not widget(app.toggle, "Playback").value


@pytest.mark.parametrize("method", ["Alpha-Beta", "Kalman CV", "Kalman CA"])
def test_state_estimation_csv_without_truth(method, monkeypatch):
    content = BytesIO(b"track_id,timestamp,x,y\na,10,0,0\na,12,4,2\na,15,10,5\n")
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: content)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Data source").select("CSV").run()
    widget(app.selectbox, "Function").select("State estimation").run()
    widget(app.selectbox, "Algorithm").select(method).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Measurements").value == "3"
    for name in [
        "Position RMSE (m)",
        "Velocity RMSE (m/s)",
        "Mean position error (m)",
        "Max position error (m)",
    ]:
        assert widget(app.metric, name).value == "N/A"
    assert app.dataframe[0].value["timestamp"].tolist() == [10, 12, 15]
    assert {"vx", "vy"}.issubset(app.dataframe[0].value.columns)
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert "Ground truth" not in [trace["name"] for trace in chart["data"]]


def test_preview_plots_have_equal_physical_axes_and_no_smoothing():
    for figure in [trajectory_figure(generate_track()), trajectory_figure(area=generate_area())]:
        plot = figure.to_plotly_json()
        layout = plot["layout"]
        assert layout["yaxis"]["scaleanchor"] == "x"
        assert layout["yaxis"]["scaleratio"] == 1
        assert layout["xaxis"]["title"]["text"] == "X (m)"
        assert layout["yaxis"]["title"]["text"] == "Y (m)"
        assert all(trace.get("line", {}).get("shape") != "spline" for trace in plot["data"])


def test_dataset_recommendation_persists_through_run_and_sample_count_decreases():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Noisy constant velocity").run()
    assert widget(app.selectbox, "Function").value == "Filtering"
    widget(app.button, "Run").click().run()
    assert widget(app.selectbox, "Function").value == "Filtering"
    assert widget(app.metric, "Filtered RMSE (m)")
    widget(app.selectbox, "Synthetic dataset").select("Figure eight").run()
    widget(app.number_input, "Target points").set_value(300).run()
    widget(app.slider, "Samples").set_value(101).run()
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert widget(app.metric, "Output points").value == "101"


def test_playback_seeking_steps_and_static_results_are_independent():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.button, "Run").click().run()
    original_metrics = [(metric.label, metric.value) for metric in app.metric]
    widget(app.toggle, "Playback").set_value(True).run()
    assert not app.exception
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 0.0
    assert widget(app.selectbox, "Playback speed").value == 1.0
    assert widget(app.button, "Previous").disabled
    widget(app.button, "Next").click().run()
    assert widget(app.slider, "Timeline (elapsed seconds)").value == pytest.approx(0.3)
    widget(app.slider, "Timeline (elapsed seconds)").set_value(30.0).run()
    assert any("Current timestamp: 30.00 s" in caption.value for caption in app.caption)
    widget(app.selectbox, "Playback speed").select(5.0).run()
    widget(app.button, "Play").click().run()
    assert widget(app.button, "Pause")
    widget(app.button, "Pause").click().run()
    assert not app.session_state["trajectory_clock"].playing
    widget(app.button, "Previous").click().run()
    assert not app.exception
    assert [(metric.label, metric.value) for metric in app.metric] == original_metrics
    widget(app.toggle, "Playback").set_value(False).run()
    assert not any(slider.label == "Timeline (elapsed seconds)" for slider in app.slider)
    assert not app.session_state["trajectory_clock"].playing
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert "Current position (sample)" not in [trace["name"] for trace in chart["data"]]


def test_playback_resets_on_inputs_run_and_reset_and_is_available_for_coverage_route():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(60.0).run()
    widget(app.button, "Run").click().run()
    assert not widget(app.toggle, "Playback").value
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Play").click().run()
    widget(app.selectbox, "Synthetic dataset").select("Circle").run()
    assert not app.session_state["trajectory_clock"].playing
    assert not widget(app.toggle, "Playback").value
    widget(app.selectbox, "Synthetic dataset").select("Area with obstacle").run()
    assert not app.toggle
    widget(app.button, "Run").click().run()
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 24.0
    widget(app.button, "Reset").click().run()
    assert not app.exception
    assert not widget(app.toggle, "Playback").value
    assert app.session_state["trajectory_clock"].position == 0


def test_coverage_swath_width_control_updates_metrics_and_plot():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Rectangle").run()
    assert widget(app.number_input, "Lane spacing (m)").value == 10.0
    width = widget(app.number_input, "Swath width (m)")
    assert width.value == 10.0
    width.set_value(6.0).run()
    widget(app.button, "Run").click().run()

    assert not app.exception and not app.error
    assert widget(app.metric, "Survey passes").value == "8"
    assert widget(app.metric, "Swath coverage (%)").value == "60.00"
    assert widget(app.metric, "Repeated coverage (%)").value == "0.00"
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert {shape["name"] for shape in chart["layout"]["shapes"]} == {
        "Covered area",
        "Uncovered area",
    }


def test_csv_selection_playback_and_file_changes_clear_stale_results(monkeypatch):
    upload = [BytesIO(b"track_id,timestamp,x,y\na,10,0,0\nb,50,4,5\na,12,2,1\nb,55,6,8\n")]
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: upload[0])
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Data source").select("CSV").run()
    assert not app.exception
    assert not app.error
    assert any("4 rows · 2 tracks · 2 selected rows" in c.value for c in app.caption)
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Output points").value == "2"
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert any("Current timestamp: 12.00 s" in c.value for c in app.caption)
    widget(app.selectbox, "Selected track").select("b").run()
    assert not app.metric
    assert not widget(app.toggle, "Playback").value
    assert set(app.dataframe[0].value["track_id"]) == {"b"}
    widget(app.selectbox, "Function").select("Filtering").run()
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Measurements").value == "2"
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Play").click().run()
    upload[0] = BytesIO(b"track_id,timestamp,x,y\nb,100,20,30\nb,107,21,32\n")
    app.run()
    assert not app.metric
    assert not app.session_state["trajectory_clock"].playing
    assert app.dataframe[0].value["x"].tolist() == [20, 21]
    upload[0] = BytesIO(b"track_id,timestamp,x,y\na,0,invalid,2\n")
    app.run()
    assert not app.exception
    assert "Column 'x' must contain finite numeric coordinates" in app.error[0].value
    assert widget(app.button, "Run").disabled
    assert not app.metric
    assert not app.toggle
    widget(app.button, "Reset").click().run()
    assert widget(app.selectbox, "Data source").value == "Synthetic"
    assert widget(app.selectbox, "Synthetic dataset").value == "Figure eight"


def test_csv_datetime_preview_and_single_sample_are_usable(monkeypatch):
    upload = [BytesIO(b"track_id,timestamp,x,y\na,2026-01-01T00:00:00Z,1,2\n")]
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: upload[0])
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Data source").select("CSV").run()
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert widget(app.metric, "Output points").value == "1"
    widget(app.toggle, "Playback").set_value(True).run()
    assert widget(app.button, "Play").disabled
    assert any("Current timestamp: 2026-01-01 00:00:00+00:00" in c.value for c in app.caption)
    assert any("Timestamp: UTC datetime" in c.value for c in app.caption)
    upload[0] = BytesIO(
        b"track_id,timestamp,x,y\na,2026-01-01T00:00:00Z,1,2\na,2026-01-01T00:00:03Z,4,6\n"
    )
    app.run()
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert not app.exception
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 3.0
    assert any("Current timestamp: 2026-01-01 00:00:03+00:00" in c.value for c in app.caption)


def test_csv_without_file_is_safe_after_coverage(monkeypatch):
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: None)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Rectangle").run()
    widget(app.button, "Run").click().run()
    widget(app.selectbox, "Data source").select("CSV").run()
    assert not app.exception
    assert not app.error
    assert not app.metric
    assert not app.toggle
    assert widget(app.button, "Run").disabled
    assert widget(app.selectbox, "Function").value == "Simplification"
    assert "Choose a valid trajectory CSV" in app.info[0].value


def test_synthetic_resampling_statistics_and_parameter_changes():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert any("Points: **401**" in c.value for c in app.caption)
    widget(app.selectbox, "Function").select("Preprocessing").run()
    widget(app.number_input, "Target interval (s)").set_value(2.0).run()
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert not app.error
    assert widget(app.metric, "Input points").value == "401"
    assert widget(app.metric, "Output points").value == "61"
    assert widget(app.metric, "Runtime (ms)")
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert "Resampled trajectory" in [trace["name"] for trace in chart["data"]]
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert not app.exception
    assert any("Points: **401**" in c.value for c in app.caption)
    widget(app.number_input, "Target interval (s)").set_value(3.0).run()
    assert not app.metric
    assert not widget(app.toggle, "Playback").value


def test_csv_datetime_resampling_and_input_statistics(monkeypatch):
    content = BytesIO(
        b"track_id,timestamp,x,y\na,2026-01-01T00:00:00Z,0,0\n"
        b"a,2026-01-01T00:00:02Z,3,4\na,2026-01-01T00:00:05Z,3,10\n"
    )
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: content)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Data source").select("CSV").run()
    assert any("Path length: **11.000 m**" in c.value for c in app.caption)
    assert any("Mean speed: **2.200 m/s**" in c.value for c in app.caption)
    widget(app.selectbox, "Function").select("Preprocessing").run()
    widget(app.number_input, "Target interval (s)").set_value(2.0).run()
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert not app.error
    assert widget(app.metric, "Input points").value == "3"
    assert widget(app.metric, "Output points").value == "4"
    assert widget(app.metric, "Min output interval (s)").value == "1.00"
    output = app.dataframe[0].value
    assert output["timestamp"].dt.second.tolist() == [0, 2, 4, 5]
    assert any("Points: **3**" in c.value for c in app.caption)


@pytest.mark.parametrize("source", ["Synthetic", "CSV"])
def test_smoothing_methods_parameters_validation_and_playback(monkeypatch, source):
    content = BytesIO(
        b"track_id,timestamp,x,y\n"
        b"a,2026-01-01T00:00:00Z,0,0\na,2026-01-01T00:00:02Z,3,4\n"
        b"a,2026-01-01T00:00:05Z,3,10\na,2026-01-01T00:00:06Z,8,8\n"
        b"a,2026-01-01T00:00:09Z,10,12\n"
    )
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: content)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Data source").select(source).run()
    widget(app.selectbox, "Function").select("Smoothing").run()
    assert widget(app.selectbox, "Algorithm").value == "Moving Average"
    assert not any(w.label == "Polynomial order" for w in app.number_input)
    for method in ("Moving Average", "Savitzky–Golay"):
        widget(app.selectbox, "Algorithm").select(method).run()
        assert not app.metric
        widget(app.button, "Run").click().run()
        assert not app.exception
        assert not app.error
        assert widget(app.metric, "Output points").value == ("5" if source == "CSV" else "401")
        chart = json.loads(app.get("plotly_chart")[0].proto.spec)
        assert "Smoothed trajectory" in [trace["name"] for trace in chart["data"]]
        widget(app.toggle, "Playback").set_value(True).run()
        widget(app.button, "Next").click().run()
        assert not app.exception
        assert widget(app.metric, "Mean displacement (m)")
    widget(app.number_input, "Polynomial order").set_value(5).run()
    assert not app.metric
    assert not widget(app.toggle, "Playback").value
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert "Polynomial order" in app.error[0].value
    assert not app.metric
    widget(app.selectbox, "Algorithm").select("Moving Average").run()
    widget(app.number_input, "Window size (samples)").set_value(4).run()
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert "positive odd integer" in app.error[0].value
    widget(app.selectbox, "Function").select("Preprocessing").run()
    assert widget(app.selectbox, "Algorithm").value == "Uniform-time resampling"
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert not app.error


def test_outlier_rules_cleaning_events_and_stale_results():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Position spike").run()
    widget(app.selectbox, "Function").select("Outlier detection").run()
    assert widget(app.number_input, "Speed threshold (m/s)").disabled
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert not app.error
    assert widget(app.metric, "Detected anomalies").value == "2"
    assert len(app.dataframe[0].value) == 2  # Events
    assert len(app.dataframe[1].value) == 401  # Original Data
    widget(app.checkbox, "Show cleaned trajectory").set_value(True).run()
    assert not app.metric
    widget(app.button, "Run").click().run()
    assert len(app.dataframe[1].value) == 399
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(60.0).run()
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert "Detected anomalies" in [trace["name"] for trace in chart["data"]]
    widget(app.checkbox, "Speed").set_value(True).run()
    widget(app.checkbox, "Acceleration").set_value(True).run()
    assert not app.metric
    assert not widget(app.toggle, "Playback").value
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert widget(app.metric, "Max observed speed (m/s)")
    assert widget(app.metric, "Max observed acceleration (m/s²)")
    for label in ("Position jump", "Speed", "Acceleration"):
        widget(app.checkbox, label).set_value(False).run()
    widget(app.button, "Run").click().run()
    assert not app.exception
    assert "Enable at least one" in app.error[0].value
    assert not app.metric
