import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from data.generators import generate_area, generate_track
from visualization.trajectory_plot import trajectory_figure

APP = Path(__file__).resolve().parents[1] / "app.py"


def widget(elements, label):
    return next(element for element in elements if element.label == label)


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
