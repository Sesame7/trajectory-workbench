import json
from io import BytesIO

import streamlit as st
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from data.csv_import import load_coverage_csv
from tests.helpers import APP, widget


def plot(app):
    return json.loads(app.get("plotly_chart")[0].proto.spec)


def test_example_maps_use_the_right_clock_and_full_run_footprints(monkeypatch):
    downloads: list[bytes] = []
    download_button = st.download_button

    def capture(label, data, **kwargs):
        assert kwargs["file_name"] == "coverage_route.csv"
        downloads.append(data)
        return download_button(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Rectangle").run()
    widget(app.selectbox, "Coverage evaluation").select("Example recording").run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Planned coverage (%)").value == "100.00"
    assert widget(app.metric, "Recorded coverage (%)").value == "85.00"
    assert widget(app.metric, "Plan only (m²)").value == "1,440.00"
    assert widget(app.metric, "Recorded repeat (%)").value == "2.50"
    assert_frame_equal(load_coverage_csv(downloads[-1]), app.dataframe[0].value)
    chart = plot(app)
    assert {s["name"] for s in chart["layout"]["shapes"]} == {"Both routes", "Plan only"}
    assert chart["layout"]["yaxis"]["scaleanchor"] == "x"
    assert {"Planned passes", "Recorded passes", "Transit"} <= {t["name"] for t in chart["data"]}
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 12
    history = plot(app)
    assert history["layout"]["shapes"] == chart["layout"]["shapes"]
    assert "Recorded passes" not in {t["name"] for t in history["data"]}
    assert history["data"][-1]["customdata"][0][0] == "01"
    widget(app.radio, "Coverage map").set_value("Recorded").run()
    assert widget(app.toggle, "Playback").value
    assert {s["name"] for s in plot(app)["layout"]["shapes"]} == {
        "Covered area",
        "Uncovered area",
        "Repeated coverage",
    }
    widget(app.radio, "Coverage map").set_value("Plan").run()
    assert not widget(app.toggle, "Playback").value
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 24
    assert widget(app.metric, "Recorded coverage (%)").value == "85.00"
    assert downloads and len(set(downloads)) == 1
    widget(app.number_input, "Swath width (m)").set_value(6.0).run()
    assert not app.metric and not app.toggle and not app.get("download_button")
    assert not app.exception


def test_polygon_editing_preview_errors_and_hole_crossing_on_a_datetime_log(monkeypatch):
    upload = BytesIO(
        b"track_id,timestamp,x,y,pass_id\n"
        b"A,2026-03-01T12:00:00Z,0,30,\nA,2026-03-01T12:00:05Z,100,30,01\n"
    )
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Data source").select("Polygon (WKT)").run()
    assert widget(app.selectbox, "Function").value == "Coverage planning"
    assert "Excluded obstacle" in {trace["name"] for trace in plot(app)["data"]}
    widget(app.selectbox, "Coverage evaluation").select("Recorded CSV").run()
    widget(app.button, "Run").click().run()
    assert not app.error and not app.exception
    assert widget(app.metric, "Outside target (m)").value == "20.00"
    assert "Outside target" in {trace["name"] for trace in plot(app)["data"]}
    assert "Figure-eight crossing" not in {trace["name"] for trace in plot(app)["data"]}
    events = app.dataframe[0].value
    assert events["pass_id"].tolist() == ["01"]
    assert events["start_timestamp"].iloc[0].hour == 12
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert any("2026-03-01 12:00:05+00:00" in c.value for c in app.caption)
    widget(app.text_area, "Polygon WKT (m)").set_value("POLYGON ((0 0,1 0,1 1))").run()
    assert app.error and widget(app.button, "Run").disabled
    assert not app.toggle and not app.metric and not app.get("download_button")
    assert not app.session_state["trajectory_clock"].playing
    polygon = "POLYGON ((0 0, 100 0, 100 40, 0 40, 0 0))"
    widget(app.text_area, "Polygon WKT (m)").set_value(polygon).run()
    assert not app.error and not app.metric
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Outside target (m)").value == "0.00"
    assert widget(app.metric, "Recorded coverage (%)").value == "25.00"


def test_recorded_csv_selects_one_track_and_invalidates_results_on_content_changes(monkeypatch):
    upload: list[BytesIO | None] = [None]
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload[0])
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Rectangle").run()
    widget(app.selectbox, "Coverage evaluation").select("Recorded CSV").run()
    assert widget(app.button, "Run").disabled
    upload[0] = BytesIO(b"track_id,timestamp,x,y\nA,0,0,5\nB,3,0,5\nA,5,120,5\nB,8,55,5\n")
    app.run()
    assert any("No pass_id column" in c.value for c in app.caption)
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Recorded coverage (%)").value == "12.50"
    assert widget(app.metric, "Recorded repeat (%)").value == "N/A"
    widget(app.selectbox, "Recorded track").select("B").run()
    assert not app.metric
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Recorded coverage (%)").value == "6.25"
    upload[0] = BytesIO(b"track_id,timestamp,x,y\nB,3,0,5\nB,8,120,5\n")
    app.run()
    assert not app.metric and not app.get("download_button")
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Recorded coverage (%)").value == "12.50"
    upload[0] = BytesIO(b"track_id,timestamp,x,y\nB,3,0,5\nB,1,120,5\n")
    app.run()
    assert "strictly increasing" in app.error[0].value
    assert widget(app.button, "Run").disabled
    assert not app.exception and not app.metric and not app.get("download_button")
    upload[0] = BytesIO(b"track_id,timestamp,x,y,pass_id\nB,3,0,5,1\nB,8,120,5,1\n")
    app.run()
    assert "first pass_id" in app.error[0].value
    assert widget(app.button, "Run").disabled
