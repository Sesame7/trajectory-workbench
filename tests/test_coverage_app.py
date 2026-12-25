import json
from io import BytesIO
from types import SimpleNamespace

import pytest
import streamlit as st
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from data.coverage import load_polygon_wkt
from data.csv_import import load_coverage_csv
from tests.helpers import APP, choose_source, widget


def plot(app):
    return json.loads(app.get("plotly_chart")[0].proto.spec)


@pytest.fixture
def downloads(monkeypatch):
    files: list[bytes] = []
    download_button = st.download_button

    def capture(label, data, **kwargs):
        assert kwargs["file_name"] == "coverage_route.csv"
        files.append(data)
        return download_button(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    return files


def test_turn_diagnostics_reuse_the_plan_without_moving_the_playback_cursor(downloads):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Rectangle")
    widget(app.button, "Run").click().run()
    assert widget(app.number_input, "Turn radius (m)").value is None
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    original = app.dataframe[0].value
    run_id = app.session_state["run_id"]
    widget(app.number_input, "Turn radius (m)").set_value(5.0).run()
    assert app.success and "14" in app.success[0].value
    widget(app.number_input, "Turn radius (m)").set_value(6.0).run()
    assert not app.exception and not app.error
    assert "14 of 14" in app.warning[0].value
    conflicts = next(df.value for df in app.dataframe if "Issue" in df.value)
    assert len(conflicts) == 14
    assert app.session_state["run_id"] == run_id
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 24
    assert_frame_equal(original, app.dataframe[0].value)
    assert downloads and len(set(downloads)) == 1
    widget(app.number_input, "Lane spacing (m)").set_value(11.0).run()
    assert not app.metric and not app.toggle and not app.warning
    assert "Turn radius (m)" not in {w.label for w in app.number_input}


def test_local_sweep_choice_map_playback_and_invalidation(downloads):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "L-shaped site")
    assert widget(app.checkbox, "Reduce transit").value
    assert widget(app.radio, "Sweep strategy").value == "Local"
    widget(app.checkbox, "Return to start").check()
    widget(app.button, "Run").click().run()
    assert not app.error and not app.exception
    run_id = app.session_state["run_id"]
    assert widget(app.radio, "View plan").value == "Local sweeps"
    assert widget(app.metric, "Path length (m)").value == "1,064.33"
    assert any("14 → 8 passes" in c.value and "1,220.0 → 1,064.3 m" in c.value for c in app.caption)
    assert not any("Saved" in c.value for c in app.caption)
    layouts = next(df.value for df in app.dataframe if "Regions" in df.value)
    assert layouts.loc[layouts["Best"], "Local"].tolist() == ["90°"]
    angles = next(df.value for df in app.dataframe if "Best single" in df.value)
    assert angles.loc[angles["Best single"], "Angle (°)"].tolist() == [0]
    names = {t["name"] for t in plot(app)["data"]}
    assert {"Sweep split", "Survey passes", "Local passes", "Return"} <= names
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(130).run()
    assert any("Pass 5 of 8 · Local" in c.value for c in app.caption)
    assert {"Local passes", "Sweep split"} <= {t["name"] for t in plot(app)["data"]}
    assert downloads and len(set(downloads)) == 1
    local = downloads[-1]
    assert_frame_equal(load_coverage_csv(local), app.dataframe[0].value, check_exact=True)
    widget(app.number_input, "Turn radius (m)").set_value(6.0).run()
    assert "12 of 15" in app.warning[0].value
    assert any("Single angle 26 of 27 · Local sweeps 12 of 15" in c.value for c in app.caption)
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 130
    widget(app.radio, "View plan").set_value("Single angle").run()
    assert not widget(app.toggle, "Playback").value
    assert widget(app.metric, "Path length (m)").value == "1,220.00"
    assert "Sweep split" not in {t["name"] for t in plot(app)["data"]}
    assert "26 of 27" in app.warning[0].value
    assert downloads[-1] != local
    assert_frame_equal(load_coverage_csv(downloads[-1]), app.dataframe[0].value, check_exact=True)
    widget(app.radio, "View plan").set_value("Local sweeps").run()
    assert downloads[-1] == local
    assert app.session_state["run_id"] == run_id
    widget(app.radio, "Sweep strategy").set_value("Best angle").run()
    assert not app.metric and not app.toggle and not app.get("download_button")
    assert "View plan" not in {r.label for r in app.radio}
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Path length (m)").value == "1,220.00"
    assert "Sweep split" not in {t["name"] for t in plot(app)["data"]}
    choose_source(app, "Rectangle")
    assert "Local" not in widget(app.radio, "Sweep strategy").options
    assert widget(app.radio, "Sweep strategy").value == "Best angle"


def test_plan_switch_reuses_recorded_clock_and_updates_the_coverage_difference(
    monkeypatch, downloads
):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "L-shaped site")
    widget(app.radio, "Working footprint").set_value("Disc").run()
    widget(app.checkbox, "Return to start").check()
    widget(app.button, "Run").click().run()
    assert not app.warning
    widget(app.radio, "View plan").set_value("Single angle").run()
    assert "Single angle covers 96.87%" in app.warning[0].value
    upload = BytesIO(downloads[-1])
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    widget(app.selectbox, "Coverage evaluation").select("Recorded CSV").run()
    assert not app.metric and not app.toggle
    widget(app.button, "Run").click().run()
    run_id = app.session_state["run_id"]
    assert not app.error and not app.exception and not app.warning
    assert widget(app.radio, "View plan").value == "Local sweeps"
    assert widget(app.radio, "Coverage map").value == "Difference"
    assert widget(app.metric, "Planned coverage (%)").value == "98.71"
    assert widget(app.metric, "Recorded coverage (%)").value == "96.87"
    layouts = next(df.value for df in app.dataframe if "Regions" in df.value)
    assert not layouts.iloc[0]["Meets target"]
    assert layouts.loc[layouts["Best"], "Meets target"].all()
    routes = next(df.value for df in app.dataframe if "Metric" in df.value).set_index("Metric")
    assert routes.loc["Swath coverage (%)"].to_dict() == {
        "Single angle": "96.87",
        "Local sweeps": "98.71",
        "Recorded": "96.87",
    }
    assert widget(app.metric, "Plan only (m²)").value != "0.00"
    assert "Plan only" in {s["name"] for s in plot(app)["layout"]["shapes"]}
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    moment = widget(app.slider, "Timeline (elapsed seconds)").value
    assert isinstance(moment, (int, float)) and moment > 0
    widget(app.radio, "View plan").set_value("Single angle").run()
    assert widget(app.slider, "Timeline (elapsed seconds)").value == moment
    assert widget(app.metric, "Planned coverage (%)").value == "96.87"
    assert widget(app.metric, "Plan only (m²)").value == "0.00"
    assert widget(app.metric, "Recorded only (m²)").value == "0.00"
    assert "Plan only" not in {s["name"] for s in plot(app)["layout"]["shapes"]}
    assert downloads[-1] == upload.getvalue()
    widget(app.radio, "Coverage map").set_value("Plan").run()
    assert not widget(app.toggle, "Playback").value
    assert app.session_state["run_id"] == run_id
    choose_source(app, "Rectangle")
    assert widget(app.selectbox, "Coverage evaluation").value == "Recorded CSV"
    assert widget(app.radio, "Sweep strategy").value == "Best angle"
    assert not app.metric and not app.get("download_button")


def test_irregular_site_controls_and_contour_playback():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Irregular site")
    assert widget(app.checkbox, "Reduce transit").value
    assert "Add edge passes" not in {c.label for c in app.checkbox}
    obstacles = [t for t in plot(app)["data"] if t["name"] == "Excluded obstacle"]
    assert len(obstacles) == 4 and {t["legendgroup"] for t in obstacles} == {"obstacles"}
    assert sum(t["showlegend"] for t in obstacles) == 1
    widget(app.radio, "Working footprint").set_value("Disc").run()
    widget(app.checkbox, "Return to start").check().run()
    widget(app.button, "Run").click().run()
    assert not app.error and not app.exception
    assert any("Saved 864.6 m" in c.value for c in app.caption)
    assert any(
        "Nearest pass 497.8 m" in c.value and "Local search 488.9 m" in c.value for c in app.caption
    )
    assert widget(app.metric, "Swath coverage (%)").value == "88.47"
    widget(app.checkbox, "Add edge passes").check().run()
    assert not app.metric and not app.toggle and not app.get("download_button")
    widget(app.button, "Run").click().run()
    assert not app.error and not app.exception
    assert "Edge passes" in {t["name"] for t in plot(app)["data"]}
    assert any("7 edge passes" in c.value for c in app.caption)
    assert widget(app.metric, "Swath coverage (%)").value == "99.92"
    original = app.dataframe[0].value
    widget(app.toggle, "Playback").set_value(True).run()
    assert any("0.0 m² covered" in c.value for c in app.caption)
    widget(app.slider, "Timeline (elapsed seconds)").set_value(31).run()
    chart = plot(app)
    assert any("Pass 2 of 38" in c.value and "Edge" in c.value for c in app.caption)
    assert "Covered so far" in {s["name"] for s in chart["layout"]["shapes"]}
    assert "Covered area" not in {s["name"] for s in chart["layout"]["shapes"]}
    assert {"Planned route", "Survey passes", "Planned position"} <= {
        t["name"] for t in chart["data"]
    }
    assert_frame_equal(app.dataframe[0].value, original)
    assert widget(app.metric, "Swath coverage (%)").value == "99.92"
    widget(app.checkbox, "Reduce transit").uncheck().run()
    assert not app.toggle and not app.metric and not app.get("download_button")
    widget(app.checkbox, "Keep disc inside").uncheck().run()
    assert "Add edge passes" not in {c.label for c in app.checkbox}
    choose_source(app, "Rectangle")
    assert "Reduce transit" not in {c.label for c in app.checkbox}


def test_apply_validates_the_editor_draft_before_replacing_a_completed_run(monkeypatch):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Irregular site")
    widget(app.checkbox, "Return to start").check().run()
    widget(app.button, "Run").click().run()
    invalid = [[[0, 0], [5, 5], [0, 5], [5, 0]]]
    edit = SimpleNamespace(apply=invalid)
    monkeypatch.setattr("ui.area_editor._editor", lambda **kwargs: edit)
    widget(app.button, "Edit area").click().run()
    assert app.error and "Self-intersection" in app.error[0].value
    assert widget(app.selectbox, "Data source").value == "Irregular site"
    assert app.metric and app.get("download_button")
    edit.apply = [[[0, 0], [50, 0], [50, 50], [0, 50]], [[20, 20], [30, 20], [30, 30], [20, 30]]]
    widget(app.button, "Edit area").click().run()
    assert not app.error and not app.exception
    assert widget(app.selectbox, "Data source").value == "Polygon (WKT)"
    wkt = widget(app.text_area, "Polygon WKT (m)").value
    assert wkt is not None
    assert load_polygon_wkt(wkt).area == 2400
    assert widget(app.checkbox, "Return to start").value
    assert not app.metric and not app.toggle and not app.get("download_button")
    choose_source(app, "Rectangle")
    choose_source(app, "Polygon (WKT)")
    assert widget(app.text_area, "Polygon WKT (m)").value == wkt
    widget(app.button, "Reset").click().run()
    choose_source(app, "Polygon (WKT)")
    assert widget(app.text_area, "Polygon WKT (m)").value != wkt


def test_example_maps_use_the_right_clock_and_full_run_footprints(downloads):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Rectangle")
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
    choose_source(app, "Polygon (WKT)")
    assert widget(app.radio, "Workspace").value == "Coverage"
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
    widget(app.number_input, "Speed (m/s)").set_value(7.0).run()
    widget(app.text_area, "Polygon WKT (m)").set_value("POLYGON ((0 0,1 0,1 1))").run()
    assert app.error and widget(app.button, "Run").disabled
    assert not app.toggle and not app.metric and not app.get("download_button")
    assert not app.session_state["trajectory_clock"].playing
    polygon = "POLYGON ((0 0, 100 0, 100 40, 0 40, 0 0))"
    widget(app.text_area, "Polygon WKT (m)").set_value(polygon).run()
    assert not app.error and not app.metric
    assert widget(app.number_input, "Speed (m/s)").value == 7.0
    assert widget(app.selectbox, "Coverage evaluation").value == "Recorded CSV"
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Outside target (m)").value == "0.00"
    assert widget(app.metric, "Recorded coverage (%)").value == "25.00"


def test_recorded_csv_selects_one_track_and_invalidates_results_on_content_changes(monkeypatch):
    upload: list[BytesIO | None] = [None]
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload[0])
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Rectangle")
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


def test_angle_search_uses_selected_route_and_reports_unattainable_goal():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Concave area")
    assert "Minimum coverage (%)" not in {w.label for w in app.number_input}
    widget(app.radio, "Sweep strategy").set_value("Best angle").run()
    assert widget(app.number_input, "Minimum coverage (%)").value == 98
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error and not app.warning
    assert widget(app.metric, "Path length (m)").value == "1,070.00"
    assert widget(app.metric, "Swath coverage (%)").value == "100.00"
    assert any("Selected 90°" in c.value and "-160.0 m" in c.value for c in app.caption)
    angles = next(df.value for df in app.dataframe if "Selected" in df.value)
    assert angles.loc[angles["Selected"], "Angle (°)"].tolist() == [90]
    assert len(angles) >= 12
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(2).run()
    assert plot(app)["data"][-1]["name"] == "Planned position"
    widget(app.number_input, "Minimum coverage (%)").set_value(100.0).run()
    assert not app.metric and not app.toggle and not app.get("download_button")
    choose_source(app, "Rectangle")
    widget(app.number_input, "Swath width (m)").set_value(6.0).run()
    widget(app.button, "Run").click().run()
    assert not app.error and not app.exception
    assert widget(app.metric, "Swath coverage (%)").value == "60.00"
    assert "No route reached 100%" in app.warning[0].value
    assert "60.00%" in app.warning[0].value
    widget(app.radio, "Sweep strategy").set_value("Fixed").run()
    assert not app.warning and not app.metric
    assert "Minimum coverage (%)" not in {w.label for w in app.number_input}


def test_local_search_only_offers_a_switch_when_a_different_plan_wins():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Area with obstacle")
    widget(app.radio, "Sweep strategy").set_value("Local").run()
    widget(app.button, "Run").click().run()
    assert not app.error and not app.exception
    assert "View plan" not in {w.label for w in app.radio}
    assert any("Kept single direction" in c.value for c in app.caption)
    layouts = next(df.value for df in app.dataframe if "Regions" in df.value)
    assert len(layouts) > 1 and layouts.iloc[0]["Best"]
    assert "Sweep split" not in {t["name"] for t in plot(app)["data"]}


def test_a_ten_square_metre_gap_on_a_square_kilometre_never_displays_as_full_coverage():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Polygon (WKT)")
    widget(app.text_area, "Polygon WKT (m)").set_value(
        "POLYGON ((0 0,1000 0,1000 1000,0 1000,0 0))"
    ).run()
    widget(app.radio, "Sweep strategy").set_value("Best angle").run()
    widget(app.number_input, "Minimum coverage (%)").set_value(100.0)
    widget(app.number_input, "Lane spacing (m)").set_value(1000.0)
    widget(app.number_input, "Swath width (m)").set_value(999.99)
    widget(app.button, "Run").click().run()
    assert not app.error and not app.exception
    assert "99.999%" in app.warning[0].value
    assert widget(app.metric, "Swath coverage (%)").value == "99.999"
    assert widget(app.metric, "Uncovered area (m²)").value == "10.00"
    routes = next(df.value for df in app.dataframe if "Metric" in df.value).set_index("Metric")
    assert routes.at["Swath coverage (%)", "Plan"] == "99.999"
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.button, "Next").click().run()
    assert any("99.999%" in c.value and "Complete" in c.value for c in app.caption)


def test_disc_preview_return_and_playback_show_actual_working_radius():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Rectangle")
    widget(app.radio, "Working footprint").set_value("Disc").run()
    assert widget(app.checkbox, "Keep disc inside").value
    assert "Swath width (m)" not in {w.label for w in app.number_input}
    assert widget(app.number_input, "Working radius (m)").value == 5
    limits = next(t for t in plot(app)["data"] if t["name"] == "Centre limits")
    assert set(limits["x"]) == {5, 115, None}
    assert set(limits["y"]) == {5, 75, None}
    widget(app.checkbox, "Return to start").check().run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Swath coverage (%)").value == "98.21"
    assert widget(app.metric, "Path length (m)").value == "1,020.00"
    assert any("Return 70.00 m" in c.value for c in app.caption)
    chart = plot(app)
    traces = {t["name"]: t for t in chart["data"]}
    assert {"Start / finish", "Pass direction", "Survey passes", "Return"} <= traces.keys()
    assert traces["Return"]["y"] == [75, 5, None]
    assert "Route endpoints" not in traces
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(2).run()
    disc = next(s for s in plot(app)["layout"]["shapes"] if s["type"] == "circle")
    assert disc["name"] == "Working disc" and disc["x0"] == 10 and disc["x1"] == 20
    widget(app.slider, "Timeline (elapsed seconds)").set_value(200).run()
    disc = next(s for s in plot(app)["layout"]["shapes"] if s["type"] == "circle")
    assert disc["name"] == "Transit disc" and disc["line"]["dash"] == "dot"
    assert (disc["x0"], disc["y0"]) == (0, 20)

    widget(app.checkbox, "Keep disc inside").uncheck().run()
    assert not app.metric and not app.toggle and not app.get("download_button")
    assert "Centre limits" not in {t["name"] for t in plot(app)["data"]}
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Swath coverage (%)").value == "100.00"
    assert widget(app.metric, "Path length (m)").value == "1,100.00"
    widget(app.radio, "Working footprint").set_value("Strip").run()
    assert not app.metric and "Working radius (m)" not in {w.label for w in app.number_input}
    assert "Keep disc inside" not in {w.label for w in app.checkbox}
    assert widget(app.checkbox, "Return to start").value


def test_disc_radius_errors_recover_and_recompute_both_maps_with_the_same_model():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose_source(app, "Rectangle")
    widget(app.selectbox, "Coverage evaluation").select("Example recording").run()
    widget(app.radio, "Working footprint").set_value("Disc").run()
    widget(app.number_input, "Working radius (m)").set_value(45.0).run()
    assert widget(app.button, "Run").disabled and "No room" in app.error[0].value
    assert not widget(app.button, "Edit area").disabled
    assert {t["name"] for t in plot(app)["data"]} == {"Planning area"}
    widget(app.number_input, "Working radius (m)").set_value(6.0).run()
    assert not widget(app.button, "Run").disabled
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Planned coverage (%)").value == "98.63"
    assert any("Lane spacing 9.71 m" in c.value for c in app.caption)
    assert any(
        "Recorded clearance 0.00 m" in c.value and "6 m minimum" in c.value for c in app.caption
    )
    for layer in ("Recorded", "Plan"):
        widget(app.radio, "Coverage map").set_value(layer).run()
        disc = next(s for s in plot(app)["layout"]["shapes"] if s["type"] == "circle")
        assert disc["x1"] - disc["x0"] == 12
    widget(app.checkbox, "Return to start").check().run()
    assert not app.metric and not app.get("download_button")
