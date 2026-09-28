from io import BytesIO

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from streamlit.testing.v1 import AppTest

from algorithms.association import ASSOCIATION_METHODS
from algorithms.tracking import track_measurements
from core.tracking_view import tracker_view
from data.measurement_csv import load_measurement_csv
from tests.test_app import APP, widget
from ui.tracking import COMPLETE_TRACKER_MODES
from visualization.tracking_plot import tracking_figure

HEADER = "timestamp,measurement_id,x,y\n"
NUMERIC = "timestamp,x,y\n10,0,0\n10,100,10\n10.5,1,0\n10.5,99,10\n12,2,0\n"
DATED = (
    "timestamp,x,y\n2026-01-01T01:00:00+01:00,0,0\n"
    "2026-01-01T00:00:00Z,100,10\n2026-01-01 00:00:00.5,1,0\n"
    "2026-01-01T00:00:00.500Z,99,10\n2026-01-01T00:00:02Z,2,0\n"
)


def test_numeric_supplied_ids_preserve_order_values_and_summary():
    content = (HEADER + "0,z,10,20\n0,001,50,30\n0.5,a,11,20\n0.5,b,49,31\n1,c,12,20\n").encode()
    imported = load_measurement_csv(content)
    assert imported.measurements.columns.tolist() == ["timestamp", "measurement_id", "x", "y"]
    assert imported.measurements.measurement_id.tolist() == ["z", "001", "a", "b", "c"]
    assert imported.measurements.timestamp.tolist() == [0, 0, 0.5, 0.5, 1]
    assert imported.measurements.x.tolist() == [10, 50, 11, 49, 12]
    assert imported.timestamps.tolist() == [0, 0.5, 1]
    assert imported.source.timestamp.tolist() == ["0", "0", "0.5", "0.5", "1"]
    assert imported.summary == {
        "Measurements": 5,
        "Scans": 3,
        "Duration (s)": 1.0,
        "Mean measurements/scan": 5 / 3,
        "Max measurements/scan": 2,
        "Timestamp type": "Numeric seconds",
        "Measurement IDs": "Supplied",
    }


def test_generated_ids_are_unique_stable_and_follow_source_row_order():
    content = NUMERIC.encode()
    first, second = load_measurement_csv(content), load_measurement_csv(content)
    assert first.measurements.measurement_id.tolist() == [f"m{i:06d}" for i in range(1, 6)]
    assert first.measurements.measurement_id.is_unique
    assert "measurement_id" not in first.source
    assert first.summary["Measurement IDs"] == "Generated"
    assert_frame_equal(first.measurements, second.measurements)
    assert_frame_equal(first.source, second.source)
    assert_series_equal(first.timestamps, second.timestamps)
    # More rows than one display-width prefix; IDs are not recycled by scan.
    many = load_measurement_csv(("timestamp,x,y\n" + "0,1,2\n" * 1001).encode())
    assert many.measurements.measurement_id.nunique() == 1001
    assert many.measurements.measurement_id.iloc[-1] == "m001001"


def test_datetime_normalization_and_exact_grouping():
    imported = load_measurement_csv(DATED.encode())
    assert str(imported.timestamps.dt.tz) == "UTC"
    assert imported.timestamps.tolist() == [
        pd.Timestamp("2026-01-01T00:00:00Z"),
        pd.Timestamp("2026-01-01T00:00:00.5Z"),
        pd.Timestamp("2026-01-01T00:00:02Z"),
    ]
    assert imported.summary["Duration (s)"] == 2
    assert imported.summary["Scans"] == 3
    assert imported.summary["Timestamp type"] == "UTC datetime"
    near = load_measurement_csv(b"timestamp,x,y\n0,1,2\n0.000001,3,4\n")
    assert len(near.timestamps) == 2  # No tolerance grouping or invented intermediate scans.


def test_source_metadata_is_retained_but_never_forwarded_or_scored():
    imported = load_measurement_csv(
        (
            "\ufefftimestamp,measurement_id,x,y,confidence,sensor_id,class,"
            "truth_target_id,is_clutter\n"
            '0,"NA,001",1,2,0.9,radar,car,target-A,False\n'
        ).encode()
    )
    assert imported.source.iloc[0]["confidence"] == "0.9"
    assert imported.source.iloc[0]["truth_target_id"] == "target-A"
    assert imported.source.iloc[0]["is_clutter"] == "False"
    assert imported.measurements.measurement_id.tolist() == ["NA,001"]
    assert set(imported.measurements) == {"timestamp", "measurement_id", "x", "y"}
    result = track_measurements(imported.measurements, imported.timestamps)
    assert result.tracks is not None and len(result.tracks) == 1
    assert imported.summary["Duration (s)"] == 0
    figure = tracking_figure(imported, result, tracker_view(result, imported.measurements))
    assert not any("Truth" in trace["name"] for trace in figure.to_plotly_json()["data"])
    assert list(figure.layout.xaxis.range) == [0, 2]  # No synthetic scenario extent.


@pytest.mark.parametrize("column", ["timestamp", "x", "y"])
def test_missing_required_column(column):
    header = [name for name in ("timestamp", "x", "y") if name != column]
    with pytest.raises(ValueError, match=f"Missing required CSV columns: {column}"):
        load_measurement_csv((",".join(header) + "\n0,1\n").encode())


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "CSV is empty"),
        ("\n\n", "CSV is empty"),
        ("timestamp,x,y\n", "no measurement rows"),
        ("timestamp,x,y\n,,\n", "finite numeric coordinates"),
        ("timestamp,x,y,x\n0,1,2,3", "column names must be unique"),
        ("timestamp,x,y,note,note\n0,1,2,a,b", "column names must be unique"),
        (HEADER + "0,a,1,2\n1,a,2,3", "unique across the whole file"),
        (HEADER + "0,,1,2", "non-empty"),
        (HEADER + "0, ,1,2", "non-empty"),
        (HEADER + "0,a,1,2\n1,,2,3", "non-empty"),
        (HEADER + "0,a,1", "row 1 has 3 fields"),
        (HEADER + "0,a,1,2,3", "row 1 has 5 fields"),
        (HEADER + '0,a,1,"2', "Malformed CSV"),
        (HEADER + "1,a,1,2\n0,b,2,3", "strictly increasing in source row order"),
        (HEADER + "0,a,1,2\n0.5,b,2,3\n0,c,3,4", "strictly increasing in source row order"),
        (HEADER + "2026-01-02,a,1,2\n2026-01-01,b,3,4", "strictly increasing"),
        (HEADER + "0,a,1,2\n2026-01-01,b,2,3", "mixed or missing"),
        (HEADER + "0,a,1,2\n,b,2,3", "mixed or missing"),
        (HEADER + "bad-time,a,1,2", "Invalid timestamp"),
        (HEADER + ",a,1,2", "Invalid timestamp"),
        (HEADER + "NaN,a,1,2", "Invalid timestamp"),
        (HEADER + "Inf,a,1,2", "timestamps must be finite"),
        (HEADER + "2026-02-30,a,1,2", "Invalid timestamp"),
    ],
)
def test_invalid_csv_reports_errors_without_repair(content, message):
    with pytest.raises(ValueError, match=message):
        load_measurement_csv(content.encode())


@pytest.mark.parametrize("value", ["", "NaN", "Inf", "-Inf", "text", "1e999"])
@pytest.mark.parametrize("column", ["x", "y"])
def test_invalid_coordinates(value, column):
    x, y = (value, "2") if column == "x" else ("1", value)
    with pytest.raises(ValueError, match=f"Column '{column}'.*finite"):
        load_measurement_csv((HEADER + f"0,a,{x},{y}\n").encode())


def test_invalid_encoding():
    with pytest.raises(ValueError, match="UTF-8"):
        load_measurement_csv(b"\xff\xfe")


@pytest.mark.parametrize("content", [NUMERIC, DATED])
@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_imported_measurements_drive_tracker_and_replay(content, method):
    imported = load_measurement_csv(content.encode())
    before = imported.measurements.copy(deep=True)
    result = track_measurements(imported.measurements, imported.timestamps, method=method)
    assert result.tracks is not None
    assert result.metrics["Scans"] == 3
    view = tracker_view(result, imported.measurements)
    assert view.metrics["Confirmed tracks"] == 1
    assert view.metrics["Coasting tracks"] == 0
    assert view.metrics["Deleted tracks"] == 1
    assert view.metrics["Created tracks"] == 2
    recorded = result.tracks.groupby("scan_index")["timestamp"].first().tolist()
    assert recorded == imported.timestamps.tolist()
    repeated = track_measurements(imported.measurements, imported.timestamps, method=method)
    assert repeated.tracks is not None
    assert_frame_equal(repeated.tracks, result.tracks)
    assert_frame_equal(imported.measurements, before)
    figure = tracking_figure(imported, result, view).to_plotly_json()
    assert figure["layout"]["yaxis"]["scaleanchor"] == "x"
    assert len(figure["layout"]["xaxis"]["range"]) == 2


@pytest.mark.parametrize("content", [NUMERIC, DATED])
@pytest.mark.parametrize("mode", COMPLETE_TRACKER_MODES)
def test_ui_csv_complete_modes_and_playback_without_truth(content, mode, monkeypatch):
    import algorithms.tracking as tracking

    upload = [BytesIO(content.encode())]
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: upload[0])
    inputs = []

    def record(measurements, timestamps, **kwargs):
        inputs.append(measurements.copy())
        assert list(measurements) == ["timestamp", "measurement_id", "x", "y"]
        return track_measurements(measurements, timestamps, **kwargs)

    monkeypatch.setattr(tracking, "track_measurements", record)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    widget(app.selectbox, "Data source").select("Multi-target CSV").run()
    assert not app.exception and not app.error
    assert widget(app.selectbox, "Function").value == "Multi-target tracking"
    assert widget(app.selectbox, "Algorithm").options == list(COMPLETE_TRACKER_MODES)
    assert any("5 measurements · 3 scans" in c.value for c in app.caption)
    widget(app.selectbox, "Algorithm").select(mode).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    for label in (
        "Correct associations",
        "Incorrect associations",
        "Clutter assignments",
        "Confirmed RMSE (m)",
    ):
        assert widget(app.metric, label).value == "N/A"
    widget(app.toggle, "Playback").set_value(True).run()
    initial = app.dataframe[0].value.copy()
    widget(app.button, "Next").click().run()
    assert widget(app.slider, "Timeline (elapsed seconds)").value == 0.5
    widget(app.slider, "Timeline (elapsed seconds)").set_value(2.0).run()
    assert widget(app.metric, "Confirmed tracks").value == "1"
    widget(app.slider, "Timeline (elapsed seconds)").set_value(0.0).run()
    assert_frame_equal(initial, app.dataframe[0].value)
    assert len(inputs) == 1
    upload[0] = BytesIO(b"timestamp,x,y,truth_target_id,is_clutter\n0,1,2,secret,False\n")
    app.run()
    assert not app.metric
    widget(app.button, "Run").click().run()
    assert widget(app.metric, "Correct associations").value == "N/A"
    assert "truth_target_id" not in inputs[-1]
    widget(app.toggle, "Playback").set_value(True).run()
    assert widget(app.button, "Play").disabled  # Single-scan files are supported.
    upload[0] = BytesIO(b"timestamp,x,y\n0,invalid,2\n")
    app.run()
    assert not app.exception and app.error
    assert widget(app.button, "Run").disabled and not app.metric


def test_csv_without_upload_and_switch_back_to_synthetic(monkeypatch):
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: None)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    widget(app.selectbox, "Synthetic dataset").select("Three-target crossing").run()
    widget(app.selectbox, "Data source").select("Multi-target CSV").run()
    assert not app.exception and widget(app.button, "Run").disabled
    assert any("Choose a valid measurement CSV" in item.value for item in app.info)
    widget(app.selectbox, "Data source").select("Synthetic").run()
    widget(app.selectbox, "Synthetic dataset").select("Three-target crossing").run()
    assert widget(app.selectbox, "Algorithm").options == [
        "Euclidean gating",
        *ASSOCIATION_METHODS,
        *COMPLETE_TRACKER_MODES,
    ]
