from io import BytesIO

import pandas as pd
import pytest
import streamlit as st
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms.association import ASSOCIATION_METHODS
from algorithms.tracking import track_measurements
from data.csv_import import load_measurement_csv
from data.multi_target import MULTI_TARGET_DATASET
from data.tracking_export import build_tracker_exports
from tests.helpers import APP, DATED, NUMERIC, stream, widget
from ui.tracking import COMPLETE_TRACKER_MODES

SCHEMAS = {
    "track_states.csv": [
        "timestamp",
        "scan_index",
        "track_id",
        "state",
        "x",
        "y",
        "vx",
        "vy",
        "measurement_id",
        "update_kind",
    ],
    "lifecycle_events.csv": [
        "timestamp",
        "scan_index",
        "track_id",
        "event",
        "previous_state",
        "state",
        "consecutive_hits",
        "consecutive_misses",
        "measurement_id",
    ],
    "associations.csv": ["timestamp", "scan_index", "track_id", "measurement_id", "distance_m"],
}
DOWNLOAD_LABELS = [
    "Download track states CSV",
    "Download lifecycle events CSV",
    "Download associations CSV",
]


def read_csv(data: bytes) -> pd.DataFrame:
    return pd.read_csv(
        BytesIO(data),
        dtype={"measurement_id": str},
        keep_default_na=False,
        float_precision="round_trip",
    )


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_export_preserves_full_recorded_histories_and_only_accepted_matches(method):
    measurements, times = stream(
        [
            (10.0, [("a0", 0, 0), ("b0", 4, 0), ("c0", 200, 0)]),
            (10.5, [("a1", 0.5, 0), ("b1", 4.5, 0)]),
            (11.0, [("a2", 1, 0), ("b2", 5, 0)]),
            (11.5, [("b3", 5.5, 0)]),
            (12.0, [("a4", 2, 0), ("b4", 6, 0)]),
        ]
    )
    result = track_measurements(measurements, times, method=method)
    assert result.tracks is not None and result.events is not None
    matches = result.metadata["association_pairs"]
    candidates = result.metadata["candidate_pairs"]
    assert len(candidates) > len(matches)
    export = build_tracker_exports(result)
    assert list(export) == list(SCHEMAS)
    for filename, recorded in zip(SCHEMAS, (result.tracks, result.events, matches), strict=True):
        columns = SCHEMAS[filename]
        actual = read_csv(export[filename])
        assert list(actual) == columns  # Also excludes index, truth and evaluation columns.
        expected = recorded.loc[:, columns].copy()
        expected["measurement_id"] = expected["measurement_id"].fillna("")
        if "previous_state" in expected:
            expected["previous_state"] = expected["previous_state"].fillna("")
        assert_frame_equal(actual, expected, check_dtype=False)
        assert pd.api.types.is_numeric_dtype(actual["timestamp"])

    states = read_csv(export["track_states.csv"])
    assert states["timestamp"].unique().tolist() == times.tolist()
    assert states.loc[states["track_id"] == "track-3", "state"].tolist() == ["Tentative", "Deleted"]
    assert set(states["update_kind"]) == {"initialized", "updated", "prediction_only"}
    coast = states.loc[states["state"] == "Coasting"]
    assert coast["update_kind"].tolist() == ["prediction_only"]
    assert coast["measurement_id"].tolist() == [""]

    events = read_csv(export["lifecycle_events.csv"])
    assert set(events["event"]) == {
        "created",
        "confirmed",
        "entered coasting",
        "reacquired",
        "deleted",
    }
    assert events.loc[events["event"] == "deleted", "measurement_id"].tolist() == [""]
    assert events.loc[events["event"] == "created", "previous_state"].tolist() == [""] * 3

    accepted = read_csv(export["associations.csv"])
    assert len(accepted) == 7
    assert not accepted.duplicated(["scan_index", "track_id"]).any()
    assert not accepted.duplicated(["scan_index", "measurement_id"]).any()
    assert build_tracker_exports(result) == export
    assert build_tracker_exports(track_measurements(measurements, times, method=method)) == export


def test_datetime_export_round_trips_all_tables_with_utc_and_fractional_seconds():
    imported = load_measurement_csv(
        b"timestamp,x,y\n"
        b"2026-01-01T01:00:00+01:00,0,0\n"
        b"2026-01-01T00:00:00.5Z,1,0\n"
        b"2026-01-01 00:00:01.000000123,2,0\n"
    )
    result = track_measurements(imported.measurements, imported.timestamps)
    assert result.tracks is not None and result.events is not None
    matches = result.metadata["association_pairs"]
    for data, frame in zip(
        build_tracker_exports(result).values(), (result.tracks, result.events, matches), strict=True
    ):
        raw = read_csv(data)["timestamp"]
        assert raw.str.fullmatch(r"2026-01-01T\d\d:\d\d:\d\d\.\d{6,9}\+00:00").all()
        round_trip = pd.read_csv(BytesIO(data), parse_dates=["timestamp"])
        stamps = round_trip["timestamp"]
        assert str(stamps.dt.tz) == "UTC"
        assert stamps.tolist() == frame["timestamp"].tolist()


@pytest.mark.parametrize("observation_count", [0, 1])
def test_empty_match_table_has_headers_even_with_no_events_or_only_creation(observation_count):
    identity = '測定, "1"\r\nsecond line'
    observations = [(identity, 0, 0)] if observation_count else []
    measurements, times = stream([(0, observations)])
    exported = build_tracker_exports(track_measurements(measurements, times))
    for filename, columns in SCHEMAS.items():
        assert list(read_csv(exported[filename])) == columns
    assert read_csv(exported["associations.csv"]).empty
    states = read_csv(exported["track_states.csv"])
    events = read_csv(exported["lifecycle_events.csv"])
    assert states["state"].tolist() == ["Tentative"] * observation_count
    assert events["event"].tolist() == ["created"] * observation_count
    assert states["measurement_id"].tolist() == [identity] * observation_count
    assert events["measurement_id"].tolist() == [identity] * observation_count


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(None, id="synthetic"),
        pytest.param(NUMERIC, id="numeric-csv"),
        pytest.param(DATED, id="datetime-csv"),
    ],
)
@pytest.mark.parametrize("mode", COMPLETE_TRACKER_MODES)
def test_ui_diagnostics_and_downloads_cover_the_full_run(content, mode, monkeypatch):
    registered: dict[str, bytes] = {}
    download_button = st.download_button

    def record(label: str, data: bytes, *, file_name: str, mime: str, **kwargs):
        assert mime == "text/csv"
        registered[file_name] = data
        return download_button(label, data, file_name=file_name, mime=mime, **kwargs)

    monkeypatch.setattr(st, "download_button", record)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    if content is None:
        widget(app.selectbox, "Synthetic dataset").select(MULTI_TARGET_DATASET).run()
        last_scan, middle = 120, 12.5
    else:
        upload = BytesIO(content.encode())
        monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
        widget(app.selectbox, "Data source").select("Multi-target CSV").run()
        last_scan, middle = 2, 0.5
    widget(app.selectbox, "Algorithm").select(mode).run()
    assert not registered
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert [button.proto.label for button in app.get("download_button")] == DOWNLOAD_LABELS
    assert any("Export full-run results" in item.value for item in app.markdown)
    assert list(registered) == list(SCHEMAS)
    full = registered.copy()
    states = read_csv(full["track_states.csv"])
    assert states["scan_index"].min() == 0
    assert states["scan_index"].max() == last_scan
    assert read_csv(full["associations.csv"])["scan_index"].max() > 0
    summary = next(table.value for table in app.dataframe if "final_timestamp" in table.value)
    totals = next(item.value for item in app.caption if "Tracks ever confirmed" in item.value)
    inputs = next(item.value for item in app.caption if "Min scan interval (s)" in item.value)
    assert ("Zero-measurement scans · **N/A**" in inputs) == (content is not None)
    assert f"Scans · **{last_scan + 1}**" in inputs
    assert "Runtime (ms)" in totals
    assert summary["measurement_updates"].sum() > 0

    widget(app.toggle, "Playback").set_value(True).run()
    for position in (middle, 0.0):
        registered.clear()
        widget(app.slider, "Timeline (elapsed seconds)").set_value(position).run()
        assert not app.exception and not app.error
        visible_events = next(table.value for table in app.dataframe if "event" in table.value)
        assert visible_events["scan_index"].max() < last_scan
        assert registered == full
        assert_frame_equal(
            next(table.value for table in app.dataframe if "final_timestamp" in table.value),
            summary,
        )
        assert {inputs, totals}.issubset(item.value for item in app.caption)

    registered.clear()
    widget(app.number_input, "Gate radius (m)").set_value(9.0).run()
    assert not registered and not app.get("download_button")


def test_teaching_association_run_has_no_export_controls():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    widget(app.selectbox, "Synthetic dataset").select(MULTI_TARGET_DATASET).run()
    widget(app.selectbox, "Algorithm").select(ASSOCIATION_METHODS[0]).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Matched pairs")
    assert not app.get("download_button")
