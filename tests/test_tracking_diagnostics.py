from io import BytesIO

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms.association import ASSOCIATION_METHODS
from algorithms.tracking import track_measurements
from core.tracking_diagnostics import tracking_diagnostics
from data.measurement_csv import load_measurement_csv
from data.multi_target import MULTI_TARGET_DATASET
from tests.test_app import APP, widget
from tests.test_measurement_csv import DATED, NUMERIC
from tests.test_tracking import stream
from ui.tracking import COMPLETE_TRACKER_MODES


@pytest.mark.parametrize("dated", [False, True], ids=["numeric", "datetime"])
def test_irregular_intervals_include_explicit_empty_scans(dated):
    measurements, times = stream(
        [(10.0, [("a", 0, 0), ("b", 30, 0)]), (10.25, []), (11.75, [("c", 0, 0)]), (14.0, [])]
    )
    if dated:
        base = pd.Timestamp("2026-01-01T00:00:00Z")
        times = base + pd.to_timedelta(times, unit="s")
        measurements["timestamp"] = base + pd.to_timedelta(measurements["timestamp"], unit="s")
    result = track_measurements(measurements, times)

    assert tracking_diagnostics(result, explicit_scan_timeline=True).input_metrics == {
        "Measurements": 3,
        "Scans": 4,
        "Duration (s)": 4.0,
        "Min scan interval (s)": 0.25,
        "Mean scan interval (s)": 4 / 3,
        "Max scan interval (s)": 2.25,
        "Min measurements/scan": 0,
        "Mean measurements/scan": 0.75,
        "Max measurements/scan": 2,
        "Zero-measurement scans": 2,
    }


@pytest.mark.parametrize("content", [NUMERIC, DATED], ids=["numeric", "datetime"])
def test_csv_reuses_import_statistics_without_inferring_empty_scans(content):
    imported = load_measurement_csv(content.encode())
    result = track_measurements(imported.measurements, imported.timestamps)
    summary = tracking_diagnostics(
        result, explicit_scan_timeline=False, import_summary=imported.summary
    ).input_metrics

    assert summary["Scans"] == imported.summary["Scans"] == 3
    for key in ("Measurements", "Duration (s)", "Mean measurements/scan", "Max measurements/scan"):
        assert summary[key] == imported.summary[key]
    assert summary["Min scan interval (s)"] == 0.5
    assert summary["Mean scan interval (s)"] == 1.0
    assert summary["Max scan interval (s)"] == 1.5
    assert summary["Min measurements/scan"] == 1
    assert summary["Zero-measurement scans"] is None


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_full_run_lifecycle_and_per_track_summary(method):
    # B disappears before confirmation. A confirms, reacquires twice, then deletes.
    measurements, times = stream(
        [
            (0.0, [("a0", 0, 0), ("b0", 100, 0)]),
            (0.5, [("a1", 1, 0)]),
            (1.0, [("a2", 2, 0)]),
            (1.5, []),
            (2.5, [("a4", 5, 0)]),
            (3.0, []),
            (4.0, [("a6", 8, 0)]),
            (4.5, []),
            (5.0, []),
            (5.5, []),
            (6.0, []),
            (6.5, []),
            (7.5, [("c12", 200, 0)]),
        ]
    )
    result = track_measurements(measurements, times, method=method)
    result.metrics["Runtime (ms)"] = 23.5
    assert result.tracks is not None and result.events is not None
    original_tracks, original_events = result.tracks.copy(), result.events.copy()
    matches = result.metadata["association_pairs"]
    assert isinstance(matches, pd.DataFrame)
    accepted_distances = matches["distance_m"].tolist()
    assert len(accepted_distances) == 4 and max(accepted_distances) > 0

    diagnostics = tracking_diagnostics(result, explicit_scan_timeline=True)

    assert diagnostics.tracking_metrics == {
        "Created tracks": 3,
        "Deleted tracks": 2,
        "Tracks ever confirmed": 1,
        "Deleted before confirmation": 1,
        "Reacquisition events": 2,
        "Accepted associations": 4,
        "Mean accepted distance (m)": pytest.approx(sum(accepted_distances) / 4),
        "Max accepted distance (m)": pytest.approx(max(accepted_distances)),
        "Runtime (ms)": 23.5,
    }
    assert list(diagnostics.per_track.itertuples(index=False, name=None)) == [
        ("track-1", 0.0, 6.5, "Deleted", 6.5, True, 1, 4, 6),
        ("track-2", 0.0, 0.5, "Deleted", 0.5, False, 1, 0, 0),
        ("track-3", 7.5, 7.5, "Tentative", 0.0, False, 1, 0, 0),
    ]
    assert_frame_equal(result.tracks, original_tracks)
    assert_frame_equal(result.events, original_events)


def test_association_statistics_exclude_other_gated_candidates_and_initializations():
    measurements, times = stream(
        [(0.0, [("a", 0, 0), ("b", 5, 0)]), (1.0, [("c", 1, 0), ("d", 7, 0)])]
    )
    result = track_measurements(measurements, times)
    assert len(result.metadata["candidate_pairs"]) == 4
    metrics = tracking_diagnostics(result, explicit_scan_timeline=True).tracking_metrics
    assert metrics["Accepted associations"] == 2
    assert metrics["Mean accepted distance (m)"] == 1.5
    assert metrics["Max accepted distance (m)"] == 2.0


def test_datetime_track_duration_preserves_sub_microsecond_time_at_deletion():
    times = pd.Series(
        pd.to_datetime(
            ["2026-01-01T00:00:00.000000123Z", "2026-01-01T00:00:00.000000525Z"],
            format="ISO8601",
        )
    )
    measurements, _ = stream([(times.iloc[0], [("a", 0, 0)])])
    result = track_measurements(measurements, times)

    summary = tracking_diagnostics(result, explicit_scan_timeline=True)
    track = summary.per_track.iloc[0]
    assert track["first_timestamp"] == times.iloc[0]
    assert track["final_timestamp"] == times.iloc[1]
    assert track["final_state"] == "Deleted"
    assert track["duration_s"] == pytest.approx(402e-9)
    assert summary.input_metrics["Min scan interval (s)"] == pytest.approx(402e-9)


@pytest.mark.parametrize("observation_count", [0, 1])
def test_single_scan_has_undefined_intervals_and_association_distances(observation_count):
    measurements, times = stream([(10, [("a", 0, 0)] * observation_count)])
    result = track_measurements(measurements, times)

    summary = tracking_diagnostics(result, explicit_scan_timeline=True)

    assert summary.input_metrics["Duration (s)"] == 0.0
    for statistic in ("Min", "Mean", "Max"):
        assert summary.input_metrics[f"{statistic} scan interval (s)"] is None
        assert summary.input_metrics[f"{statistic} measurements/scan"] == observation_count
    assert summary.input_metrics["Zero-measurement scans"] == 1 - observation_count
    metrics = summary.tracking_metrics
    for count in ("Tracks ever confirmed", "Deleted before confirmation", "Accepted associations"):
        assert metrics[count] == 0
    assert metrics["Mean accepted distance (m)"] is None
    assert metrics["Max accepted distance (m)"] is None
    assert metrics["Runtime (ms)"] is None  # The core tracker does not time itself.
    assert summary.per_track["final_state"].tolist() == ["Tentative"] * observation_count
    assert summary.per_track["duration_s"].tolist() == [0.0] * observation_count
    assert summary.per_track["measurement_updates"].tolist() == [0] * observation_count


@pytest.mark.parametrize(
    ("content", "mode"),
    [
        pytest.param(None, "Complete tracker — Greedy", id="synthetic-greedy"),
        pytest.param(DATED, "Complete tracker — Hungarian", id="csv-hungarian"),
    ],
)
def test_ui_diagnostics_use_the_full_run_while_seeking(content, mode, monkeypatch):
    import algorithms.tracking as tracking

    methods = []

    def record_run(measurements, timestamps, *, method, **kwargs):
        methods.append(method)
        return track_measurements(measurements, timestamps, method=method, **kwargs)

    monkeypatch.setattr(tracking, "track_measurements", record_run)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    if content is None:
        widget(app.selectbox, "Synthetic dataset").select(MULTI_TARGET_DATASET).run()
        last_scan, middle = 120, 12.5
    else:
        upload = BytesIO(content.encode())
        monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: upload)
        widget(app.selectbox, "Data source").select("Multi-target CSV").run()
        last_scan, middle = 2, 0.5
    widget(app.selectbox, "Algorithm").select(mode).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error

    def full_run_values():
        captions = [item.value for item in app.caption]
        inputs = next(value for value in captions if "Min scan interval (s)" in value)
        totals = next(value for value in captions if "Tracks ever confirmed" in value)
        per_track = next(
            table.value for table in app.dataframe if "final_timestamp" in table.value
        )
        return inputs, totals, per_track

    inputs, totals, per_track = full_run_values()
    assert ("Zero-measurement scans · **N/A**" in inputs) == (content is not None)
    assert f"Scans · **{last_scan + 1}**" in inputs
    assert "Runtime (ms)" in totals
    assert any(item.value == "**Full-run diagnostics**" for item in app.markdown)
    assert per_track["measurement_updates"].sum() > 0
    assert len(app.get("download_button")) == 3

    widget(app.toggle, "Playback").set_value(True).run()
    for position in (0.0, middle, 0.0):
        widget(app.slider, "Timeline (elapsed seconds)").set_value(position).run()
        assert not app.exception and not app.error
        visible = next(table.value for table in app.dataframe if "event" in table.value)
        assert visible["scan_index"].max() < last_scan
        current_inputs, current_totals, current_summary = full_run_values()
        assert (current_inputs, current_totals) == (inputs, totals)
        assert_frame_equal(current_summary, per_track)
    assert methods == [COMPLETE_TRACKER_MODES[mode]]
