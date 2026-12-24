from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms.association import ASSOCIATION_METHODS
from algorithms.tracking import track_measurements
from core.tracking_view import tracker_view
from data.multi_target import generate_multi_target
from data.tracking_evaluation import evaluate_tracker
from tests.helpers import APP, choose_source, stream, widget
from ui.analysis import ASSIGNMENTS
from visualization.tracking_plot import tracking_figure


@pytest.fixture(params=ASSOCIATION_METHODS)
def replay(request):
    measurements, times = stream(
        [
            (0.0, [("a0", 0, 0), ("clutter0", 100, 0)]),
            (1.0, [("a1", 1, 0)]),
            (2.0, [("a2", 2, 0)]),
            (3.0, []),
            (4.0, [("a4", 4, 0)]),
            (5.0, []),
            (6.0, []),
            (7.0, []),
            (8.0, []),
            (9.0, []),
            (10.0, []),
        ]
    )
    return measurements, times, track_measurements(measurements, times, method=request.param)


def test_scan_counts_births_coasting_reacquisition_and_deleted_history(replay):
    measurements, _, result = replay
    expected = {
        0: (2, 2, 0, 0, 2, 0),
        1: (1, 1, 0, 0, 2, 1),
        2: (1, 0, 1, 0, 2, 1),
        3: (1, 0, 0, 1, 2, 1),
        4: (1, 0, 1, 0, 2, 1),
        9: (0, 0, 0, 0, 2, 2),
        10: (0, 0, 0, 0, 2, 2),
    }
    for time, counts in expected.items():
        view = tracker_view(result, measurements, time)
        assert tuple(view.metrics.values()) == counts
        assert "Deleted" not in set(view.active["state"])
        assert view.events["timestamp"].le(time).to_numpy().all()
        assert view.history["timestamp"].le(time).to_numpy().all()
        assert set(view.active["timestamp"]) <= {time}
    first = tracker_view(result, measurements, 0)
    assert first.matches.empty and first.predictions.empty
    assert_frame_equal(first.unmatched_measurements, first.measurements)
    np.testing.assert_array_equal(first.active[["x", "y"]], measurements.iloc[:2][["x", "y"]])
    assert_frame_equal(tracker_view(result, measurements).events, result.events)
    assert tracker_view(result, measurements).timestamp == 10


def test_seek_and_replay_are_identical_and_do_not_modify_results(replay):
    measurements, times, result = replay
    assert result.tracks is not None
    original = result.tracks.copy(deep=True)
    baseline = tracker_view(result, measurements, 4)
    for time in (9, 0, 4, 2, 4, 10, 4):
        view = tracker_view(result, measurements, time)
        if time == 4:
            assert_frame_equal(view.active, baseline.active)
            assert_frame_equal(view.history, baseline.history)
            assert_frame_equal(view.matches, baseline.matches)
            assert_frame_equal(view.events, baseline.events)
    repeated = track_measurements(measurements, times, method=result.metadata["association_method"])
    assert_frame_equal(tracker_view(repeated, measurements, 4).active, baseline.active)
    assert_frame_equal(result.tracks, original)
    held = tracker_view(result, measurements, 4.9)
    assert held.timestamp == 4
    assert_frame_equal(held.active, baseline.active)
    with pytest.raises(ValueError, match="No scan available"):
        tracker_view(result, measurements, -1)


def test_datetime_view_holds_latest_scan(replay):
    measurements, times, result = replay
    start = pd.Timestamp("2026-01-01", tz="UTC")
    times = pd.Series(start + pd.to_timedelta(times.to_numpy(), unit="s"))
    dated = measurements.copy()
    dated["timestamp"] = start + pd.to_timedelta(dated["timestamp"].to_numpy(), unit="s")
    result = track_measurements(dated, times, method=result.metadata["association_method"])
    stamp = pd.Timestamp("2026-01-01T00:00:04.900Z")
    assert isinstance(stamp, pd.Timestamp)
    view = tracker_view(result, dated, stamp)
    assert view.timestamp == times.iloc[4]
    assert view.metrics["Confirmed tracks"] == 1


@pytest.fixture
def evaluation_case():
    # Stationary observations make assignments unambiguous; labels intentionally change
    # to exercise evaluator-only identity errors without altering tracker decisions.
    measurements, times = stream(
        [(float(t), [(f"a{t}", 0, 0), (f"b{t}", 100, 0)]) for t in range(4)]
    )
    labels = pd.DataFrame(
        [
            ("a0", "A", False),
            ("b0", None, True),
            ("a1", "A", False),
            ("b1", "B", False),
            ("a2", "B", False),
            ("b2", None, True),
            ("a3", None, True),
            ("b3", "B", False),
        ],
        columns=["measurement_id", "truth_target_id", "is_clutter"],
    )
    truth = pd.DataFrame(
        [(float(t), "A", 3.0, 4.0) for t in range(4)],
        columns=["timestamp", "target_id", "x_true", "y_true"],
    )
    labels["truth_target_id"] = labels["truth_target_id"].astype("string")
    return measurements, track_measurements(measurements, times), labels, truth


def test_birth_anchored_association_evaluation_and_clutter_semantics(evaluation_case):
    measurements, result, labels, truth = evaluation_case
    for time, expected in ((0, (0, 0, 0)), (1, (1, 1, 0)), (2, (0, 2, 1)), (3, (0, 2, 1))):
        scored = evaluate_tracker(tracker_view(result, measurements, time), labels, truth)
        assert tuple(scored.metrics.values())[:3] == expected
        # A correct target detection cannot retrospectively change a clutter birth identity.
        assert scored.metadata["birth_identities"].iloc[1]["birth_is_clutter"]
        assert pd.isna(scored.metadata["birth_identities"].iloc[1]["birth_target_id"])
        assert scored.metrics["Confirmed RMSE (m)"] == (5.0 if time >= 2 else "N/A")
        if time >= 2:
            assert len(scored.metadata["confirmed_errors"]) == 1


def test_evaluation_ignores_future_labels_and_does_not_change_tracker(evaluation_case):
    measurements, result, labels, truth = evaluation_case
    view = tracker_view(result, measurements, 1)
    baseline = evaluate_tracker(view, labels, truth)
    reduced = labels.loc[labels["measurement_id"].isin(["a0", "b0", "a1", "b1"])]
    events = evaluate_tracker(view, reduced, truth).events
    assert events is not None and baseline.events is not None
    assert_frame_equal(events, baseline.events)
    no_truth = evaluate_tracker(view, labels, truth.iloc[:0])
    assert no_truth.metrics["Confirmed RMSE (m)"] == "N/A"
    before = result.tracks.copy(deep=True) if result.tracks is not None else None
    evaluate_tracker(view, labels.assign(truth_target_id="different", is_clutter=False), truth)
    assert before is not None and result.tracks is not None
    assert_frame_equal(before, result.tracks)
    with pytest.raises(ValueError, match="missing"):
        evaluate_tracker(view, reduced.iloc[:1], truth)


def test_plot_uses_current_tracker_states_and_links_only(replay):
    measurements, times, result = replay
    scenario = replace(generate_multi_target(), measurements=measurements, timestamps=times)
    for time in (0, 2, 3, 4, 9, 10):
        view = tracker_view(result, measurements, time)
        figure = tracking_figure(scenario, result, view).to_plotly_json()
        assert figure["layout"]["yaxis"]["scaleanchor"] == "x"
        traces = {trace["name"]: trace for trace in figure["data"]}
        shown = {
            identity
            for name in ("Tentative", "Confirmed", "Coasting")
            for identity in traces[name]["text"]
        }
        assert shown == set(view.active["track_id"])
        assert set(traces["Anonymous measurements"]["text"]) == set(
            view.measurements.measurement_id
        )
        links = traces["Associations (prediction → observation)"]
        assert len(links["x"]) == 3 * len(view.matches)
        for name in ("Estimated trails", "Deleted history"):
            if name in traces:
                trail = traces[name]
                ids = trail["text"]
                assert ids[-1] is None
                assert all(
                    a is None or b is None or a == b for a, b in zip(ids[:-1], ids[1:], strict=True)
                )
                assert [x is None for x in trail["x"]] == [label is None for label in ids]
        if time >= 9:
            assert "Deleted history" in traces and not shown


@pytest.mark.parametrize("mode", ASSIGNMENTS)
def test_complete_ui_passes_only_anonymous_stream_and_reuses_recorded_playback(mode, monkeypatch):
    import algorithms.tracking as tracking
    import data.multi_target as simulation

    scenario = generate_multi_target()
    # Poison supplied priors: the complete path must not depend on them at all.
    scenario = replace(scenario, initial_states=pd.DataFrame({"not_a_prior": ["unused"]}))
    monkeypatch.setattr(simulation, "generate_multi_target", lambda **kwargs: scenario)
    calls = []

    def record(measurements, timestamps, **kwargs):
        assert list(measurements) == ["timestamp", "measurement_id", "x", "y"]
        calls.append(kwargs)
        return track_measurements(measurements, timestamps, **kwargs)

    monkeypatch.setattr(tracking, "track_measurements", record)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    choose_source(app, "Three-target crossing")
    assert widget(app.selectbox, "Analysis").options == [
        "Complete tracker",
        "Data association",
        "Euclidean gating",
    ]
    assert widget(app.selectbox, "Assignment").options == list(ASSIGNMENTS)
    widget(app.selectbox, "Assignment").select(mode).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert calls == [{"method": ASSIGNMENTS[mode], "gate_radius": 8.0}]
    widget(app.toggle, "Playback").set_value(True).run()
    snapshots = {}
    for time in (0.0, 1.0, 30.0, 60.0, 0.0, 30.0):
        widget(app.slider, "Timeline (elapsed seconds)").set_value(time).run()
        assert not app.exception and not app.error
        states = app.dataframe[0].value
        events = next(table.value for table in app.dataframe if "event" in table.value)
        counts = {metric.label: metric.value for metric in app.metric}
        assert "Deleted" not in set(states["state"])
        assert events["timestamp"].le(time).to_numpy().all()
        if time == 0:
            births = scenario.measurements.loc[scenario.measurements["timestamp"] == 0]
            assert int(counts["Created tracks"]) == len(births)
            assert set(states["update_kind"]) == {"initialized"}
        if time in snapshots:
            old_states, old_events, old_counts = snapshots[time]
            assert_frame_equal(states, old_states)
            assert_frame_equal(events, old_events)
            assert counts == old_counts
        snapshots[time] = states.copy(), events.copy(), counts
    assert len(calls) == 1  # Seeking is read-only; the tracker runs only on Run.


def test_empty_stream_has_full_scan_timeline_and_zero_metrics(monkeypatch):
    import data.multi_target as simulation

    empty = generate_multi_target(detection_probability=0, clutter_rate=0)
    monkeypatch.setattr(simulation, "generate_multi_target", lambda **kwargs: empty)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    choose_source(app, "Three-target crossing")
    widget(app.selectbox, "Assignment").select("Hungarian").run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    widget(app.toggle, "Playback").set_value(True).run()
    for time in (0.0, 30.0, 60.0):
        widget(app.slider, "Timeline (elapsed seconds)").set_value(time).run()
        assert not app.exception and not app.error
        assert widget(app.metric, "Active tracks").value == "0"
        assert widget(app.metric, "Created tracks").value == "0"
        assert widget(app.metric, "Confirmed RMSE (m)").value == "N/A"
        assert any(f"Scan timestamp: {time:.2f} s" in caption.value for caption in app.caption)
