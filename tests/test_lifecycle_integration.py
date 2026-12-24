from dataclasses import replace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms.association import ASSOCIATION_METHODS, associate_timeline
from algorithms.gating import predict_gate_timeline
from algorithms.lifecycle_replay import replay_association_lifecycle
from tests.helpers import APP, choose_source, widget


@pytest.fixture(params=ASSOCIATION_METHODS)
def associated(request):
    initial = pd.DataFrame(
        {
            "track_id": ["prior-a", "prior-b", "prior-c"],
            "timestamp": 0.0,
            "x": [0.0, 100.0, 200.0],
            "y": 0.0,
            "vx": 0.0,
            "vy": 0.0,
        }
    )
    observations = []
    for scan in range(11):
        for index, hits in enumerate(({0, 1, 2, 4, 10}, {0, 2}, set(range(2, 11)))):
            if scan in hits:
                observations.append((float(scan), f"obs-{scan}-{index}", index * 100 + 1, 0.0))
        # Ungated clutter must not create a full track or lifecycle record in this adapter.
        observations.append((float(scan), f"extra-{scan}", 500.0, 500.0))
    measurements = pd.DataFrame(observations, columns=["timestamp", "measurement_id", "x", "y"])
    gated = predict_gate_timeline(
        initial, pd.Series(range(11), dtype=float), measurements, radius=5
    )
    return associate_timeline(gated, measurements, method=request.param)


def by_prior(view, identity):
    return view.records.set_index("prior_track_id").loc[identity]


def test_association_hits_confirmation_and_independent_tentative_miss(associated):
    first = replay_association_lifecycle(associated, 0)
    assert first.metrics == {
        "Active tracks": 2,
        "Tentative": 2,
        "Confirmed": 0,
        "Coasting": 0,
        "Deleted so far": 0,
    }
    assert by_prior(first, "prior-a")["consecutive_hits"] == 1
    third = replay_association_lifecycle(associated, 2)
    assert by_prior(third, "prior-a")["state"] == "Confirmed"
    assert by_prior(third, "prior-a")["consecutive_hits"] == 3
    assert by_prior(third, "prior-b")["state"] == "Deleted"
    assert by_prior(third, "prior-c")["state"] == "Tentative"
    assert third.metrics == {
        "Active tracks": 2,
        "Tentative": 1,
        "Confirmed": 1,
        "Coasting": 0,
        "Deleted so far": 1,
    }
    assert len(third.records) == 3  # Neither clutter nor a deleted prior's new match initiates.


def test_unmatched_confirmed_coasts_and_reacquisition_resets_misses(associated):
    coast = replay_association_lifecycle(associated, 3)
    assert by_prior(coast, "prior-a")["state"] == "Coasting"
    assert by_prior(coast, "prior-a")["consecutive_misses"] == 1
    assert coast.metrics["Coasting"] == 1
    returned = replay_association_lifecycle(associated, 4)
    assert by_prior(returned, "prior-a")["state"] == "Confirmed"
    assert by_prior(returned, "prior-a")["consecutive_misses"] == 0
    assert returned.metrics["Confirmed"] == 2
    assert list(returned.events.loc[returned.events["timestamp"] == 4, "event"]) == [
        "reacquired",
        "confirmed",
    ]


def test_deletion_excludes_active_track_and_future_assignment_cannot_revive(associated):
    before = replay_association_lifecycle(associated, 8)
    assert by_prior(before, "prior-a")["state"] == "Coasting"
    assert by_prior(before, "prior-a")["consecutive_misses"] == 4
    deleted = replay_association_lifecycle(associated, 9)
    assert by_prior(deleted, "prior-a")["state"] == "Deleted"
    assert deleted.active_tracks["prior_track_id"].tolist() == ["prior-c"]
    final = replay_association_lifecycle(associated)
    assert final.timestamp == 10
    assert by_prior(final, "prior-a").equals(by_prior(deleted, "prior-a"))
    assert final.metrics == {
        "Active tracks": 1,
        "Tentative": 0,
        "Confirmed": 1,
        "Coasting": 0,
        "Deleted so far": 2,
    }
    assert len(final.records) == 3


def test_configured_miss_threshold_and_confirmation_are_reused(associated):
    view = replay_association_lifecycle(associated, 6, confirmation_hits=1, max_misses=2)
    assert by_prior(view, "prior-a")["state"] == "Deleted"
    assert by_prior(view, "prior-a")["consecutive_misses"] == 2
    assert by_prior(view, "prior-a")["last_scan"] == 6
    assert by_prior(view, "prior-c")["state"] == "Confirmed"


def test_event_order_and_seek_replay_are_deterministic_without_mutating_inputs(associated):
    assert associated.tracks is not None
    original_tracks = associated.tracks.copy(deep=True)
    original_pairs = associated.metadata["association_pairs"].copy(deep=True)
    baseline = replay_association_lifecycle(associated, 9)
    assert list(zip(baseline.events["timestamp"], baseline.events["event"], strict=True)) == [
        (0, "created"),
        (0, "created"),
        (1, "deleted"),
        (2, "confirmed"),
        (2, "created"),
        (3, "entered coasting"),
        (4, "reacquired"),
        (4, "confirmed"),
        (5, "entered coasting"),
        (9, "deleted"),
    ]
    for time in (9, 2, 9, 0, 9):
        view = replay_association_lifecycle(associated, time)
        assert view.events["timestamp"].le(time).to_numpy().all()
        if time == 9:
            assert_frame_equal(view.records, baseline.records)
            assert_frame_equal(view.events, baseline.events)
            assert view.metrics == baseline.metrics
    assert_frame_equal(associated.tracks, original_tracks)
    assert_frame_equal(associated.metadata["association_pairs"], original_pairs)
    # Reordering pair rows cannot change ID allocation or transition order.
    shuffled = replace(
        associated,
        metadata={
            **associated.metadata,
            "association_pairs": original_pairs.sample(frac=1, random_state=7),
        },
    )
    assert_frame_equal(replay_association_lifecycle(shuffled, 9).events, baseline.events)


def test_empty_associations_and_fractional_scan_hold(associated):
    empty = replace(
        associated,
        metadata={
            **associated.metadata,
            "association_pairs": associated.metadata["association_pairs"].iloc[:0],
        },
    )
    view = replay_association_lifecycle(empty)
    assert view.records.empty and view.active_tracks.empty and view.events.empty
    assert all(value == 0 for value in view.metrics.values())
    held = replay_association_lifecycle(associated, 3.75)
    assert held.timestamp == 3
    assert_frame_equal(held.records, replay_association_lifecycle(associated, 3).records)
    with pytest.raises(ValueError, match="No scan"):
        replay_association_lifecycle(associated, -1)


def test_datetime_timeline_and_future_pairs_do_not_change_prefix(associated):
    assert associated.tracks is not None
    tracks = associated.tracks.copy()
    pairs = associated.metadata["association_pairs"].copy()
    start = pd.Timestamp("2026-01-01", tz="UTC")
    assert isinstance(start, pd.Timestamp)
    for frame in (tracks, pairs):
        frame["timestamp"] = start + pd.to_timedelta(frame["timestamp"].to_numpy(), unit="s")
    dated = replace(
        associated, tracks=tracks, metadata={**associated.metadata, "association_pairs": pairs}
    )
    reference = pd.Timestamp("2026-01-01T00:00:04Z")
    assert isinstance(reference, pd.Timestamp)
    view = replay_association_lifecycle(dated, reference)
    assert view.timestamp == reference
    assert view.events["timestamp"].le(reference).to_numpy().all()
    assert view.metrics["Confirmed"] == 2
    pairs.loc[pairs["timestamp"] > reference, "measurement_id"] = "changed-future"
    repeated = replay_association_lifecycle(dated, reference)
    assert_frame_equal(view.events, repeated.events)
    assert_frame_equal(view.records, repeated.records)


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_ui_lifecycle_status_events_and_backward_forward_seek(method):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    choose_source(app, "Three-target crossing")
    widget(app.selectbox, "Analysis").select("Data association").run()
    widget(app.selectbox, "Assignment").select(method.split()[0]).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    widget(app.toggle, "Playback").set_value(True).run()
    snapshots = {}
    for time in (0.0, 1.0, 2.5, 60.0, 1.0, 0.0):
        widget(app.slider, "Timeline (elapsed seconds)").set_value(time).run()
        assert not app.exception and not app.error
        counts = next(c.value for c in app.caption if c.value.startswith("Lifecycle ·"))
        statuses = [table.value for table in app.dataframe if "Lifecycle ID" in table.value]
        active = statuses[0] if statuses else pd.DataFrame()
        events = next(table.value for table in app.dataframe if "event" in table.value)
        assert events["timestamp"].le(time).to_numpy().all()
        if not active.empty:
            assert "Deleted" not in set(active["Status"])
        if time == 0:
            assert "Tentative: 3" in counts
        if time in snapshots:
            old_counts, old_active, old_events = snapshots[time]
            assert counts == old_counts
            assert_frame_equal(active, old_active)
            assert_frame_equal(events, old_events)
        snapshots[time] = counts, active.copy(), events.copy()
    widget(app.selectbox, "Analysis").select("Euclidean gating").run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not any(c.value.startswith("Lifecycle ·") for c in app.caption)
