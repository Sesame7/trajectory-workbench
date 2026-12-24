from dataclasses import FrozenInstanceError

import pytest

from algorithms.lifecycle import LifecycleManager, TrackState


def confirmed_manager() -> LifecycleManager:
    manager = LifecycleManager()
    manager.update({}, ["obs-0"])
    manager.update({"track-1": "obs-1"})
    manager.update({"track-1": "obs-2"})
    return manager


def test_creation_counts_as_first_hit_and_records_observation():
    manager = LifecycleManager()
    events = manager.update({}, ["obs-0"])
    track = manager.active_tracks[0]
    assert track.track_id == "track-1"
    assert track.state == TrackState.TENTATIVE
    assert (track.consecutive_hits, track.consecutive_misses) == (1, 0)
    assert track.created_scan == track.last_scan == 0
    assert len(events) == 1 and events == manager.events
    event = events[0]
    assert (event.name, event.measurement_id, event.previous_state) == ("created", "obs-0", None)
    assert event.state == TrackState.TENTATIVE and event.scan_index == 0
    assert (event.consecutive_hits, event.consecutive_misses) == (1, 0)


def test_ids_are_monotonic_unique_and_never_reused_after_deletion():
    manager = LifecycleManager()
    for scan in range(12):
        manager.update({}, [f"obs-{scan}"])
    assert [track.track_id for track in manager.tracks] == [f"track-{i}" for i in range(1, 13)]
    assert [track.track_id for track in manager.active_tracks] == ["track-12"]
    assert all(track.state == TrackState.DELETED for track in manager.tracks[:-1])


def test_exactly_three_consecutive_hits_confirm_and_further_hits_emit_no_transition():
    manager = LifecycleManager()
    manager.update({}, ["first"])
    assert manager.update({"track-1": "second"}) == ()
    assert manager.tracks[0].state == TrackState.TENTATIVE
    assert manager.tracks[0].consecutive_hits == 2
    events = manager.update({"track-1": "third"})
    assert [event.name for event in events] == ["confirmed"]
    assert events[0].previous_state == TrackState.TENTATIVE
    assert events[0].scan_index == 2 and events[0].measurement_id == "third"
    assert manager.tracks[0].state == TrackState.CONFIRMED
    assert manager.tracks[0].consecutive_hits == 3
    assert manager.update({"track-1": "fourth"}) == ()
    assert manager.tracks[0].consecutive_hits == 4


@pytest.mark.parametrize("hits", [1, 2])
def test_tentative_miss_deletes_immediately(hits):
    manager = LifecycleManager()
    manager.update({}, ["birth"])
    if hits == 2:
        manager.update({"track-1": "second"})
    events = manager.update({})
    assert not manager.active_tracks
    assert manager.tracks[0].state == TrackState.DELETED
    assert (manager.tracks[0].consecutive_hits, manager.tracks[0].consecutive_misses) == (0, 1)
    assert [event.name for event in events] == ["deleted"]
    assert events[0].previous_state == TrackState.TENTATIVE


def test_coasting_miss_progression_and_deletion_on_exactly_fifth_miss():
    manager = confirmed_manager()
    for miss in range(1, 6):
        events = manager.update({})
        track = manager.tracks[0]
        assert track.consecutive_misses == miss and track.consecutive_hits == 0
        assert track.last_scan == 2 + miss
        if miss < 5:
            assert track.state == TrackState.COASTING and manager.active_tracks == (track,)
        else:
            assert track.state == TrackState.DELETED and not manager.active_tracks
        assert [event.name for event in events] == (
            ["entered coasting"] if miss == 1 else ["deleted"] if miss == 5 else []
        )


@pytest.mark.parametrize("misses", [1, 4])
def test_reacquisition_confirms_immediately_and_resets_consecutive_misses(misses):
    manager = confirmed_manager()
    for _ in range(misses):
        manager.update({})
    events = manager.update({"track-1": "return"})
    track = manager.tracks[0]
    assert track.state == TrackState.CONFIRMED
    assert (track.consecutive_hits, track.consecutive_misses) == (1, 0)
    assert [event.name for event in events] == ["reacquired"]
    assert events[0].previous_state == TrackState.COASTING
    assert events[0].consecutive_misses == 0 and events[0].measurement_id == "return"
    # The next gap starts a fresh five-miss allowance.
    for miss in range(1, 5):
        manager.update({})
        assert manager.tracks[0].consecutive_misses == miss
        assert manager.tracks[0].state == TrackState.COASTING
    manager.update({})
    assert manager.tracks[0].state == TrackState.DELETED


def test_deleted_tracks_are_frozen_skipped_and_cannot_revive():
    manager = LifecycleManager()
    manager.update({}, ["clutter"])
    manager.update({})
    deleted, history = manager.tracks[0], manager.events
    assert manager.update({}) == ()
    assert manager.tracks == (deleted,) and manager.events == history
    with pytest.raises(ValueError, match="cannot revive"):
        manager.update({"track-1": "return"})
    assert manager.tracks == (deleted,) and manager.events == history
    event = manager.update({}, ["new-observation"])[0]
    assert event.track_id == "track-2" and event.scan_index == 3
    assert manager.tracks[0] == deleted


def test_lifecycle_event_order_and_snapshot_counters():
    manager = confirmed_manager()
    manager.update({})
    manager.update({"track-1": "return"})
    for _ in range(5):
        manager.update({})
    assert [(event.scan_index, event.name) for event in manager.events] == [
        (0, "created"),
        (2, "confirmed"),
        (3, "entered coasting"),
        (4, "reacquired"),
        (5, "entered coasting"),
        (9, "deleted"),
    ]
    assert [event.consecutive_misses for event in manager.events] == [0, 0, 1, 0, 1, 5]
    assert [event.consecutive_hits for event in manager.events] == [1, 3, 0, 1, 0, 0]


def test_multiple_tracks_progress_independently_and_clutter_disappears():
    manager = LifecycleManager()
    manager.update({}, ["a", "b", "c"])
    events = manager.update({"track-1": "d", "track-2": "e"})
    assert [(event.track_id, event.name) for event in events] == [("track-3", "deleted")]
    manager.update({"track-1": "f", "track-2": "g"}, ["h"])
    assert [track.state for track in manager.tracks] == [
        TrackState.CONFIRMED,
        TrackState.CONFIRMED,
        TrackState.DELETED,
        TrackState.TENTATIVE,
    ]
    events = manager.update({"track-1": "i"})
    assert [(event.track_id, event.name) for event in events] == [
        ("track-2", "entered coasting"),
        ("track-4", "deleted"),
    ]
    manager.update({"track-1": "j", "track-2": "k"})
    assert [track.state for track in manager.active_tracks] == [
        TrackState.CONFIRMED,
        TrackState.CONFIRMED,
    ]
    assert manager.tracks[2].last_scan == 1 and manager.tracks[3].last_scan == 3


def test_reordered_inputs_give_identical_ids_records_and_events():
    first, second = LifecycleManager(), LifecycleManager()
    first.update({}, ["b", "a"])
    second.update({}, ["a", "b"])
    first.update({"track-2": "d", "track-1": "c"})
    second.update({"track-1": "c", "track-2": "d"})
    first.update({"track-1": "e"}, ["g", "f"])
    second.update({"track-1": "e"}, ["f", "g"])
    assert first.tracks == second.tracks and first.events == second.events
    assert [(event.track_id, event.name) for event in first.events[-4:]] == [
        ("track-1", "confirmed"),
        ("track-2", "deleted"),
        ("track-3", "created"),
        ("track-4", "created"),
    ]


def test_configurable_thresholds_include_single_hit_and_single_miss():
    manager = LifecycleManager(confirmation_hits=1, max_misses=1)
    assert [event.name for event in manager.update({}, ["a"])] == ["created", "confirmed"]
    assert manager.tracks[0].state == TrackState.CONFIRMED
    assert [event.name for event in manager.update({})] == ["entered coasting", "deleted"]
    assert manager.tracks[0].state == TrackState.DELETED


@pytest.mark.parametrize("name", ["confirmation_hits", "max_misses"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_thresholds(name, value):
    with pytest.raises(ValueError, match="positive integer"):
        LifecycleManager(**{name: value})


@pytest.mark.parametrize(
    ("matches", "unmatched"),
    [
        ({"unknown": "a"}, []),
        ({"track-1": "a", "track-2": "a"}, []),
        ({"track-1": "a"}, ["a"]),
        ({}, ["a", "a"]),
        ({"track-1": ""}, []),
    ],
)
def test_invalid_decisions_are_atomic(matches, unmatched):
    manager = LifecycleManager()
    manager.update({}, ["first", "second"])
    tracks, events = manager.tracks, manager.events
    with pytest.raises(ValueError):
        manager.update(matches, unmatched)
    assert manager.tracks == tracks and manager.events == events
    created = manager.update({}, ["new"])[-1]
    assert created.track_id == "track-3" and created.scan_index == 1


def test_empty_scans_advance_clock_and_snapshots_are_immutable():
    manager = LifecycleManager()
    assert manager.update({}) == () and not manager.tracks
    manager.update({}, ["a"])
    snapshot = manager.tracks[0]
    assert snapshot.created_scan == 1
    with pytest.raises(FrozenInstanceError):
        snapshot.__setattr__("state", TrackState.DELETED)
    manager.update({"track-1": "b"})
    assert snapshot.consecutive_hits == 1 and manager.tracks[0].consecutive_hits == 2


def test_last_scan_retains_deletions_for_one_update_only():
    lifecycle = LifecycleManager()
    lifecycle.update({}, ["m1", "m2"])
    lifecycle.update({"track-2": "m3"}, ["m4"])
    assert [track.track_id for track in lifecycle.updated_tracks] == [
        "track-1",
        "track-2",
        "track-3",
    ]
    assert [track.track_id for track in lifecycle.active_tracks] == ["track-2", "track-3"]
    lifecycle.update({})
    assert [track.track_id for track in lifecycle.updated_tracks] == ["track-2", "track-3"]
    assert len(lifecycle.tracks) == 3
