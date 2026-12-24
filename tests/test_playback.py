import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from algorithms.coverage import plan_lawn_mower_coverage
from algorithms.patterns import detect_figure_eight
from algorithms.simplification import simplify_lttb
from core.playback import (
    PlaybackState,
    Timeline,
    current_positions,
    format_timestamp,
    history_until,
    planned_history,
)
from data.generators import generate_area, generate_track
from visualization.trajectory_plot import trajectory_figure


def irregular_track():
    track = generate_track(points=4)
    track["timestamp"] = [10.0, 10.25, 12.0, 20.0]
    return track


def test_irregular_timeline_seeks_real_sample_times_and_slices_without_mutation():
    track = irregular_track()
    before = track.copy(deep=True)
    timeline = Timeline.from_tracks(track)
    assert timeline.samples == (0.0, 0.25, 2.0, 10.0)
    assert timeline.duration == 10
    assert timeline.step(0.25, 1) == 2
    assert timeline.step(1.0, -1) == 0.25
    assert timeline.step(2.0, -1) == 0.25
    assert timeline.step(0.0, -1) == 0
    assert timeline.step(10.0, 1) == 10
    history = history_until(track, timeline.timestamp_at(1.0))
    assert_frame_equal(history, track.iloc[:2])
    assert current_positions(history)["timestamp"].tolist() == [10.25]
    assert history_until(track, 9.0).empty
    assert_frame_equal(history_until(track, timeline.timestamp_at(timeline.duration)), track)
    assert_frame_equal(track, before)


def test_datetime_timeline_preserves_absolute_timestamp_and_timezone():
    track = irregular_track()
    track["timestamp"] = pd.Timestamp("2026-09-17T12:00:00+08:00") + pd.to_timedelta(
        [0.0, 0.25, 2.0, 10.0], unit="s"
    )
    timeline = Timeline.from_tracks(track)
    timestamp = timeline.timestamp_at(2.0)
    assert timestamp == track["timestamp"].iloc[2]
    assert format_timestamp(timestamp) == "2026-09-17 12:00:02+08:00"
    assert len(history_until(track, timestamp)) == 3


@pytest.mark.parametrize(
    "stamps",
    [
        [-0.25, 0.1, 0.3, 0.301],
        pd.Timestamp("2026-02-03T00:00Z") + pd.to_timedelta([0, 297, 16335, 32670], unit="ns"),
    ],
)
def test_stepping_preserves_exact_recorded_timestamps(stamps):
    track = irregular_track().assign(timestamp=stamps)
    timeline = Timeline.from_tracks(track)
    at = 0.0
    for i, stamp in enumerate(stamps):
        if i:
            at = timeline.step(at, 1)
        assert timeline.timestamp_at(at) == stamp
        assert len(history_until(track, timeline.timestamp_at(at))) == i + 1
    assert format_timestamp(0.301) == "0.301 s"


def test_shared_clock_slices_staggered_targets_without_connecting_them():
    first = irregular_track()
    second = first.assign(track_id="second", timestamp=first["timestamp"] + 5)
    tracks = pd.concat([first, second], ignore_index=True)
    timeline = Timeline.from_tracks(tracks)
    assert timeline.duration == 15
    assert current_positions(history_until(tracks, timeline.timestamp_at(4)))[
        "track_id"
    ].tolist() == [first["track_id"].iloc[0]]
    positions = current_positions(history_until(tracks, timeline.timestamp_at(6)))
    assert positions["timestamp"].tolist() == [12.0, 15.25]


@pytest.mark.parametrize("timestamps", [[0, 2, 1, 3], [0, 1, 1, 3], [0, 1, np.nan, 3]])
def test_timeline_rejects_misleading_time_order(timestamps):
    with pytest.raises(ValueError, match="strictly increasing"):
        Timeline.from_tracks(irregular_track().assign(timestamp=timestamps))


def test_empty_and_single_sample_timelines():
    with pytest.raises(ValueError, match="at least one"):
        Timeline.from_tracks(irregular_track().iloc[:0])
    timeline = Timeline.from_tracks(irregular_track().iloc[:1])
    assert timeline.duration == 0
    assert timeline.step(0, 1) == 0
    assert not PlaybackState(timeline.duration).play(100).playing


@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0, 5.0])
def test_clock_uses_elapsed_wall_time_not_update_count(speed):
    clock = PlaybackState(100, speed=speed).play(50)
    assert clock.advance(51.75).position == 1.75 * speed
    assert clock.advance(50.1).advance(51.75).position == pytest.approx(1.75 * speed)
    # A late refresh catches up rather than pretending exactly one frame elapsed.
    assert clock.advance(60).position == 10 * speed


def test_pause_seek_speed_change_end_and_replay():
    clock = PlaybackState(10).play(100)
    clock = clock.change_speed(2.0, 102)
    assert clock.position == 2
    clock = clock.pause(103)
    assert clock.position == 4
    assert clock.advance(500) == clock
    clock = clock.play(500).advance(501)
    assert clock.position == 6
    clock = clock.seek(3.25)
    assert clock.position == 3.25 and not clock.playing
    clock = clock.play(600).advance(610)
    assert clock.position == 10 and not clock.playing
    assert clock.play(700).position == 0
    assert clock.seek(-1).position == 0
    assert clock.seek(100).position == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"duration": -1},
        {"duration": np.inf},
        {"duration": 10, "speed": 0},
        {"duration": 10, "speed": np.nan},
    ],
)
def test_invalid_clock_values(kwargs):
    with pytest.raises(ValueError):
        PlaybackState(**kwargs)


def test_playback_plot_hides_future_samples_has_stable_equal_axes_and_leaves_results_intact():
    track = generate_track(noise_std=0.3)
    result = simplify_lttb(track, 60)
    assert result.tracks is not None
    original_result = result.tracks.copy(deep=True)
    early = trajectory_figure(track, result=result, current_time=15.0).to_plotly_json()
    later = trajectory_figure(track, result=result, current_time=70.0).to_plotly_json()
    for trace in early["data"]:
        assert all(float(row[1]) <= 15 for row in trace["customdata"])
    assert early["data"][-1]["name"] == "Current position (sample)"
    assert len(early["data"][-1]["customdata"]) == 1
    for axis in ["xaxis", "yaxis"]:
        assert early["layout"][axis]["range"] == later["layout"][axis]["range"]
    assert early["layout"]["yaxis"]["scaleanchor"] == "x"
    assert early["layout"]["yaxis"]["scaleratio"] == 1
    assert_frame_equal(result.tracks, original_result)
    static = trajectory_figure(track, result=result).to_plotly_json()
    assert len(static["data"][0]["customdata"]) == 401
    assert all(trace["name"] != "Current position (sample)" for trace in static["data"])


def test_pattern_event_appears_only_after_its_interval_completes():
    track = generate_track()
    result = detect_figure_eight(track)
    early = trajectory_figure(track, result=result, function="Pattern detection", current_time=60)
    end = trajectory_figure(track, result=result, function="Pattern detection", current_time=120)
    assert "Figure-eight crossing" not in [
        trace["name"] for trace in early.to_plotly_json()["data"]
    ]
    assert "Figure-eight crossing" in [trace["name"] for trace in end.to_plotly_json()["data"]]
    assert result.events is not None and len(result.events) == 1


def test_coverage_playback_uses_route_timestamps_and_preserves_static_plan():
    area = generate_area("Area with obstacle")
    result = plan_lawn_mower_coverage(area, swath_width=14)
    assert result.tracks is not None
    timeline = Timeline.from_tracks(result.tracks)
    assert timeline.duration == pytest.approx(result.metrics["Duration (s)"])
    frame = trajectory_figure(
        area=area, result=result, function="Coverage planning", current_time=1.0
    ).to_plotly_json()
    names = [trace["name"] for trace in frame["data"]]
    assert "Excluded obstacle" in names and "Route history" in names
    assert "Survey passes" not in names
    assert len(frame["data"][-1]["customdata"]) == 1
    static = trajectory_figure(
        area=area, result=result, function="Coverage planning"
    ).to_plotly_json()
    assert {"Survey passes", "Transit"} <= {trace["name"] for trace in static["data"]}
    overlays = static["layout"]["shapes"]
    assert {shape["name"] for shape in overlays} == {"Covered area", "Repeated coverage"}
    covered = next(shape for shape in overlays if shape["name"] == "Covered area")
    assert covered["fillrule"] == "evenodd" and covered["path"].count("M ") == 2
    assert frame["layout"]["shapes"] == overlays


def test_plan_moves_between_waypoints_and_recordings_remain_sampled():
    result = plan_lawn_mower_coverage(generate_area(), speed=5)
    assert result.tracks is not None
    waypoints = result.tracks
    original = waypoints.copy(deep=True)
    for seconds, xy in ((1, (5, 5)), (24, (120, 5)), (25, (120, 10)), (27, (115, 15))):
        history = planned_history(waypoints, seconds)
        tip = history.iloc[-1]
        assert (tip.x, tip.y) == xy
        assert tip.timestamp == seconds and history.timestamp.is_unique
        assert bool(tip.pass_id) == (seconds != 25)
    assert_frame_equal(history_until(waypoints, 1), original.iloc[:1])
    assert_frame_equal(planned_history(waypoints, 300), original)
    assert_frame_equal(waypoints, original)
