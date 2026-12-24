import numpy as np
import pandas as pd
import pytest

from algorithms.resampling import resample_uniform
from core.statistics import trajectory_statistics
from core.track import REQUIRED_COLUMNS, validate_track
from visualization.trajectory_plot import trajectory_figure


def make_track(times, x=None, y=None):
    count = len(times)
    return pd.DataFrame(
        {
            "track_id": ["001"] * count,
            "timestamp": times,
            "x": list(range(count)) if x is None else x,
            "y": [0.0] * count if y is None else y,
        }
    )


@pytest.mark.parametrize(
    ("times", "x", "interval", "expected_times", "expected_x"),
    [
        ([10, 11, 12, 13, 14], [0, 2, 4, 6, 8], 2, [10, 12, 14], [0, 4, 8]),
        ([10, 11, 14], [0, 4, 10], 2, [10, 12, 14], [0, 6, 10]),
        ([0, 2, 5], [0, 4, 10], 2, [0, 2, 4, 5], [0, 4, 8, 10]),
        ([10, 14], [0, 8], 1, [10, 11, 12, 13, 14], [0, 2, 4, 6, 8]),
        ([10, 14], [0, 8], 10, [10, 14], [0, 8]),
        ([0, 0.3], [0, 3], 0.1, [0, 0.1, 0.2, 0.3], [0, 1, 2, 3]),
    ],
)
def test_resampling_grid_interpolation_and_endpoints(
    times, x, interval, expected_times, expected_x
):
    track = make_track(times, x, [-value for value in x])
    track.index = np.arange(len(track)) * 7 + 10  # Positional endpoints, not index labels.
    track["speed"] = 999  # Do not carry stale optional fields into interpolated output.
    original = track.copy(deep=True)
    result = resample_uniform(track, interval)
    output = result.tracks
    assert output is not None
    assert output["timestamp"].tolist() == pytest.approx(expected_times)
    assert output["x"].tolist() == pytest.approx(expected_x)
    assert output["y"].tolist() == pytest.approx([-value for value in expected_x])
    assert output["track_id"].tolist() == ["001"] * len(expected_times)
    assert list(output.columns) == list(REQUIRED_COLUMNS)
    for position in (0, -1):
        for column in ("timestamp", "x", "y"):
            assert output[column].iloc[position] == track[column].iloc[position]
    assert result.metrics["Input points"] == len(track)
    assert result.metrics["Output points"] == len(expected_times)
    assert result.metrics["Target interval (s)"] == interval
    assert result.metrics["Min output interval (s)"] == pytest.approx(np.diff(expected_times).min())
    pd.testing.assert_frame_equal(track, original)
    validate_track(output)


@pytest.mark.parametrize("timezone", [None, "UTC", "Asia/Shanghai"])
def test_datetime_resampling_retains_timezone_fractional_times_and_endpoints(timezone):
    origin = pd.Timestamp("2026-01-01 12:00:00", tz=timezone)
    track = make_track(origin + pd.to_timedelta([0, 1, 2.5], unit="s"), [0, 4, 10], [0, 2, 5])
    result = resample_uniform(track, 0.75)
    output = result.tracks
    assert output is not None
    expected = origin + pd.to_timedelta([0, 0.75, 1.5, 2.25, 2.5], unit="s")
    assert output["timestamp"].tolist() == expected.tolist()
    assert output["timestamp"].dt.tz == track["timestamp"].dt.tz
    assert output["x"].tolist() == pytest.approx([0, 3, 6, 9, 10])
    assert output["y"].tolist() == pytest.approx([0, 1.5, 3, 4.5, 5])
    stats = trajectory_statistics(track)
    assert stats.start_time == origin
    assert stats.end_time == expected[-1]
    assert stats.duration == 2.5


@pytest.mark.parametrize("count", [0, 1])
def test_short_tracks_have_no_invented_intervals_or_speed(count):
    track = make_track([10.0][:count], [2.0][:count], [3.0][:count])
    result = resample_uniform(track, 1)
    assert result.tracks is not None
    pd.testing.assert_frame_equal(result.tracks, track)
    assert result.metrics["Mean output interval (s)"] == "N/A"
    stats = trajectory_statistics(track)
    assert stats.point_count == count
    assert stats.start_time == (10 if count else None)
    assert stats.end_time == stats.start_time
    assert stats.duration == stats.path_length == stats.net_displacement == 0
    assert stats.mean_interval is stats.min_interval is stats.max_interval is None
    assert stats.mean_speed is stats.max_speed is None


def test_statistics_use_time_weighted_speed_and_segment_distances():
    track = make_track([10, 12, 15], [0, 3, 3], [0, 4, 10])
    track["speed"] = 999
    stats = trajectory_statistics(track)
    assert stats.point_count == 3
    assert (stats.start_time, stats.end_time, stats.duration) == (10, 15, 5)
    assert stats.path_length == 11
    assert stats.net_displacement == pytest.approx(np.sqrt(109))
    assert (stats.mean_interval, stats.min_interval, stats.max_interval) == (2.5, 2, 3)
    assert stats.mean_speed == 2.2
    assert stats.max_speed == 2.5


def test_stationary_regular_track_has_zero_speed():
    stats = trajectory_statistics(make_track([1, 2, 3], [4, 4, 4], [5, 5, 5]))
    assert stats.path_length == stats.net_displacement == stats.mean_speed == stats.max_speed == 0
    assert stats.mean_interval == stats.min_interval == stats.max_interval == 1


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf"), True])
def test_invalid_interval_is_rejected(interval):
    with pytest.raises(ValueError, match="finite and positive"):
        resample_uniform(make_track([0, 1]), interval)


@pytest.mark.parametrize(
    "track",
    [
        make_track([0, 0]),
        make_track([2, 1]),
        make_track([0, float("nan")]),
        make_track([0, 1], [0, float("inf")]),
        make_track(["bad", "times"]),
        make_track([0, 1]).assign(track_id=["a", "b"]),
        make_track([0, 1]).drop(columns="x"),
    ],
)
def test_statistics_and_resampling_do_not_repair_invalid_input(track):
    for operation in (trajectory_statistics, resample_uniform):
        with pytest.raises(ValueError):
            operation(track)


def test_excessive_grid_and_unrepresentable_timestamps_are_rejected():
    with pytest.raises(ValueError, match="limited to"):
        resample_uniform(make_track([0, 1]), 1e-6)
    with pytest.raises(ValueError, match="timestamp precision"):
        resample_uniform(make_track([1e16, 1e16 + 2]), 0.5)
    origin = pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError, match="timestamp precision"):
        end = pd.Timestamp("2026-01-01 00:00:00.000000002")
        resample_uniform(make_track([origin, end]), 0.1e-9)


def test_resampled_plot_keeps_original_and_equal_axes_during_playback():
    track = make_track([0, 2, 5], [0, 4, 10], [0, 2, 5])
    result = resample_uniform(track, 1)
    plot = trajectory_figure(track, result=result, function="Preprocessing", current_time=2)
    data = plot.to_plotly_json()
    assert data["layout"]["yaxis"]["scaleanchor"] == "x"
    traces = {trace["name"]: trace for trace in data["data"]}
    assert len(traces["Original / measurements"]["customdata"]) == 2
    assert len(traces["Resampled trajectory"]["customdata"]) == 3
    assert traces["Resampled trajectory"]["mode"] == "lines+markers"
