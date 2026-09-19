import numpy as np
import pandas as pd
import pytest

from algorithms.smoothing import smooth_moving_average, smooth_savgol
from core.track import REQUIRED_COLUMNS
from data.generators import generate_track
from visualization.trajectory_plot import trajectory_figure


def make_track(x, y=None, timestamps=None):
    return pd.DataFrame(
        {
            "track_id": ["001"] * len(x),
            "timestamp": np.arange(len(x), dtype=float) if timestamps is None else timestamps,
            "x": x,
            "y": np.zeros(len(x)) if y is None else y,
        }
    )


def test_moving_average_known_signal_and_metrics():
    result = smooth_moving_average(make_track([0, 0, 9, 0, 0], [0, 3, 0, 3, 0]), 3)
    output = result.tracks
    assert output is not None
    np.testing.assert_allclose(output["x"], [0, 3, 3, 3, 0])
    np.testing.assert_allclose(output["y"], [0, 1, 2, 1, 0])
    expected_displacement = (2 * np.sqrt(13) + np.sqrt(40)) / 5
    assert result.metrics["Mean displacement (m)"] == pytest.approx(expected_displacement)
    assert result.metrics["Path length before (m)"] == pytest.approx(6 + 2 * np.sqrt(90))
    assert result.metrics["Path length after (m)"] == pytest.approx(2 + 2 * np.sqrt(10))


def test_moving_average_truncates_boundary_windows_and_pins_endpoints():
    result = smooth_moving_average(make_track([0, 2, 4, 6, 8, 10, 12]), 5)
    assert result.tracks is not None
    np.testing.assert_allclose(result.tracks["x"], [0, 3, 4, 6, 8, 9, 12])


def test_savgol_known_impulse_coefficients_and_fixed_endpoints():
    result = smooth_savgol(make_track([0, 0, 0, 35, 0, 0, 0]), 5, 2)
    assert result.tracks is not None
    np.testing.assert_allclose(result.tracks["x"].iloc[2:5], [12, 17, 12], atol=1e-12)
    assert result.tracks["x"].iloc[0] == result.tracks["x"].iloc[-1] == 0


def test_savgol_preserves_quadratic_in_both_axes_including_edge_fits():
    sample = np.arange(9, dtype=float)
    track = make_track(sample**2 + 3 * sample, 2 * sample**2 - sample)
    result = smooth_savgol(track, 5, 2)
    assert result.tracks is not None
    np.testing.assert_allclose(result.tracks[["x", "y"]], track[["x", "y"]], atol=1e-12)


@pytest.mark.parametrize("method", [smooth_moving_average, smooth_savgol])
@pytest.mark.parametrize("time_kind", ["regular", "irregular", "datetime"])
def test_preserves_times_ids_index_and_input_without_stale_optional_fields(method, time_kind):
    times = np.array([10, 11, 13, 17, 18, 25, 31], dtype=float)
    if time_kind == "regular":
        times = np.arange(7, dtype=float)
    stamps = (
        pd.Timestamp("2026-01-01", tz="Asia/Shanghai") + pd.to_timedelta(times, unit="s")
        if time_kind == "datetime"
        else times
    )
    track = make_track([0, 4, 1, 7, 3, 9, 6], [5, 3, 8, 3, 7, 1, 4], stamps)
    track.index = np.arange(7) * 3 + 8
    track["speed"] = 999
    original = track.copy(deep=True)
    result = method(track, 5)
    output = result.tracks
    assert output is not None
    pd.testing.assert_frame_equal(
        output[["track_id", "timestamp"]], track[["track_id", "timestamp"]]
    )
    np.testing.assert_array_equal(output[["x", "y"]].iloc[[0, -1]], track[["x", "y"]].iloc[[0, -1]])
    assert list(output.columns) == list(REQUIRED_COLUMNS)
    assert result.metrics["Input points"] == result.metrics["Output points"] == len(track)
    pd.testing.assert_frame_equal(track, original)
    # Neither smoother changes weights when only the timestamps change.
    regular = method(track.assign(timestamp=np.arange(7)), 5).tracks
    assert regular is not None
    np.testing.assert_allclose(output[["x", "y"]], regular[["x", "y"]])


@pytest.mark.parametrize("method", [smooth_moving_average, smooth_savgol])
def test_reduces_error_on_deterministic_noisy_signal(method):
    track = generate_track("Noisy constant velocity", seed=7, noise_std=3.0)
    result = method(track, 11)
    assert result.tracks is not None
    truth = track[["x_true", "y_true"]].to_numpy()
    before = np.mean((track[["x", "y"]].to_numpy() - truth) ** 2)
    after = np.mean((result.tracks[["x", "y"]].to_numpy() - truth) ** 2)
    assert after < before


@pytest.mark.parametrize("method", [smooth_moving_average, smooth_savgol])
@pytest.mark.parametrize("window", [0, -1, 2, 4, 7, 3.0, True])
def test_invalid_windows_are_rejected(method, window):
    with pytest.raises(ValueError, match="Window size"):
        method(make_track([0, 1, 2, 3, 4]), window)


@pytest.mark.parametrize("order", [-1, 5, 6, 2.0, True])
def test_invalid_polynomial_order_is_rejected(order):
    with pytest.raises(ValueError, match="Polynomial order"):
        smooth_savgol(make_track([0, 1, 2, 3, 4]), 5, order)


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("method", [smooth_moving_average, smooth_savgol])
def test_short_tracks_reject_oversized_window_without_adjusting_it(method, count):
    with pytest.raises(ValueError, match="must not exceed"):
        method(make_track(list(range(count))), 3)


@pytest.mark.parametrize("count", [1, 2, 5])
def test_window_one_is_identity_for_both_methods(count):
    track = make_track(np.arange(count, dtype=float))
    for result in (smooth_moving_average(track, 1), smooth_savgol(track, 1, 0)):
        assert result.tracks is not None
        pd.testing.assert_frame_equal(result.tracks, track)
        assert result.metrics["Mean displacement (m)"] == 0


@pytest.mark.parametrize("method", [smooth_moving_average, smooth_savgol])
@pytest.mark.parametrize("problem", ["unordered", "nonfinite", "multiple", "missing"])
def test_invalid_tracks_are_not_repaired(method, problem):
    track = make_track([0.0, 1.0, 2.0, 3.0, 4.0])
    if problem == "unordered":
        track["timestamp"] = [0, 1, 3, 2, 4]
    elif problem == "nonfinite":
        track.loc[2, "x"] = np.inf
    elif problem == "multiple":
        track.loc[2, "track_id"] = "other"
    else:
        track = track.drop(columns="x")
    with pytest.raises(ValueError):
        method(track)


@pytest.mark.parametrize("method", [smooth_moving_average, smooth_savgol])
def test_smoothed_history_uses_existing_equal_scale_playback(method):
    track = make_track([0, 5, 2, 7, 4], timestamps=[0, 2, 5, 7, 9])
    result = method(track)
    figure = trajectory_figure(track, result=result, function="Smoothing", current_time=5)
    plot = figure.to_plotly_json()
    traces = {trace["name"]: trace for trace in plot["data"]}
    assert len(traces["Original / measurements"]["customdata"]) == 3
    assert len(traces["Smoothed trajectory"]["customdata"]) == 3
    assert plot["layout"]["yaxis"]["scaleanchor"] == "x"
