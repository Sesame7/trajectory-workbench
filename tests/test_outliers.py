import numpy as np
import pandas as pd
import pytest

from algorithms.outliers import detect_outliers
from data.generators import generate_track
from visualization.trajectory_plot import trajectory_figure


def track(x, times=None, y=None):
    return pd.DataFrame(
        {
            "track_id": ["001"] * len(x),
            "timestamp": np.arange(len(x), dtype=float) if times is None else times,
            "x": x,
            "y": np.zeros(len(x)) if y is None else y,
        }
    )


def positions(result):
    assert result.events is not None
    return result.events["sample_position"].tolist()


def test_clean_linear_motion_and_exact_thresholds_are_not_flagged():
    original = track([0, 2, 4, 6])
    result = detect_outliers(
        original, jump_threshold=2, speed_threshold=2, acceleration_threshold=0, clean=True
    )
    assert positions(result) == []
    assert result.tracks is not None
    pd.testing.assert_frame_equal(result.tracks, original)
    assert result.metrics["Max observed speed (m/s)"] == 2
    assert result.metrics["Max observed acceleration (m/s²)"] == 0


def test_isolated_spike_flags_both_original_segments_without_recursive_removal():
    original = track([0, 1, 50, 3, 4, 5])
    original.index = [10, 20, 30, 40, 50, 60]
    original["metadata"] = "keep"
    before = original.copy(deep=True)
    result = detect_outliers(original, jump_threshold=10, clean=True)
    assert positions(result) == [2, 3]
    assert result.events is not None
    assert result.events["jump_m"].tolist() == [49, 47]
    assert result.tracks is not None
    pd.testing.assert_frame_equal(result.tracks, original.iloc[[0, 1, 4, 5]])
    pd.testing.assert_frame_equal(original, before)
    # The new 1->4 gap is not re-tested against a threshold of 2.
    assert positions(detect_outliers(original, jump_threshold=2, clean=True)) == [2, 3]
    assert detect_outliers(original, jump_threshold=10).tracks is None


@pytest.mark.parametrize("datetime", [False, True])
def test_speed_uses_actual_time_and_preserves_retained_timestamps(datetime):
    times = [0, 2, 2.1, 5]
    if datetime:
        times = pd.Timestamp("2026-01-01", tz="Asia/Shanghai") + pd.to_timedelta(times, unit="s")
    original = track([0, 2, 4, 6], times)
    result = detect_outliers(original, speed_threshold=10, clean=True)
    assert positions(result) == [2]
    assert result.metrics["Max observed speed (m/s)"] == pytest.approx(20)
    assert result.tracks is not None
    pd.testing.assert_frame_equal(result.tracks, original.iloc[[0, 1, 3]])
    assert result.events is not None
    assert result.events["timestamp"].iloc[0] == original["timestamp"].iloc[2]


def test_acceleration_uses_segment_midpoint_spacing_and_flags_third_sample():
    # velocities = 1, 5, 5; first midpoint separation = (2 + 4)/2 = 3 seconds.
    result = detect_outliers(track([0, 2, 22, 27], [0, 2, 6, 7]), acceleration_threshold=1)
    assert positions(result) == [2]
    assert result.metrics["Max observed acceleration (m/s²)"] == pytest.approx(4 / 3)
    assert result.events is not None
    assert result.events["rules"].tolist() == ["Acceleration"]


def test_acceleration_includes_direction_changes_at_constant_speed():
    result = detect_outliers(track([0, 1, 1], y=[0, 0, 1]), acceleration_threshold=1)
    assert positions(result) == [2]
    assert result.metrics["Max observed acceleration (m/s²)"] == pytest.approx(np.sqrt(2))


def test_combined_rules_count_samples_once_and_record_all_reasons():
    original = track([0, 1, 50, 3, 4, 5])
    result = detect_outliers(
        original, jump_threshold=10, speed_threshold=10, acceleration_threshold=10, clean=True
    )
    assert positions(result) == [2, 3, 4]
    assert result.events is not None
    assert result.events["rules"].tolist() == [
        "Position jump; Speed; Acceleration",
        "Position jump; Speed; Acceleration",
        "Acceleration",
    ]
    assert result.metrics["Detected anomalies"] == 3
    assert result.metrics["Retained points"] == 3
    assert positions(detect_outliers(original, acceleration_threshold=10)) == [2, 3, 4]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_short_tracks_have_explicit_unavailable_derivatives(count):
    original = track([0, 10][:count])
    result = detect_outliers(original, speed_threshold=5, acceleration_threshold=1, clean=True)
    assert positions(result) == ([1] if count == 2 else [])
    assert result.metrics["Max observed acceleration (m/s²)"] == "N/A"
    assert result.metrics["Max observed speed (m/s)"] == (10 if count == 2 else "N/A")
    assert result.tracks is not None
    assert len(result.tracks) == min(1, count)


def test_last_can_be_removed_first_is_never_tested():
    result = detect_outliers(track([100, 1, 2, 100]), jump_threshold=10, clean=True)
    assert positions(result) == [1, 3]
    assert result.tracks is not None
    assert result.tracks["x"].tolist() == [100, 2]


@pytest.mark.parametrize(
    "parameter", ["jump_threshold", "speed_threshold", "acceleration_threshold"]
)
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_thresholds_are_rejected(parameter, value):
    with pytest.raises(ValueError, match="finite and non-negative"):
        detect_outliers(track([0, 1, 2]), **{parameter: value})


def test_all_disabled_and_invalid_input_are_not_silently_repaired():
    with pytest.raises(ValueError, match="Enable at least one"):
        detect_outliers(track([0, 1]))
    for invalid in (
        track([0, 1], [1, 0]),
        track([0, np.inf]),
        track([0, 1], [0, 0]),
        track([0, 1]).assign(track_id=["a", "b"]),
        track([0, 1]).drop(columns="x"),
    ):
        with pytest.raises(ValueError):
            detect_outliers(invalid, jump_threshold=10)


def test_deterministic_synthetic_spike_is_visible_to_thresholds():
    original = generate_track("Position spike", points=101, seed=7)
    pd.testing.assert_frame_equal(original, generate_track("Position spike", points=101, seed=7))
    assert positions(detect_outliers(original, jump_threshold=10)) == [50, 51]
    assert (original[["x", "y"]].to_numpy() - original[["x_true", "y_true"]].to_numpy())[
        50
    ].tolist() == [50, -40]


@pytest.mark.parametrize("datetime", [False, True])
def test_playback_hides_future_detections_and_cleaned_samples_never_bridge_gaps(datetime):
    times = (
        pd.date_range("2026-01-01", periods=5, freq="s", tz="UTC") if datetime else [0, 1, 2, 3, 4]
    )
    original = track([0, 1, 50, 3, 4], times)
    result = detect_outliers(original, jump_threshold=10, clean=True)
    for time, expected in [(times[1], 0), (times[2], 1), (times[-1], 2)]:
        figure = trajectory_figure(
            original, result=result, function="Outlier detection", current_time=time
        )
        plot = figure.to_plotly_json()
        traces = {trace["name"]: trace for trace in plot["data"]}
        if expected:
            assert len(traces["Detected anomalies"]["customdata"]) == expected
            assert traces["Detected anomalies"]["marker"]["symbol"] == "x"
        else:
            assert "Detected anomalies" not in traces
        assert traces["Retained samples (no repair)"]["mode"] == "markers"
        assert traces["Current position (sample)"]["marker"]["symbol"] == "circle-open"
        assert plot["layout"]["yaxis"]["scaleanchor"] == "x"
