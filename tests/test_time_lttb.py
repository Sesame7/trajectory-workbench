import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from algorithms.simplification import BUCKET_STRATEGIES, simplify_lttb
from data.generators import generate_track

TIME_BALANCED = "Equal time span (exact count)"


def clustered_track() -> pd.DataFrame:
    times = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 90, 91, 92, 93, 94, 100]
    return pd.DataFrame({"track_id": "clustered", "timestamp": times, "x": times, "y": 0.0})


@pytest.mark.parametrize("datetime", [False, True])
@pytest.mark.parametrize("target", [2, 3, 7, 16, 60, 400, 401, 500])
def test_time_balanced_exact_original_rows_and_endpoints(target, datetime):
    track = generate_track("Irregular sampling", noise_std=0.4, seed=12)
    if datetime:
        timestamps = track["timestamp"]
        assert isinstance(timestamps, pd.Series)
        track["timestamp"] = pd.Timestamp("2026-01-01", tz="Asia/Shanghai") + pd.to_timedelta(
            timestamps, unit="s"
        )
    # Row labels are not positional indices, and optional fields must survive.
    track.index = pd.Index(np.arange(len(track)) * 3 + 100)
    before = track.copy(deep=True)
    result = simplify_lttb(track, target, bucket_strategy=TIME_BALANCED)
    output = result.tracks
    assert output is not None
    assert len(output) == min(target, len(track))
    assert output.index.is_unique and output.index.is_monotonic_increasing
    assert output.index[0] == track.index[0]
    assert output.index[-1] == track.index[-1]
    assert_frame_equal(output, track.loc[output.index])
    assert_frame_equal(track, before)
    repeated = simplify_lttb(track, target, bucket_strategy=TIME_BALANCED).tracks
    assert repeated is not None
    assert_frame_equal(output, repeated)


def test_empty_buckets_keep_initial_choices_and_fill_largest_eligible_gaps():
    track = clustered_track()
    track.loc[4, "y"] = 5
    track.loc[6, "y"] = -2
    # Five time buckets, three empty. First pass picks 4 and 10 plus endpoints.
    # The largest eligible gap (4,10) chooses 6 by XY area, then (6,10)
    # chooses 7 by XY area, then (7,10) chooses 8 by the earliest-row tie.
    output = simplify_lttb(track, 7, bucket_strategy=TIME_BALANCED).tracks
    assert output is not None
    assert output.index.tolist() == [0, 4, 6, 7, 8, 10, 15]


def test_empty_bucket_collinear_ties_and_exhausted_gaps():
    track = clustered_track()
    output = simplify_lttb(track, 7, bucket_strategy=TIME_BALANCED).tracks
    assert output is not None
    assert output.index.tolist() == [0, 1, 2, 3, 4, 10, 15]
    # Near-full quotas eventually exhaust the dense cluster; even the largest
    # observation gap cannot compete once it contains no unselected samples.
    output = simplify_lttb(track, 15, bucket_strategy=TIME_BALANCED).tracks
    assert output is not None
    assert len(output) == 15
    assert output.index.is_unique
    assert {11, 12, 13}.issubset(output.index)


def test_bucket_boundaries_use_interior_span_and_last_bucket_includes_end():
    track = pd.DataFrame(
        {"track_id": "boundaries", "timestamp": [0, 10, 20, 30, 40, 50, 60, 100], "x": 0, "y": 0}
    )
    output = simplify_lttb(track, 4, bucket_strategy=TIME_BALANCED).tracks
    assert output is not None
    # Interior range [10,60], split at 35. Earliest tied rows are 10 and 40.
    assert output["timestamp"].tolist() == [0, 10, 40, 100]
    track["timestamp"] = [0, 10, 20, 35, 40, 50, 60, 100]
    output = simplify_lttb(track, 4, bucket_strategy=TIME_BALANCED).tracks
    assert output is not None
    assert output["timestamp"].tolist() == [0, 10, 35, 100]


def test_equal_duration_gap_ties_choose_earliest_gap():
    track = pd.DataFrame(
        {
            "track_id": "ties",
            "timestamp": [0, 10, 11, 12, 40, 41, 42, 70, 71, 72, 100],
            "x": 0,
            "y": 0,
        }
    )
    output = simplify_lttb(track, 7, bucket_strategy=TIME_BALANCED).tracks
    assert output is not None
    # Initial 10/40/70 choices leave three eligible 30 s gaps. Fill the earliest
    # one, then the next still-30 s gap, using first candidates on XY-area ties.
    assert output["timestamp"].tolist() == [0, 10, 11, 40, 41, 70, 100]


@pytest.mark.parametrize("strategy", BUCKET_STRATEGIES)
@pytest.mark.parametrize("size", [0, 1, 2, 16])
def test_passthrough_and_short_track_interval_metrics(strategy, size):
    track = clustered_track().iloc[:size]
    result = simplify_lttb(track, max(2, size), bucket_strategy=strategy)
    assert result.tracks is not None
    assert result.tracks is not track
    assert_frame_equal(result.tracks, track)
    if size < 2:
        assert result.metrics["Mean selected interval (s)"] == "N/A"
        assert result.metrics["Max selected interval (s)"] == "N/A"


@pytest.mark.parametrize("strategy", BUCKET_STRATEGIES)
def test_interval_metrics_and_datetime_selections_match_numeric(strategy):
    track = clustered_track()
    numeric = simplify_lttb(track, 7, bucket_strategy=strategy)
    assert numeric.tracks is not None
    intervals = np.diff(numeric.tracks["timestamp"].to_numpy(float))
    assert numeric.metrics["Mean selected interval (s)"] == pytest.approx(intervals.mean())
    assert numeric.metrics["Max selected interval (s)"] == pytest.approx(intervals.max())
    timestamps = track["timestamp"]
    assert isinstance(timestamps, pd.Series)
    track["timestamp"] = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(
        timestamps, unit="s"
    )
    dated = simplify_lttb(track, 7, bucket_strategy=strategy)
    assert dated.tracks is not None
    assert dated.tracks.index.tolist() == numeric.tracks.index.tolist()
    assert dated.metrics == numeric.metrics


def test_standard_lttb_regression_and_default_strategy():
    track = generate_track(points=31, noise_std=0.4, seed=12)
    default = simplify_lttb(track, 7).tracks
    explicit = simplify_lttb(track, 7, bucket_strategy="Equal sample count").tracks
    assert default is not None and explicit is not None
    # Recorded from the existing implementation before adding time balancing.
    assert default.index.tolist() == [0, 4, 10, 17, 21, 26, 30]
    assert_frame_equal(default, explicit)
    track["timestamp"] = np.arange(len(track), dtype=float) ** 2
    irregular = simplify_lttb(track, 7).tracks
    assert irregular is not None
    assert irregular.index.tolist() == default.index.tolist()


def test_irregular_demo_has_variable_rates_and_observation_gap():
    track = generate_track("Irregular sampling", noise_std=0.3, seed=7)
    times = track["timestamp"].to_numpy(float)
    assert np.all(np.diff(times) > 0)
    assert times[0] == 0 and times[-1] == 120
    assert not np.any((times > 45) & (times < 80))
    assert np.diff(times).max() > 35
    assert len(np.unique(np.round(np.diff(times), 5))) >= 4
    assert_frame_equal(track, generate_track("Irregular sampling", noise_std=0.3, seed=7))
    standard = simplify_lttb(track, 60).tracks
    balanced = simplify_lttb(track, 60, bucket_strategy=TIME_BALANCED).tracks
    assert standard is not None and balanced is not None
    assert standard.index.tolist() != balanced.index.tolist()


def test_invalid_strategy_and_invalid_time_are_rejected():
    track = clustered_track()
    with pytest.raises(ValueError, match="Bucket strategy"):
        simplify_lttb(track, 7, bucket_strategy="unknown")
    track.loc[5, "timestamp"] = 3
    with pytest.raises(ValueError, match="strictly increasing"):
        simplify_lttb(track, 7, bucket_strategy=TIME_BALANCED)
