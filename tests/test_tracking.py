import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from algorithms.association import ASSOCIATION_METHODS
from algorithms.filtering import kalman_cv
from algorithms.tracking import track_measurements


def stream(scans):
    rows = [
        (time, identity, x, y) for time, observations in scans for identity, x, y in observations
    ]
    return (
        pd.DataFrame(rows, columns=["timestamp", "measurement_id", "x", "y"]),
        pd.Series([time for time, _ in scans]),
    )


@pytest.fixture(params=ASSOCIATION_METHODS)
def tracked(request):
    measurements, times = stream(
        [
            (0.0, [("a0", 0, 0), ("b0", 100, 10), ("c0", 500, 500)]),
            (1.0, [("a1", 1, 0), ("b1", 99, 10)]),
            (2.0, [("a2", 2, 0), ("b2", 98, 10), ("d2", 200, 50)]),
            (3.0, [("b3", 97, 10)]),
            (4.0, [("a4", 4.3, 0), ("b4", 96, 10)]),
            (5.0, []),
            (6.0, [("b6", 94, 10)]),
            (7.0, [("b7", 93, 10)]),
            (8.0, [("b8", 92, 10)]),
            (9.0, [("b9", 91, 10)]),
            (10.0, [("a10", 10, 0), ("b10", 90, 10)]),
        ]
    )
    return measurements, times, track_measurements(measurements, times, method=request.param)


def row(result, time, track_id):
    assert result.tracks is not None
    return result.tracks.loc[
        (result.tracks["timestamp"] == time) & (result.tracks["track_id"] == track_id)
    ].iloc[0]


def test_births_initialize_from_anonymous_measurements_and_only_gate_next_scan(tracked):
    measurements, _, result = tracked
    assert result.tracks is not None
    initial = result.tracks.loc[result.tracks["scan_index"] == 0]
    assert initial["state"].tolist() == ["Tentative"] * 3
    assert initial["track_id"].tolist() == ["track-1", "track-2", "track-3"]
    np.testing.assert_array_equal(initial[["x", "y"]], measurements.iloc[:3][["x", "y"]])
    np.testing.assert_array_equal(initial[["vx", "vy"]], 0)
    assert initial["consecutive_hits"].tolist() == [1, 1, 1]
    assert initial["update_kind"].tolist() == ["initialized"] * 3
    assert initial["measurement_updated"].to_numpy().all()
    np.testing.assert_array_equal(
        np.asarray(initial["covariance"].iloc[0]), np.diag([9, 9, 100, 100])
    )
    predictions = result.metadata["predictions"]
    assert predictions.loc[predictions["timestamp"] == 0].empty
    assert set(predictions.loc[predictions["timestamp"] == 1, "track_id"]) == {
        "track-1",
        "track-2",
        "track-3",
    }
    assert "track-4" not in set(predictions.loc[predictions["timestamp"] == 2, "track_id"])
    assert "track-4" in set(predictions.loc[predictions["timestamp"] == 3, "track_id"])


def test_consecutive_hits_confirm_and_tentative_clutter_miss_deletes(tracked):
    _, _, result = tracked
    assert row(result, 1, "track-1")["state"] == "Tentative"
    assert row(result, 2, "track-1")["state"] == "Confirmed"
    assert row(result, 2, "track-1")["consecutive_hits"] == 3
    assert row(result, 1, "track-3")["state"] == "Deleted"
    assert row(result, 3, "track-4")["state"] == "Deleted"
    assert result.tracks is not None
    assert result.tracks.loc[result.tracks["track_id"] == "track-3", "timestamp"].tolist() == [0, 1]


def test_coasting_predicts_and_reacquisition_corrects_before_returning_confirmed(tracked):
    _, _, result = tracked
    previous = row(result, 2, "track-1")
    coast = row(result, 3, "track-1")
    assert coast["state"] == "Coasting" and coast["consecutive_misses"] == 1
    assert coast["measurement_id"] is None and not coast["measurement_updated"]
    assert coast["update_kind"] == "prediction_only"
    np.testing.assert_allclose(
        coast[["x", "y"]].to_numpy(float),
        previous[["x", "y"]].to_numpy(float) + previous[["vx", "vy"]].to_numpy(float),
    )
    assert np.asarray(coast["covariance"])[0, 0] > np.asarray(previous["covariance"])[0, 0]
    returned = row(result, 4, "track-1")
    assert returned["state"] == "Confirmed" and returned["consecutive_misses"] == 0
    assert returned["measurement_updated"] and returned["measurement_id"] == "a4"
    predicted = result.metadata["predictions"]
    position = predicted.loc[
        (predicted["timestamp"] == 4) & (predicted["track_id"] == "track-1"), "x"
    ].iloc[0]
    assert abs(returned["x"] - 4.3) < abs(position - 4.3)
    assert result.events is not None
    event = result.events.loc[
        (result.events["timestamp"] == 4) & (result.events["track_id"] == "track-1")
    ]
    assert event["event"].tolist() == ["reacquired"]


def test_exact_five_miss_deletion_and_no_id_reuse_or_deleted_participation(tracked):
    _, _, result = tracked
    for time in range(5, 10):
        current = row(result, time, "track-1")
        assert current["consecutive_misses"] == time - 4
        assert current["state"] == ("Deleted" if time == 9 else "Coasting")
    assert result.tracks is not None
    assert result.tracks.loc[
        (result.tracks["timestamp"] == 10) & (result.tracks["track_id"] == "track-1")
    ].empty
    assert row(result, 10, "track-5")["measurement_id"] == "a10"
    assert row(result, 10, "track-5")["state"] == "Tentative"
    for key in ("predictions", "candidate_pairs", "association_pairs"):
        table = result.metadata[key]
        assert table.loc[(table["timestamp"] > 9) & (table["track_id"] == "track-1")].empty
    assert result.events is not None
    births = result.events.loc[result.events["event"] == "created"]
    assert births["track_id"].tolist() == [f"track-{i}" for i in range(1, 6)]
    assert result.metrics == {
        "Scans": 11,
        "Created tracks": 5,
        "Active tracks": 2,
        "Deleted tracks": 3,
    }


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_matched_update_matches_independent_closed_form_cv_step(method):
    measurements, times = stream([(0.0, [("first", 0, 0)]), (2.0, [("second", 6, 0)])])
    result = track_measurements(
        measurements, times, method=method, gate_radius=20, measurement_std=2, acceleration_std=0
    )
    updated = row(result, 2, "track-1")
    # Pxx predicted = 4 + 2²*100 = 404; innovation variance 408; Px,v = 200.
    assert updated["x"] == pytest.approx(6 * 404 / 408)
    assert updated["vx"] == pytest.approx(6 * 200 / 408)
    assert np.asarray(updated["covariance"])[0, 0] == pytest.approx(4 * 404 / 408)
    assert updated["update_kind"] == "updated" and updated["measurement_updated"]
    assert updated["measurement_id"] == "second"


@pytest.mark.parametrize("method", ASSOCIATION_METHODS)
def test_competing_tracks_and_measurements_remain_one_to_one(method):
    measurements, times = stream(
        [
            (0.0, [("a", 0, 0), ("b", 2, 0)]),
            (1.0, [("c", 1, 0)]),
            (2.0, [("d", 1, 0), ("e", 1.5, 0), ("f", 100, 0)]),
        ]
    )
    result = track_measurements(measurements, times, method=method)
    pairs = result.metadata["association_pairs"]
    assert not pairs.duplicated(["timestamp", "track_id"]).any()
    assert not pairs.duplicated(["timestamp", "measurement_id"]).any()
    assert len(pairs.loc[pairs["timestamp"] == 1]) == 1
    assert len(pairs.loc[pairs["timestamp"] == 2]) == 1
    assert result.tracks is not None
    consumed = result.tracks.dropna(subset=["measurement_id"])
    assert not consumed.duplicated(["timestamp", "measurement_id"]).any()
    assert set(consumed["measurement_id"]) == set(measurements["measurement_id"])
    shuffled = track_measurements(measurements.sample(frac=1, random_state=9), times, method=method)
    assert shuffled.tracks is not None
    assert_frame_equal(result.tracks, shuffled.tracks)
    assert_frame_equal(result.metadata["candidate_pairs"], shuffled.metadata["candidate_pairs"])


@pytest.mark.parametrize("dated", [False, True])
def test_variable_dt_and_single_target_kalman_regression(dated):
    measurements, times = stream(
        [
            (10.0, [("a", 4, 7)]),
            (10.5, [("b", 5, 6.75)]),
            (13.5, [("c", 11, 5.25)]),
            (15.25, []),
        ]
    )
    if dated:
        origin = pd.Timestamp("2026-01-01", tz="UTC")
        measurements["timestamp"] = origin + pd.to_timedelta(
            measurements["timestamp"].to_numpy(), unit="s"
        )
        times = pd.Series(origin + pd.to_timedelta(times.to_numpy(), unit="s"))
    result = track_measurements(measurements, times, gate_radius=30, acceleration_std=0)
    legacy = kalman_cv(
        measurements.drop(columns="measurement_id").assign(track_id="track-1"), acceleration_std=0
    )
    assert result.tracks is not None and legacy.tracks is not None
    np.testing.assert_allclose(
        result.tracks[["x", "y", "vx", "vy"]].iloc[:3], legacy.tracks[["x", "y", "vx", "vy"]]
    )
    previous, coast = result.tracks.iloc[2], result.tracks.iloc[3]
    np.testing.assert_allclose(
        coast[["x", "y"]].to_numpy(float),
        previous[["x", "y"]].to_numpy(float) + 1.75 * previous[["vx", "vy"]].to_numpy(float),
    )
    transition = np.eye(4)
    transition[0, 2] = transition[1, 3] = 1.75
    np.testing.assert_allclose(
        np.asarray(coast["covariance"]),
        transition @ np.asarray(previous["covariance"]) @ transition.T,
    )
    assert result.tracks["timestamp"].tolist() == times.tolist()


def test_deterministic_replay_row_order_and_causal_prefix_without_input_mutation(tracked):
    measurements, times, result = tracked
    original = measurements.copy(deep=True)
    repeated = track_measurements(
        measurements.sample(frac=1, random_state=7),
        times,
        method=result.metadata["association_method"],
    )
    assert result.tracks is not None and repeated.tracks is not None
    assert result.events is not None and repeated.events is not None
    assert_frame_equal(result.tracks, repeated.tracks)
    assert_frame_equal(result.events, repeated.events)
    assert result.metrics == repeated.metrics
    for key in ("predictions", "candidate_pairs", "association_pairs", "scans"):
        assert_frame_equal(result.metadata[key], repeated.metadata[key])
    changed = measurements.copy()
    changed.loc[changed["timestamp"] > 4, ["x", "y"]] += 10000
    future = track_measurements(changed, times, method=result.metadata["association_method"])
    assert future.tracks is not None
    assert_frame_equal(
        result.tracks.loc[result.tracks["timestamp"] <= 4],
        future.tracks.loc[future.tracks["timestamp"] <= 4],
    )
    assert_frame_equal(measurements, original)


@pytest.mark.parametrize("label", ["truth_target_id", "is_clutter", "target_id"])
def test_truth_columns_rejected_at_input_boundary(label):
    measurements, times = stream([(0.0, [("anonymous", 1, 2)])])
    with pytest.raises(ValueError, match="only"):
        track_measurements(measurements.assign(**{label: "hidden"}), times)


def test_empty_stream_empty_scans_and_late_first_detection():
    empty = pd.DataFrame(columns=["timestamp", "measurement_id", "x", "y"])
    for times in (pd.Series([], dtype=float), pd.Series([0.0, 1.0])):
        result = track_measurements(empty, times)
        assert result.tracks is not None and result.tracks.empty
        assert result.events is not None and result.events.empty
        assert result.metrics["Created tracks"] == 0
        assert len(result.metadata["scans"]) == len(times)
    measurements, times = stream([(0.0, []), (1.0, [("late", 3, 4)]), (2.0, [])])
    result = track_measurements(measurements, times)
    assert row(result, 1, "track-1")["state"] == "Tentative"
    assert row(result, 2, "track-1")["state"] == "Deleted"


@pytest.mark.parametrize(
    "problem", ["duplicate_id", "nan_xy", "outside_schedule", "unordered", "nat"]
)
def test_invalid_streams_are_not_silently_repaired(problem):
    measurements, times = stream([(0.0, [("a", 0, 0)]), (1.0, [("b", 1, 0)])])
    if problem == "duplicate_id":
        measurements["measurement_id"] = "same"
    elif problem == "nan_xy":
        measurements.loc[0, "x"] = np.nan
    elif problem == "outside_schedule":
        measurements.loc[0, "timestamp"] = 100
    elif problem == "unordered":
        times = pd.Series([1.0, 0.0])
    else:
        times = pd.Series([pd.Timestamp("2026-01-01"), pd.NaT])
    with pytest.raises(ValueError):
        track_measurements(measurements, times)


@pytest.mark.parametrize(
    "options",
    [
        {"method": "unknown"},
        {"gate_radius": 0},
        {"measurement_std": 0},
        {"acceleration_std": -1},
        {"gate_radius": np.inf},
        {"measurement_std": True},
    ],
)
def test_invalid_parameters(options):
    measurements, times = stream([(0.0, [("a", 0, 0)])])
    with pytest.raises(ValueError):
        track_measurements(measurements, times, **options)
