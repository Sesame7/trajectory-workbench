from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from algorithms import estimation
from data.generators import _maneuver_state, generate_track
from visualization.trajectory_plot import trajectory_figure

APP = Path(__file__).resolve().parents[1] / "app.py"
TRUTH = ["x_true", "y_true", "vx_true", "vy_true", "ax_true", "ay_true"]


def widget(elements, label):
    return next(element for element in elements if element.label == label)


def test_maneuver_deterministic_noise_independent_analytical_truth():
    clean = generate_track("Piecewise maneuver", points=401)
    noisy = generate_track("Piecewise maneuver", points=401, noise_std=3, seed=7)
    assert_frame_equal(noisy, generate_track("Piecewise maneuver", noise_std=3, seed=7))
    assert_frame_equal(clean[TRUTH], noisy[TRUTH])
    thin = generate_track("Piecewise maneuver", points=5)
    assert_frame_equal(
        thin[TRUTH].reset_index(drop=True), clean.iloc[::100][TRUTH].reset_index(drop=True)
    )
    np.testing.assert_allclose(
        thin[["x_true", "y_true"]], [[0, 20], [60, 50], [165, 35], [315, -25], [420, -67]]
    )
    np.testing.assert_allclose(
        thin[["vx_true", "vy_true"]], [[2, 1], [2, 1], [5, -2], [5, -2], [2, -0.8]]
    )
    np.testing.assert_allclose(
        thin[["ax_true", "ay_true"]], [[0, 0], [0.1, -0.1], [0, 0], [-0.1, 0.04], [-0.1, 0.04]]
    )
    final = clean.loc[clean["timestamp"] >= 90, ["vx_true", "vy_true"]].to_numpy()
    assert np.all(np.diff(np.linalg.norm(final, axis=1)) < 0)
    assert np.all(final @ final[0] > 0)  # Deceleration never reverses travel direction.


@pytest.mark.parametrize("boundary", [30.0, 60.0, 90.0])
def test_maneuver_continuity_and_right_continuous_acceleration(boundary):
    time = np.array([boundary - 1e-7, boundary, boundary + 1e-7])
    position, velocity, acceleration = _maneuver_state(time)
    np.testing.assert_allclose(position[0], position[1], atol=1e-6, rtol=0)
    np.testing.assert_allclose(position[2], position[1], atol=1e-6, rtol=0)
    np.testing.assert_allclose(velocity[0], velocity[1], atol=1e-7, rtol=0)
    np.testing.assert_allclose(velocity[2], velocity[1], atol=1e-7, rtol=0)
    assert not np.array_equal(acceleration[0], acceleration[1])
    np.testing.assert_array_equal(acceleration[1], acceleration[2])


def test_comparison_identical_inputs_parameter_forwarding_and_timing(monkeypatch):
    track = generate_track("Piecewise maneuver", noise_std=3)
    before = track.copy(deep=True)
    calls = []

    def spy(function):
        def call(data, **params):
            calls.append((data, params))
            assert_frame_equal(data, before)
            return function(data, **params)

        return call

    for name in ("alpha_beta", "estimate_kalman_cv", "kalman_ca"):
        monkeypatch.setattr(estimation, name, spy(getattr(estimation, name)))
    clock = iter([0, 0.001, 10, 10.002, 20, 20.003])
    monkeypatch.setattr(estimation, "perf_counter", lambda: next(clock))
    results = estimation.compare_estimators(
        track, alpha=0.6, beta=0.1, measurement_std=2, acceleration_std=0.3, jerk_std=0.04
    )
    assert all(data is track for data, _ in calls)
    assert [params for _, params in calls] == [
        {"alpha": 0.6, "beta": 0.1},
        {"measurement_std": 2, "acceleration_std": 0.3},
        {"measurement_std": 2, "jerk_std": 0.04},
    ]
    assert [result.metrics["Runtime (ms)"] for result in results.values()] == pytest.approx(
        [1, 2, 3]
    )
    assert_frame_equal(track, before)


@pytest.mark.parametrize("datetime", [False, True])
@pytest.mark.parametrize("truth", [False, True])
def test_comparison_matches_individual_states_and_full_trajectory_metrics(datetime, truth):
    track = generate_track("Piecewise maneuver", points=101, noise_std=3)
    if datetime:
        timestamps = track["timestamp"]
        assert isinstance(timestamps, pd.Series)
        track["timestamp"] = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(
            timestamps, unit="s"
        )
    if not truth:
        track = track.drop(columns=TRUTH)
    results = estimation.compare_estimators(track)
    table = estimation.estimator_comparison_table(results)
    assert table["Estimator"].tolist() == list(estimation.ESTIMATORS)
    for row, (name, estimator) in enumerate(
        zip(
            estimation.ESTIMATORS,
            (estimation.alpha_beta, estimation.estimate_kalman_cv, estimation.kalman_ca),
            strict=True,
        )
    ):
        individual = estimator(track)
        result = results[name]
        assert individual.tracks is not None and result.tracks is not None
        assert_frame_equal(result.tracks, individual.tracks)
        assert_frame_equal(
            result.tracks[["track_id", "timestamp"]], track[["track_id", "timestamp"]]
        )
        for column in table.columns[1:]:
            assert table.iloc[row][column] == result.metrics[column]
            if column != "Runtime (ms)":
                assert result.metrics[column] == individual.metrics[column]
                if not truth:
                    assert result.metrics[column] == "N/A"
        # Initialization contributes its actual velocity error to the same metrics.
        if truth:
            errors = (
                result.tracks[["vx", "vy"]].to_numpy() - track[["vx_true", "vy_true"]].to_numpy()
            )
            assert np.linalg.norm(errors[0]) > 0
            assert result.metrics["Velocity RMSE (m/s)"] == pytest.approx(
                np.sqrt(np.mean(np.sum(errors**2, axis=1)))
            )


@pytest.mark.parametrize("size", [0, 1, 2])
def test_comparison_short_tracks(size):
    track = generate_track("Piecewise maneuver").iloc[:size]
    results = estimation.compare_estimators(track)
    assert len(estimation.estimator_comparison_table(results)) == 3
    for result in results.values():
        assert result.tracks is not None and len(result.tracks) == size


def test_comparison_plot_playback_and_full_run_bounds_do_not_mutate_results():
    track = generate_track("Piecewise maneuver", noise_std=3)
    results = estimation.compare_estimators(track)
    table = estimation.estimator_comparison_table(results)
    snapshots = {
        name: result.tracks.copy(deep=True)
        for name, result in results.items()
        if result.tracks is not None
    }
    layouts = []
    for timestamp, count in [(0.0, 1), (30.0, 101), (90.0, 301), (120.0, 401)]:
        plot = trajectory_figure(
            track, comparison=results, function="State estimation", current_time=timestamp
        ).to_plotly_json()
        traces = {trace["name"]: trace for trace in plot["data"]}
        for name in [
            "Original / measurements",
            "Ground truth",
            *[f"{name} estimate" for name in estimation.ESTIMATORS],
        ]:
            assert len(traces[name]["customdata"]) == count
        assert len(traces["Current position (sample)"]["customdata"]) == 1
        assert (
            len({traces[f"{name} estimate"]["line"]["dash"] for name in estimation.ESTIMATORS}) == 3
        )
        assert plot["layout"]["yaxis"]["scaleanchor"] == "x"
        assert plot["layout"]["yaxis"]["scaleratio"] == 1
        layouts.append((plot["layout"]["xaxis"]["range"], plot["layout"]["yaxis"]["range"]))
    assert all(layout == layouts[0] for layout in layouts)
    assert_frame_equal(table, estimation.estimator_comparison_table(results))
    for name, result in results.items():
        assert result.tracks is not None
        assert_frame_equal(result.tracks, snapshots[name])
    extreme = results["Alpha-Beta"].tracks
    assert extreme is not None
    extreme.loc[extreme.index[-1], "x"] = 1000
    plot = trajectory_figure(
        track, comparison=results, function="State estimation", current_time=0
    ).to_plotly_json()
    assert plot["layout"]["xaxis"]["range"][1] > 1000


def test_comparison_ui_playback_parameter_changes_and_single_mode_regression():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Synthetic dataset").select("Piecewise maneuver").run()
    assert widget(app.selectbox, "Function").value == "State estimation"
    assert not widget(app.checkbox, "Compare estimators").value
    widget(app.number_input, "Alpha (position gain)").set_value(0.5).run()
    widget(app.checkbox, "Compare estimators").set_value(True).run()
    assert widget(app.selectbox, "Algorithm").disabled
    assert widget(app.number_input, "Alpha (position gain)").value == 0.5
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    table = app.dataframe[0].value.copy()
    assert table["Estimator"].tolist() == list(estimation.ESTIMATORS)
    assert len(app.dataframe[1].value) == 3 * 401
    widget(app.toggle, "Playback").set_value(True).run()
    widget(app.slider, "Timeline (elapsed seconds)").set_value(60.0).run()
    assert not app.exception
    assert_frame_equal(table, app.dataframe[0].value)
    widget(app.number_input, "Jerk process noise std (m/s^2.5)").set_value(0.05).run()
    assert not widget(app.toggle, "Playback").value
    assert len(app.dataframe) == 1  # Only input data; no stale comparison table.
    widget(app.button, "Run").click().run()
    widget(app.checkbox, "Compare estimators").set_value(False).run()
    assert len(app.dataframe) == 1
    assert widget(app.number_input, "Alpha (position gain)").value == 0.5
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert widget(app.metric, "Measurements").value == "401"
    assert len(app.dataframe) == 1 and len(app.dataframe[0].value) == 401
    assert "estimator" not in app.dataframe[0].value
    widget(app.button, "Reset").click().run()
    assert widget(app.selectbox, "Function").value == "Simplification"


def test_comparison_csv_no_truth_ui(monkeypatch):
    content = BytesIO(b"track_id,timestamp,x,y\na,0,0,0\na,1,2,1\na,3,6,2\n")
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: content)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    widget(app.selectbox, "Data source").select("CSV").run()
    widget(app.selectbox, "Function").select("State estimation").run()
    widget(app.checkbox, "Compare estimators").set_value(True).run()
    widget(app.button, "Run").click().run()
    assert not app.exception and not app.error
    assert app.dataframe[0].value["Position RMSE (m)"].tolist() == ["N/A"] * 3
