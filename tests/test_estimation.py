import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from algorithms.estimation import alpha_beta, estimate_kalman_cv, kalman_ca
from algorithms.filtering import kalman_cv
from data.generators import TRACK_DATASETS, generate_track
from visualization.trajectory_plot import trajectory_figure

ESTIMATORS = (alpha_beta, estimate_kalman_cv, kalman_ca)
STATE = ["x", "y", "vx", "vy"]
ERROR_METRICS = [
    "Position RMSE (m)",
    "Velocity RMSE (m/s)",
    "Mean position error (m)",
    "Max position error (m)",
]


def test_alpha_beta_converges_on_constant_velocity_and_reduces_measurement_noise():
    clean = generate_track("Noisy constant velocity")
    result = alpha_beta(clean)
    assert result.tracks is not None
    np.testing.assert_allclose(result.tracks[["vx", "vy"]].iloc[-1], [1.5, 0.65], atol=1e-8)
    np.testing.assert_allclose(result.tracks[["x", "y"]].iloc[-1], [180, 98], atol=1e-8)
    noisy = generate_track("Noisy constant velocity", noise_std=3, seed=7)
    filtered = alpha_beta(noisy)
    rmse = filtered.metrics["Position RMSE (m)"]
    assert isinstance(rmse, float) and rmse < 3.0


def test_alpha_beta_hand_computed_variable_dt_update():
    track = pd.DataFrame(
        {"track_id": "a", "timestamp": [10.0, 12.0, 15.0], "x": [0, 4, 10], "y": [0, 2, 5]}
    )
    result = alpha_beta(track, alpha=0.5, beta=0.25)
    assert result.tracks is not None
    np.testing.assert_allclose(
        result.tracks[STATE], [[0, 0, 0, 0], [2, 1, 0.5, 0.25], [6.75, 3.375, 25 / 24, 25 / 48]]
    )


def test_kalman_cv_adapter_preserves_legacy_state_and_api():
    track = generate_track("Noisy constant velocity", points=5, noise_std=3, seed=7)
    legacy = kalman_cv(track)
    adapted = estimate_kalman_cv(track)
    assert legacy.tracks is not None and adapted.tracks is not None
    assert_frame_equal(legacy.tracks, adapted.tracks)
    np.testing.assert_allclose(
        adapted.tracks[STATE].iloc[-1],
        [178.56668207062816, 96.30959412057294, 1.42132243384922, 0.36079402589306364],
        rtol=1e-12,
    )
    assert "Filtered RMSE (m)" in legacy.metrics
    assert adapted.metrics["Position RMSE (m)"] == pytest.approx(
        legacy.metrics["Filtered RMSE (m)"]
    )


def test_kalman_ca_constant_acceleration_with_analytical_state():
    track = generate_track("Constant acceleration", noise_std=3, seed=7)
    result = kalman_ca(track)
    assert result.tracks is not None
    assert {"ax", "ay", "sigma_x", "sigma_y"}.issubset(result.tracks.columns)
    rmse = result.metrics["Position RMSE (m)"]
    assert isinstance(rmse, float) and rmse < 2.0
    clean = kalman_ca(generate_track("Constant acceleration"), measurement_std=0.1, jerk_std=0)
    assert clean.tracks is not None
    np.testing.assert_allclose(clean.tracks[["ax", "ay"]].iloc[-1], [0.04, -0.02], atol=1e-5)
    np.testing.assert_allclose(clean.tracks[["vx", "vy"]].iloc[-1], [6.3, -1.75], atol=1e-4)


def test_kalman_ca_one_step_matches_closed_form():
    track = pd.DataFrame({"track_id": "a", "timestamp": [0.0, 2.0], "x": [0, 6], "y": [0, 4]})
    result = kalman_ca(track, measurement_std=2, jerk_std=0)
    assert result.tracks is not None
    # Prior Pxx = 4 + 4*100 + 4*1 = 408; innovation variance = 412.
    np.testing.assert_allclose(result.tracks[["x", "y"]].iloc[1], 408 / 412 * np.array([6, 4]))
    np.testing.assert_allclose(result.tracks[["vx", "vy"]].iloc[1], 204 / 412 * np.array([6, 4]))
    np.testing.assert_allclose(result.tracks[["ax", "ay"]].iloc[1], 2 / 412 * np.array([6, 4]))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_variable_intervals_datetime_equivalence_preservation_and_causality(estimator):
    time = np.concatenate(([0.0], np.cumsum(np.tile([0.1, 0.7, 1.2, 0.3], 30))))
    track = pd.DataFrame(
        {"track_id": "variable", "timestamp": time, "x": 2 * time, "y": 10 - 0.5 * time},
        index=pd.Index(np.arange(len(time)) * 2 + 10),
    )
    before = track.copy(deep=True)
    numeric = estimator(track).tracks
    assert numeric is not None
    assert len(numeric) == len(track)
    assert_frame_equal(numeric[["track_id", "timestamp"]], track.loc[:, ["track_id", "timestamp"]])
    assert np.isfinite(numeric[STATE].to_numpy()).all()
    np.testing.assert_allclose(numeric[["vx", "vy"]].iloc[-1], [2, -0.5], atol=0.01)
    assert_frame_equal(track, before)
    repeated = estimator(track).tracks
    prefix = estimator(track.iloc[:30]).tracks
    assert repeated is not None and prefix is not None
    assert_frame_equal(numeric, repeated)
    assert_frame_equal(numeric.iloc[:30], prefix)
    track["timestamp"] = pd.Timestamp("2026-01-01", tz="Asia/Shanghai") + pd.to_timedelta(
        time, unit="s"
    )
    dated = estimator(track).tracks
    assert dated is not None
    assert_frame_equal(dated[["track_id", "timestamp"]], track.loc[:, ["track_id", "timestamp"]])
    np.testing.assert_allclose(dated[STATE], numeric[STATE], atol=1e-10)


def test_kalman_ca_irregular_datetime_acceleration():
    time = np.concatenate(([0.0], np.cumsum(np.tile([0.1, 0.7, 1.2, 0.3], 100))))
    track = pd.DataFrame(
        {
            "track_id": "accelerating",
            "timestamp": pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(time, unit="s"),
            "x": 1.5 * time + 0.02 * time**2,
            "y": 20 + 0.65 * time - 0.01 * time**2,
        }
    )
    result = kalman_ca(track, measurement_std=0.1, jerk_std=0)
    assert result.tracks is not None
    np.testing.assert_allclose(result.tracks[["ax", "ay"]].iloc[-1], [0.04, -0.02], atol=1e-5)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_metrics_use_explicit_truth_and_do_not_drive_estimates(estimator):
    track = generate_track("Constant acceleration", points=51, noise_std=2)
    result = estimator(track)
    assert result.tracks is not None
    errors = np.linalg.norm(
        result.tracks[["x", "y"]].to_numpy() - track[["x_true", "y_true"]].to_numpy(), axis=1
    )
    velocity_errors = np.linalg.norm(
        result.tracks[["vx", "vy"]].to_numpy() - track[["vx_true", "vy_true"]].to_numpy(), axis=1
    )
    assert result.metrics["Position RMSE (m)"] == pytest.approx(np.sqrt(np.mean(errors**2)))
    assert result.metrics["Mean position error (m)"] == pytest.approx(errors.mean())
    assert result.metrics["Max position error (m)"] == pytest.approx(errors.max())
    assert result.metrics["Velocity RMSE (m/s)"] == pytest.approx(
        np.sqrt(np.mean(velocity_errors**2))
    )
    missing = estimator(track.loc[:, ["track_id", "timestamp", "x", "y"]])
    assert missing.tracks is not None
    assert_frame_equal(result.tracks[STATE], missing.tracks[STATE])
    assert all(missing.metrics[name] == "N/A" for name in ERROR_METRICS)
    measured = track[["x", "y"]].to_numpy()
    residuals = measured - track[["x_true", "y_true"]].to_numpy()
    assert result.metrics["Measurement RMSE (m)"] == pytest.approx(
        np.sqrt(np.mean(np.sum(residuals**2, axis=1)))
    )
    corrections = np.linalg.norm(missing.tracks[["x", "y"]].to_numpy() - measured, axis=1)
    assert missing.metrics["Mean correction (m)"] == pytest.approx(corrections.mean())
    assert missing.metrics["Max correction (m)"] == pytest.approx(corrections.max())
    assert missing.metrics["Mean estimated speed (m/s)"] == pytest.approx(
        np.linalg.norm(missing.tracks[["vx", "vy"]].to_numpy(), axis=1).mean()
    )
    partial = estimator(track.drop(columns=["vx_true", "vy_true"]))
    assert partial.metrics["Velocity RMSE (m/s)"] == "N/A"
    assert partial.metrics["Position RMSE (m)"] == result.metrics["Position RMSE (m)"]


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("size", [0, 1, 2])
def test_short_tracks(estimator, size):
    track = generate_track("Constant acceleration").iloc[:size]
    result = estimator(track)
    assert result.tracks is not None
    assert len(result.tracks) == size
    assert set(STATE).issubset(result.tracks.columns)
    if size:
        np.testing.assert_array_equal(result.tracks[["x", "y"]].iloc[0], track[["x", "y"]].iloc[0])
        np.testing.assert_array_equal(result.tracks[["vx", "vy"]].iloc[0], [0, 0])
    else:
        assert all(result.metrics[name] == "N/A" for name in ERROR_METRICS)


@pytest.mark.parametrize("name", ["alpha", "beta"])
@pytest.mark.parametrize("value", [0, -0.1, 1.01, np.nan, np.inf, True])
def test_alpha_beta_rejects_invalid_gains(name, value):
    with pytest.raises(ValueError, match=name):
        alpha_beta(generate_track(), **{name: value})


@pytest.mark.parametrize(
    "params",
    [
        {"measurement_std": 0},
        {"measurement_std": -1},
        {"measurement_std": np.nan},
        {"measurement_std": np.inf},
        {"jerk_std": -1},
        {"jerk_std": np.nan},
        {"jerk_std": np.inf},
        {"jerk_std": True},
    ],
)
def test_ca_rejects_invalid_noise(params):
    with pytest.raises(ValueError):
        kalman_ca(generate_track(), **params)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_estimators_reuse_input_validation(estimator):
    track = generate_track()
    track.loc[1, "timestamp"] = 0
    with pytest.raises(ValueError, match="strictly increasing"):
        estimator(track)
    track = generate_track()
    track.loc[2, "x"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        estimator(track)
    track = generate_track()
    track.loc[2, "vx_true"] = np.nan
    with pytest.raises(ValueError, match="Ground-truth"):
        estimator(track)


@pytest.mark.parametrize("kind", TRACK_DATASETS)
def test_generators_provide_noise_independent_analytical_truth(kind):
    clean = generate_track(kind, points=101)
    noisy = generate_track(kind, points=101, noise_std=7, seed=19)
    truth_columns = ["x_true", "y_true", "vx_true", "vy_true", "ax_true", "ay_true"]
    assert_frame_equal(clean.loc[:, truth_columns], noisy.loc[:, truth_columns])
    assert np.isfinite(clean[truth_columns].to_numpy()).all()
    # Check the exact analytical initial state, not numerical derivatives.
    omega = 2 * np.pi / 120
    expected = {
        "Figure eight": [60 * omega, 70 * omega, 0, 0],
        "Noisy constant velocity": [1.5, 0.65, 0, 0],
        "Position spike": [1.5, 0.65, 0, 0],
        "Constant acceleration": [1.5, 0.65, 0.04, -0.02],
        "Piecewise maneuver": [2, 1, 0, 0],
        "Circle": [0, 50 * omega, -50 * omega**2, 0],
        "Open wave": [1, 50 * omega, 0, 0],
        "Irregular sampling": [1, 50 * omega, 0, 0],
    }
    np.testing.assert_allclose(clean[truth_columns[2:]].iloc[0], expected[kind], atol=1e-14)


def test_ca_analytical_truth_at_multiple_sample_times():
    track = generate_track("Constant acceleration", points=5)
    t = track["timestamp"].to_numpy()
    np.testing.assert_allclose(track["x_true"], 1.5 * t + 0.02 * t**2)
    np.testing.assert_allclose(track["y_true"], 20 + 0.65 * t - 0.01 * t**2)
    np.testing.assert_allclose(track["vx_true"], 1.5 + 0.04 * t)
    np.testing.assert_allclose(track["vy_true"], 0.65 - 0.02 * t)
    np.testing.assert_allclose(track[["ax_true", "ay_true"]], np.tile([0.04, -0.02], (5, 1)))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_estimation_plot_truth_equal_axes_and_playback(estimator):
    track = generate_track("Noisy constant velocity", points=11)
    result = estimator(track)
    figure = trajectory_figure(track, result=result, function="State estimation", current_time=36.0)
    plot = figure.to_plotly_json()
    assert plot["layout"]["yaxis"]["scaleanchor"] == "x"
    assert plot["layout"]["yaxis"]["scaleratio"] == 1
    traces = {trace["name"]: trace for trace in plot["data"]}
    assert "Ground truth" in traces  # Also shown when measurements are noiseless.
    estimate = traces[f"{result.metadata['estimator']} estimate"]
    assert len(estimate["customdata"]) == 4
    assert len(traces["Original / measurements"]["customdata"]) == 4
