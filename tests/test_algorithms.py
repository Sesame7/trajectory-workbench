import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union

from algorithms.coverage import evaluate_coverage, plan_lawn_mower_coverage
from algorithms.filtering import kalman_cv
from algorithms.patterns import detect_figure_eight
from algorithms.simplification import simplify_lttb
from core.track import validate_track
from data.generators import AREA_DATASETS, generate_area, generate_track


@pytest.mark.parametrize("target", [2, 3, 17, 400, 401, 600])
def test_lttb_size_endpoints_order_and_original_rows(target):
    track = generate_track(noise_std=0.4, seed=12)
    before = track.copy(deep=True)
    output = simplify_lttb(track, target).tracks
    assert output is not None
    assert len(output) == min(target, len(track))
    assert output.index[0] == 0
    assert output.index[-1] == len(track) - 1
    assert output.index.is_unique and output.index.is_monotonic_increasing
    assert_frame_equal(output, track.loc[output.index])
    assert_frame_equal(track, before)


def test_lttb_preserves_spike_and_handles_collinear_ties():
    track = generate_track("Noisy constant velocity", points=7)
    track["y"] = [0, 0, 0, 30, 0, 0, 0]
    output = simplify_lttb(track, 3).tracks
    assert output is not None
    assert list(output.index) == [0, 3, 6]
    track["y"] = 0
    output = simplify_lttb(track, 4).tracks
    assert output is not None
    assert list(output.index) == [0, 1, 3, 6]


def test_kalman_improves_deterministic_position_rmse():
    track = generate_track("Noisy constant velocity", noise_std=3.0, seed=7)
    before = track.copy(deep=True)
    result = kalman_cv(track)
    filtered_rmse = result.metrics["Filtered RMSE (m)"]
    measurement_rmse = result.metrics["Measurement RMSE (m)"]
    assert isinstance(filtered_rmse, float)
    assert isinstance(measurement_rmse, float)
    assert filtered_rmse < measurement_rmse * 0.5
    assert result.tracks is not None
    assert len(result.tracks) == len(track)
    assert np.isfinite(result.tracks[["x", "y", "vx", "vy", "sigma_x", "sigma_y"]]).all().all()
    assert (result.tracks[["sigma_x", "sigma_y"]].to_numpy() >= 0).all()
    assert_frame_equal(track, before)
    repeated = kalman_cv(track)
    assert repeated.tracks is not None
    assert_frame_equal(result.tracks, repeated.tracks)


def test_kalman_one_step_matches_closed_form():
    track = generate_track("Noisy constant velocity", points=2)
    track["timestamp"] = [0.0, 2.0]
    track[["x", "y"]] = [[0.0, 0.0], [6.0, 4.0]]
    result = kalman_cv(track, measurement_std=2.0, acceleration_std=0.0)
    assert result.tracks is not None
    gain = 404.0 / 408.0  # Pxx + dt² Pvv, divided by predicted variance + R.
    np.testing.assert_allclose(result.tracks[["x", "y"]].iloc[1], gain * np.array([6.0, 4.0]))
    np.testing.assert_allclose(
        result.tracks[["vx", "vy"]].iloc[1], 200 / 408 * np.array([6.0, 4.0])
    )


def test_kalman_irregular_datetime_intervals():
    track = generate_track("Noisy constant velocity", points=101)
    seconds = np.cumsum(np.linspace(0.1, 2, len(track)))
    seconds -= seconds[0]
    track["timestamp"] = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(seconds, unit="s")
    track["x"] = track["x_true"] = 1.5 * seconds
    track["y"] = track["y_true"] = 0.65 * seconds
    output = kalman_cv(track, measurement_std=0.1, acceleration_std=0).tracks
    assert output is not None
    np.testing.assert_allclose(output[["vx", "vy"]].iloc[-1], [1.5, 0.65], atol=0.001)


@pytest.mark.parametrize("noise", [0.0, 0.3, 1.0])
def test_figure_eight_positive(noise):
    track = generate_track("Figure eight", noise_std=noise, seed=7)
    result = detect_figure_eight(track)
    assert result.metrics["Detected"] == "Yes"
    assert result.metrics["Dominant lobes"] == 2
    balance = result.metrics["Lobe balance"]
    assert isinstance(balance, float)
    assert balance > 0.85
    assert result.events is not None
    assert len(result.events) == 1
    assert result.events.iloc[0]["start_timestamp"] == 0
    assert result.events.iloc[0]["end_timestamp"] == 120
    assert np.linalg.norm(result.events[["x", "y"]].iloc[0]) < 5


def test_figure_eight_phase_rotation_translation_and_scale():
    track = generate_track()
    t = np.linspace(0.43, 2 * np.pi + 0.43, len(track))
    xy = np.column_stack((60 * np.sin(t), 35 * np.sin(2 * t)))
    theta = 0.73
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    track[["x", "y"]] = 2.3 * xy @ rotation.T + [400, -250]
    assert detect_figure_eight(track).metrics["Detected"] == "Yes"


@pytest.mark.parametrize("kind", ["Circle", "Open wave", "Noisy constant velocity"])
def test_figure_eight_negative(kind):
    result = detect_figure_eight(generate_track(kind, noise_std=0.3, seed=7))
    assert result.metrics["Detected"] == "No"
    assert result.events is not None
    assert result.events.empty


def test_figure_eight_stationary_and_unbalanced_lobes():
    track = generate_track()
    track[["x", "y"]] = 0.0
    result = detect_figure_eight(track)
    assert result.events is not None
    assert result.events.empty
    track = generate_track()
    left = track["x"] < 0
    track.loc[left, ["x", "y"]] *= 0.2
    result = detect_figure_eight(track)
    assert result.events is not None
    assert result.events.empty


@pytest.mark.parametrize("algorithm", [simplify_lttb, kalman_cv, detect_figure_eight])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_short_tracks_are_explicit_and_safe(algorithm, count):
    track = generate_track().iloc[:count]
    result = algorithm(track)
    if result.tracks is not None:
        assert len(result.tracks) == count
    if result.events is not None:
        assert result.events.empty


@pytest.mark.parametrize("kind", AREA_DATASETS)
@pytest.mark.parametrize("angle", [0, 23, 90, 137])
def test_coverage_route_stays_in_polygon_and_respects_spacing(kind, angle):
    area = generate_area(kind)
    result = plan_lawn_mower_coverage(area, spacing=10, swath_width=14, angle_degrees=angle)
    path = result.geometry["path"]
    navigable = area.buffer(1e-8)
    assert navigable.covers(path)
    assert navigable.covers(result.geometry["sweeps"])
    covered = result.geometry["swath"]
    uncovered = result.geometry["uncovered"]
    repeated = result.geometry["repeated"]
    for geometry in (covered, uncovered, repeated):
        assert geometry.is_empty or navigable.covers(geometry)
    assert covered.area + uncovered.area == pytest.approx(area.area)
    assert repeated.difference(covered).area == pytest.approx(0, abs=1e-8)
    coverage = result.metrics["Swath coverage (%)"]
    overlap = result.metrics["Repeated coverage (%)"]
    assert isinstance(coverage, float) and isinstance(overlap, float)
    assert 0 < overlap <= coverage <= 100
    np.testing.assert_allclose(np.diff(result.metadata["lane_positions_m"]), 10, atol=1e-8)
    survey_length = result.metrics["Survey length (m)"]
    transit_length = result.metrics["Transit length (m)"]
    assert isinstance(survey_length, float)
    assert isinstance(transit_length, float)
    assert result.metrics["Path length (m)"] == pytest.approx(survey_length + transit_length)
    assert result.tracks is not None
    assert result.tracks["timestamp"].iloc[-1] == pytest.approx(path.length / 5)
    assert np.all(np.diff(result.tracks["timestamp"]) > 0)


@pytest.mark.parametrize(
    ("width", "covered", "repeated"), [(6, 3600, 0), (10, 6000, 0), (14, 6000, 2000)]
)
def test_coverage_rectangle_analytic_geometry_excludes_transits(width, covered, repeated):
    result = plan_lawn_mower_coverage(box(0, 0, 100, 60), spacing=10, swath_width=width)
    assert result.metrics["Survey passes"] == 6
    assert result.metrics["Survey length (m)"] == pytest.approx(600)
    assert result.metrics["Transit length (m)"] == pytest.approx(50)
    assert result.metrics["Survey distance ratio (%)"] == pytest.approx(100 * 600 / 650)
    assert result.metrics["Covered area (m²)"] == pytest.approx(covered)
    assert result.metrics["Uncovered area (m²)"] == pytest.approx(6000 - covered)
    assert result.metrics["Repeated coverage area (m²)"] == pytest.approx(repeated)
    assert result.metrics["Swath coverage (%)"] == pytest.approx(100 * covered / 6000)
    assert result.metrics["Repeated coverage (%)"] == pytest.approx(100 * repeated / 6000)
    np.testing.assert_allclose(result.metadata["lane_positions_m"], [5, 15, 25, 35, 45, 55])
    sweeps = result.geometry["sweeps"]
    assert isinstance(sweeps, MultiLineString)
    assert sweeps.geoms[0].coords[0][0] < sweeps.geoms[0].coords[-1][0]
    assert sweeps.geoms[1].coords[0][0] > sweeps.geoms[1].coords[-1][0]


def test_coverage_evaluation_counts_triple_overlap_once_with_square_ends():
    area = box(0, 0, 50, 30)
    passes = [LineString([(20, y), (30, y)]) for y in (5, 15, 25)]
    result = evaluate_coverage(area, passes, swath_width=26)

    assert result.geometry["swath"].equals(box(7, 0, 43, 30))
    assert result.geometry["repeated"].equals(box(7, 2, 43, 28))
    assert result.metrics["Repeated coverage area (m²)"] == pytest.approx(36 * 26)


def test_coverage_swath_width_changes_only_evaluation():
    area = generate_area("Area with obstacle")
    default = plan_lawn_mower_coverage(area, spacing=12, angle_degrees=23, speed=7)
    equal = plan_lawn_mower_coverage(area, spacing=12, swath_width=12, angle_degrees=23, speed=7)
    narrow = plan_lawn_mower_coverage(area, spacing=12, swath_width=6, angle_degrees=23, speed=7)

    assert default.metrics == equal.metrics
    assert default.geometry["swath"].equals(equal.geometry["swath"])
    sweeps = default.geometry["sweeps"]
    assert isinstance(sweeps, MultiLineString)
    legacy = unary_union([line.buffer(6, cap_style="square") for line in sweeps.geoms])
    assert default.geometry["swath"].area == pytest.approx(legacy.intersection(area).area)
    assert narrow.geometry["swath"].area < default.geometry["swath"].area
    for name in ("path", "sweeps", "transits"):
        assert narrow.geometry[name].equals_exact(default.geometry[name], tolerance=0)
    assert narrow.tracks is not None and default.tracks is not None
    assert_frame_equal(narrow.tracks, default.tracks)


def test_coverage_single_lane_and_rotated_input():
    area = affinity.rotate(box(0, 0, 100, 8), 32)
    result = plan_lawn_mower_coverage(area, spacing=20, angle_degrees=32)
    assert result.metrics["Survey passes"] == 1
    assert result.metrics["Transit length (m)"] == 0
    assert result.metrics["Survey distance ratio (%)"] == 100
    assert area.buffer(1e-8).covers(result.geometry["path"])


@pytest.mark.parametrize(
    "bad_area",
    [
        Polygon(),
        Polygon([(0, 0), (1, 1), (0, 1), (1, 0)]),
        MultiPolygon([box(0, 0, 1, 1)]),
        LineString([(0, 0), (1, 1)]),
    ],
)
def test_coverage_rejects_invalid_or_unsupported_regions(bad_area):
    with pytest.raises(ValueError, match="Polygon"):
        plan_lawn_mower_coverage(bad_area)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spacing": 0},
        {"spacing": -1},
        {"spacing": 1e-8},
        {"swath_width": 0},
        {"swath_width": -1},
        {"swath_width": np.inf},
        {"swath_width": np.nan},
        {"angle_degrees": np.nan},
        {"speed": 0},
    ],
)
def test_coverage_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        plan_lawn_mower_coverage(generate_area(), **kwargs)


@pytest.mark.parametrize("target", [0, 1, 2.5, True])
def test_lttb_rejects_invalid_target(target):
    with pytest.raises(ValueError, match="target_points"):
        simplify_lttb(generate_track(), target)


@pytest.mark.parametrize(
    "kwargs", [{"measurement_std": 0}, {"measurement_std": np.nan}, {"acceleration_std": -1}]
)
def test_kalman_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        kalman_cv(generate_track(), **kwargs)


@pytest.mark.parametrize(
    "kwargs", [{"closure_tolerance": 0}, {"min_lobe_balance": 1.1}, {"smoothing_window": 4}]
)
def test_pattern_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        detect_figure_eight(generate_track(), **kwargs)


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "nan",
        "infinity",
        "multiple",
        "duplicate_time",
        "reverse_time",
        "null_id",
        "text_time",
    ],
)
def test_common_track_contract(problem):
    track = generate_track()
    if problem == "missing":
        track = track.drop(columns="x")
    elif problem == "nan":
        track.loc[1, "x"] = np.nan
    elif problem == "infinity":
        track.loc[1, "y"] = np.inf
    elif problem == "multiple":
        track.loc[1, "track_id"] = "another"
    elif problem == "duplicate_time":
        track.loc[1, "timestamp"] = 0
    elif problem == "reverse_time":
        track = track.iloc[::-1]
    elif problem == "null_id":
        track.loc[1, "track_id"] = None
    else:
        track["timestamp"] = "not a timestamp"
    with pytest.raises(ValueError):
        validate_track(track)


def test_seeded_datasets_are_reproducible():
    first = generate_track(noise_std=1, seed=42)
    assert_frame_equal(first, generate_track(noise_std=1, seed=42))
    assert not first.equals(generate_track(noise_std=1, seed=43))
