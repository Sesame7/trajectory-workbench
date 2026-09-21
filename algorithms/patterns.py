"""An explainable, single-cycle figure-eight shape heuristic."""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from shapely.geometry import LineString
from shapely.ops import nearest_points, polygonize, unary_union

from core.result import AlgorithmResult
from core.track import validate_track

EVENT_COLUMNS = ["event", "track_id", "start_timestamp", "end_timestamp", "x", "y", "shape_score"]


def _winding(xy: np.ndarray, point: np.ndarray) -> float:
    vectors = xy - point
    a, b = vectors[:-1], vectors[1:]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return float(np.arctan2(cross, np.sum(a * b, axis=1)).sum() / (2 * np.pi))


def detect_figure_eight(
    track: pd.DataFrame,
    *,
    closure_tolerance: float = 0.15,
    min_lobe_balance: float = 0.25,
    smoothing_window: int = 11,
) -> AlgorithmResult:
    """Detect a closed trajectory with two dominant, oppositely wound lobes.

    Designed for one sampled cycle. A Savitzky-Golay window removes measurement
    jitter for detection only; the returned diagnostic track makes this explicit.
    Faces below 5% of the largest lobe are treated as jitter. The shape score is
    descriptive, not a calibrated probability or a general activity classifier.
    """
    validate_track(track)
    if not np.isfinite(closure_tolerance) or not 0 < closure_tolerance <= 1:
        raise ValueError("closure_tolerance must be in (0, 1].")
    if not np.isfinite(min_lobe_balance) or not 0 < min_lobe_balance <= 1:
        raise ValueError("min_lobe_balance must be in (0, 1].")
    if (
        isinstance(smoothing_window, bool)
        or not isinstance(smoothing_window, int)
        or smoothing_window < 1
        or smoothing_window % 2 == 0
    ):
        raise ValueError("smoothing_window must be a positive odd integer; 1 disables smoothing.")
    events = pd.DataFrame(columns=EVENT_COLUMNS)
    result = AlgorithmResult(
        events=events,
        metrics={"Detected": "No", "Dominant lobes": 0, "Lobe balance": 0.0, "Shape score": 0.0},
        metadata={
            "method": "Single closed cycle; two dominant touching lobes with opposite winding.",
            "score": "Closure quality × lobe-area balance; not a probability.",
        },
    )
    if len(track) < 16:
        result.metadata["reason"] = "At least 16 samples are needed for the shape demonstration."
        return result
    xy = track[["x", "y"]].to_numpy(float)
    extent = float(np.linalg.norm(np.ptp(xy, axis=0)))
    if extent <= np.finfo(float).eps:
        result.metadata["reason"] = "Stationary trajectory; no enclosed lobes."
        return result
    gap = float(np.linalg.norm(xy[-1] - xy[0]))
    result.metrics["Endpoint gap (m)"] = gap
    result.metrics["Closure ratio"] = gap / extent
    if gap / extent > closure_tolerance:
        result.metadata["reason"] = "Endpoints are too far apart for one closed cycle."
        return result
    window = min(smoothing_window, len(xy) if len(xy) % 2 else len(xy) - 1)
    if window >= 5:
        # SciPy's return type also permits non-NumPy array backends.
        xy = np.asarray(savgol_filter(xy, window, polyorder=2, axis=0, mode="interp"), dtype=float)
    diagnostic = track.copy()
    diagnostic[["x", "y"]] = xy
    result.tracks = diagnostic
    result.metadata["smoothing_window"] = window if window >= 5 else 1
    # Closing the accepted small endpoint gap permits polygonization of one cycle.
    closed = np.vstack((xy, xy[0]))
    faces = sorted(polygonize(unary_union(LineString(closed))), key=lambda p: p.area, reverse=True)
    if not faces or faces[0].area <= extent**2 * 1e-5:
        result.metadata["reason"] = "No substantial enclosed lobes."
        return result
    lobes = [face for face in faces if face.area >= faces[0].area * 0.05]
    result.metrics["Dominant lobes"] = len(lobes)
    if len(lobes) != 2:
        result.metadata["reason"] = "The trajectory does not enclose exactly two dominant lobes."
        return result
    first, second = lobes
    balance = second.area / first.area
    opposite = (
        _winding(closed, np.array(first.representative_point().coords[0]))
        * _winding(closed, np.array(second.representative_point().coords[0]))
        < 0
    )
    near_crossing = first.distance(second) <= extent * 0.05
    score = float(max(0, 1 - gap / (extent * closure_tolerance)) * balance)
    detected = balance >= min_lobe_balance and opposite and near_crossing
    result.metrics.update(
        {
            "Detected": "Yes" if detected else "No",
            "Lobe balance": balance,
            "Shape score": score,
            "First lobe area (m²)": first.area,
            "Second lobe area (m²)": second.area,
        }
    )
    result.geometry = {"first_lobe": first, "second_lobe": second}
    result.metadata.update(
        {
            "opposite_winding": opposite,
            "lobes_near_crossing": near_crossing,
            "reason": "Two balanced, oppositely wound lobes."
            if detected
            else "Lobe checks failed.",
        }
    )
    if detected:
        p, q = nearest_points(first, second)
        crossing = (np.array(p.coords[0]) + np.array(q.coords[0])) / 2
        result.events = pd.DataFrame(
            [
                [
                    "figure_eight",
                    track["track_id"].iloc[0],
                    track["timestamp"].iloc[0],
                    track["timestamp"].iloc[-1],
                    *crossing,
                    score,
                ]
            ],
            columns=EVENT_COLUMNS,
        )
    return result
