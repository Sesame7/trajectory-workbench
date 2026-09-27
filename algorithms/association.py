"""One-to-one scan association. No simulator labels or measurement updates."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from algorithms.gating import MEASUREMENT_COLUMNS, PAIR_COLUMNS
from core.result import AlgorithmResult

ASSOCIATION_METHODS = ("Greedy Nearest Neighbor", "Hungarian / Global Nearest Neighbor")


def associate_scan(
    predicted: pd.DataFrame,
    measurements: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    method: str = ASSOCIATION_METHODS[0],
) -> AlgorithmResult:
    """Resolve already-gated pairs; events are matches, metadata holds unmatched rows.

    Greedy sorts by distance, then track ID and measurement ID. Hungarian maximizes
    feasible match count, then minimizes total XY distance. Dummy columns allow every
    track to remain unmatched; absent candidate edges are infinite, never selected.
    Sorted IDs make equal-cost cases reproducible without using truth or input order.
    Distances are the validated gating output, not recomputed or re-gated here.
    """
    started = perf_counter()
    if method not in ASSOCIATION_METHODS:
        raise ValueError("Choose Greedy Nearest Neighbor or Hungarian / Global Nearest Neighbor.")
    state_columns = {
        "track_id",
        "timestamp",
        "x",
        "y",
        "vx",
        "vy",
        "ax",
        "ay",
        "speed",
        "sigma_x",
        "sigma_y",
    }
    if not {"track_id", "timestamp", "x", "y"}.issubset(predicted.columns) or not set(
        predicted.columns
    ).issubset(state_columns):
        raise ValueError("Association accepts predicted state columns only, without truth labels.")
    if set(measurements.columns) != set(MEASUREMENT_COLUMNS):
        raise ValueError("Association accepts anonymous measurement columns only.")
    if set(candidates.columns) != set(PAIR_COLUMNS):
        raise ValueError("Association accepts gating pair columns only.")
    for frame, identity in ((predicted, "track_id"), (measurements, "measurement_id")):
        if not frame.columns.is_unique:
            raise ValueError("Scan columns and non-null IDs must be unique.")
        ids = frame[identity]
        assert isinstance(ids, pd.Series)  # Unique columns make this a single Series.
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError("Scan columns and non-null IDs must be unique.")
        if not ids.map(lambda value: isinstance(value, str)).all():
            raise ValueError("Association IDs must be strings.")
        if not np.isfinite(frame[["x", "y"]].to_numpy(float)).all():
            raise ValueError("Association coordinates must be finite.")
    stamps = pd.concat([predicted.timestamp, measurements.timestamp, candidates.timestamp])
    assert isinstance(stamps, pd.Series)
    if stamps.isna().to_numpy().any() or len(stamps.drop_duplicates()) > 1:
        raise ValueError("Association inputs must belong to one scan timestamp.")
    if (
        not candidates.columns.is_unique
        or candidates.duplicated(["track_id", "measurement_id"]).any()
    ):
        raise ValueError("Candidate pairs must be unique.")
    if (
        not candidates.track_id.isin(predicted.track_id).all()
        or not candidates.measurement_id.isin(measurements.measurement_id).all()
    ):
        raise ValueError("Candidate IDs must belong to the supplied scan.")
    distances = candidates.distance_m.to_numpy(float)
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("Candidate distances must be finite and non-negative.")
    tracks = predicted.sort_values("track_id").reset_index(drop=True)
    observations = measurements.sort_values("measurement_id").reset_index(drop=True)
    pairs = candidates.sort_values(["track_id", "measurement_id"]).reset_index(drop=True)
    selected: list[int] = []
    if method == ASSOCIATION_METHODS[0]:
        used_tracks: set[str] = set()
        used_measurements: set[str] = set()
        for index in pairs.sort_values(["distance_m", "track_id", "measurement_id"]).index:
            track_id = pairs.track_id.iloc[index]
            measurement_id = pairs.measurement_id.iloc[index]
            if track_id not in used_tracks and measurement_id not in used_measurements:
                selected.append(int(index))
                used_tracks.add(track_id)
                used_measurements.add(measurement_id)
    elif len(tracks) and len(observations) and len(pairs):
        n, m = len(tracks), len(observations)
        # Normalize feasible edges to [0,1]. An unmatched cost > min(n,m) makes
        # match count the first objective, regardless of the physical distance scale.
        scale = max(1.0, float(pairs.distance_m.max()))
        cost = np.full((n, m + n), np.inf)
        cost[:, m:] = min(n, m) + 1.0
        rows = pd.Index(tracks.track_id).get_indexer(pd.Index(pairs.track_id))
        columns = pd.Index(observations.measurement_id).get_indexer(pd.Index(pairs.measurement_id))
        cost[rows, columns] = pairs.distance_m.to_numpy(float) / scale
        chosen_rows, chosen_columns = linear_sum_assignment(cost)
        pair_indices = {
            (int(row), int(column)): index
            for index, (row, column) in enumerate(zip(rows, columns, strict=True))
        }
        selected = [
            pair_indices[(int(row), int(column))]
            for row, column in zip(chosen_rows, chosen_columns, strict=True)
            if column < m
        ]
    matches = (
        pairs.iloc[selected].sort_values(["track_id", "measurement_id"]).reset_index(drop=True)
    )
    unmatched_tracks = tracks.loc[~tracks.track_id.isin(matches.track_id)].copy()
    unmatched_measurements = observations.loc[
        ~observations.measurement_id.isin(matches.measurement_id)
    ].copy()
    return AlgorithmResult(
        tracks=predicted.copy(),
        events=matches,
        metrics={
            "Matched pairs": len(matches),
            "Unmatched tracks": len(unmatched_tracks),
            "Unmatched measurements": len(unmatched_measurements),
            "Runtime (ms)": (perf_counter() - started) * 1000,
        },
        metadata={
            "association_method": method,
            "unmatched_tracks": unmatched_tracks,
            "unmatched_measurements": unmatched_measurements,
        },
    )


def associate_timeline(
    gated: AlgorithmResult,
    measurements: pd.DataFrame,
    *,
    method: str,
) -> AlgorithmResult:
    """Attach scan decisions to existing predictions/gates without mutating either.

    Gating events remain intact for the Phase 3A view. Association never feeds back
    into the supplied priors or prediction timeline in this phase.
    """
    started = perf_counter()
    if gated.tracks is None or gated.events is None or gated.tracks.empty:
        raise ValueError("Association requires a predicted/gated scan timeline.")
    if not measurements.timestamp.isin(gated.tracks.timestamp).all():
        raise ValueError("Measurements must belong to the gated timeline.")
    matches, unmatched_tracks, unmatched_measurements, metrics = [], [], [], []
    for stamp, states in gated.tracks.groupby("timestamp", sort=False):
        result = associate_scan(
            states,
            measurements.loc[measurements.timestamp == stamp],
            gated.events.loc[gated.events.timestamp == stamp],
            method=method,
        )
        assert result.events is not None
        matches.append(result.events)
        unmatched_tracks.append(result.metadata["unmatched_tracks"])
        unmatched_measurements.append(result.metadata["unmatched_measurements"])
        metrics.append({"timestamp": stamp, **result.metrics})
    return replace(
        gated,
        metrics={**gated.metrics, "Association runtime (ms)": (perf_counter() - started) * 1000},
        metadata={
            **gated.metadata,
            "association_method": method,
            "association_pairs": pd.concat(matches, ignore_index=True),
            "unmatched_tracks": pd.concat(unmatched_tracks, ignore_index=True),
            "unmatched_measurements": pd.concat(unmatched_measurements, ignore_index=True),
            "association_scan_metrics": pd.DataFrame(metrics),
            "association_objective": "Greedy shortest feasible pairs; Hungarian maximum feasible "
            "cardinality then minimum total distance. ID-sorted ties. No measurement updates.",
        },
    )
