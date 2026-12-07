"""Descriptive statistics from complete tracker runs, independent of playback and truth."""

from dataclasses import dataclass

import pandas as pd

from core.result import AlgorithmResult

type DiagnosticValue = int | float | None


@dataclass(frozen=True)
class TrackingDiagnostics:
    input_metrics: dict[str, DiagnosticValue]
    tracking_metrics: dict[str, DiagnosticValue]
    per_track: pd.DataFrame


def _in_seconds(values: pd.Series) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(values):
        return values.dt.total_seconds()
    return values.astype(float)


def tracking_diagnostics(
    result: AlgorithmResult,
    *,
    explicit_scan_timeline: bool,
    import_summary: dict[str, int | float | str] | None = None,
) -> TrackingDiagnostics:
    """Summarize the completed histories. None denotes an unavailable statistic.

    Set explicit_scan_timeline only when the source provides a schedule that can
    include scans with no observations. A measurement-only CSV provides observed
    scan times, so its gaps do not supply evidence of empty scans.
    """
    tracks, events = result.tracks, result.events
    scans = result.metadata.get("scans")
    matches = result.metadata.get("association_pairs")
    if (
        tracks is None
        or events is None
        or not isinstance(scans, pd.DataFrame)
        or not isinstance(matches, pd.DataFrame)
    ):
        raise ValueError("Tracking diagnostics require a complete tracker result.")

    counts, timestamps = scans["Measurements"], scans["timestamp"]
    assert isinstance(counts, pd.Series) and isinstance(timestamps, pd.Series)
    if pd.api.types.is_numeric_dtype(timestamps):
        timestamps = timestamps.astype(float)  # Keep differences signed for unsigned input.
    intervals = _in_seconds(timestamps.diff()).iloc[1:].to_numpy(dtype=float)
    scan_count = result.metrics["Scans"]
    assert isinstance(scan_count, int)
    if import_summary is None:
        measurement_count = int(counts.sum())
        duration = float(intervals.sum()) if scan_count else None
        mean_count = float(counts.mean()) if scan_count else None
        max_count = int(counts.max()) if scan_count else None
    else:
        measurement_count = int(import_summary["Measurements"])
        duration = float(import_summary["Duration (s)"])
        mean_count = float(import_summary["Mean measurements/scan"])
        max_count = int(import_summary["Max measurements/scan"])
    input_metrics: dict[str, DiagnosticValue] = {
        "Measurements": measurement_count,
        "Scans": scan_count,
        "Duration (s)": duration,
        "Min scan interval (s)": float(intervals.min()) if intervals.size else None,
        "Mean scan interval (s)": float(intervals.mean()) if intervals.size else None,
        "Max scan interval (s)": float(intervals.max()) if intervals.size else None,
        "Min measurements/scan": int(counts.min()) if scan_count else None,
        "Mean measurements/scan": mean_count,
        "Max measurements/scan": max_count,
        "Zero-measurement scans": int(counts.eq(0).sum()) if explicit_scan_timeline else None,
    }

    confirmed = events.loc[events["event"] == "confirmed", "track_id"]
    deleted = events.loc[events["event"] == "deleted", "track_id"]
    created_count = result.metrics["Created tracks"]
    deleted_count = result.metrics["Deleted tracks"]
    runtime = result.metrics.get("Runtime (ms)")
    assert isinstance(created_count, int) and isinstance(deleted_count, int)
    assert runtime is None or isinstance(runtime, (int, float))
    distances = matches["distance_m"].to_numpy(dtype=float)
    tracking_metrics: dict[str, DiagnosticValue] = {
        "Created tracks": created_count,
        "Deleted tracks": deleted_count,
        "Tracks ever confirmed": int(confirmed.nunique()),
        "Deleted before confirmation": int((~deleted.isin(confirmed)).to_numpy().sum()),
        "Reacquisition events": int(events["event"].eq("reacquired").to_numpy().sum()),
        "Accepted associations": len(matches),
        "Mean accepted distance (m)": float(distances.mean()) if distances.size else None,
        "Max accepted distance (m)": float(distances.max()) if distances.size else None,
        "Runtime (ms)": runtime,
    }

    # One state row per track per scan, including the final prediction at deletion.
    per_track = (
        tracks.assign(
            initializations=tracks["update_kind"].eq("initialized"),
            measurement_updates=tracks["update_kind"].eq("updated"),
            coasting_scans=tracks["state"].eq("Coasting"),
        )
        .groupby("track_id", sort=False, as_index=False)
        .agg(
            first_timestamp=("timestamp", "first"),
            final_timestamp=("timestamp", "last"),
            final_state=("state", "last"),
            initializations=("initializations", "sum"),
            measurement_updates=("measurement_updates", "sum"),
            coasting_scans=("coasting_scans", "sum"),
        )
    )
    assert isinstance(per_track, pd.DataFrame)
    first, final = per_track["first_timestamp"], per_track["final_timestamp"]
    assert isinstance(first, pd.Series) and isinstance(final, pd.Series)
    if not pd.api.types.is_datetime64_any_dtype(first):
        first, final = first.astype(float), final.astype(float)
    per_track["duration_s"] = _in_seconds(final - first)
    per_track["ever_confirmed"] = per_track["track_id"].isin(confirmed)
    return TrackingDiagnostics(
        input_metrics,
        tracking_metrics,
        per_track.loc[
            :,
            [
                "track_id",
                "first_timestamp",
                "final_timestamp",
                "final_state",
                "duration_s",
                "ever_confirmed",
                "initializations",
                "measurement_updates",
                "coasting_scans",
            ],
        ],
    )
