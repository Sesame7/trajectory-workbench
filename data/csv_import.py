"""Read trajectory and multi-target measurement CSV files."""

import csv
from dataclasses import dataclass
from io import StringIO

import numpy as np
import pandas as pd

from core.track import REQUIRED_COLUMNS, validate_track


@dataclass(frozen=True)
class MeasurementCSV:
    source: pd.DataFrame
    measurements: pd.DataFrame
    timestamps: pd.Series
    summary: dict[str, int | float | str]


def _read_csv_rows(
    content: bytes, required_columns: tuple[str, ...], *, row_name: str
) -> pd.DataFrame:
    """Read UTF-8 fields as strings, checking headers/row widths before pandas inference."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must use UTF-8 encoding. Export the file as UTF-8 CSV.") from exc
    try:
        rows = [row for row in csv.reader(StringIO(text), strict=True) if row]
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV: {exc}.") from exc
    if not rows:
        raise ValueError(f"CSV is empty. Include a header and at least one {row_name} row.")
    header, *records = rows
    missing = set(required_columns) - set(header)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}.")
    if len(set(header)) != len(header):
        raise ValueError("CSV column names must be unique.")
    if not records:
        raise ValueError(f"CSV contains no {row_name} rows.")
    for index, row in enumerate(records, start=1):
        if len(row) != len(header):
            raise ValueError(f"CSV data row {index} has {len(row)} fields; expected {len(header)}.")
    return pd.DataFrame(records, columns=header)


def _parse_timestamps(stamps: pd.Series) -> pd.Series:
    """Parse one timestamp mode; datetimes and naive datetimes normalize to UTC."""
    stamps = stamps.str.strip()
    numeric = pd.to_numeric(stamps, errors="coerce")
    assert isinstance(numeric, pd.Series)
    if numeric.notna().all():
        # to_numeric detects the mode but can round adjacent float timestamps together.
        if pd.api.types.is_float_dtype(numeric):
            numeric = stamps.astype(float)
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError("Numeric timestamps must be finite seconds.")
        return numeric
    if numeric.notna().any():
        raise ValueError(
            "Timestamps must all be numeric seconds or all be datetimes; "
            "mixed or missing values are not supported."
        )
    datetimes = pd.to_datetime(stamps, format="mixed", errors="coerce", utc=True)
    assert isinstance(datetimes, pd.Series)
    if datetimes.isna().any():
        raise ValueError(
            "Invalid timestamp. Use finite numeric seconds or valid datetime strings "
            "(for example, 2026-01-01T12:00:00Z), with no missing values."
        )
    return datetimes


def _parse_coordinates(frame: pd.DataFrame) -> None:
    for column in ("x", "y"):
        message = f"Column '{column}' must contain finite numeric coordinates (metres)."
        try:
            values = frame[column].astype(float)
        except ValueError as exc:
            raise ValueError(message) from exc
        assert isinstance(values, pd.Series)
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(message)
        frame[column] = values


def load_csv_trajectory(content: bytes) -> pd.DataFrame:
    """Import core trajectory fields in file order, with text IDs and UTC datetimes."""
    source = _read_csv_rows(content, REQUIRED_COLUMNS, row_name="trajectory")
    return _trajectory_columns(source)


def load_coverage_csv(content: bytes) -> pd.DataFrame:
    """Keep optional incoming pass labels without changing the general CSV schema."""
    source = _read_csv_rows(content, REQUIRED_COLUMNS, row_name="trajectory")
    track = _trajectory_columns(source)
    if "pass_id" in source:
        track["pass_id"] = source["pass_id"]
    return track


def _trajectory_columns(source: pd.DataFrame) -> pd.DataFrame:
    track = source.loc[:, list(REQUIRED_COLUMNS)].copy()
    if track["track_id"].str.strip().eq("").any():
        raise ValueError("Every CSV row must have a non-empty track_id.")
    _parse_coordinates(track)

    stamps = track["timestamp"]
    assert isinstance(stamps, pd.Series)
    track["timestamp"] = _parse_timestamps(stamps)

    for track_id, group in track.groupby("track_id", sort=False):
        try:
            validate_track(group)
        except (ValueError, OverflowError) as exc:
            raise ValueError(
                f"Track {track_id!r}: timestamps must be usable and strictly increasing "
                "in file order, with no duplicates."
            ) from exc
    return track


def load_measurement_csv(content: bytes) -> MeasurementCSV:
    """Group equal timestamps into scans and keep source metadata separate."""
    source = _read_csv_rows(content, ("timestamp", "x", "y"), row_name="measurement")
    measurements = source.loc[:, ["timestamp", "x", "y"]].copy()
    supplied = "measurement_id" in source
    if supplied:
        ids = source["measurement_id"]
        assert isinstance(ids, pd.Series)
        if ids.str.strip().eq("").any():
            raise ValueError("Every supplied measurement_id must be non-empty.")
        if ids.duplicated().any():
            raise ValueError("Supplied measurement_id values must be unique across the whole file.")
        measurements["measurement_id"] = ids
    else:
        measurements["measurement_id"] = [f"m{index:06d}" for index in range(1, len(source) + 1)]
    _parse_coordinates(measurements)
    raw_times = measurements["timestamp"]
    assert isinstance(raw_times, pd.Series)
    stamps = _parse_timestamps(raw_times)
    if not stamps.is_monotonic_increasing:
        raise ValueError("Scan timestamp groups must be strictly increasing in source row order.")
    measurements["timestamp"] = stamps
    timestamps = stamps.drop_duplicates().reset_index(drop=True)
    schedule = pd.DataFrame({"track_id": "scans", "timestamp": timestamps, "x": 0.0, "y": 0.0})
    try:
        seconds = validate_track(schedule)
    except (ValueError, OverflowError) as exc:
        raise ValueError(
            "Scan timestamps must have usable, strictly increasing elapsed times."
        ) from exc
    counts = stamps.value_counts(sort=False)
    dated = pd.api.types.is_datetime64_any_dtype(stamps)
    return MeasurementCSV(
        source=source,
        measurements=measurements.loc[:, ["timestamp", "measurement_id", "x", "y"]],
        timestamps=timestamps,
        summary={
            "Measurements": len(measurements),
            "Scans": len(timestamps),
            "Duration (s)": float(seconds[-1]),
            "Mean measurements/scan": float(counts.mean()),
            "Max measurements/scan": int(counts.max()),
            "Timestamp type": "UTC datetime" if dated else "Numeric seconds",
            "Measurement IDs": "Supplied" if supplied else "Generated",
        },
    )
