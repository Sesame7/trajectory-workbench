"""Read local CSV bytes into the common trajectory schema, without changing the source."""

import csv
from io import StringIO

import numpy as np
import pandas as pd

from core.track import REQUIRED_COLUMNS, validate_track


def read_csv_rows(
    content: bytes, required_columns: tuple[str, ...], *, row_name: str = "trajectory"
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


def parse_csv_timestamps(stamps: pd.Series) -> pd.Series:
    """Parse one timestamp mode; datetimes and naive datetimes normalize to UTC."""
    stamps = stamps.str.strip()
    numeric = pd.to_numeric(stamps, errors="coerce")
    assert isinstance(numeric, pd.Series)
    if numeric.notna().all():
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


def load_csv_trajectory(content: bytes) -> pd.DataFrame:
    """Validate every track in a UTF-8, comma-separated CSV; preserve input row order.

    Only the four core columns are imported. IDs stay strings (including leading
    zeros). Numeric timestamps are seconds; datetimes are normalized to UTC, with
    timezone-naive values interpreted as UTC. No sorting or repair is performed.
    """
    track = read_csv_rows(content, REQUIRED_COLUMNS).loc[:, list(REQUIRED_COLUMNS)].copy()
    if track["track_id"].str.strip().eq("").any():
        raise ValueError("Every CSV row must have a non-empty track_id.")
    for column in ("x", "y"):
        values = pd.to_numeric(track[column], errors="coerce")
        assert isinstance(values, pd.Series)  # Unique CSV columns retain their row index.
        values = values.astype(float)
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"Column '{column}' must contain finite numeric coordinates (metres).")
        track[column] = values

    stamps = track["timestamp"]
    assert isinstance(stamps, pd.Series)
    track["timestamp"] = parse_csv_timestamps(stamps)

    for track_id, group in track.groupby("track_id", sort=False):
        try:
            validate_track(group)
        except (ValueError, OverflowError) as exc:
            raise ValueError(
                f"Track {track_id!r}: timestamps must be usable and strictly increasing "
                "in file order, with no duplicates."
            ) from exc
    return track
