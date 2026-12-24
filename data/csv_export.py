"""Shared UTF-8 serialization for ordered trajectories and scan histories."""

from datetime import datetime

import pandas as pd

from core.track import REQUIRED_COLUMNS


def csv_bytes(frame: pd.DataFrame, columns: list[str]) -> bytes:
    selected = frame.loc[:, columns]
    timestamps = selected["timestamp"]
    assert isinstance(timestamps, pd.Series)
    # Association history can have object dtype after concatenating empty scans.
    if not timestamps.empty and isinstance(timestamps.iat[0], datetime):
        utc = pd.to_datetime(timestamps, utc=True)
        assert isinstance(utc, pd.Series)
        timespec = "nanoseconds" if utc.dt.nanosecond.to_numpy().any() else "microseconds"
        selected = selected.assign(
            timestamp=utc.map(lambda stamp: stamp.isoformat(timespec=timespec))
        )
    # A fixed line ending also keeps embedded CR or LF characters in IDs quoted.
    return selected.to_csv(index=False, na_rep="", lineterminator="\r\n").encode("utf-8")


def trajectory_csv(track: pd.DataFrame) -> bytes:
    """Export only the four fields accepted on reimport, preserving IDs and timestamps."""
    return csv_bytes(track, list(REQUIRED_COLUMNS))
