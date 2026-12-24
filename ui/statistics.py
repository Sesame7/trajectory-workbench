"""Compact selected-input statistics, independent of the algorithm result metrics."""

import streamlit as st

from core.playback import format_timestamp
from core.statistics import TrajectoryStatistics
from ui.results import format_metric


def track_statistics_view(stats: TrajectoryStatistics) -> None:
    def value(number: float | None, unit: str) -> str:
        return "N/A" if number is None else f"{format_metric(number, digits=3)} {unit}"

    with st.container(gap="xsmall"):
        st.markdown("**Selected track statistics**")
        start = format_timestamp(stats.start_time) if stats.start_time is not None else "N/A"
        end = format_timestamp(stats.end_time) if stats.end_time is not None else "N/A"
        st.caption(f"Start: {start} · End: {end}")
        groups = (
            (
                f"Points: **{stats.point_count:,}**",
                f"Duration: **{value(stats.duration, 's')}**",
                f"Path length: **{value(stats.path_length, 'm')}**",
            ),
            (
                f"Mean sampling interval: **{value(stats.mean_interval, 's')}**",
                f"Min sampling interval: **{value(stats.min_interval, 's')}**",
                f"Max sampling interval: **{value(stats.max_interval, 's')}**",
            ),
            (
                f"Net displacement: **{value(stats.net_displacement, 'm')}**",
                f"Mean speed: **{value(stats.mean_speed, 'm/s')}**",
                f"Max speed: **{value(stats.max_speed, 'm/s')}**",
            ),
        )
        for column, lines in zip(st.columns(3, gap="small"), groups, strict=True):
            column.caption("  \n".join(lines))
