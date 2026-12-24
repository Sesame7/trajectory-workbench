"""Full-trajectory metrics, events and downloads independent of the playback cursor."""

import pandas as pd
import streamlit as st

from algorithms.estimation import estimator_comparison_table
from core.result import AlgorithmResult
from core.statistics import TrajectoryStatistics
from data.csv_export import trajectory_csv
from ui.analysis import Run
from ui.results import metric_grid
from ui.statistics import track_statistics_view


def _comparison(results: dict[str, AlgorithmResult]) -> None:
    table = estimator_comparison_table(results)
    first = next(iter(results.values()))
    if "Mean correction (m)" in first.metrics:
        table = pd.DataFrame(
            [
                {
                    "Estimator": name,
                    **{
                        key: value
                        for key, value in estimate.metrics.items()
                        if value != "N/A" and key != "Measurements"
                    },
                }
                for name, estimate in results.items()
            ]
        )
    with st.container(key="metrics", gap="xsmall"):
        st.subheader("Metrics")
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                name: st.column_config.NumberColumn(format="%.2f")
                for name in table.columns
                if name != "Estimator"
            },
        )


def _download(track: pd.DataFrame, name: str = "Trajectory") -> None:
    st.download_button(
        f"Download {name} CSV",
        data=trajectory_csv(track),
        file_name=f"{name.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        on_click="ignore",
        help="Full trajectory with track_id, timestamp, x, y for reimport.",
    )


def _data(track: pd.DataFrame, run: Run | None, unit: str) -> None:
    result = run.result if run else None
    table = track
    label = "Input"
    if run and run.comparison:
        label = "All estimates"
        frames = []
        with st.container(horizontal=True):
            for name, estimate in run.comparison.items():
                assert estimate.tracks is not None
                _download(estimate.tracks, name)
                frames.append(estimate.tracks.assign(estimator=name))
        table = pd.concat(frames, ignore_index=True)
    elif result is not None and result.tracks is not None:
        table = result.tracks
        label = "Retained samples" if "Detected anomalies" in result.metrics else "Output"
        _download(table)
    units = f"{label} · XY (m) · Timestamp: {unit}"
    if "vx" in table:
        units += " · Velocity (m/s)"
    if "ax" in table:
        units += " · Acceleration (m/s²)"
    st.caption(units)
    st.dataframe(table, hide_index=True, width="stretch")


def trajectory_details(track: pd.DataFrame, stats: TrajectoryStatistics, run: Run | None) -> None:
    result = run.result if run else None
    comparison = run.comparison if run else None
    if comparison:
        _comparison(comparison)
    elif result:
        metric_grid({k: v for k, v in result.metrics.items() if v != "N/A"})
    first = next(iter(comparison.values())) if comparison else result
    if first and "Mean correction (m)" in first.metrics:
        st.caption("Correction measures distance from the input. Accuracy requires ground truth.")
    unit = "UTC datetime" if pd.api.types.is_datetime64_any_dtype(track["timestamp"]) else "s"
    events = result.events if result else None
    *event_tab, data, diagnostics = st.tabs(
        ["Events", "Data", "Diagnostics"] if events is not None else ["Data", "Diagnostics"]
    )
    if events is not None and result is not None:
        with event_tab[0]:
            if events.empty:
                st.caption("No events detected.")
            else:
                st.caption(
                    f"Flagged samples · Time ({unit}) · Jump (m) · Speed (m/s) · "
                    "Acceleration (m/s²) · sample_position starts at zero"
                    if "Detected anomalies" in result.metrics
                    else f"Time ({unit}) · coast_age_s is time since the last observation."
                    if result.metadata.get("coasting")
                    else f"Detected lobes · XY (m) · Start and end times ({unit})"
                )
                st.dataframe(events, hide_index=True, width="stretch")
    with data:
        _data(track, run, unit)
    with diagnostics:
        track_statistics_view(stats)
        if comparison or result:
            with st.expander("Algorithm details"):
                if comparison:
                    st.json({name: estimate.metadata for name, estimate in comparison.items()})
                elif result:
                    st.json(result.metadata)
