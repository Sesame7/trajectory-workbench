"""Complete tracker controls, scan results and full-run diagnostics."""

import streamlit as st

from algorithms.association import ASSOCIATION_METHODS
from core.playback import format_timestamp
from core.tracking_diagnostics import DiagnosticValue, TrackingDiagnostics
from core.tracking_view import TrackerView
from data.measurement_csv import MeasurementCSV
from data.multi_target import MultiTargetScenario
from data.tracking_evaluation import evaluate_tracker

COMPLETE_TRACKER_MODES = {
    "Complete tracker — Greedy": ASSOCIATION_METHODS[0],
    "Complete tracker — Hungarian": ASSOCIATION_METHODS[1],
}


def tracking_details(
    scenario: MultiTargetScenario | MeasurementCSV,
    view: TrackerView,
    *,
    exports: dict[str, bytes],
    full_run: TrackingDiagnostics,
) -> None:
    evaluation = (
        evaluate_tracker(view, scenario.labels, scenario.truth)
        if isinstance(scenario, MultiTargetScenario)
        else None
    )
    truth_metrics: dict[str, float | int | str] = {
        "Correct associations": "N/A",
        "Incorrect associations": "N/A",
        "Clutter assignments": "N/A",
        "Confirmed RMSE (m)": "N/A",
    }
    if evaluation is not None:
        truth_metrics = evaluation.metrics
    values = {**view.metrics, **truth_metrics}
    st.caption(
        f"Scan timestamp: {format_timestamp(view.timestamp)} · "
        "State/association metrics: current scan · Created/deleted: through this scan."
    )
    with st.container(key="metrics", gap="xsmall"):
        st.subheader("Metrics")
        items = list(values.items())
        for offset in range(0, len(items), 6):
            group = items[offset : offset + 6]
            for column, (label, value) in zip(
                st.columns(len(group), gap="xsmall"), group, strict=True
            ):
                column.metric(label, f"{value:.2f}" if isinstance(value, float) else value)
    st.caption("Active tracker-generated tracks · XY: m · velocity: m/s")
    st.dataframe(
        view.active[["track_id", "state", "x", "y", "vx", "vy", "measurement_id", "update_kind"]],
        hide_index=True,
        width="stretch",
    )
    events, data, diagnostics = st.tabs(["Events", "Data", "Diagnostics"])
    with events:
        st.caption("Lifecycle events through this scan · ordered by scan and transition.")
        st.dataframe(view.events, hide_index=True, width="stretch")
        st.caption("Current matched pairs · pre-update association distance: m")
        st.dataframe(view.matches, hide_index=True, width="stretch")
    with data:
        with st.container(gap="xsmall"):
            st.markdown("**Export full-run results**")
            buttons = (
                ("Download track states CSV", "track_states.csv"),
                ("Download lifecycle events CSV", "lifecycle_events.csv"),
                ("Download associations CSV", "associations.csv"),
            )
            for column, (label, filename) in zip(
                st.columns(len(buttons), gap="xsmall"), buttons, strict=True
            ):
                with column:
                    st.download_button(
                        label,
                        data=exports[filename],
                        file_name=filename,
                        mime="text/csv",
                        on_click="ignore",
                        width="stretch",
                    )
        st.caption("Anonymous measurements · no truth or clutter labels enter the tracker.")
        st.dataframe(view.measurements, hide_index=True, width="stretch")
        st.caption("Unmatched measurements · each initializes a new Tentative track this scan.")
        st.dataframe(view.unmatched_measurements, hide_index=True, width="stretch")
    with diagnostics:
        _full_run_details(full_run)
        with st.expander("Selected scan details"):
            if evaluation is not None:
                st.caption(
                    "Evaluation only: identities are fixed by birth observations. Births are not "
                    "associations; clutter-born tracks cannot score correct matches. "
                    "Incorrect includes clutter assignments. "
                    "Confirmed RMSE excludes unanchored tracks; duplicate tracks "
                    "may share a truth identity."
                )
                st.dataframe(evaluation.events, hide_index=True, width="stretch")
                st.caption("Birth identity mapping · evaluation only")
                st.dataframe(
                    evaluation.metadata["birth_identities"], hide_index=True, width="stretch"
                )
                st.caption("Scored Confirmed positions · exact current-scan truth only")
                st.dataframe(
                    evaluation.metadata["confirmed_errors"], hide_index=True, width="stretch"
                )
            else:
                st.caption(
                    "Truth evaluation unavailable for external CSV. Source metadata, including any "
                    "truth/clutter columns, is not used for tracking or evaluation."
                )
            st.caption(
                "State history through this scan · deleted rows retained; covariance: x,y,vx,vy"
            )
            st.dataframe(view.history, hide_index=True, width="stretch")


def _full_run_details(summary: TrackingDiagnostics) -> None:
    def display(value: DiagnosticValue) -> str:
        if value is None:
            return "N/A"
        return f"{value:,}" if isinstance(value, int) else f"{value:,.6g}"

    with st.container(gap="xsmall"):
        st.markdown("**Full-run diagnostics**")
        groups = (("Input", summary.input_metrics), ("Tracking", summary.tracking_metrics))
        for column, (label, metrics) in zip(st.columns(2, gap="small"), groups, strict=True):
            column.markdown(f"**{label}**")
            lines = (f"{name} · **{display(value)}**" for name, value in metrics.items())
            column.caption("  \n".join(lines))
        if summary.input_metrics["Zero-measurement scans"] is None:
            st.caption("CSV timestamps describe observed scans. Empty scans require a schedule.")
        st.markdown("**Per-track summary**")
        st.caption(
            "Duration spans the first through final recorded state, including deletion. "
            "Updates exclude initialization."
        )
        st.dataframe(
            summary.per_track,
            hide_index=True,
            width="stretch",
            column_config={
                "track_id": "Track ID",
                "first_timestamp": "First timestamp",
                "final_timestamp": "Final timestamp",
                "final_state": "Final state",
                "duration_s": st.column_config.NumberColumn("Duration (s)", format="%.6g"),
                "ever_confirmed": "Ever confirmed",
                "initializations": "Initializations",
                "measurement_updates": "Measurement updates",
                "coasting_scans": "Coasting scans",
            },
        )
