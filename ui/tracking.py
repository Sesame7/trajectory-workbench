"""Complete tracker controls and compact scan-local result presentation."""

import streamlit as st

from algorithms.association import ASSOCIATION_METHODS
from core.playback import format_timestamp
from core.result import AlgorithmResult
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
    result: AlgorithmResult,
    view: TrackerView,
    *,
    exports: dict[str, bytes],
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
    values = {
        **view.metrics,
        **truth_metrics,
        "Runtime (ms)": result.metrics["Runtime (ms)"],
    }
    st.caption(
        f"Scan timestamp: {format_timestamp(view.timestamp)} · "
        "State/association metrics: current scan · Created/deleted: cumulative · Runtime: full run."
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
        if evaluation is not None:
            st.caption(
                "Evaluation only: identities are fixed by birth observations. Births are not "
                "associations; clutter-born tracks cannot score correct matches. "
                "Incorrect includes clutter assignments. "
                "Confirmed RMSE excludes unanchored tracks; duplicate tracks "
                "may share a truth identity. Runtime excludes evaluation."
            )
            st.dataframe(evaluation.events, hide_index=True, width="stretch")
            st.caption("Birth identity mapping · evaluation only")
            st.dataframe(evaluation.metadata["birth_identities"], hide_index=True, width="stretch")
            st.caption("Scored Confirmed positions · exact current-scan truth only")
            st.dataframe(evaluation.metadata["confirmed_errors"], hide_index=True, width="stretch")
        else:
            st.caption(
                "Truth evaluation unavailable for external CSV. Source metadata, including any "
                "truth/clutter columns, is not used for tracking or evaluation. "
                "Only scans containing measurements are represented."
            )
        st.caption("State history through this scan · deleted rows retained; covariance: x,y,vx,vy")
        st.dataframe(view.history, hide_index=True, width="stretch")
