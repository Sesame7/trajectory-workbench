"""Scan-local results inside the shared playback fragment."""

import streamlit as st

from algorithms.lifecycle_replay import replay_association_lifecycle
from core.playback import Timestamp, format_timestamp
from core.result import AlgorithmResult, Metric
from data.multi_target import MultiTargetScenario, demo_track_truth
from data.tracking_evaluation import evaluate_associations
from ui.results import metric_grid


def gating_details(
    scenario: MultiTargetScenario, result: AlgorithmResult, stamp: Timestamp
) -> None:
    assert result.tracks is not None and result.events is not None
    scan = scenario.measurements.loc[scenario.measurements["timestamp"] == stamp]
    states = result.tracks.loc[result.tracks["timestamp"] == stamp]
    pairs = result.events.loc[result.events["timestamp"] == stamp]
    labels = scenario.labels.loc[scenario.labels["measurement_id"].isin(scan["measurement_id"])]
    associated = "association_method" in result.metadata
    metrics = result.metadata["association_scan_metrics" if associated else "scan_metrics"]
    scan_metrics = metrics.loc[metrics["timestamp"] == stamp].iloc[0].drop("timestamp")
    values: dict[str, Metric] = {
        label: int(value) for label, value in scan_metrics.items() if label != "Runtime (ms)"
    }
    runtime = float(scan_metrics["Runtime (ms)"])
    matches, evaluation, lifecycle = None, None, None
    if associated:
        all_matches = result.metadata["association_pairs"]
        matches = all_matches.loc[all_matches.timestamp == stamp]
        evaluation = evaluate_associations(matches, labels, demo_track_truth())
        values.update(evaluation.metrics)
        lifecycle = replay_association_lifecycle(result, stamp)
    else:
        values["Known clutter (demo)"] = int(labels["is_clutter"].sum())
    values["Runtime (ms)"] = runtime
    st.caption(
        f"Scan timestamp: {format_timestamp(stamp)} · "
        + (
            "One-to-one assignments · Demo truth for evaluation."
            if associated
            else "All gated candidates."
        )
    )
    metric_grid(values, columns=4)
    if lifecycle is not None:
        with st.container(gap="xsmall"):
            st.caption(
                "Lifecycle · "
                + " · ".join(f"{label}: {value}" for label, value in lifecycle.metrics.items())
            )
            st.caption("First assignment starts a tentative record. The plot shows fixed priors.")
            active = lifecycle.active_tracks
            if active.empty:
                st.caption("No active lifecycle tracks at this scan.")
            else:
                labels_by_column = {
                    "prior_track_id": "Prior track",
                    "track_id": "Lifecycle ID",
                    "state": "Status",
                    "consecutive_hits": "Consecutive hits",
                    "consecutive_misses": "Consecutive misses",
                }
                display_tracks = active.loc[:, list(labels_by_column)]
                display_tracks.columns = list(labels_by_column.values())
                st.dataframe(
                    display_tracks,
                    hide_index=True,
                    width="stretch",
                )
    events, data, diagnostics = st.tabs(["Events", "Data", "Diagnostics"])
    with events:
        if lifecycle is not None:
            st.caption("Lifecycle events through this scan · ordered by time and transition.")
            st.dataframe(lifecycle.events, hide_index=True, width="stretch")
        if matches is not None:
            st.caption("Matched pairs · Distance in metres")
            st.dataframe(matches, hide_index=True, width="stretch")
        st.caption("Candidate pairs · Distance in metres")
        st.dataframe(pairs, hide_index=True, width="stretch")
    with data:
        st.caption("Tracker-visible measurements · timestamp: s · XY: m")
        st.dataframe(scan, hide_index=True, width="stretch")
        st.caption("Predicted states · velocity: m/s")
        st.dataframe(states, hide_index=True, width="stretch")
        if associated:
            for name, key in (
                ("Unmatched tracks", "unmatched_tracks"),
                ("Unmatched measurements", "unmatched_measurements"),
            ):
                rows = result.metadata[key]
                st.caption(name)
                st.dataframe(rows.loc[rows.timestamp == stamp], hide_index=True, width="stretch")
    with diagnostics:
        if lifecycle is not None:
            st.caption("Lifecycle history includes deleted records.")
            st.dataframe(lifecycle.records, hide_index=True, width="stretch")
        tables = {
            "scan_metrics",
            "association_scan_metrics",
            "association_pairs",
            "unmatched_tracks",
            "unmatched_measurements",
        }
        st.json({key: value for key, value in result.metadata.items() if key not in tables})
        st.caption(
            f"Full-run runtime: {result.metrics['Runtime (ms)']:.2f} ms. "
            + ("Scan runtime covers association." if associated else "Scan runtime covers gating.")
        )
        st.caption("Synthetic evaluation labels")
        st.dataframe(labels, hide_index=True, width="stretch")
        if evaluation is not None:
            st.caption("Incorrect associations include clutter assignments.")
            st.dataframe(demo_track_truth(), hide_index=True, width="stretch")
            st.dataframe(evaluation.events, hide_index=True, width="stretch")
