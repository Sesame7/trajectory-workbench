"""Scan-local results inside the shared playback fragment."""

import streamlit as st

from algorithms.lifecycle_replay import replay_association_lifecycle
from core.playback import Timestamp, format_timestamp
from core.result import AlgorithmResult
from data.association_evaluation import evaluate_associations
from data.multi_target import MultiTargetScenario, demo_track_truth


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
    values = metrics.loc[metrics["timestamp"] == stamp].iloc[0].drop("timestamp").to_dict()
    runtime = values.pop("Runtime (ms)")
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
            "One-to-one assignments; evaluation uses demo truth. "
            if associated
            else "All candidates retained; no association. "
        )
        + "Metrics and tables describe this scan."
    )
    with st.container(key="metrics", gap="xsmall"):
        st.subheader("Metrics")
        items = list(values.items())
        for offset in range(0, len(items), 4):
            group = items[offset : offset + 4]
            for column, (label, value) in zip(
                st.columns(len(group), gap="xsmall"), group, strict=True
            ):
                column.metric(label, f"{value:.2f}" if label == "Runtime (ms)" else int(value))
    if lifecycle is not None:
        with st.container(gap="xsmall"):
            st.caption(
                "Lifecycle · "
                + " · ".join(f"{label}: {value}" for label, value in lifecycle.metrics.items())
            )
            st.caption(
                "Active lifecycle records · first assignment starts a tentative record. "
                "The plot retains fixed demo priors, including those whose lifecycle ended."
            )
            if lifecycle.active_tracks.empty:
                st.caption("No active lifecycle tracks at this scan.")
            else:
                display_tracks = lifecycle.active_tracks[
                    [
                        "prior_track_id",
                        "track_id",
                        "state",
                        "consecutive_hits",
                        "consecutive_misses",
                    ]
                ].copy()

                display_tracks.columns = [
                    "Prior track",
                    "Lifecycle ID",
                    "Status",
                    "Consecutive hits",
                    "Consecutive misses",
                ]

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
            st.caption(
                "Matched pairs · association distance: m · "
                "each track/measurement used at most once."
            )
            st.dataframe(matches, hide_index=True, width="stretch")
        st.caption("Candidate pairs · distance: m · inclusive gate boundary.")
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
            st.caption(
                "Lifecycle history includes deleted records. Later assignments cannot revive them. "
                "Unmatched observations do not initiate motion tracks."
            )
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
            + (
                "Scan runtime measures association only, excluding evaluation. "
                if associated
                else "Scan runtime measures gating only. "
            )
            + "Labels below are evaluator-only."
        )
        st.dataframe(labels, hide_index=True, width="stretch")
        if evaluation is not None:
            st.caption(
                "Incorrect includes clutter assignments. "
                "Identity mapping is used only after association."
            )
            st.dataframe(demo_track_truth(), hide_index=True, width="stretch")
            st.dataframe(evaluation.events, hide_index=True, width="stretch")
