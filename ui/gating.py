"""Scan-local results inside the shared playback fragment."""

import streamlit as st

from core.playback import Timestamp, format_timestamp
from core.result import AlgorithmResult
from data.multi_target import MultiTargetScenario


def gating_details(
    scenario: MultiTargetScenario, result: AlgorithmResult, stamp: Timestamp
) -> None:
    assert result.tracks is not None and result.events is not None
    scan = scenario.measurements.loc[scenario.measurements["timestamp"] == stamp]
    states = result.tracks.loc[result.tracks["timestamp"] == stamp]
    pairs = result.events.loc[result.events["timestamp"] == stamp]
    labels = scenario.labels.loc[scenario.labels["measurement_id"].isin(scan["measurement_id"])]
    metrics = result.metadata["scan_metrics"]
    values = metrics.loc[metrics["timestamp"] == stamp].iloc[0].drop("timestamp").to_dict()
    runtime = values.pop("Runtime (ms)")
    values["Known clutter (demo)"] = int(labels["is_clutter"].sum())
    values["Runtime (ms)"] = runtime
    st.caption(
        f"Scan timestamp: {format_timestamp(stamp)} · All candidates retained; no association. "
        "Metrics and tables describe this scan."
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
    events, data, diagnostics = st.tabs(["Events", "Data", "Diagnostics"])
    with events:
        st.caption("Candidate pairs · distance: m · inclusive gate boundary. No assignments.")
        st.dataframe(pairs, hide_index=True, width="stretch")
    with data:
        st.caption("Tracker-visible measurements · timestamp: s · XY: m")
        st.dataframe(scan, hide_index=True, width="stretch")
        st.caption("Predicted states · velocity: m/s")
        st.dataframe(states, hide_index=True, width="stretch")
    with diagnostics:
        st.json({key: value for key, value in result.metadata.items() if key != "scan_metrics"})
        st.caption(
            f"Full-run runtime: {result.metrics['Runtime (ms)']:.2f} ms. "
            "Scan runtime measures gating only. Labels below are evaluator-only."
        )
        st.dataframe(labels, hide_index=True, width="stretch")
