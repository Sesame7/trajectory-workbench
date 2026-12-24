"""Inputs and full-run results for polygon coverage."""

from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st
from shapely.geometry import Polygon

from algorithms.coverage_evaluation import segment_pass_ids
from core.result import AlgorithmResult
from data.coverage import coverage_route_csv, load_polygon_wkt
from data.csv_import import load_coverage_csv
from ui.results import format_metric, metric_grid


def polygon_input() -> Polygon:
    text = st.text_area(
        "Polygon WKT (m)",
        "POLYGON ((0 0, 100 0, 100 60, 0 60, 0 0), (40 20, 60 20, 60 40, 40 40, 40 20))",
        help="One local XY polygon. Close each ring. Rings after the first are holes.",
    )
    return load_polygon_wkt(text)


def recording_input(dataset: str) -> tuple[pd.DataFrame | None, str | None]:
    """Return the selected log and a revision for any requested comparison."""
    options = ["Plan only", "Recorded CSV"]
    if dataset == "Rectangle":
        options.insert(1, "Example recording")
    mode = st.selectbox("Coverage evaluation", options)
    if mode == "Plan only":
        return None, None
    if mode == "Example recording":
        content = (Path(__file__).resolve().parents[1] / "examples" / "coverage.csv").read_bytes()
        st.caption("The example skips one lane and shifts another 2 m from the default plan.")
    else:
        upload = st.file_uploader(
            "Recorded route CSV",
            type=["csv"],
            key="coverage_csv",
            help="Use track_id, timestamp, x, y and optional pass_id. "
            "Use the polygon's XY frame and seconds or ISO 8601 timestamps.",
        )
        st.caption(
            "pass_id marks the segment ending at each sample. Leave it blank at the start "
            "and during transit. Consecutive matching IDs form one survey pass."
        )
        if upload is None:
            return None, mode
        content = upload.getvalue()
    logs = load_coverage_csv(content)
    ids = logs["track_id"].drop_duplicates().tolist()
    selected = st.selectbox("Recorded track", ids) if len(ids) > 1 else ids[0]
    route = logs.loc[logs["track_id"] == selected].copy()
    segment_pass_ids(route)
    if mode == "Recorded CSV":
        st.caption(f"{len(route):,} samples · Straight segments join samples across time gaps.")
    if "pass_id" not in route:
        st.caption("No pass_id column. All travel counts as one pass. Repeat coverage is unknown.")
    return route, f"{mode}/{sha256(content).hexdigest()}/{selected}"


def coverage_parameters() -> dict[str, float]:
    spacing = st.number_input("Lane spacing (m)", 0.01, value=10.0, step=1.0)
    width = st.number_input(
        "Swath width (m)",
        0.01,
        value=10.0,
        step=0.5,
        help="Full working width, applied equally to the plan and recording.",
    )
    st.caption("Spacing sets the route. Square-ended swaths cover survey passes only.")
    angle = st.slider("Sweep angle (°)", 0, 179, 0, help="Counterclockwise from the X axis.")
    speed = st.number_input("Travel speed (m/s)", 0.01, value=5.0, step=0.1)
    st.caption("Constant plan speed. Boundary travel is allowed. No turn radius or clearance.")
    return {"spacing": spacing, "swath_width": width, "angle_degrees": angle, "speed": speed}


def coverage_map(
    plan: AlgorithmResult, recording: AlgorithmResult | None
) -> tuple[AlgorithmResult, bool]:
    """The difference layer follows the recorded clock, independent of plan timing."""
    layer = "Plan"
    if recording is not None:
        layer = st.radio(
            "Coverage map",
            ["Difference", "Recorded", "Plan"],
            horizontal=True,
            help="Plan only shows planned work the recording missed. Recorded only shows "
            "extra work inside the target. The two routes can have different timestamps.",
        )
    if recording is None or layer == "Plan":
        st.caption("Full-run footprints and metrics · Playback follows planned waypoints.")
        return plan, False
    st.caption("Full-run footprints and metrics · Playback follows recorded samples.")
    return recording, layer == "Difference"


def coverage_details(plan: AlgorithmResult, recording: AlgorithmResult | None) -> None:
    assert plan.tracks is not None
    metrics = {key: value for key, value in plan.metrics.items() if key != "Runtime (ms)"}
    if recording is None:
        metric_grid(metrics)
    else:
        actual = recording.metrics
        metric_grid(
            {
                "Planned coverage (%)": metrics["Swath coverage (%)"],
                "Recorded coverage (%)": actual["Swath coverage (%)"],
                "Plan only (m²)": actual["Plan only (m²)"],
                "Recorded only (m²)": actual["Recorded only (m²)"],
                "Recorded repeat (%)": actual["Repeated coverage (%)"],
                "Outside target (m)": actual["Outside target (m)"],
            }
        )
    st.caption(
        "Coverage uses the target area excluding holes. Repeated area counts locations swept "
        "by two or more passes once. Survey distance ratio uses total route length."
    )
    events, data, diagnostics = st.tabs(["Events", "Data", "Diagnostics"])
    with events:
        if recording is None:
            st.caption("Choose a recording to check for travel outside the target.")
        elif recording.events is None or recording.events.empty:
            st.caption("No recorded travel outside the target.")
        else:
            st.caption(
                "Recorded segments outside the target or crossing a hole, including transit. "
                "Times bracket each full segment."
            )
            st.dataframe(recording.events, hide_index=True, width="stretch")
    with data:
        st.download_button(
            "Download planned route CSV",
            data=coverage_route_csv(plan.tracks),
            file_name="coverage_route.csv",
            mime="text/csv",
            on_click="ignore",
        )
        st.caption(
            "Full plan · XY in m · Time in s · pass_id labels the incoming segment. "
            "Blank marks the start or transit."
        )
        st.dataframe(plan.tracks, hide_index=True, width="stretch")
        if recording is not None and recording.tracks is not None:
            dated = pd.api.types.is_datetime64_any_dtype(recording.tracks["timestamp"])
            st.caption(f"Recorded route · XY in m · Time in {'UTC' if dated else 's'}")
            st.dataframe(recording.tracks, hide_index=True, width="stretch")
        st.code(plan.geometry["area"].wkt, language=None)
    with diagnostics:
        if recording is not None:
            st.caption("Full routes · Coverage uses the same working width on both routes.")
            table = pd.DataFrame(
                [
                    {
                        "Metric": key,
                        "Plan": format_metric(value),
                        "Recorded": format_metric(recording.metrics[key]),
                    }
                    for key, value in metrics.items()
                ]
            )
            st.dataframe(table, hide_index=True, width="stretch")
        st.caption(f"Runtime {plan.metrics['Runtime (ms)']:.2f} ms")
        st.json(plan.metadata)
