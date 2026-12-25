"""Site inputs, recorded routes and sweep settings for the Coverage sidebar."""

from hashlib import sha256

import pandas as pd
import streamlit as st

from algorithms.coverage_evaluation import segment_pass_ids
from data.csv_import import load_coverage_csv
from examples import example_csv


def polygon_input() -> str:
    if "coverage_wkt" not in st.session_state:
        st.session_state["coverage_wkt"] = st.session_state.get(
            "custom_area",
            "POLYGON ((0 0, 100 0, 100 60, 0 60, 0 0), (40 20, 60 20, 60 40, 40 40, 40 20))",
        )
    text = st.text_area(
        "Polygon WKT (m)",
        key="coverage_wkt",
        help="One local XY polygon. Close each ring. Rings after the first are holes.",
    )
    st.session_state["custom_area"] = text
    return text


def recording_input(dataset: str) -> tuple[pd.DataFrame | None, str | None]:
    """Return the selected log and a revision for any requested comparison."""
    options = ["Plan only", "Recorded CSV"]
    if dataset == "Rectangle":
        options.insert(1, "Example recording")
    mode = st.session_state.get("coverage_mode")
    st.session_state["coverage_mode"] = mode if mode in options else options[0]
    mode = st.selectbox("Coverage evaluation", options, key="coverage_mode")
    if mode == "Plan only":
        return None, None
    if mode == "Example recording":
        content = example_csv("coverage")
        st.caption("The log skips a lane and shifts another by 2 m from the default plan.")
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


def coverage_parameters(*, can_detour: bool, reduce_by_default: bool) -> dict[str, float | bool]:
    footprint = st.radio(
        "Working footprint",
        ["Strip", "Disc"],
        horizontal=True,
        help="A strip has square ends. A moving disc sweeps round ends. "
        "Both models count only survey passes inside the original target.",
    )
    params: dict[str, float | bool] = {}
    tool, spacing = st.columns(2, gap="small", vertical_alignment="bottom")
    if footprint == "Disc":
        params["working_radius"] = tool.number_input(
            "Working radius (m)",
            0.01,
            value=5.0,
            step=0.5,
            help="Distance from the centre to the edge of the circular footprint.",
        )
        params["keep_disc_inside"] = st.checkbox(
            "Keep disc inside",
            value=True,
            help="Keep the centre at least one radius from outer edges and holes, "
            "including transit. Turn off to let the footprint extend past the boundary.",
        )
    else:
        params["swath_width"] = tool.number_input(
            "Swath width (m)",
            0.01,
            value=10.0,
            step=0.5,
            help="Full working width. Changing it leaves the lane positions fixed.",
        )
    inset = params.get("keep_disc_inside")
    params["spacing"] = spacing.number_input(
        "Max lane spacing (m)" if inset else "Lane spacing (m)",
        0.01,
        value=10.0,
        step=1.0,
        key="coverage_spacing",
        help="Lanes fit between the centre limits. Actual spacing may be smaller."
        if inset
        else "Distance between lane centres. Narrower footprints can leave gaps.",
    )
    if inset:
        params["edge_passes"] = st.checkbox(
            "Add edge passes",
            help="Sweep along the centre limits around the perimeter and holes. "
            "Fills gaps at round ends at the cost of extra distance and overlap.",
        )
    choices = ["Fixed", "Best angle"]
    if can_detour:
        choices.append("Local")
    # Older Streamlit versions reset a keyed radio when its options change.
    strategy = st.session_state.get("coverage_strategy", "Fixed")
    st.session_state["coverage_strategy"] = strategy if strategy in choices else "Best angle"
    strategy = st.radio(
        "Sweep strategy",
        choices,
        horizontal=True,
        key="coverage_strategy",
        help="Fixed uses one direction. Best angle compares the included angle, a 15° grid "
        "and the axes of the tightest bounding rectangle."
        + (
            " Local also tries different directions in parts of the site, "
            "starting from the same point as the best single angle."
            if can_detour
            else ""
        ),
    )
    speed, angle = st.columns(2, gap="small", vertical_alignment="bottom")
    params["speed"] = speed.number_input(
        "Speed (m/s)",
        0.01,
        value=5.0,
        step=0.1,
        help="Constant planned speed on both survey and transit segments.",
    )
    params["angle_degrees"] = angle.number_input(
        "Sweep angle (°)" if strategy == "Fixed" else "Include angle (°)",
        0,
        179,
        0,
        key="coverage_angle",
        help="Counterclockwise from the X axis.",
    )
    if strategy != "Fixed":
        params["local_sweeps"] = strategy == "Local"
        params["minimum_coverage"] = st.number_input(
            "Minimum coverage (%)",
            0.0,
            100.0,
            98.0,
            0.5,
            help="Pick the shortest qualifying route. If none qualifies, maximize coverage.",
        )
    params["return_to_start"] = st.checkbox(
        "Return to start",
        help="Add the shortest permitted return as transit, including its distance and time.",
    )
    if can_detour or params.get("edge_passes"):
        st.session_state.setdefault("reduce_transit", reduce_by_default)
        params["reduce_transit"] = st.checkbox(
            "Reduce transit",
            key="reduce_transit",
            help="Compare row order and the nearest reachable end. For up to 256 passes, "
            "also move and reverse passes to shorten travel. Keeps the start fixed "
            "and counts any return.",
        )
    st.caption("Instant turns · Transit adds no coverage")
    return params
