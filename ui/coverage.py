"""Inputs and full-run results for polygon coverage."""

from hashlib import sha256

import pandas as pd
import streamlit as st

from algorithms.coverage_evaluation import segment_pass_ids
from algorithms.coverage_turns import check_turn_radius
from core.result import AlgorithmResult
from data.coverage import coverage_route_csv
from data.csv_import import load_coverage_csv
from examples import example_csv
from ui.results import format_metric, metric_grid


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
    if st.session_state.get("coverage_mode") not in options:
        st.session_state["coverage_mode"] = options[0]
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
    speed, angle = st.columns(2, gap="small", vertical_alignment="bottom")
    params["speed"] = speed.number_input(
        "Travel speed (m/s)",
        0.01,
        value=5.0,
        step=0.1,
        help="Constant planned speed on both survey and transit segments.",
    )
    params["angle_degrees"] = angle.number_input(
        "Sweep angle (°)", 0, 179, 0, help="Counterclockwise from the X axis."
    )
    params["return_to_start"] = st.checkbox(
        "Return to start",
        help="Add the shortest permitted return as transit, including its distance and time.",
    )
    if can_detour or params.get("edge_passes"):
        params["reduce_transit"] = st.checkbox(
            "Reduce transit",
            value=reduce_by_default,
            key="reduce_transit",
            help="Compare row order and the nearest reachable end. For up to 256 passes, "
            "also move and reverse passes to shorten travel. Keeps the start fixed "
            "and counts any return.",
        )
    if st.checkbox(
        "Compare sweep angles",
        help="Try the chosen angle, every 15° and the two axes of the tightest bounding rectangle.",
    ):
        if can_detour:
            params["local_sweeps"] = st.checkbox(
                "Try local sweeps",
                help="Try different directions in parts of the site that need fewer passes. "
                "Compare complete routes from the same start as the best single angle. "
                "Tests up to eight layouts on grids of up to 256 passes.",
            )
        params["minimum_coverage"] = st.number_input(
            "Minimum coverage (%)",
            0.0,
            100.0,
            98.0,
            0.5,
            help="Pick the shortest qualifying route. If none qualifies, maximize coverage.",
        )
    st.caption("Instant turns · Transit adds no coverage")
    return params


def _angle_summary(plan: AlgorithmResult) -> None:
    search = plan.metadata["angle_search"]
    angle = plan.metadata["angle_degrees"]
    count = len(search["candidates"])
    target = search["minimum_coverage"]
    local = plan.metadata.get("local_search")
    if local and local["selected"]:
        before = local["candidates"][0]
        after = local["candidates"][local["selected"]]
        coverage = f"{after['Coverage (%)']:.2f}%"
        previous = f"{before['Coverage (%)']:.2f}%"
        if previous != coverage:
            coverage = f"{previous} → {coverage}"
        st.caption(
            f"Local sweeps · {angle:g}° + {after['Local']} · "
            f"{before['Passes']} → {after['Passes']} passes · "
            f"Path {before['Path (m)']:,.1f} → {after['Path (m)']:,.1f} m · "
            f"Coverage {coverage}"
        )
        if not search["met_target"]:
            st.warning(f"No route reached {target:g}%. Showing the highest coverage.")
        return
    if not search["met_target"]:
        st.warning(
            f"No route reached {target:g}%. Best coverage was "
            f"{plan.metrics['Swath coverage (%)']:.2f}% at {angle:g}°."
        )
        return
    baseline = next(
        (row for row in search["candidates"] if row["Angle (°)"] == search["requested_angle"]), None
    )
    summary = f"Selected {angle:g}° · Shortest route meeting {target:g}% · {count} angles tested"
    if baseline and baseline["Angle (°)"] != angle:
        change = float(plan.metrics["Path length (m)"]) - baseline["Path (m)"]
        summary += f" · {change:+,.1f} m vs {baseline['Angle (°)']:g}°"
    if local:
        summary += " · Kept single direction"
    st.caption(summary)


def coverage_map(
    plan: AlgorithmResult, recording: AlgorithmResult | None
) -> tuple[AlgorithmResult, bool]:
    """The difference layer follows the recorded clock, independent of plan timing."""
    if "angle_search" in plan.metadata:
        _angle_summary(plan)
    if "regions" not in plan.metadata and (comparison := plan.metadata.get("transit_comparison")):
        before = comparison["row_order_m"]
        after = float(plan.metrics["Transit length (m)"])
        if comparison["selected"] != "Row order":
            st.caption(
                f"Transit {before:,.1f} → {after:,.1f} m · "
                f"Saved {before - after:,.1f} m vs row order · Same survey passes"
            )
        else:
            st.caption(f"Transit {before:,.1f} m · Row order was already as short or shorter")
    if recording is not None:
        if recording.metadata.get("clearance_met") is False:
            st.caption(
                f"Recorded clearance {recording.metrics['Minimum clearance (m)']:.2f} m "
                f"falls below the planned {plan.metadata['clearance_m']:g} m minimum."
            )
        layer = st.radio(
            "Coverage map",
            ["Difference", "Recorded", "Plan"],
            horizontal=True,
            label_visibility="collapsed",
            help="Plan only marks missed area. Recorded only marks extra area. "
            "Difference and Recorded use the log's clock.",
        )
        if layer != "Plan":
            return recording, layer == "Difference"
    return plan, False


def _coverage_metrics(plan: AlgorithmResult, recording: AlgorithmResult | None) -> None:
    metrics = plan.metrics
    if recording is None:
        keys = (
            "Swath coverage (%)",
            "Uncovered area (m²)",
            "Repeated coverage (%)",
            "Covered area rate (m²/s)",
            "Area (m²)",
            "Survey passes",
            "Path length (m)",
            "Duration (s)",
        )
        metric_grid({key: metrics[key] for key in keys})
    else:
        actual = recording.metrics
        metric_grid(
            {
                "Planned coverage (%)": metrics["Swath coverage (%)"],
                "Recorded coverage (%)": actual["Swath coverage (%)"],
                "Plan only (m²)": actual["Plan only (m²)"],
                "Recorded only (m²)": actual["Recorded only (m²)"],
                "Planned rate (m²/s)": metrics["Covered area rate (m²/s)"],
                "Recorded rate (m²/s)": actual["Covered area rate (m²/s)"],
                "Recorded repeat (%)": actual["Repeated coverage (%)"],
                "Outside target (m)": actual["Outside target (m)"],
            }
        )


@st.fragment
def _turn_check(plan: AlgorithmResult) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        radius = st.number_input(
            "Turn radius (m)",
            min_value=0.01,
            value=None,
            step=0.5,
            placeholder="Optional",
            width=170,
        )
        st.caption(
            "Test tangent arcs on the plan, including transit. Start and finish are stops. "
            "Playback, coverage and CSV keep the original route."
        )
    if radius is None:
        return
    turns = check_turn_radius(plan, radius)
    if turns.empty:
        st.caption("The route has no turns.")
        return
    conflicts = turns.loc[turns["Issue"] != ""]
    if conflicts.empty:
        st.success(f"All turns fit a radius of {radius:g} m ({len(turns)} checked).")
        return
    st.warning(f"Turn conflicts at {radius:g} m · {len(conflicts)} of {len(turns)}")
    st.dataframe(
        conflicts,
        hide_index=True,
        width="stretch",
        column_config={
            key: st.column_config.NumberColumn(format="%.2f")
            for key in ("Time (s)", "X (m)", "Y (m)", "Turn (°)")
        },
    )
    st.caption("Times refer to the original plan. Positive angles turn left.")


def _diagnostics(plan: AlgorithmResult, recording: AlgorithmResult | None) -> None:
    _turn_check(plan)
    if comparison := plan.metadata.get("transit_comparison"):
        st.markdown("**Transit distance**")
        order = "Initial order" if "regions" in plan.metadata else "Row order"
        lengths = [
            f"{order} {comparison['row_order_m']:,.1f} m",
            f"Nearest pass {comparison['nearest_pass_m']:,.1f} m",
        ]
        if "local_search_m" in comparison:
            lengths.append(f"Local search {comparison['local_search_m']:,.1f} m")
        st.caption(" · ".join(lengths))
    local = plan.metadata.get("local_search")
    if local:
        st.markdown("**Local sweeps**")
        if len(local["candidates"]) > 1:
            table = pd.DataFrame(local["candidates"])
            table.insert(0, "Selected", table.index == local["selected"])
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                column_config={
                    key: st.column_config.NumberColumn(format="%.2f")
                    for key in ("Base (°)", "Coverage (%)", "Repeat (%)", "Path (m)", "Transit (m)")
                },
            )
            st.caption(
                "All layouts start at the same point. Routes can cross the dotted sweep splits."
            )
        else:
            st.caption("No local layout qualified for comparison. Kept the single direction.")
        if local["skipped"]:
            st.caption("Skipped · " + " · ".join(local["skipped"]))
    search = plan.metadata.get("angle_search")
    if search:
        st.markdown("**Sweep angles**")
        table = pd.DataFrame(search["candidates"])
        table.insert(
            0, "Best single" if local else "Selected", table["Angle (°)"] == search["global_angle"]
        )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                key: st.column_config.NumberColumn(format="%.2f")
                for key in ("Angle (°)", "Coverage (%)", "Path (m)", "Transit (m)", "Duration (s)")
            },
        )
        if search["skipped"]:
            st.caption("Skipped angles")
            st.dataframe(search["skipped"], hide_index=True, width="stretch")
    st.markdown("**Full routes**")
    rows = []
    for key, value in plan.metrics.items():
        if key == "Runtime (ms)":
            continue
        row = {"Metric": key, "Plan": format_metric(value)}
        if recording:
            row["Recorded"] = format_metric(recording.metrics[key])
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Survey distance ratio uses total path length. Repeat counts area swept by at least "
        "two passes once. Rate divides unique covered area by total elapsed time."
    )
    if plan.metadata["working_radius_m"] is not None:
        st.caption(
            "Minimum clearance measures centre distance to the nearest edge or hole, "
            "including transit. Travel outside the target gives zero clearance."
        )
    st.caption(f"Runtime {plan.metrics['Runtime (ms)']:.2f} ms")
    with st.expander("Plan details"):
        st.json(
            {k: v for k, v in plan.metadata.items() if k not in ("angle_search", "local_search")}
        )


def coverage_details(plan: AlgorithmResult, recording: AlgorithmResult | None) -> None:
    assert plan.tracks is not None
    _coverage_metrics(plan, recording)
    *event_tab, data, diagnostics = st.tabs(
        ["Events", "Data", "Diagnostics"] if recording else ["Data", "Diagnostics"]
    )
    if recording:
        with event_tab[0]:
            if recording.events is None or recording.events.empty:
                st.caption("No recorded travel outside the target.")
            else:
                st.caption("Segments leaving the target or crossing a hole, including transit.")
                st.dataframe(recording.events, hide_index=True, width="stretch")
    with data:
        st.download_button(
            "Download planned route CSV",
            data=coverage_route_csv(plan.tracks),
            file_name="coverage_route.csv",
            mime="text/csv",
            on_click="ignore",
        )
        st.caption("Plan · XY (m) · Time (s) · pass_id labels incoming survey segments.")
        st.dataframe(plan.tracks, hide_index=True, width="stretch")
        if recording and recording.tracks is not None:
            dated = pd.api.types.is_datetime64_any_dtype(recording.tracks["timestamp"])
            st.caption(f"Recording · XY (m) · Time ({'UTC' if dated else 's'})")
            st.dataframe(recording.tracks, hide_index=True, width="stretch")
        st.code(plan.geometry["area"].wkt, language=None)
    with diagnostics:
        _diagnostics(plan, recording)
