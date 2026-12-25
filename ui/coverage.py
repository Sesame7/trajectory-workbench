"""Compare survey plans and show the active route and its recording."""

import pandas as pd
import streamlit as st

from algorithms.coverage_turns import check_turn_radius
from core.result import AlgorithmResult, Metric
from data.coverage import coverage_route_csv
from ui.analysis import Run
from ui.inputs import Inputs
from ui.results import format_metric, metric_grid


def select_plan(run: Run) -> Run:
    """Select a saved plan for the map, playback, diagnostics and download."""
    if run.single is not None:
        view = st.radio(
            "View plan",
            ["Local sweeps", "Single angle"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"coverage_plan_{st.session_state['run_id']}",
            help="Switch the map, playback, metrics and planned route CSV.",
        )
        if view == "Single angle":
            return run.single
    return run


def coverage_summary(data: Inputs, params: dict, plan: AlgorithmResult | None) -> None:
    assert data.area is not None
    parts = [f"{data.area.area:,.2f} m²"]
    if holes := len(data.area.interiors):
        parts.append(f"{holes} obstacle{'s' if holes > 1 else ''}")
    if "working_radius" in params:
        parts.append(f"Disc radius {params['working_radius']:g} m")
    else:
        parts.append(f"Strip width {params['swath_width']:g} m")
    if plan:
        local = plan.metadata.get("local_search")
        if "angle_search" not in plan.metadata or (local and local["selected"]):
            sweep = f"Sweep {plan.metadata['angle_degrees']:g}°"
            if local and "regions" in plan.metadata:
                sweep += " + " + local["candidates"][local["selected"]]["Local"]
            parts.append(sweep)
        if data.centre_limits is not None:
            label = "Base spacing" if "regions" in plan.metadata else "Lane spacing"
            parts.append(f"{label} {plan.metadata['spacing_m']:.2f} m")
        if edges := plan.metadata.get("edge_pass_numbers"):
            parts.append(f"{len(edges)} edge pass{'es' if len(edges) > 1 else ''}")
        if "return_path" in plan.geometry:
            parts.append(f"Return {plan.geometry['return_path'].length:,.2f} m")
    elif params.get("local_sweeps"):
        parts.append("Compare the best single angle with local directions from the same start")
    elif "minimum_coverage" in params:
        parts.append("Find the shortest route meeting the coverage target")
    st.caption(" · ".join(parts))


def _coverage_digits(value: Metric, target: float) -> int:
    """Rounding to two decimals must not turn a shortfall into a hit."""
    pct = float(value)
    bound = target if round(pct, 9) < target else 100
    if round(pct, 9) >= bound:
        return 2
    return next(d for d in range(2, 10) if round(pct, d) < bound)


def format_coverage(value: Metric, target: float = 100) -> str:
    return format_metric(value, digits=_coverage_digits(value, target))


def _angle_summary(plan: AlgorithmResult) -> None:
    search = plan.metadata["angle_search"]
    angle = plan.metadata["angle_degrees"]
    count = len(search["candidates"])
    target = search["minimum_coverage"]
    local = plan.metadata.get("local_search")
    if local and local["selected"]:
        before = local["candidates"][0]
        after = local["candidates"][local["selected"]]
        coverage = format_coverage(after["Coverage (%)"], target) + "%"
        previous = format_coverage(before["Coverage (%)"], target) + "%"
        if previous != coverage:
            coverage = f"{previous} → {coverage}"
        st.caption(
            "Single → Local · "
            f"{before['Passes']} → {after['Passes']} passes · "
            f"Path {before['Path (m)']:,.1f} → {after['Path (m)']:,.1f} m · "
            f"Coverage {coverage} · Target {target:g}%"
        )
        if not search["met_target"]:
            if "regions" in plan.metadata:
                st.warning(f"No route reached {target:g}%. Showing the highest coverage.")
            else:
                st.warning(f"Single angle covers {previous}, below the {target:g}% target.")
        return
    if not search["met_target"]:
        st.warning(
            f"No route reached {target:g}%. Best coverage was "
            f"{format_coverage(plan.metrics['Swath coverage (%)'], target)}% at {angle:g}°."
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
    paired = plan.metadata.get("local_search", {}).get("selected")
    if not paired and (comparison := plan.metadata.get("transit_comparison")):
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
    target = plan.metadata.get("angle_search", {}).get("minimum_coverage", 100)
    coverage = format_coverage(metrics["Swath coverage (%)"], target)
    if recording is None:
        keys = (
            "Uncovered area (m²)",
            "Repeated coverage (%)",
            "Covered area rate (m²/s)",
            "Area (m²)",
            "Survey passes",
            "Path length (m)",
            "Duration (s)",
        )
        metric_grid({"Swath coverage (%)": coverage, **{key: metrics[key] for key in keys}})
    else:
        actual = recording.metrics
        metric_grid(
            {
                "Planned coverage (%)": coverage,
                "Recorded coverage (%)": format_coverage(actual["Swath coverage (%)"]),
                "Plan only (m²)": actual["Plan only (m²)"],
                "Recorded only (m²)": actual["Recorded only (m²)"],
                "Planned rate (m²/s)": metrics["Covered area rate (m²/s)"],
                "Recorded rate (m²/s)": actual["Covered area rate (m²/s)"],
                "Recorded repeat (%)": actual["Repeated coverage (%)"],
                "Outside target (m)": actual["Outside target (m)"],
            }
        )


@st.fragment
def _turn_check(plans: dict[str, AlgorithmResult], active: str) -> None:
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
    checks = {name: check_turn_radius(plan, radius) for name, plan in plans.items()}
    if len(checks) > 1:
        counts = (
            f"{name} {(table['Issue'] != '').sum()} of {len(table)}"
            for name, table in checks.items()
        )
        st.caption("Conflicts · " + " · ".join(counts))
    turns = checks[active]
    if turns.empty:
        st.caption("The route has no turns.")
        return
    conflicts = turns.loc[turns["Issue"] != ""]
    if conflicts.empty:
        st.success(f"{active} · All turns fit a radius of {radius:g} m ({len(turns)} checked).")
        return
    st.warning(f"{active} · Turn conflicts at {radius:g} m · {len(conflicts)} of {len(turns)}")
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


def _candidates(table: pd.DataFrame, target: float) -> None:
    digits = max(_coverage_digits(value, target) for value in table["Coverage (%)"])
    formats = {
        key: st.column_config.NumberColumn(format=f"%.{digits if key == 'Coverage (%)' else 2}f")
        for key in table
        if key.endswith(")")
    }
    st.dataframe(table, hide_index=True, width="stretch", column_config=formats)


def _search_details(plan: AlgorithmResult) -> None:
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
    search = plan.metadata.get("angle_search")
    if not search:
        return
    local = plan.metadata.get("local_search")
    if local:
        st.markdown("**Local sweeps**")
        if len(local["candidates"]) > 1:
            table = pd.DataFrame(local["candidates"])
            table.insert(0, "Best", table.index == local["selected"])
            _candidates(table, search["minimum_coverage"])
            st.caption(
                "All layouts start at the same point. Routes can cross the dotted sweep splits."
            )
        else:
            st.caption("No local layout qualified for comparison. Kept the single direction.")
        if local["skipped"]:
            st.caption("Skipped · " + " · ".join(local["skipped"]))
    st.markdown("**Sweep angles**")
    table = pd.DataFrame(search["candidates"])
    table.insert(
        0, "Best single" if local else "Selected", table["Angle (°)"] == search["global_angle"]
    )
    _candidates(table, search["minimum_coverage"])
    if search["skipped"]:
        st.caption("Skipped angles")
        st.dataframe(search["skipped"], hide_index=True, width="stretch")


def _diagnostics(
    plans: dict[str, AlgorithmResult], active: str, recording: AlgorithmResult | None
) -> None:
    plan = plans[active]
    _turn_check(plans, active)
    _search_details(plan)
    st.markdown("**Full routes**")
    routes = {**plans, "Recorded": recording} if recording else plans
    target = plan.metadata.get("angle_search", {}).get("minimum_coverage", 100)
    rows = []
    for key in plan.metrics:
        if key == "Runtime (ms)":
            continue
        row = {"Metric": key}
        for name, route in routes.items():
            value = route.metrics[key]
            row[name] = (
                format_coverage(value, target)
                if key == "Swath coverage (%)"
                else format_metric(value)
            )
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


def coverage_details(saved: Run, view: Run) -> None:
    plan, recording = view.result, view.execution
    assert plan is not None and plan.tracks is not None
    active = "Plan"
    plans = {active: plan}
    if saved.single is not None:
        assert saved.single.result is not None and saved.result is not None
        active = "Single angle" if view is saved.single else "Local sweeps"
        plans = {"Single angle": saved.single.result, "Local sweeps": saved.result}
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
        st.caption(f"{active} · XY (m) · Time (s) · pass_id labels incoming survey segments.")
        st.dataframe(plan.tracks, hide_index=True, width="stretch")
        if recording and recording.tracks is not None:
            dated = pd.api.types.is_datetime64_any_dtype(recording.tracks["timestamp"])
            st.caption(f"Recording · XY (m) · Time ({'UTC' if dated else 's'})")
            st.dataframe(recording.tracks, hide_index=True, width="stretch")
        st.code(plan.geometry["area"].wkt, language=None)
    with diagnostics:
        _diagnostics(plans, active, recording)
