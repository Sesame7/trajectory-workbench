"""Trajectory Workbench entry point."""

import streamlit as st

from core import __version__
from core.statistics import TrajectoryStatistics, trajectory_statistics
from data.csv_import import MeasurementCSV
from ui.analysis import COMPARE, Analysis, Run, run_analysis
from ui.area_editor import edit_area
from ui.coverage import coverage_details, coverage_summary, select_plan
from ui.inputs import SOURCES, Inputs, import_guide, read_inputs
from ui.parameters import parameters
from ui.playback import pause_playback, reset_playback, trajectory_view
from ui.trajectory import trajectory_details

LAYOUT_CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding: 1.5rem 2rem 3rem; }
[data-testid="stSidebarHeader"] { height: 2.5rem; margin-bottom: 0; }
.st-key-controls h2 { font-size: 1.14rem; padding: 0 0 0.4rem; }
.st-key-workspace [role="radiogroup"] { gap: 0.25rem; justify-content: space-between; }
.st-key-actions { margin: 0.25rem 0 0.5rem; }
.st-key-heading h3 { font-size: 1.35rem; padding: 0; }
.st-key-plot .st-key-trajectory_canvas { height: clamp(370px, 58vh, 680px); }
.st-key-metrics h3 { font-size: 1rem; padding: 0.25rem 0 0.5rem; }
.st-key-metrics [data-testid="stMetricValue"] { font-size: 1.15rem; line-height: 1.4; }
.st-key-metrics [data-testid="stMetricLabel"] p { white-space: normal; }
.st-key-values { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); }
@media (min-width: 981px) and (max-height: 800px) {
    [data-testid="stMainBlockContainer"] { padding-top: 1rem; }
    .st-key-controls, .st-key-workbench { row-gap: 0.25rem; }
    .st-key-actions { margin: 0; }
    .st-key-values { row-gap: 0.5rem; }
}
@media (min-width: 1250px) {
    .st-key-values:has(> :nth-child(10)) { grid-template-columns: repeat(5, minmax(0, 1fr)); }
}
@media (max-width: 980px) {
    .st-key-values { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] { padding: 4.25rem 1rem 2rem; }
    .st-key-plot .st-key-trajectory_canvas { height: clamp(310px, 45vh, 420px); }
}
</style>
"""


def _sidebar() -> tuple[Inputs, Analysis | None, bool]:
    with st.sidebar, st.container(key="controls", gap="xsmall"):
        st.header("Trajectory Workbench", anchor=False)
        workspace = st.radio(
            "Workspace",
            list(SOURCES),
            horizontal=True,
            key="workspace",
            label_visibility="collapsed",
        )
        actions = st.container(key="actions")
        data = read_inputs(workspace)
        analysis = parameters(data, workspace)
        with actions:
            primary, secondary = st.columns([3, 2], gap="xsmall")
            run = primary.button("Run", type="primary", width="stretch", disabled=not data.ready)
            secondary.button(
                "Reset",
                on_click=st.session_state.clear,
                width="stretch",
                help="Return to the initial example and default settings.",
            )
        st.caption(f"v{__version__} · Cartesian XY in metres")
    return data, analysis, run


def _results(data: Inputs, analysis: Analysis, requested: bool) -> Run | None:
    saved = st.session_state.get("completed_run")
    if requested or (saved and saved.signature != analysis.signature(data)):
        st.session_state.pop("completed_run", None)
        saved = None
    if requested:
        try:
            message = (
                "Comparing sweep layouts…"
                if "minimum_coverage" in analysis.params
                else "Running analysis…"
            )
            with st.spinner(message, show_time=True):
                saved = run_analysis(data, analysis)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["completed_run"] = saved
            st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1
    return saved


def _heading(data: Inputs, run: Run | None) -> Run | None:
    with st.container(key="heading", horizontal=True, vertical_alignment="center"):
        st.subheader(data.source, anchor=False, width="content")
        if run:
            st.badge("Results", color="green")
        else:
            st.badge("Preview", color="gray", help="Choose settings and press Run.")
        if data.area is not None and st.button(
            "Edit area", icon=":material/polyline:", type="tertiary", on_click=pause_playback
        ):
            edit_area(data.area)
        if data.area is not None and run:
            return select_plan(run)
    return run


def _summary(
    data: Inputs, analysis: Analysis, run: Run | None, stats: TrajectoryStatistics | None
) -> None:
    if data.area is not None:
        coverage_summary(data, analysis.params, run.result if run else None)
        return
    parts = [analysis.function]
    if analysis.method:
        parts.append("Estimator comparison" if analysis.method == COMPARE else analysis.method)
    if stats:
        parts.extend([f"{stats.point_count:,} samples", f"{stats.duration:,.6g} s"])
    elif data.scans is not None:
        parts.extend(
            [
                f"{len(data.scans.measurements):,} measurements",
                f"{len(data.scans.timestamps):,} scans",
            ]
        )
        if isinstance(data.scans, MeasurementCSV):
            parts.append(f"{data.scans.summary['Duration (s)']:,.6g} s")
        else:
            parts.append("3 targets crossing at 30 s")
    st.caption(" · ".join(parts))


def main() -> None:
    st.set_page_config(page_title="Trajectory Workbench", layout="wide")
    st.html(LAYOUT_CSS)
    data, analysis, requested = _sidebar()
    if analysis is None:
        st.session_state.pop("completed_run", None)
        reset_playback()
        st.subheader(data.source)
        if data.error:
            st.error(data.error)
        elif data.awaiting_file:
            import_guide(data.awaiting_file)
        return

    with st.container(key="workbench", gap="xsmall"):
        saved = _results(data, analysis, requested)
        run = _heading(data, saved)
        stats = trajectory_statistics(data.track) if data.track is not None else None
        _summary(data, analysis, run, stats)
        if data.error:
            st.error(data.error)
        trajectory_view(data, analysis, run)
        if data.area is not None:
            if saved and run:
                coverage_details(saved, run)
            else:
                with st.expander("Polygon WKT (m)"):
                    st.code(data.area.wkt, language=None)
        elif data.track is not None and stats is not None:
            trajectory_details(data.track, stats, run)
        elif data.scans is not None and not run:
            with st.expander("Input measurements"):
                st.dataframe(data.scans.measurements, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
