"""One timestamp clock for trajectories, survey routes and scan views."""

from bisect import bisect_left
from itertools import pairwise
from math import ceil, log10
from time import perf_counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from algorithms.coverage_playback import PlanPlayback
from algorithms.prediction import predict_state, prediction_endpoint_error
from core.playback import PlaybackState, Timeline, Timestamp, format_timestamp, scan_timestamp
from core.result import AlgorithmResult
from core.tracking_diagnostics import tracking_diagnostics
from core.tracking_view import tracker_view
from data.csv_import import MeasurementCSV
from data.multi_target import MultiTargetScenario
from data.tracking_export import build_tracker_exports
from ui.analysis import Analysis, Run
from ui.coverage import coverage_map, format_coverage
from ui.gating import gating_details
from ui.inputs import Inputs
from ui.tracking import tracking_details
from visualization.gating_plot import gating_figure
from visualization.tracking_plot import measurement_figure, tracking_figure
from visualization.trajectory_plot import trajectory_figure


def reset_playback() -> None:
    """Stop the clock even when the selected input has no playable timeline."""
    st.session_state["trajectory_clock"] = PlaybackState(0.0)
    st.session_state["trajectory_mode"] = False
    st.session_state.pop("trajectory_revision", None)


def _clock() -> PlaybackState:
    return st.session_state["trajectory_clock"]


def pause_playback() -> None:
    """Keep an editing dialog from competing with an automatic playback tick."""
    st.session_state["trajectory_clock"] = _clock().pause(perf_counter())


def _toggle_mode() -> None:
    st.session_state["trajectory_mode"] = st.session_state["trajectory_playback"]
    st.session_state["trajectory_clock"] = _clock().seek(0.0)


def _seek() -> None:
    st.session_state["trajectory_clock"] = _clock().seek(st.session_state["trajectory_time"])


def _step(timeline: Timeline, direction: int) -> None:
    clock = _clock().advance(perf_counter())
    position = timeline.step(clock.position, -1 if direction < 0 else 1)
    st.session_state["trajectory_clock"] = clock.seek(position)


def _toggle_play() -> None:
    clock = _clock()
    now = perf_counter()
    st.session_state["trajectory_clock"] = clock.pause(now) if clock.playing else clock.play(now)


def _change_speed() -> None:
    st.session_state["trajectory_clock"] = _clock().change_speed(
        st.session_state["trajectory_speed"], perf_counter()
    )


def _controls(
    timeline: Timeline,
    stamp: Timestamp | None,
    precision: int,
    summary: str,
    *,
    progress: str | None = None,
) -> None:
    if not timeline.duration:
        st.caption(f"Timestamp: {format_timestamp(timeline.origin)}")
        return
    clock = _clock()
    # Widget keys can disappear during a timer transition. Restore from the durable clock.
    st.session_state["trajectory_playback"] = stamp is not None
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.toggle("Playback", key="trajectory_playback", on_change=_toggle_mode)
        if stamp is None:
            return
        st.button(
            "Pause" if clock.playing else "Play",
            key="trajectory_play",
            on_click=_toggle_play,
            width=84,
        )
        st.button(
            "Previous",
            key="trajectory_previous",
            on_click=_step,
            args=(timeline, -1),
            disabled=clock.position == 0,
            width=94,
        )
        st.button(
            "Next",
            key="trajectory_next",
            on_click=_step,
            args=(timeline, 1),
            disabled=clock.position == timeline.duration,
            width=78,
        )
        st.session_state["trajectory_speed"] = clock.speed
        st.selectbox(
            "Playback speed",
            [0.5, 1.0, 2.0, 5.0],
            key="trajectory_speed",
            width=90,
            format_func=lambda value: f"{value:g}x",
            label_visibility="collapsed",
            on_change=_change_speed,
        )
        if progress:
            st.caption(progress)
    # Keep the live slider separate so timer updates cannot be echoed back as seeks.
    key = "trajectory_live_time" if clock.playing else "trajectory_time"
    st.session_state[key] = clock.position
    st.slider(
        "Timeline (elapsed seconds)",
        0.0,
        timeline.duration,
        step=min(10.0**-precision, timeline.duration),
        format=f"%.{precision}f s",
        label_visibility="collapsed",
        key=key,
        on_change=None if clock.playing else _seek,
        disabled=clock.playing,
    )
    stepped = timeline.samples[bisect_left(timeline.samples, clock.position)] == clock.position
    if stepped and not progress:
        cursor = format_timestamp(stamp)
    elif isinstance(stamp, pd.Timestamp):
        cursor = stamp.isoformat(sep=" ", timespec="milliseconds" if precision <= 3 else "auto")
    else:
        cursor = format_timestamp(round(stamp, precision))
    st.caption(
        f"Current timestamp: {cursor} · {summary}",
        help="Pause to seek. Previous and Next pause at a sample or waypoint.",
    )


def _timeline(data: Inputs, result: AlgorithmResult | None) -> Timeline | None:
    if data.scans is not None:
        if result is None:
            return None
        # Empty scans, births and deletions cannot alter the playback schedule.
        source = pd.DataFrame(
            {"track_id": "scans", "timestamp": data.scans.timestamps, "x": 0.0, "y": 0.0}
        )
    elif data.truth is not None:
        source = data.truth
    elif data.track is not None:
        source = data.track
    elif result is not None and result.tracks is not None:
        source = result.tracks
    else:
        return None
    return Timeline.from_tracks(source)


def _plot(figure: go.Figure) -> None:
    with st.container(key="plot"):
        st.plotly_chart(
            figure,
            width="stretch",
            height="stretch",
            theme=None,
            config={"scrollZoom": True, "displaylogo": False},
            key="trajectory_canvas",
        )


def _prediction_details(prediction: pd.DataFrame, track: pd.DataFrame | None) -> None:
    start = format_timestamp(prediction["timestamp"].iloc[0])
    end = format_timestamp(prediction["timestamp"].iloc[-1])
    error = prediction_endpoint_error(prediction, track)
    display = f"{error:.2f} m" if error is not None else "N/A"
    st.caption(
        f"Prediction origin: {start} → {end} · Endpoint prediction error: {display}",
        help="Prediction starts at the cursor. Error uses interpolated ground truth "
        "when the endpoint falls within the reference timeline.",
    )


def _coast_status(states: pd.DataFrame, stamp: Timestamp | None) -> None:
    history = states if stamp is None else states.loc[states["timestamp"] <= stamp]
    if not history.empty:
        current = history.iloc[-1]
        st.caption(
            f"Track status: {current['status']} · Coast age: {current['coast_age_s']:.2f} s",
            help="Reacquired lasts one update. Coast age resets on each observation.",
        )


def trajectory_view(data: Inputs, analysis: Analysis, run: Run | None) -> None:
    """Render the current frame without rerunning an algorithm or rebuilding exports."""
    result = run.result if run else None
    difference = False
    survey = None
    if data.area is not None and run and result:
        result, difference = coverage_map(result, run.execution)
        if result is run.result:
            survey = PlanPlayback(result)
    revision = (
        run.signature if run and result is run.result else analysis.signature(data),
        st.session_state.get("run_id") if run else None,
        run is not None and result is not run.result,
    )
    timeline = _timeline(data, result)
    if st.session_state.get("trajectory_revision") != revision or not isinstance(
        st.session_state.get("trajectory_clock"), PlaybackState
    ):
        st.session_state["trajectory_revision"] = revision
        st.session_state["trajectory_clock"] = PlaybackState(timeline.duration if timeline else 0.0)
        st.session_state["trajectory_mode"] = False
    if timeline is None:
        if data.scans is not None:
            _plot(measurement_figure(data.scans.measurements))
        else:
            _plot(trajectory_figure(area=data.area, centre_limits=data.centre_limits))
        return
    interval = min((b - a for a, b in pairwise(timeline.samples)), default=1.0)
    precision = max(2, min(9, 1 + ceil(-log10(interval))))
    exports = full_run = None
    if analysis.function == "Complete tracker" and result and data.scans is not None:
        exports = build_tracker_exports(result)
        summary = data.scans.summary if isinstance(data.scans, MeasurementCSV) else None
        full_run = tracking_diagnostics(
            result,
            explicit_scan_timeline=summary is None,
            import_summary=summary,
        )
    automatic = _clock().playing

    @st.fragment(run_every=0.2 if automatic else None)
    def render() -> None:
        clock = _clock().advance(perf_counter())
        st.session_state["trajectory_clock"] = clock
        if clock.playing != automatic:
            st.rerun()  # Register or remove the timer, including at the end of the timeline.
        stamp = (
            timeline.timestamp_at(clock.position) if st.session_state["trajectory_mode"] else None
        )
        scans = data.scans
        if scans is not None and result:
            if full_run is not None and exports is not None:
                view = tracker_view(result, scans.measurements, stamp)
                _plot(tracking_figure(scans, result, view))
                _controls(
                    timeline, stamp, precision, "Latest scan · Full-run exports and diagnostics"
                )
                tracking_details(scans, view, exports=exports, full_run=full_run)
            else:
                assert isinstance(scans, MultiTargetScenario) and result.tracks is not None
                scan = scan_timestamp(result.tracks, stamp)
                _plot(gating_figure(scans, result, scan))
                _controls(timeline, stamp, precision, "Latest scan")
                gating_details(scans, result, scan)
            return

        prediction = None
        if analysis.prediction_horizon is not None and result and result.tracks is not None:
            try:
                prediction = predict_state(
                    result.tracks,
                    estimator=result.metadata["estimator"],
                    horizon=analysis.prediction_horizon,
                    reference_time=stamp,
                ).tracks
            except ValueError as exc:
                st.error(str(exc))
        frame = survey.at(clock.position) if survey and stamp is not None else None
        _plot(
            trajectory_figure(
                data.track,
                area=data.area,
                coverage_difference=difference,
                survey_frame=frame,
                result=result,
                comparison=run.comparison if run else None,
                function=analysis.function,
                current_time=stamp,
                prediction=prediction,
                truth=data.truth,
            )
        )
        progress = None
        if frame is not None and data.area is not None:
            covered = frame.covered.area
            percent = format_coverage(
                100 * covered / data.area.area, analysis.params.get("minimum_coverage", 100)
            )
            progress = f"**{percent}%** · {covered:,.1f} m² covered · {frame.phase}"
            summary = "Constant plan speed · Full-run metrics"
        elif data.area is not None:
            summary = "Recorded samples · Full-run footprints and metrics"
        elif (data.truth is not None and result) or prediction is not None:
            summary = "Latest estimate · Full-run metrics"
        else:
            summary = "Latest sample · Full-run statistics"
        _controls(timeline, stamp, precision, summary, progress=progress)
        if data.truth is not None and result and result.tracks is not None:
            _coast_status(result.tracks, stamp)
        if prediction is not None:
            _prediction_details(prediction, data.track)

    render()
