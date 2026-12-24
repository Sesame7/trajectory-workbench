"""Compact trajectory playback using Streamlit's non-blocking fragment timer."""

from time import perf_counter

import pandas as pd
import streamlit as st
from shapely.geometry import Polygon

from algorithms.prediction import predict_state, prediction_endpoint_error
from core.playback import PlaybackState, Timeline, format_timestamp, history_until, scan_timestamp
from core.result import AlgorithmResult
from core.tracking_diagnostics import tracking_diagnostics
from core.tracking_view import tracker_view
from data.csv_import import MeasurementCSV
from data.multi_target import MultiTargetScenario
from data.tracking_export import build_tracker_exports
from ui.gating import gating_details
from ui.tracking import tracking_details
from visualization.gating_plot import gating_figure
from visualization.tracking_plot import tracking_figure
from visualization.trajectory_plot import trajectory_figure


def trajectory_view(
    track: pd.DataFrame | None,
    *,
    area: Polygon | None,
    result: AlgorithmResult | None,
    function: str,
    revision: object,
    comparison: dict[str, AlgorithmResult] | None = None,
    prediction_horizon: float | None = None,
    truth: pd.DataFrame | None = None,
    multi_target: MultiTargetScenario | MeasurementCSV | None = None,
    complete_tracker: bool = False,
    coverage_difference: bool = False,
) -> None:
    """Render the plot and its controls without recomputing algorithms during playback."""
    source = track if track is not None else result.tracks if result is not None else None
    coasting = truth is not None and result is not None
    if truth is not None:
        source = truth
    exports = None
    full_run = None
    if complete_tracker and result is not None and multi_target is not None:
        # Use the scan clock even before any birth or after every track has been deleted.
        source = pd.DataFrame(
            {"track_id": "scans", "timestamp": multi_target.timestamps, "x": 0.0, "y": 0.0}
        )
        # Prepare full-run outputs outside the fragment for reuse during playback.
        exports = build_tracker_exports(result)
        imported = isinstance(multi_target, MeasurementCSV)
        full_run = tracking_diagnostics(
            result,
            explicit_scan_timeline=not imported,
            import_summary=multi_target.summary if imported else None,
        )
    timeline = Timeline.from_tracks(source) if source is not None and not source.empty else None
    state_key, mode_key = "trajectory_clock", "trajectory_playback"
    mode_state_key = "trajectory_mode"
    slider_key, speed_key = "trajectory_time", "trajectory_speed"
    revision_key = "trajectory_revision"
    # Streamlit can retain an instance of the old class after reloading source files.
    if st.session_state.get(revision_key) != revision or not isinstance(
        st.session_state.get(state_key), PlaybackState
    ):
        st.session_state[revision_key] = revision
        st.session_state[state_key] = PlaybackState(timeline.duration if timeline else 0.0)
        st.session_state[mode_state_key] = False
    if function == "Coverage planning" and area is None:
        return

    def state() -> PlaybackState:
        value = st.session_state[state_key]
        assert isinstance(value, PlaybackState)
        return value

    def change_mode() -> None:
        st.session_state[mode_state_key] = st.session_state[mode_key]
        st.session_state[state_key] = state().seek(0.0)

    def seek() -> None:
        st.session_state[state_key] = state().seek(st.session_state[slider_key])

    def step(direction: int) -> None:
        assert timeline is not None
        position = state().advance(perf_counter()).position
        st.session_state[state_key] = state().seek(
            timeline.step(position, -1 if direction < 0 else 1)
        )

    def toggle_play() -> None:
        clock = state()
        now = perf_counter()
        st.session_state[state_key] = clock.pause(now) if clock.playing else clock.play(now)

    def change_speed() -> None:
        st.session_state[state_key] = state().change_speed(
            st.session_state[speed_key], perf_counter()
        )

    automatic = state().playing

    @st.fragment(run_every=0.2 if automatic else None)
    def render() -> None:
        clock = state().advance(perf_counter())
        st.session_state[state_key] = clock
        # Re-register the timer only when starting/stopping, including reaching the end.
        if clock.playing != automatic:
            st.rerun()
        active = st.session_state[mode_state_key] and timeline is not None
        timestamp = timeline.timestamp_at(clock.position) if active and timeline else None
        view = (
            tracker_view(result, multi_target.measurements, timestamp)
            if complete_tracker and result is not None and multi_target is not None
            else None
        )
        scan_time = (
            view.timestamp
            if view is not None
            else scan_timestamp(result.tracks, timestamp)
            if multi_target is not None and result is not None and result.tracks is not None
            else None
        )
        prediction = None
        prediction_error = None
        prediction_failure = None
        if (
            prediction_horizon is not None
            and function == "State estimation"
            and comparison is None
            and result is not None
            and result.tracks is not None
        ):
            try:
                prediction = predict_state(
                    result.tracks,
                    estimator=result.metadata["estimator"],
                    horizon=prediction_horizon,
                    reference_time=timestamp,
                ).tracks
                assert prediction is not None
                prediction_error = prediction_endpoint_error(prediction, track)
            except ValueError as exc:
                prediction_failure = str(exc)
        st.plotly_chart(
            tracking_figure(multi_target, result, view)
            if multi_target is not None and result is not None and view is not None
            else gating_figure(multi_target, result, scan_time)
            if isinstance(multi_target, MultiTargetScenario)
            and result is not None
            and scan_time is not None
            else trajectory_figure(
                track,
                area=area,
                coverage_difference=coverage_difference,
                result=result,
                comparison=comparison,
                function=function,
                current_time=timestamp,
                prediction=prediction,
                truth=truth,
            ),
            width="stretch",
            config={"scrollZoom": True, "displaylogo": False},
            key="trajectory_canvas",
        )
        if timeline is None:
            return
        # Widget keys may be cleaned up when a timer transition triggers a full rerun.
        # Keep durable mode/clock state separate and restore widget values before rendering.
        st.session_state[mode_key] = active
        with st.container(gap="xsmall"):
            if active:
                controls = st.columns([1.2, 1, 1, 1, 1.2], gap="small", vertical_alignment="bottom")
                controls[0].toggle("Playback", key=mode_key, on_change=change_mode)
                controls[1].button(
                    "Pause" if clock.playing else "Play",
                    key="trajectory_play",
                    on_click=toggle_play,
                    disabled=timeline.duration == 0,
                    width="stretch",
                )
                controls[2].button(
                    "Previous",
                    key="trajectory_previous",
                    on_click=step,
                    args=(-1,),
                    disabled=clock.position == 0,
                    width="stretch",
                )
                controls[3].button(
                    "Next",
                    key="trajectory_next",
                    on_click=step,
                    args=(1,),
                    disabled=clock.position == timeline.duration,
                    width="stretch",
                )
                st.session_state[speed_key] = clock.speed
                controls[4].selectbox(
                    "Playback speed",
                    [0.5, 1.0, 2.0, 5.0],
                    key=speed_key,
                    format_func=lambda value: f"{value:g}x",
                    on_change=change_speed,
                )
                # A separate read-only slider follows the clock while playing. Timer
                # updates must not be echoed back as user seeks by widget synchronization.
                timeline_key = "trajectory_live_time" if clock.playing else slider_key
                st.session_state[timeline_key] = min(timeline.duration, round(clock.position, 2))
                st.slider(
                    "Timeline (elapsed seconds)",
                    0.0,
                    max(timeline.duration, 0.01),
                    step=min(0.01, timeline.duration) if timeline.duration else 0.01,
                    key=timeline_key,
                    on_change=None if clock.playing else seek,
                    disabled=clock.playing or timeline.duration == 0,
                    help="Pause to seek. Previous / Next also pause at a recorded sample.",
                )
                assert timestamp is not None
                summary = (
                    "Scan results follow playback. Full-run diagnostics are fixed."
                    if complete_tracker
                    else "Gates, metrics and tables show the latest scan."
                    if multi_target is not None
                    else "Estimator metrics summarize the full run; prediction follows this time."
                    if prediction is not None
                    else "Results below summarize the full run."
                )
                st.caption(
                    f"Current timestamp: {format_timestamp(timestamp)} · "
                    + (
                        "Scan playback · "
                        if multi_target is not None
                        else "Position: latest scheduled estimate · "
                        if coasting
                        else "Position: latest recorded sample · "
                    )
                    + summary
                )
            else:
                st.toggle("Playback", key=mode_key, on_change=change_mode)
        if multi_target is not None and result is not None and scan_time is not None:
            if view is not None:
                assert exports is not None and full_run is not None
                tracking_details(multi_target, view, exports=exports, full_run=full_run)
            else:
                assert isinstance(multi_target, MultiTargetScenario)
                gating_details(multi_target, result, scan_time)
        if coasting and result is not None and result.tracks is not None:
            history = (
                history_until(result.tracks, timestamp) if timestamp is not None else result.tracks
            )
            if not history.empty:
                current = history.iloc[-1]
                st.caption(
                    f"Track status: {current['status']} · "
                    f"Coast age: {current['coast_age_s']:.2f} s",
                    help="Status at the latest expected update. Reacquired lasts one update. "
                    "Coast age is time since the last observation; updates reset it to zero. "
                    "Metrics and Events below describe the full run.",
                )
        if prediction_failure:
            st.error(prediction_failure)
        elif prediction is not None:
            start = format_timestamp(prediction["timestamp"].iloc[0])
            end = format_timestamp(prediction["timestamp"].iloc[-1])
            error = f"{prediction_error:.2f} m" if prediction_error is not None else "N/A"
            st.caption(
                f"Prediction origin: {start} → {end} · Endpoint prediction error: {error}",
                help="CV for Alpha-Beta/Kalman CV; CA for Kalman CA. Between samples, the last "
                "estimated state is propagated to the exact playback time. Error uses linearly "
                "interpolated truth XY, when available within its recorded interval.",
            )

    render()
