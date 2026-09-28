"""One workbench shell for trajectory inspection, processing and algorithm demonstrations."""

from hashlib import sha256
from time import perf_counter

import pandas as pd
import streamlit as st

from algorithms.association import ASSOCIATION_METHODS, associate_timeline
from algorithms.coasting import coast_track
from algorithms.coverage import plan_lawn_mower_coverage
from algorithms.estimation import (
    ESTIMATORS,
    alpha_beta,
    compare_estimators,
    estimate_kalman_cv,
    estimator_comparison_table,
    kalman_ca,
)
from algorithms.filtering import kalman_cv
from algorithms.gating import predict_gate_timeline
from algorithms.outliers import detect_outliers
from algorithms.patterns import detect_figure_eight
from algorithms.resampling import resample_uniform
from algorithms.simplification import BUCKET_STRATEGIES, simplify_lttb
from algorithms.smoothing import smooth_moving_average, smooth_savgol
from algorithms.tracking import track_measurements
from core.playback import format_timestamp
from core.result import AlgorithmResult
from core.statistics import trajectory_statistics
from data.csv_import import load_csv_trajectory
from data.generators import (
    AREA_DATASETS,
    MISSED_DATASET,
    TRACK_DATASETS,
    generate_area,
    generate_missed_detections,
    generate_track,
)
from data.measurement_csv import load_measurement_csv
from data.multi_target import MULTI_TARGET_DATASET, MultiTargetScenario, generate_multi_target
from ui.playback import trajectory_view
from ui.statistics import track_statistics_view
from ui.tracking import COMPLETE_TRACKER_MODES

ALGORITHMS = {
    "Simplification": "Largest Triangle Three Buckets (LTTB)",
    "Filtering": "Constant-velocity Kalman filter",
    "State estimation": "Alpha-Beta",
    "Pattern detection": "Two-lobe figure-eight heuristic",
    "Coverage planning": "Lawn-mower polygon coverage",
    "Preprocessing": "Uniform-time resampling",
    "Smoothing": "Moving Average",
    "Outlier detection": "XY threshold rules",
    "Multi-target tracking": "Euclidean gating",
}

# Streamlit provides container gaps, but no padding or metric typography controls.
LAYOUT_CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 1.5rem; }
[data-testid="stMainBlockContainer"] h1 { padding: 0 0 0.25rem; }
[data-testid="stSidebarHeader"] { height: 2.75rem; margin-bottom: 0; }
.st-key-controls h2 { padding: 0.25rem 0 0.5rem; }
.st-key-controls h3 { padding: 0.5rem 0 0.25rem; }
.st-key-metrics h3 { font-size: 1rem; padding: 0; }
.st-key-metrics [data-testid="stMetricValue"] {
    font-size: 1.125rem;
    line-height: 1.4;
    padding-bottom: 0;
}
.st-key-metrics [data-testid="stMetricLabel"] p { white-space: normal; }
</style>
"""


def reset() -> None:
    st.session_state.clear()


def dataset_changed() -> None:
    dataset = st.session_state["dataset"]
    st.session_state["function"] = (
        "Coverage planning"
        if dataset in AREA_DATASETS
        else "Multi-target tracking"
        if dataset == MULTI_TARGET_DATASET
        else "Filtering"
        if dataset == "Noisy constant velocity"
        else "State estimation"
        if dataset in {"Constant acceleration", "Piecewise maneuver", MISSED_DATASET}
        else "Simplification"
    )
    st.session_state["noise_std"] = (
        3.0
        if dataset
        in {
            "Noisy constant velocity",
            "Constant acceleration",
            "Piecewise maneuver",
            MISSED_DATASET,
        }
        else 0.3
    )


def main() -> None:
    st.set_page_config(page_title="Trajectory Workbench", layout="wide")
    st.html(LAYOUT_CSS)
    track = None
    truth = None
    import_error = None
    import_id = None
    multi_target = None
    with st.sidebar, st.container(key="controls", gap="xsmall"):
        st.header("Controls")
        st.subheader("Data")
        source = st.selectbox(
            "Data source", ["Synthetic", "CSV", "Multi-target CSV"], key="data_source"
        )
        dataset_params = {}
        points: int | None = None
        if source == "Synthetic":
            dataset = st.selectbox(
                "Synthetic dataset",
                [*TRACK_DATASETS, MISSED_DATASET, MULTI_TARGET_DATASET, *AREA_DATASETS],
                key="dataset",
                on_change=dataset_changed,
            )
            is_area = dataset in AREA_DATASETS
            if dataset == MULTI_TARGET_DATASET:
                noise = st.slider(
                    "Measurement noise std (m)", 0.0, 8.0, 2.0, 0.1, key="multi_noise"
                )
                probability = st.slider("Detection probability", 0.0, 1.0, 0.85, 0.05)
                clutter = st.slider("Mean clutter per scan", 0.0, 5.0, 1.0, 0.25)
                seed = st.number_input("Random seed", 0, 2**32 - 1, 7, 1, key="seed")
                dataset_params = {
                    "noise_std": noise,
                    "detection_probability": probability,
                    "clutter_rate": clutter,
                    "seed": seed,
                }
                multi_target = generate_multi_target(**dataset_params)
                st.caption("3 targets · 2 Hz · 60 s · crossing near 30 s")
            elif not is_area:
                points = st.slider("Samples", 101, 2001, 401, 100, key="points")
                st.session_state.setdefault("noise_std", 0.3)
                noise = st.slider("Measurement noise std (m)", 0.0, 8.0, step=0.1, key="noise_std")
                seed = st.number_input("Random seed", 0, 2**32 - 1, 7, 1, key="seed")
                dataset_params = {"points": points, "noise_std": noise, "seed": seed}
                if dataset == MISSED_DATASET:
                    missing_start, missing_end = st.slider(
                        "Missing interval (s)",
                        1.0,
                        119.0,
                        (45.0, 65.0),
                        1.0,
                        key="missing_interval",
                    )
                    dataset_params.update(missing_start=missing_start, missing_end=missing_end)
                    try:
                        track, truth = generate_missed_detections(**dataset_params)
                    except ValueError as exc:
                        st.error(str(exc))
                    st.caption(
                        "Measurements absent on [start, end); truth retains every expected update."
                    )
                else:
                    track = generate_track(dataset, **dataset_params)
        elif source == "Multi-target CSV":
            dataset, is_area = "Multi-target CSV", False
            uploaded = st.file_uploader(
                "Measurement CSV",
                type=["csv"],
                key="measurement_csv_upload",
                help="UTF-8 CSV: timestamp, x, y; optional unique measurement_id. "
                "XY in metres; numeric seconds or UTC-normalized datetimes. "
                "Extra columns remain source metadata only.",
            )
            st.caption(
                "Equal timestamps form a scan. Scans with zero measurements cannot be encoded."
            )
            if uploaded is not None:
                content = uploaded.getvalue()
                import_id = sha256(content).hexdigest()
                try:
                    multi_target = load_measurement_csv(content)
                except ValueError as exc:
                    import_error = str(exc)
                else:
                    summary = multi_target.summary
                    st.caption(
                        f"{summary['Measurements']:,} measurements · {summary['Scans']:,} scans · "
                        f"Duration: {summary['Duration (s)']:.2f} s"
                    )
                    st.caption(
                        f"Measurements/scan: mean {summary['Mean measurements/scan']:.2f}, "
                        f"max {summary['Max measurements/scan']} · {summary['Timestamp type']} · "
                        f"IDs: {summary['Measurement IDs']}"
                    )
        else:
            dataset, is_area = "CSV", False
            uploaded = st.file_uploader(
                "Trajectory CSV",
                type=["csv"],
                key="csv_upload",
                help="UTF-8 CSV: track_id, timestamp, x, y. XY in metres; timestamps in seconds "
                "or datetime strings (normalized to UTC). Extra columns are ignored.",
            )
            if uploaded is not None:
                content = uploaded.getvalue()
                import_id = sha256(content).hexdigest()
                try:
                    imported = load_csv_trajectory(content)
                except ValueError as exc:
                    import_error = str(exc)
                else:
                    ids = imported["track_id"].drop_duplicates().tolist()
                    if st.session_state.get("csv_track") not in ids:
                        st.session_state["csv_track"] = ids[0]
                    selected = st.selectbox("Selected track", ids, key="csv_track")
                    track = imported.loc[imported["track_id"] == selected].copy()
                    points = len(track)
                    dataset = f"CSV · {selected}"
                    st.caption(
                        f"{len(imported):,} rows · {len(ids):,} tracks · {points:,} selected rows"
                    )
                    start = track["timestamp"].iloc[0]
                    end = track["timestamp"].iloc[-1]
                    st.caption(
                        f"Selected time range: {format_timestamp(start)} → {format_timestamp(end)}"
                    )
        st.subheader("Analysis")
        functions = (
            ["Coverage planning"]
            if is_area
            else ["Multi-target tracking"]
            if multi_target is not None or source == "Multi-target CSV"
            else ["State estimation"]
            if dataset == MISSED_DATASET
            else [
                name
                for name in ALGORITHMS
                if name not in {"Coverage planning", "Multi-target tracking"}
            ]
        )
        default_function = "Filtering" if dataset == "Noisy constant velocity" else "Simplification"
        st.session_state.setdefault(
            "function", "Coverage planning" if is_area else default_function
        )
        if st.session_state["function"] not in functions:
            st.session_state["function"] = functions[0]
        function = st.selectbox("Function", functions, key="function")
        coasting = dataset == MISSED_DATASET
        compare = (
            function == "State estimation"
            and not coasting
            and st.checkbox("Compare estimators", key="compare_estimators")
        )
        algorithm = st.selectbox(
            "Algorithm",
            ["Moving Average", "Savitzky–Golay"]
            if function == "Smoothing"
            else list(COMPLETE_TRACKER_MODES)
            if source == "Multi-target CSV"
            else ["Euclidean gating", *ASSOCIATION_METHODS, *COMPLETE_TRACKER_MODES]
            if function == "Multi-target tracking"
            else list(ESTIMATORS)
            if function == "State estimation"
            else [ALGORITHMS[function]],
            index=2 if function == "State estimation" and dataset == "Constant acceleration" else 0,
            disabled=compare
            or function not in {"Smoothing", "State estimation", "Multi-target tracking"},
        )
        st.subheader("Parameters")
        params = {}
        if function == "Multi-target tracking":
            params["radius"] = st.number_input("Gate radius (m)", 0.1, 50.0, 8.0, 0.5)
            st.caption(
                "Anonymous observations initiate tracks; Kalman CV updates or coasts. "
                "CSV metadata is not used for tracking or truth evaluation."
                if source == "Multi-target CSV"
                else "Anonymous observations initiate tracks; Kalman CV updates or coasts. "
                "Truth is used only for evaluation."
                if algorithm in COMPLETE_TRACKER_MODES
                else "Supplied initial states; CV prediction only. "
                "Association decisions do not update states. "
                "Truth/clutter labels are shown only for synthetic evaluation."
            )
        elif function == "Simplification":
            # A single imported sample is valid; LTTB already returns short tracks unchanged.
            target_limit = max(2, points or 2)
            st.session_state.setdefault("target_points", 60)
            if st.session_state["target_points"] > target_limit:
                st.session_state["target_points"] = target_limit
            params["target_points"] = st.number_input(
                "Target points",
                2,
                target_limit,
                step=1,
                key="target_points",
                disabled=source == "CSV" and track is None,
            )
            params["bucket_strategy"] = st.selectbox(
                "Bucket strategy", BUCKET_STRATEGIES, key="bucket_strategy"
            )
            st.caption("Keeps original samples and endpoints; selects triangles in XY space.")
        elif function == "Preprocessing":
            params["interval"] = st.number_input(
                "Target interval (s)",
                min_value=0.001,
                value=1.0,
                step=0.1,
                format="%.3f",
                key="resampling_interval",
            )
            st.caption(
                "Linear XY interpolation. Both endpoints retained; "
                "the final interval may be shorter."
            )
        elif function == "Smoothing":
            params["window_size"] = st.number_input(
                "Window size (samples)", min_value=1, value=5, step=2, key="smoothing_window"
            )
            if algorithm == "Savitzky–Golay":
                params["polynomial_order"] = st.number_input(
                    "Polynomial order", min_value=0, value=2, step=1, key="polynomial_order"
                )
            st.caption(
                "Odd window no larger than the track. Sample-index smoothing; "
                "timestamps and XY endpoints retained."
            )
        elif function == "Outlier detection":
            for name, parameter, unit, default in (
                ("Position jump", "jump_threshold", "m", 10.0),
                ("Speed", "speed_threshold", "m/s", 20.0),
                ("Acceleration", "acceleration_threshold", "m/s²", 10.0),
            ):
                enabled = st.checkbox(
                    name, value=name == "Position jump", key=f"enable_{parameter}"
                )
                threshold = st.number_input(
                    f"{name} threshold ({unit})",
                    min_value=0.0,
                    value=default,
                    key=parameter,
                    disabled=not enabled,
                )
                params[parameter] = threshold if enabled else None
            params["clean"] = st.checkbox("Show cleaned trajectory", key="clean_outliers")
            st.caption(
                "Flags the later sample using original segments. Adjacent samples may be "
                "flagged around a spike. Cleaning removes rows without repair."
            )
        elif function in {"Filtering", "State estimation"}:
            if compare or algorithm == "Alpha-Beta":
                params["alpha"] = st.number_input(
                    "Alpha (position gain)", 0.01, 1.0, 0.35, 0.01, key="alpha"
                )
                params["beta"] = st.number_input(
                    "Beta (velocity gain)", 0.01, 1.0, 0.08, 0.01, key="beta"
                )
                if not compare:
                    st.caption("Fixed gains; actual time intervals. Starts with zero velocity.")
            if compare or algorithm != "Alpha-Beta":
                params["measurement_std"] = st.number_input(
                    "Measurement std (m)", 0.1, 20.0, 3.0, 0.1, key="measurement_std"
                )
            if compare or algorithm == "Kalman CA":
                params["jerk_std"] = st.number_input(
                    "Jerk process noise std (m/s^2.5)", 0.0, 5.0, 0.02, 0.01, key="jerk_std"
                )
                if not compare:
                    st.caption("Position, velocity and acceleration; actual time intervals.")
            if compare or algorithm not in {"Alpha-Beta", "Kalman CA"}:
                params["acceleration_std"] = st.number_input(
                    "Process noise std (m/s^1.5)", 0.0, 5.0, 0.2, 0.05, key="acceleration_std"
                )
                if not compare:
                    st.caption(
                        "State: position and velocity. Process noise permits changes in velocity."
                    )
            if compare:
                st.caption(
                    "All three estimators use the same measurements. "
                    "Measurement std is shared by both Kalman filters."
                )
        elif function == "Pattern detection":
            params["closure_tolerance"] = st.slider("Maximum closure ratio", 0.01, 0.5, 0.15, 0.01)
            params["min_lobe_balance"] = st.slider("Minimum lobe area ratio", 0.05, 1.0, 0.25, 0.05)
            params["smoothing_window"] = st.select_slider(
                "Detection smoothing window (samples)", [1, 5, 11, 21, 31], value=11
            )
            st.caption(
                "One closed cycle with two opposite-winding lobes. "
                "Shape score is not a probability."
            )
        else:
            params["spacing"] = st.number_input("Lane / swath spacing (m)", 2.0, 50.0, 10.0, 1.0)
            params["angle_degrees"] = st.slider("Sweep angle (°)", 0, 179, 0)
            params["speed"] = st.number_input("Travel speed (m/s)", 0.1, 20.0, 5.0, 0.1)
            st.caption("Point vehicle; turns may follow boundaries. No turn radius or clearance.")
        prediction_horizon = None
        if function == "State estimation" and not compare and not coasting:
            show_prediction = st.checkbox("Show prediction", key="show_prediction")
            horizon = st.number_input(
                "Prediction horizon (seconds)",
                min_value=0.1,
                max_value=60.0,
                value=10.0,
                step=0.5,
                key="prediction_horizon",
                disabled=not show_prediction,
                help="Projects the current estimated state forward without future measurements.",
            )
            if show_prediction:
                prediction_horizon = horizon
        run = st.button(
            "Run",
            type="primary",
            width="stretch",
            disabled=not is_area and track is None and multi_target is None,
        )
        st.button("Reset", on_click=reset, width="stretch")

    area = generate_area(dataset) if is_area else None
    signature = (
        source,
        dataset,
        import_id,
        tuple(dataset_params.items()),
        function,
        algorithm,
        compare,
        tuple(params.items()),
    )
    if run:
        st.session_state.pop("result", None)
        st.session_state.pop("comparison_results", None)
        started = perf_counter()
        try:
            # Dataset/function options guarantee the matching input is present.
            if multi_target is not None:
                if algorithm in COMPLETE_TRACKER_MODES:
                    result = track_measurements(
                        multi_target.measurements,
                        multi_target.timestamps,
                        method=COMPLETE_TRACKER_MODES[algorithm],
                        gate_radius=params["radius"],
                    )
                    result.metadata["complete_tracker"] = True
                else:
                    # Teaching modes require synthetic supplied priors; CSV exposes only
                    # complete tracker modes, which initialize from anonymous observations.
                    assert isinstance(multi_target, MultiTargetScenario)
                    result = predict_gate_timeline(
                        multi_target.initial_states,
                        multi_target.timestamps,
                        multi_target.measurements,
                        **params,
                    )
                    if algorithm in ASSOCIATION_METHODS:
                        result = associate_timeline(
                            result, multi_target.measurements, method=algorithm
                        )
            elif compare:
                assert track is not None
                st.session_state["comparison_results"] = compare_estimators(track, **params)
                result = None
            elif function == "Coverage planning":
                assert area is not None
                result = plan_lawn_mower_coverage(area, **params)
            else:
                assert track is not None
                if function == "Simplification":
                    result = simplify_lttb(track, **params)
                elif function == "Filtering":
                    result = kalman_cv(track, **params)
                elif function == "State estimation":
                    if coasting:
                        assert truth is not None
                        expected_timestamps = truth["timestamp"]
                        assert isinstance(expected_timestamps, pd.Series)
                        result = coast_track(
                            track, expected_timestamps, estimator=algorithm, truth=truth, **params
                        )
                    elif algorithm == "Alpha-Beta":
                        result = alpha_beta(track, **params)
                    elif algorithm == "Kalman CV":
                        result = estimate_kalman_cv(track, **params)
                    else:
                        result = kalman_ca(track, **params)
                elif function == "Preprocessing":
                    result = resample_uniform(track, **params)
                elif function == "Smoothing":
                    result = (
                        smooth_moving_average(track, **params)
                        if algorithm == "Moving Average"
                        else smooth_savgol(track, **params)
                    )
                elif function == "Outlier detection":
                    result = detect_outliers(track, **params)
                else:
                    result = detect_figure_eight(track, **params)
            if result is not None:
                result.metrics["Runtime (ms)"] = (perf_counter() - started) * 1000
            st.session_state["result"] = result
            st.session_state["result_signature"] = signature
        except ValueError as exc:
            st.error(str(exc))
    result = (
        st.session_state.get("result")
        if st.session_state.get("result_signature") == signature
        else None
    )
    comparison: dict[str, AlgorithmResult] | None = (
        st.session_state.get("comparison_results")
        if st.session_state.get("result_signature") == signature
        else None
    )

    with st.container(gap="xsmall"):
        st.title("Trajectory Workbench")
        title_algorithm = "Estimator comparison" if compare else algorithm
        st.caption(f"v0.3.0 · {dataset} · {title_algorithm} · Cartesian XY in metres")
        if import_error:
            st.error(f"CSV import failed: {import_error}")
        trajectory_view(
            track,
            area=area,
            result=result,
            comparison=comparison,
            prediction_horizon=prediction_horizon,
            truth=truth,
            multi_target=multi_target,
            function=function,
            revision=(signature, id(result), id(comparison)),
        )
    if multi_target is not None or source == "Multi-target CSV":
        if result is None:
            st.info(
                "Choose a valid measurement CSV to enable Run."
                if multi_target is None
                else "Preview · Press Run to create tracks from anonymous observations."
                if algorithm in COMPLETE_TRACKER_MODES
                else (
                    "Preview · Select parameters and press Run to compute scan "
                    "predictions and gates."
                )
            )
        return
    if comparison is not None:
        with st.container(key="metrics", gap="small"):
            st.subheader("Metrics")
            st.dataframe(
                estimator_comparison_table(comparison),
                hide_index=True,
                width="stretch",
                column_config={
                    name: st.column_config.NumberColumn(format="%.2f")
                    for name in (
                        "Position RMSE (m)",
                        "Velocity RMSE (m/s)",
                        "Mean position error (m)",
                        "Max position error (m)",
                        "Runtime (ms)",
                    )
                },
            )
            st.caption(
                "Full trajectory, including initialization. Fixed estimator order; no ranking."
            )
    elif result is None:
        st.info(
            "Choose a valid trajectory CSV in the Data section to preview and play it."
            if source == "CSV" and track is None
            else "Preview · Select parameters and press Run to compute results."
        )
    else:
        with st.container(key="metrics", gap="xsmall"):
            st.subheader("Metrics")
            metrics = list(result.metrics.items())
            columns_per_row = len(metrics) if len(metrics) <= 6 else (len(metrics) + 1) // 2
            for offset in range(0, len(metrics), columns_per_row):
                group = metrics[offset : offset + columns_per_row]
                for column, (label, value) in zip(
                    st.columns(len(group), gap="xsmall"), group, strict=True
                ):
                    column.metric(label, f"{value:,.2f}" if isinstance(value, float) else value)

    if track is not None:
        track_statistics_view(trajectory_statistics(track))

    events_tab, data_tab, diagnostics_tab = st.tabs(["Events", "Data", "Diagnostics"])
    timestamp_unit = (
        "UTC datetime"
        if track is not None and pd.api.types.is_datetime64_any_dtype(track["timestamp"])
        else "s"
    )
    with events_tab:
        if result is not None and result.events is not None and not result.events.empty:
            st.caption(
                f"Flagged samples · timestamp: {timestamp_unit} · jump: m · speed: m/s · "
                "acceleration: m/s² · sample_position: zero-based input row."
                if function == "Outlier detection"
                else f"Coast events: coordinates in m; timestamps in {timestamp_unit}; "
                "coast_age_s is seconds since the previous observation, before update."
                if coasting
                else f"Event coordinates in m; start/end timestamps in {timestamp_unit}; "
                "shape score is descriptive."
            )
            st.dataframe(result.events, hide_index=True, width="stretch")
        else:
            st.caption(
                "No detected events."
                if result is not None or comparison is not None
                else "Run an algorithm to inspect events."
            )
    with data_tab:
        if function == "Outlier detection" and result is not None:
            st.caption(
                "Cleaned trajectory: retained rows only; no interpolation or repair."
                if result.tracks is not None
                else "Original rows. Enable Show cleaned trajectory and Run for retained rows."
            )
        st.caption(
            f"Coordinates: m · Timestamp: {timestamp_unit} · Velocity and speed: m/s · "
            "Acceleration: m/s² · Position uncertainty: m"
        )
        if comparison is not None:
            st.dataframe(
                pd.concat(
                    [
                        estimate.tracks.assign(estimator=name)
                        for name, estimate in comparison.items()
                        if estimate.tracks is not None
                    ],
                    ignore_index=True,
                ),
                hide_index=True,
                width="stretch",
            )
        elif result is not None and result.tracks is not None:
            st.dataframe(result.tracks, hide_index=True, width="stretch")
        elif track is not None:
            st.dataframe(track, hide_index=True, width="stretch")
        elif area is not None:
            st.code(area.wkt, language=None)
    with diagnostics_tab:
        if comparison is not None:
            st.json({name: estimate.metadata for name, estimate in comparison.items()})
        elif result is not None:
            st.json(result.metadata)
        else:
            st.caption(
                "Results refresh when you press Run. Reset restores the default demonstration."
            )


if __name__ == "__main__":
    main()
