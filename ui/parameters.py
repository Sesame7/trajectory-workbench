"""Show only the analysis choices and parameters that apply to the selected input."""

import streamlit as st

from algorithms.coverage import disc_centre_area
from algorithms.simplification import BUCKET_STRATEGIES
from data.multi_target import MultiTargetScenario
from ui.analysis import ASSIGNMENTS, COMPARE, TRACKING_MODES, TRAJECTORY_METHODS, Analysis
from ui.coverage_inputs import coverage_parameters
from ui.inputs import Inputs


def _tracking(data: Inputs) -> Analysis:
    mode = (
        st.selectbox("Analysis", TRACKING_MODES, key="tracking_mode")
        if isinstance(data.scans, MultiTargetScenario)
        else "Complete tracker"
    )
    method = ""
    if mode != "Euclidean gating":
        method = st.selectbox(
            "Assignment",
            list(ASSIGNMENTS),
            help="Hungarian optimizes the scan. Greedy takes the closest pair first.",
        )
    radius = st.number_input("Gate radius (m)", 0.1, 50.0, 8.0, 0.5)
    st.caption(
        "Kalman CV tracks start from unmatched measurements."
        if mode == "Complete tracker"
        else "Fixed velocity priors on the demo tracks. Matches do not update predictions."
        if mode == "Data association"
        else "Show every measurement within each predicted gate."
    )
    return Analysis(mode, method, {"radius": radius})


def _simplification(count: int) -> dict:
    if count <= 2:
        st.caption("LTTB keeps both endpoints. This track already fits.")
        return {"target_points": 2}
    st.session_state.setdefault("target_points", 60)
    st.session_state["target_points"] = min(count, st.session_state["target_points"])
    return {
        "target_points": st.number_input(
            "Target points",
            2,
            count,
            step=1,
            key="target_points",
            help="LTTB keeps original samples and endpoints using triangle areas in XY.",
        ),
        "bucket_strategy": st.selectbox(
            "Bucket strategy",
            BUCKET_STRATEGIES,
            key="bucket_strategy",
            help="Time-based buckets distribute retained points across irregular samples.",
        ),
    }


def _smoothing(method: str) -> dict:
    params = {
        "window_size": st.number_input(
            "Window size (samples)",
            min_value=1,
            value=5,
            step=2,
            key="smoothing_window",
            help="Use an odd window no larger than the track. XY endpoints are preserved.",
        )
    }
    if method == "Savitzky–Golay":
        params["polynomial_order"] = st.number_input(
            "Polynomial order",
            min_value=0,
            value=2,
            step=1,
            key="polynomial_order",
            help="Choose an order below the window size.",
        )
    return params


def _outliers() -> dict:
    params = {}
    for name, parameter, unit, default in (
        ("Position jump", "jump_threshold", "m", 10.0),
        ("Speed", "speed_threshold", "m/s", 20.0),
        ("Acceleration", "acceleration_threshold", "m/s²", 10.0),
    ):
        if st.checkbox(name, value=name == "Position jump", key=f"enable_{parameter}"):
            params[parameter] = st.number_input(
                f"{name} threshold ({unit})", min_value=0.0, value=default, key=parameter
            )
        else:
            params[parameter] = None
    params["clean"] = st.checkbox(
        "Show cleaned trajectory",
        key="clean_outliers",
        help="Drop flagged rows without interpolation. A spike may flag adjacent samples.",
    )
    st.caption("Each rule flags the later sample of the original segment.")
    return params


def _estimation(method: str) -> dict:
    params = {}
    if method in (COMPARE, "Alpha-Beta"):
        params["alpha"] = st.number_input(
            "Alpha (position gain)", 0.01, 1.0, 0.35, 0.01, key="alpha"
        )
        params["beta"] = st.number_input("Beta (velocity gain)", 0.01, 1.0, 0.08, 0.01, key="beta")
    if method != "Alpha-Beta":
        params["measurement_std"] = st.number_input(
            "Measurement std (m)",
            0.1,
            20.0,
            3.0,
            0.1,
            key="measurement_std",
            help="Position uncertainty used by the Kalman filters.",
        )
    if method in (COMPARE, "Kalman CV"):
        params["acceleration_std"] = st.number_input(
            "CV process noise (m/s^1.5)",
            0.0,
            5.0,
            0.2,
            0.05,
            key="acceleration_std",
            help="White acceleration noise for the constant-velocity model.",
        )
    if method in (COMPARE, "Kalman CA"):
        params["jerk_std"] = st.number_input(
            "CA jerk noise (m/s^2.5)",
            0.0,
            5.0,
            0.02,
            0.01,
            key="jerk_std",
            help="White jerk noise for the constant-acceleration model.",
        )
    return params


def _trajectory(data: Inputs) -> Analysis:
    assert data.track is not None
    coasting = data.truth is not None
    function = (
        "State estimation"
        if coasting
        else st.selectbox("Analysis", list(TRAJECTORY_METHODS), key="analysis")
    )
    options: list[str] = list(TRAJECTORY_METHODS[function])
    method = options[0]
    horizon = None
    if function == "Simplification":
        params = _simplification(len(data.track))
    elif function == "Resampling":
        params = {
            "interval": st.number_input(
                "Target interval (s)",
                min_value=0.001,
                value=1.0,
                step=0.1,
                format="%.3f",
                key="resampling_interval",
                help="Keep both endpoints. The final interval may be shorter.",
            )
        }
    elif function == "Smoothing":
        method = st.selectbox("Smoother", options)
        params = _smoothing(method)
    elif function == "Outlier detection":
        params = _outliers()
    elif function == "State estimation":
        if not coasting:
            options.append(COMPARE)
        method = st.selectbox("Estimator", options, key="estimator")
        params = _estimation(method)
        if (
            not coasting
            and method != COMPARE
            and st.checkbox("Show prediction", key="show_prediction")
        ):
            horizon = st.number_input(
                "Prediction horizon (seconds)",
                0.1,
                60.0,
                10.0,
                0.5,
                key="prediction_horizon",
                help="Forecast from the latest estimate at the selected time.",
            )
    else:
        params = {
            "closure_tolerance": st.slider("Maximum closure ratio", 0.01, 0.5, 0.15, 0.01),
            "min_lobe_balance": st.slider("Minimum lobe area ratio", 0.05, 1.0, 0.25, 0.05),
            "smoothing_window": st.select_slider(
                "Detection window (samples)", [1, 5, 11, 21, 31], value=11
            ),
        }
        st.caption("Look for one closed cycle with two oppositely wound lobes.")
    return Analysis(function, method, params, horizon)


def parameters(data: Inputs, workspace: str) -> Analysis | None:
    if workspace == "Coverage":
        area = data.area
        params = coverage_parameters(
            can_detour=area is None or not area.equals(area.convex_hull),
            reduce_by_default=data.source in ("Irregular site", "L-shaped site"),
        )
        if not data.ready:
            return None
        if area is not None and params.get("keep_disc_inside"):
            try:
                data.centre_limits = disc_centre_area(area, params["working_radius"])
            except ValueError as exc:
                # Keep the valid site visible and editable even if this tool cannot fit.
                data.error = str(exc)
        return Analysis("Coverage planning", "Parallel lanes", params)
    if not data.ready:
        return None
    if data.scans is not None:
        return _tracking(data)
    return _trajectory(data)
