"""Select a compatible data source and identify the exact input for a run."""

from dataclasses import dataclass
from hashlib import sha256

import pandas as pd
import streamlit as st
from shapely.geometry import Polygon

from data import multi_target
from data.coverage import load_polygon_wkt
from data.csv_import import MeasurementCSV, load_csv_trajectory, load_measurement_csv
from data.generators import (
    AREA_DATASETS,
    MISSED_DATASET,
    TRACK_DATASETS,
    generate_area,
    generate_missed_detections,
    generate_track,
)
from data.multi_target import MULTI_TARGET_DATASET, MultiTargetScenario
from examples import example_csv
from ui.coverage_inputs import polygon_input, recording_input

TRAJECTORY_CSV = "Trajectory CSV"
MEASUREMENT_CSV = "Measurement CSV"
POLYGON = "Polygon (WKT)"
SOURCES = {
    "Trajectory": [*TRACK_DATASETS, MISSED_DATASET, TRAJECTORY_CSV],
    "Tracking": [MULTI_TARGET_DATASET, MEASUREMENT_CSV],
    "Coverage": [*AREA_DATASETS, POLYGON],
}


@dataclass
class Inputs:
    source: str
    revision: tuple = ()
    track: pd.DataFrame | None = None
    truth: pd.DataFrame | None = None
    scans: MultiTargetScenario | MeasurementCSV | None = None
    area: Polygon | None = None
    centre_limits: Polygon | None = None
    recording: pd.DataFrame | None = None
    awaiting_file: str | None = None
    error: str | None = None

    @property
    def ready(self) -> bool:
        return self.error is None and self.awaiting_file is None


def _suggest_defaults() -> None:
    if st.session_state["workspace"] == "Coverage":
        if st.session_state["source_Coverage"] == "L-shaped site":
            st.session_state["coverage_strategy"] = "Local"
            st.session_state["reduce_transit"] = True
        return
    source = st.session_state["source_Trajectory"]
    estimator = {
        "Noisy constant velocity": "Kalman CV",
        "Constant acceleration": "Kalman CA",
        "Piecewise maneuver": "Alpha-Beta",
        MISSED_DATASET: "Kalman CV",
    }.get(source)
    st.session_state["noise_std"] = 3.0 if estimator else 0.3
    st.session_state["estimator"] = estimator or "Kalman CV"
    st.session_state["analysis"] = (
        "State estimation"
        if estimator
        else {"Position spike": "Outlier detection", "Irregular sampling": "Resampling"}.get(
            source, "Simplification"
        )
    )


def _trajectory(data: Inputs) -> None:
    if data.source == TRAJECTORY_CSV:
        upload = st.file_uploader(
            TRAJECTORY_CSV,
            type=["csv"],
            key="csv_upload",
            help="UTF-8 with track_id, timestamp, x, y. Use metres and seconds or ISO 8601.",
        )
        if upload is None:
            data.awaiting_file = "trajectory"
            return
        content = upload.getvalue()
        imported = load_csv_trajectory(content)
        ids = imported["track_id"].drop_duplicates().tolist()
        if st.session_state.get("csv_track") not in ids:
            st.session_state["csv_track"] = ids[0]
        selected = st.selectbox("Selected track", ids, key="csv_track") if len(ids) > 1 else ids[0]
        track = imported.loc[imported["track_id"] == selected].copy()
        data.track = track
        data.revision = (sha256(content).hexdigest(), selected)
        if len(ids) > 1:
            st.caption(
                f"{len(imported):,} rows · {len(ids):,} tracks · {len(track):,} selected rows"
            )
        return

    with st.expander("Simulation settings"):
        points = st.slider("Samples", 101, 2001, 401, 100, key="points")
        st.session_state.setdefault("noise_std", 0.3)
        noise = st.slider("Measurement noise std (m)", 0.0, 8.0, step=0.1, key="noise_std")
        seed = st.number_input("Random seed", 0, 2**32 - 1, 7, 1, key="seed")
    data.revision = (points, noise, seed)
    if data.source == MISSED_DATASET:
        start, end = st.slider(
            "Missing interval (s)",
            1.0,
            119.0,
            (45.0, 65.0),
            1.0,
            key="missing_interval",
            help="Observations stop at the start and resume at the end. Estimates continue.",
        )
        data.revision += (start, end)
        data.track, data.truth = generate_missed_detections(
            points=points, noise_std=noise, seed=seed, missing_start=start, missing_end=end
        )
    else:
        data.track = generate_track(data.source, points=points, noise_std=noise, seed=seed)


def _measurements(data: Inputs) -> None:
    if data.source == MEASUREMENT_CSV:
        upload = st.file_uploader(
            MEASUREMENT_CSV,
            type=["csv"],
            key="measurement_csv_upload",
            help="UTF-8 with timestamp, x, y and optional measurement_id. "
            "Equal timestamps group measurements into one scan.",
        )
        if upload is None:
            data.awaiting_file = "measurements"
            return
        content = upload.getvalue()
        data.scans = load_measurement_csv(content)
        data.revision = (sha256(content).hexdigest(),)
        return

    with st.expander("Simulation settings"):
        noise = st.slider("Measurement noise std (m)", 0.0, 8.0, 2.0, 0.1, key="multi_noise")
        probability = st.slider("Detection probability", 0.0, 1.0, 0.85, 0.05)
        clutter = st.slider("Mean clutter per scan", 0.0, 5.0, 1.0, 0.25)
        seed = st.number_input("Random seed", 0, 2**32 - 1, 7, 1, key="tracking_seed")
    data.revision = (noise, probability, clutter, seed)
    data.scans = multi_target.generate_multi_target(
        noise_std=noise, detection_probability=probability, clutter_rate=clutter, seed=seed
    )


def read_inputs(workspace: str) -> Inputs:
    if workspace == "Coverage" and "edited_area" in st.session_state:
        # Apply a validated drawing before creating the source and WKT widgets.
        st.session_state["source_Coverage"] = POLYGON
        st.session_state["coverage_wkt"] = st.session_state.pop("edited_area")
    data = Inputs(
        st.selectbox(
            "Data source",
            SOURCES[workspace],
            key=f"source_{workspace}",
            on_change=_suggest_defaults if workspace != "Tracking" else None,
        )
    )
    try:
        if workspace == "Trajectory":
            _trajectory(data)
        elif workspace == "Tracking":
            _measurements(data)
        else:
            # Render both inputs before parsing the polygon so an edit cannot clear a log.
            wkt = polygon_input() if data.source == POLYGON else None
            data.recording, log_id = recording_input(data.source)
            data.area = load_polygon_wkt(wkt) if wkt is not None else generate_area(data.source)
            data.revision = (data.area.wkb, log_id)
            if log_id is not None and data.recording is None:
                data.awaiting_file = "coverage"
    except ValueError as exc:
        data.error = str(exc)
    return data


def import_guide(example: str) -> None:
    instructions = {
        "trajectory": "Use track_id, timestamp, x, y. Times must increase within each track.",
        "measurements": "Use timestamp, x, y and optional measurement_id. "
        "Rows with equal timestamps form one scan.",
        "coverage": "Use track_id, timestamp, x, y and optional pass_id. "
        "Choose Plan only to work without a log.",
    }
    st.markdown("**Upload a CSV in the sidebar**")
    st.write(instructions[example])
    st.caption("UTF-8 · Cartesian XY in metres · Numeric seconds or ISO 8601 timestamps")
    content = example_csv(example)
    st.code(content.decode("utf-8").strip(), language=None)
    st.download_button(
        "Download example CSV",
        data=content,
        file_name=f"{example}.csv",
        mime="text/csv",
        on_click="ignore",
    )
