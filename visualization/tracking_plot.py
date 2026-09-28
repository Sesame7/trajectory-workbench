"""Tracker-generated histories and current decisions, with separate reference truth."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.result import AlgorithmResult
from core.tracking_view import TrackerView
from data.measurement_csv import MeasurementCSV
from data.multi_target import MultiTargetScenario
from visualization.trajectory_plot import BLUE, DARK, GRAY, ORANGE, trajectory_figure


def tracking_figure(
    scenario: MultiTargetScenario | MeasurementCSV, result: AlgorithmResult, view: TrackerView
) -> go.Figure:
    """Current markers/links never persist across scans; deleted trails are muted history."""
    figure = trajectory_figure()
    truth = (
        scenario.truth.loc[scenario.truth["timestamp"] <= view.timestamp]
        if isinstance(scenario, MultiTargetScenario)
        else pd.DataFrame(columns=["target_id", "x_true", "y_true"])
    )
    for index, (identity, group) in enumerate(truth.groupby("target_id", sort=False)):
        figure.add_trace(
            go.Scatter(
                x=group["x_true"],
                y=group["y_true"],
                mode="lines",
                name="Truth (evaluation only)",
                legendgroup="truth",
                showlegend=index == 0,
                line={"color": DARK, "width": 1, "dash": "dot"},
                text=[str(identity)] * len(group),
                hovertemplate="%{text}<extra>Truth (evaluation only)</extra>",
            )
        )
    shown = set()
    active_ids = set(view.active["track_id"])
    for identity, group in view.history.groupby("track_id", sort=False):
        deleted = identity not in active_ids
        name = "Deleted history" if deleted else "Estimated trails"
        figure.add_trace(
            go.Scatter(
                x=group["x"],
                y=group["y"],
                mode="lines",
                name=name,
                legendgroup=name,
                showlegend=name not in shown,
                line={"color": GRAY if deleted else BLUE, "width": 1 if deleted else 2},
                opacity=0.3 if deleted else 0.8,
                text=[str(identity)] * len(group),
                hovertemplate="%{text}<br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
            )
        )
        shown.add(name)
    linked = view.matches.merge(
        view.predictions[["track_id", "x", "y"]], on="track_id", validate="one_to_one"
    ).merge(
        view.measurements[["measurement_id", "x", "y"]],
        on="measurement_id",
        suffixes=("_predicted", "_observed"),
        validate="one_to_one",
    )
    xs, ys = [], []
    for px, py, mx, my in linked[
        ["x_predicted", "y_predicted", "x_observed", "y_observed"]
    ].itertuples(index=False, name=None):
        xs.extend([px, mx, None])
        ys.extend([py, my, None])
    figure.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name="Associations (prediction → observation)",
            line={"color": "#3B8074", "width": 2},
            hoverinfo="skip",
        )
    )
    for frame, identity, name, symbol, color, size in (
        (view.measurements, "measurement_id", "Anonymous measurements", "x", GRAY, 8),
        (
            view.unmatched_measurements,
            "measurement_id",
            "Unmatched / initiated",
            "circle-open",
            GRAY,
            16,
        ),
        *(
            (view.active.loc[view.active["state"] == state], "track_id", state, symbol, color, 11)
            for state, symbol, color in (
                ("Tentative", "circle-open", BLUE),
                ("Confirmed", "circle", BLUE),
                ("Coasting", "diamond", ORANGE),
            )
        ),
    ):
        figure.add_trace(
            go.Scatter(
                x=frame["x"],
                y=frame["y"],
                mode="markers",
                name=name,
                marker={"color": color, "symbol": symbol, "size": size},
                text=frame[identity],
                hovertemplate="%{text}<br>X: %{x:.2f} m<br>Y: %{y:.2f} m"
                "<extra>%{fullData.name}</extra>",
            )
        )
    # Fixed full-run bounds avoid zoom jumps while seeking, even when no tracks survive.
    assert result.tracks is not None
    extent = pd.concat([scenario.measurements[["x", "y"]], result.tracks[["x", "y"]]])
    if isinstance(scenario, MeasurementCSV):
        # External coordinates need data bounds, not the synthetic scenario window.
        ranges = {}
        for axis in ("x", "y"):
            values = np.asarray(extent[axis], dtype=float)
            low, high = float(values.min()), float(values.max())
            padding = max(1.0, (high - low) * 0.05)
            ranges[axis] = [low - padding, high + padding]
        figure.update_xaxes(range=ranges["x"], autorange=False)
        figure.update_yaxes(range=ranges["y"], autorange=False)
        figure.update_layout(uirevision="complete-tracker")
        return figure
    figure.update_xaxes(
        range=[
            float(
                np.nan_to_num(
                    np.asarray(extent["x"]), nan=-80.0, posinf=np.inf, neginf=-np.inf
                ).min(initial=-80.0)
            )
            - 5,
            float(
                np.nan_to_num(np.asarray(extent["x"]), nan=80.0, posinf=np.inf, neginf=-np.inf).max(
                    initial=80.0
                )
            )
            + 5,
        ],
        autorange=False,
    )
    figure.update_yaxes(
        range=[
            float(
                np.nan_to_num(
                    np.asarray(extent["y"]), nan=-50.0, posinf=np.inf, neginf=-np.inf
                ).min(initial=-50.0)
            )
            - 5,
            float(
                np.nan_to_num(
                    np.asarray(extent["y"]), nan=110.0, posinf=np.inf, neginf=-np.inf
                ).max(initial=110.0)
            )
            + 5,
        ],
        autorange=False,
    )
    figure.update_layout(uirevision="complete-tracker")
    return figure
