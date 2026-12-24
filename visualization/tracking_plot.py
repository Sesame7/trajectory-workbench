"""Tracker-generated histories and current decisions, with separate reference truth."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.result import AlgorithmResult
from core.tracking_view import TrackerView
from data.csv_import import MeasurementCSV
from data.multi_target import MultiTargetScenario
from visualization import BLUE, DARK, GRAY, ORANGE
from visualization.trajectory_plot import trajectory_figure


def measurement_figure(measurements: pd.DataFrame) -> go.Figure:
    """Preview every input observation, without implying connections or identities."""
    figure = trajectory_figure()
    figure.add_trace(
        go.Scatter(
            x=measurements["x"],
            y=measurements["y"],
            mode="markers",
            name="All measurements",
            marker={"color": BLUE, "size": 6, "opacity": 0.7},
            customdata=measurements[["measurement_id", "timestamp"]].astype(str).to_numpy(),
            hovertemplate="%{customdata[0]} · %{customdata[1]}"
            "<br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
        )
    )
    return figure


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
    # Keep a constant number of legend entries and traces even with heavy clutter.
    # The explicit break after every ID prevents Plotly joining separate tracks.
    active = view.history["track_id"].isin(view.active["track_id"])
    for deleted, name, group in (
        (True, "Deleted history", view.history.loc[~active]),
        (False, "Estimated trails", view.history.loc[active]),
    ):
        if group.empty:
            continue
        xs, ys, labels = [], [], []
        for identity, trail in group.groupby("track_id", sort=False):
            xs.extend([*trail["x"], None])
            ys.extend([*trail["y"], None])
            labels.extend([str(identity)] * len(trail) + [None])
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=name,
                line={"color": GRAY if deleted else BLUE, "width": 1 if deleted else 2},
                opacity=0.3 if deleted else 0.8,
                text=labels,
                hovertemplate="%{text}<br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
            )
        )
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
    # Set full-run bounds, including the reference window for the synthetic scenario.
    assert result.tracks is not None
    observations = scenario.measurements[["x", "y"]].to_numpy(float)
    estimates = result.tracks[["x", "y"]].to_numpy(float)
    synthetic = isinstance(scenario, MultiTargetScenario)
    xy = (
        np.vstack((observations, estimates, [-80, -50], [80, 110]))
        if synthetic
        else np.vstack((observations, estimates))
    )
    if len(xy):
        low, high = xy.min(axis=0), xy.max(axis=0)
        padding = 5.0 if synthetic else np.maximum((high - low) * 0.05, 1.0)
        low, high = low - padding, high + padding
        figure.update_xaxes(range=[low[0], high[0]], autorange=False)
        figure.update_yaxes(range=[low[1], high[1]], autorange=False)
    figure.update_layout(uirevision="complete-tracker")
    return figure
