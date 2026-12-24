"""Current-scan gates with separate synthetic evaluation overlays."""

import plotly.graph_objects as go

from core.playback import Timestamp
from core.result import AlgorithmResult
from data.multi_target import MultiTargetScenario
from visualization import BLUE, DARK, GRAY, ORANGE
from visualization.trajectory_plot import trajectory_figure


def gating_figure(
    scenario: MultiTargetScenario,
    result: AlgorithmResult,
    stamp: Timestamp,
) -> go.Figure:
    """Only the selected scan has circles/observations; history contains trails only."""
    assert result.tracks is not None and result.events is not None
    figure = trajectory_figure()
    truth = scenario.truth.loc[scenario.truth["timestamp"] <= stamp]
    history = result.tracks.loc[result.tracks["timestamp"] <= stamp]
    for frame, identity, x, y, name, color, dash in (
        (truth, "target_id", "x_true", "y_true", "Truth (demo)", DARK, "dot"),
        (history, "track_id", "x", "y", "Predicted trails", BLUE, "dash"),
    ):
        for index, (identifier, group) in enumerate(frame.groupby(identity, sort=False)):
            figure.add_trace(
                go.Scatter(
                    x=group[x],
                    y=group[y],
                    mode="lines",
                    name=name,
                    legendgroup=name,
                    showlegend=index == 0,
                    line={"color": color, "width": 1.5, "dash": dash},
                    text=[str(identifier)] * len(group),
                    hovertemplate="%{text}<br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
                )
            )
    current = result.tracks.loc[result.tracks["timestamp"] == stamp]
    radius = float(result.metadata["gate_radius_m"])
    for index, (x, y) in enumerate(current[["x", "y"]].to_numpy(dtype=float)):
        figure.add_shape(
            type="circle",
            xref="x",
            yref="y",
            x0=x - radius,
            x1=x + radius,
            y0=y - radius,
            y1=y + radius,
            line={"color": BLUE, "width": 1, "dash": "dot"},
            name="Gate radius",
            showlegend=index == 0,
        )
    figure.add_trace(
        go.Scatter(
            x=current["x"],
            y=current["y"],
            mode="markers",
            name="Predicted states",
            marker={"color": BLUE, "symbol": "cross", "size": 11},
            text=current["track_id"],
            hovertemplate="%{text}<br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
        )
    )
    scan = scenario.measurements.loc[scenario.measurements["timestamp"] == stamp]
    # Labels are used ONLY here, after prediction/gating, for the synthetic evaluation view.
    labeled = scan.merge(scenario.labels, on="measurement_id", validate="one_to_one")
    for clutter, name, symbol, color in (
        (False, "Measurements", "circle", GRAY),
        (True, "Clutter (demo)", "x", ORANGE),
    ):
        group = labeled.loc[labeled["is_clutter"] == clutter]
        figure.add_trace(
            go.Scatter(
                x=group["x"],
                y=group["y"],
                mode="markers",
                name=name,
                marker={"color": color, "symbol": symbol, "size": 8},
                text=group["measurement_id"],
                hovertemplate="%{text}<br>X: %{x:.2f} m<br>Y: %{y:.2f} m"
                "<extra>%{fullData.name}</extra>",
            )
        )
    pairs = result.events.loc[result.events["timestamp"] == stamp]
    candidates = scan.loc[scan["measurement_id"].isin(pairs["measurement_id"])]
    counts = pairs.groupby("measurement_id").size()
    figure.add_trace(
        go.Scatter(
            x=candidates["x"],
            y=candidates["y"],
            mode="markers",
            name="Gated candidates",
            marker={"color": ORANGE, "symbol": "circle-open", "size": 17, "line": {"width": 2}},
            text=candidates["measurement_id"],
            customdata=candidates["measurement_id"].map(counts),
            hovertemplate="%{text}<br>Candidate for %{customdata} track(s)<extra></extra>",
        )
    )
    if "association_pairs" in result.metadata:
        all_matches = result.metadata["association_pairs"]
        matches = all_matches.loc[all_matches.timestamp == stamp]
        linked = matches.merge(current[["track_id", "x", "y"]], on="track_id").merge(
            scan[["measurement_id", "x", "y"]],
            on="measurement_id",
            suffixes=("_track", "_measurement"),
        )
        x_coordinates, y_coordinates, descriptions = [], [], []
        for _, row in linked.iterrows():
            x_coordinates.extend([row.x_track, row.x_measurement, None])
            y_coordinates.extend([row.y_track, row.y_measurement, None])
            text = f"{row.track_id} → {row.measurement_id}<br>Distance: {row.distance_m:.2f} m"
            descriptions.extend([text, text, None])
        figure.add_trace(
            go.Scatter(
                x=x_coordinates,
                y=y_coordinates,
                mode="lines",
                name="Associations",
                line={"color": "#3B8074", "width": 3},
                text=descriptions,
                hovertemplate="%{text}<extra></extra>",
            )
        )
        for frame, identity, name, symbol in (
            (current, "track_id", "Unmatched tracks", "square-open"),
            (scan, "measurement_id", "Unmatched measurements", "diamond-open"),
        ):
            unmatched = frame.loc[~frame[identity].isin(matches[identity])]
            figure.add_trace(
                go.Scatter(
                    x=unmatched.x,
                    y=unmatched.y,
                    mode="markers",
                    name=name,
                    marker={"color": "#786092", "symbol": symbol, "size": 20, "line": {"width": 2}},
                    text=unmatched[identity],
                    hovertemplate="%{text}<extra>%{fullData.name}</extra>",
                )
            )
    # Fixed scenario bounds include clutter support and every gate at every scan.
    figure.update_xaxes(
        range=[
            min(-80, result.tracks.x.min() - radius) - 5,
            max(80, result.tracks.x.max() + radius) + 5,
        ],
        autorange=False,
    )
    figure.update_yaxes(
        range=[
            min(-50, result.tracks.y.min() - radius) - 5,
            max(110, result.tracks.y.max() + radius) + 5,
        ],
        autorange=False,
    )
    figure.update_layout(uirevision="gating")
    return figure
