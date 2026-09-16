"""Consistent, equal-scale Cartesian plots for all four demonstrations."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry

from core.result import AlgorithmResult

BLUE = "#2F6B9A"
GRAY = "#8793A0"
DARK = "#263746"
ORANGE = "#B45309"


def _track_trace(
    track: pd.DataFrame, name: str, *, color: str, dash: str = "solid", mode: str = "lines"
) -> go.Scatter:
    custom = track[["track_id", "timestamp"]].astype(str).to_numpy()
    time_unit = "" if pd.api.types.is_datetime64_any_dtype(track["timestamp"]) else " s"
    hover = (
        f"Track ID: %{{customdata[0]}}<br>Timestamp: %{{customdata[1]}}{time_unit}<br>"
        "X: %{x:.2f} m<br>Y: %{y:.2f} m"
    )
    if "speed" in track:
        custom = np.column_stack((custom, track["speed"].to_numpy()))
        hover += "<br>Speed: %{customdata[2]:.2f} m/s"
    return go.Scatter(
        x=track["x"],
        y=track["y"],
        name=name,
        mode=mode,
        line={"color": color, "width": 1.5 if color == GRAY else 2, "dash": dash},
        marker={"color": color, "size": 4},
        customdata=custom,
        hovertemplate=hover + "<extra>%{fullData.name}</extra>",
    )


def _geometry_trace(geometry: BaseGeometry, name: str, *, color: str, dash: str) -> go.Scatter:
    parts = list(geometry.geoms) if isinstance(geometry, BaseMultipartGeometry) else [geometry]
    x, y = [], []
    for part in parts:
        if not part.is_empty:
            coords = np.asarray(part.coords)
            x.extend([*coords[:, 0], None])
            y.extend([*coords[:, 1], None])
    return go.Scatter(
        x=x,
        y=y,
        name=name,
        mode="lines",
        line={"color": color, "width": 2, "dash": dash},
        hovertemplate="X: %{x:.2f} m<br>Y: %{y:.2f} m<extra>%{fullData.name}</extra>",
    )


def _add_area(figure: go.Figure, area: Polygon) -> None:
    rings = [area.exterior, *area.interiors]
    for i, ring in enumerate(rings):
        xy = np.asarray(ring.coords)
        figure.add_trace(
            go.Scatter(
                x=xy[:, 0],
                y=xy[:, 1],
                name="Planning area" if i == 0 else "Excluded obstacle",
                mode="lines",
                line={"color": DARK, "width": 1.5, "dash": "solid" if i == 0 else "dot"},
                fill="toself",
                fillcolor="rgba(47,107,154,0.08)" if i == 0 else "#FFFFFF",
                showlegend=i <= 1,
                hovertemplate="X: %{x:.2f} m<br>Y: %{y:.2f} m<extra>%{fullData.name}</extra>",
            )
        )


def trajectory_figure(
    track: pd.DataFrame | None = None,
    *,
    area: Polygon | None = None,
    result: AlgorithmResult | None = None,
    function: str = "Simplification",
) -> go.Figure:
    figure = go.Figure()
    if area is not None:
        _add_area(figure, area)
    if track is not None:
        figure.add_trace(
            _track_trace(track, "Original / measurements", color=GRAY, mode="lines+markers")
        )
        if {"x_true", "y_true"}.issubset(track.columns) and not np.allclose(
            track[["x", "y"]], track[["x_true", "y_true"]]
        ):
            truth = track.copy()
            truth[["x", "y"]] = track[["x_true", "y_true"]].to_numpy()
            figure.add_trace(_track_trace(truth, "Ground truth", color=DARK, dash="dash"))
    if result is not None:
        if function == "Coverage planning":
            figure.add_trace(
                _geometry_trace(result.geometry["transits"], "Transit", color=GRAY, dash="dash")
            )
            figure.add_trace(
                _geometry_trace(
                    result.geometry["sweeps"], "Survey passes", color=BLUE, dash="solid"
                )
            )
            if result.tracks is not None:
                endpoints = result.tracks.iloc[[0, -1]]
                figure.add_trace(
                    go.Scatter(
                        x=endpoints["x"],
                        y=endpoints["y"],
                        text=["Start", "End"],
                        name="Route endpoints",
                        mode="markers",
                        marker={"symbol": ["circle", "x"], "size": 10, "color": DARK},
                        hovertemplate="%{text}<br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
                    )
                )
        elif result.tracks is not None:
            names = {
                "Simplification": "LTTB selection",
                "Filtering": "Kalman estimate",
                "Pattern detection": (
                    "Detection input (smoothed)"
                    if result.metadata.get("smoothing_window", 1) > 1
                    else "Detection input"
                ),
            }
            figure.add_trace(
                _track_trace(
                    result.tracks,
                    names[function],
                    color=BLUE,
                    dash="dot" if function == "Pattern detection" else "solid",
                    mode="lines+markers" if function == "Simplification" else "lines",
                )
            )
        if result.events is not None and not result.events.empty:
            figure.add_trace(
                go.Scatter(
                    x=result.events["x"],
                    y=result.events["y"],
                    name="Figure-eight crossing",
                    mode="markers",
                    marker={"symbol": "diamond", "size": 13, "color": ORANGE, "line": {"width": 1}},
                    hovertemplate=(
                        "Detected crossing<br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>"
                    ),
                )
            )
    figure.update_layout(
        template="plotly_white",
        height=560,
        margin={"l": 20, "r": 20, "t": 32, "b": 20},
        xaxis={"title": "X (m)", "constrain": "domain", "gridcolor": "#E6EAF0"},
        yaxis={
            "title": "Y (m)",
            "scaleanchor": "x",
            "scaleratio": 1,
            "constrain": "domain",
            "gridcolor": "#E6EAF0",
        },
        legend={"orientation": "h", "y": 1.02, "x": 0},
        hovermode="closest",
        dragmode="pan",
        font={"color": DARK, "size": 12},
    )
    return figure
