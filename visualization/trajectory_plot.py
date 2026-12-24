"""Consistent, equal-scale Cartesian plots for static results and timestamp playback."""

from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry

from core.playback import (
    Timestamp,
    current_positions,
    format_timestamp,
    history_until,
    planned_history,
)
from core.result import AlgorithmResult

BLUE = "#2F6B9A"
GRAY = "#8793A0"
DARK = "#263746"
ORANGE = "#B45309"


def _track_trace(
    track: pd.DataFrame, name: str, *, color: str, dash: str = "solid", mode: str = "lines"
) -> go.Scatter:
    stamps = track["timestamp"]
    assert isinstance(stamps, pd.Series)
    dated = pd.api.types.is_datetime64_any_dtype(stamps)
    times = stamps.map(format_timestamp) if dated else stamps.astype(str)
    custom = np.column_stack((track["track_id"].astype(str), times))
    time_unit = "" if dated else " s"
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


def _path_coordinate(x: float, y: float, *_: float) -> str:
    # SVG commands in Plotly shape paths need tiny rotated XY in decimal form.
    return ",".join(np.format_float_positional(value, trim="-") for value in (x, y))


def _polygon_path(geometry: BaseGeometry) -> str:
    if isinstance(geometry, Polygon) and not geometry.is_empty:
        return " ".join(
            "M " + " L ".join(_path_coordinate(*point) for point in ring.coords[:-1]) + " Z"
            for ring in (geometry.exterior, *geometry.interiors)
        )
    if isinstance(geometry, BaseMultipartGeometry):
        return " ".join(filter(None, (_polygon_path(part) for part in geometry.geoms)))
    return ""


def _add_area(
    figure: go.Figure, area: Polygon, coverage: dict[str, BaseGeometry] | None, difference: bool
) -> None:
    if coverage is None:
        fills = [(area, "Planning area", "rgba(47,107,154,0.08)")]
    elif difference:
        fills = [
            (coverage["both"], "Both routes", "rgba(47,107,154,0.22)"),
            (coverage["missed"], "Plan only", "rgba(202,94,14,0.55)"),
            (coverage["added"], "Recorded only", "rgba(19,136,111,0.52)"),
            (coverage["neither"], "Neither route", "rgba(115,125,139,0.25)"),
        ]
    else:
        fills = [
            (coverage["swath"], "Covered area", "rgba(47,107,154,0.24)"),
            (coverage["uncovered"], "Uncovered area", "rgba(180,83,9,0.22)"),
            (coverage["repeated"], "Repeated coverage", "rgba(110,70,140,0.45)"),
        ]
    for geometry, name, color in fills:
        path = _polygon_path(geometry)
        if path:
            figure.add_shape(
                type="path",
                path=path,
                fillrule="evenodd",
                fillcolor=color,
                line_width=0,
                name=name,
                showlegend=coverage is not None,
                layer="below",
            )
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
    current_time: Timestamp | None = None,
    comparison: dict[str, AlgorithmResult] | None = None,
    prediction: pd.DataFrame | None = None,
    truth: pd.DataFrame | None = None,
    coverage_difference: bool = False,
) -> go.Figure:
    coasting = truth is not None or (result is not None and result.metadata.get("coasting", False))
    full_truth = truth
    full_track, full_result = track, result
    planned = (
        function == "Coverage planning" and result is not None and "speed_m_s" in result.metadata
    )
    if current_time is not None:
        truth = history_until(truth, current_time) if truth is not None else None
        track = history_until(track, current_time) if track is not None else None
        if result is not None:
            events = result.events
            if events is not None and "end_timestamp" in events:
                events = events.loc[events["end_timestamp"] <= current_time].copy()
            elif events is not None and (function == "Outlier detection" or coasting):
                events = events.loc[events["timestamp"] <= current_time].copy()
            history = None
            if result.tracks is not None:
                history = (
                    planned_history(result.tracks, current_time)
                    if planned and not isinstance(current_time, pd.Timestamp)
                    else history_until(result.tracks, current_time)
                )
            result = replace(result, tracks=history, events=events)
    figure = go.Figure()
    if area is not None:
        coverage = (
            result.geometry if function == "Coverage planning" and result is not None else None
        )
        _add_area(figure, area, coverage, coverage_difference)
        if coverage_difference and coverage is not None:
            figure.add_trace(
                _geometry_trace(
                    coverage["planned_sweeps"], "Planned passes", color=DARK, dash="dot"
                )
            )
    if track is not None:
        figure.add_trace(
            _track_trace(
                track,
                "Original / measurements",
                color=GRAY,
                mode="markers" if coasting else "lines+markers",
            )
        )
        if {"x_true", "y_true"}.issubset(track.columns) and (
            function == "State estimation"
            or not np.allclose(track[["x", "y"]], track[["x_true", "y_true"]])
        ):
            truth = track.copy()
            truth[["x", "y"]] = track[["x_true", "y_true"]].to_numpy()
            figure.add_trace(_track_trace(truth, "Ground truth", color=DARK, dash="dash"))
    if coasting and truth is not None:
        figure.add_trace(_track_trace(truth, "Ground truth", color=DARK, dash="dash"))
    if result is not None:
        if function == "Coverage planning" and current_time is not None:
            if result.tracks is not None:
                figure.add_trace(_track_trace(result.tracks, "Route history", color=BLUE))
        elif function == "Coverage planning":
            passes = "Recorded passes" if "planned_sweeps" in result.geometry else "Survey passes"
            figure.add_trace(
                _geometry_trace(result.geometry["transits"], "Transit", color=GRAY, dash="dash")
            )
            figure.add_trace(
                _geometry_trace(result.geometry["sweeps"], passes, color=BLUE, dash="solid")
            )
            outside = result.geometry.get("outside")
            if outside is not None and not outside.is_empty:
                figure.add_trace(
                    _geometry_trace(outside, "Outside target", color=ORANGE, dash="dashdot")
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
        elif function == "Outlier detection" and result.tracks is not None:
            figure.add_trace(
                _track_trace(
                    result.tracks, "Retained samples (no repair)", color=BLUE, mode="markers"
                )
            )
        elif coasting and result.tracks is not None:
            states = result.tracks
            missing = states["status"] == "Coasting"
            observed = states.copy()
            observed.loc[missing, ["x", "y"]] = np.nan
            figure.add_trace(_track_trace(observed, "Estimated track", color=BLUE))
            # Include the preceding observed state to anchor each dashed coast segment.
            coast = states.copy()
            coast.loc[~(missing | missing.shift(-1, fill_value=False)), ["x", "y"]] = np.nan
            figure.add_trace(
                _track_trace(coast, "Coasting (prediction only)", color=ORANGE, dash="dash")
            )
            reacquired = states.loc[states["status"] == "Reacquired"]
            marker = _track_trace(reacquired, "Reacquired", color=ORANGE, mode="markers")
            marker.update(marker={"symbol": "diamond", "size": 12})
            figure.add_trace(marker)
        elif result.tracks is not None:
            names = {
                "Simplification": "LTTB selection",
                "Filtering": "Kalman estimate",
                "State estimation": f"{result.metadata.get('estimator', 'State')} estimate",
                "Preprocessing": "Resampled trajectory",
                "Resampling": "Resampled trajectory",
                "Smoothing": "Smoothed trajectory",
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
                    mode="lines+markers"
                    if function in {"Simplification", "Preprocessing", "Resampling", "Smoothing"}
                    else "lines",
                )
            )
        if (
            result.events is not None
            and not result.events.empty
            and function == "Outlier detection"
        ):
            anomalies = _track_trace(
                result.events, "Detected anomalies", color=ORANGE, mode="markers"
            )
            hover = anomalies.hovertemplate
            assert isinstance(hover, str)  # _track_trace always sets one shared string template.
            anomalies.update(
                marker={"symbol": "x", "size": 12, "color": ORANGE},
                text=result.events["rules"],
                hovertemplate=hover.replace("<extra>", "<br>Rules: %{text}<extra>"),
            )
            figure.add_trace(anomalies)
        elif (
            result.events is not None
            and not result.events.empty
            and function == "Pattern detection"
        ):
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
    if comparison is not None:
        # Each method has a fixed color AND dash style, distinct from dashed truth.
        styles = {
            "Alpha-Beta": (BLUE, "solid"),
            "Kalman CV": ("#3B8074", "dot"),
            "Kalman CA": ("#786092", "dashdot"),
        }
        for name, estimate in comparison.items():
            if estimate.tracks is not None:
                history = (
                    history_until(estimate.tracks, current_time)
                    if current_time is not None
                    else estimate.tracks
                )
                color, dash = styles[name]
                figure.add_trace(_track_trace(history, f"{name} estimate", color=color, dash=dash))
    if prediction is not None and function == "State estimation" and comparison is None:
        figure.add_trace(_track_trace(prediction, "Prediction", color=BLUE, dash="dash"))
    else:
        prediction = None
    figure.update_layout(
        template="plotly_white",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="rgba(0,0,0,0)",
        height=460,
        margin={"l": 16, "r": 20, "t": 38, "b": 12},
        xaxis={"title": "X (m)", "constrain": "domain", "gridcolor": "#E6EAF0"},
        yaxis={
            "title": "Y (m)",
            "scaleanchor": "x",
            "scaleratio": 1,
            "constrain": "domain",
            "gridcolor": "#E6EAF0",
        },
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        hovermode="closest",
        dragmode="pan",
        font={"color": DARK, "size": 12},
    )
    if current_time is not None:
        history = track if track is not None else result.tracks if result is not None else None
        if coasting and result is not None:
            history = result.tracks
        if history is not None:
            marker = _track_trace(
                current_positions(history),
                "Current estimated state"
                if coasting
                else "Planned position"
                if planned
                else "Current position (sample)",
                color=BLUE,
                mode="markers",
            )
            marker.update(
                marker={
                    "size": 18 if function == "Outlier detection" or coasting else 12,
                    "symbol": "circle-open"
                    if function == "Outlier detection" or coasting
                    else "circle",
                    "line": {"width": 2, "color": DARK},
                }
            )
            figure.add_trace(marker)
        _set_playback_bounds(
            figure, full_track, full_result, area, comparison, prediction, full_truth
        )
        figure.update_layout(uirevision="playback")
    return figure


def _set_playback_bounds(
    figure: go.Figure,
    track: pd.DataFrame | None,
    result: AlgorithmResult | None,
    area: Polygon | None,
    comparison: dict[str, AlgorithmResult] | None = None,
    prediction: pd.DataFrame | None = None,
    truth: pd.DataFrame | None = None,
) -> None:
    """Use full-run bounds so revealing samples doesn't pan/zoom the viewport each tick."""
    coordinates = []
    if truth is not None and not truth.empty:
        coordinates.append(truth[["x", "y"]].to_numpy(float))
    if track is not None and not track.empty:
        coordinates.append(track[["x", "y"]].to_numpy(float))
        if {"x_true", "y_true"}.issubset(track.columns):
            coordinates.append(track[["x_true", "y_true"]].to_numpy(float))
    if result is not None and result.tracks is not None and not result.tracks.empty:
        coordinates.append(result.tracks[["x", "y"]].to_numpy(float))
    for estimate in (comparison or {}).values():
        if estimate.tracks is not None and not estimate.tracks.empty:
            coordinates.append(estimate.tracks[["x", "y"]].to_numpy(float))
    if area is not None:
        coordinates.append(np.asarray(area.exterior.coords)[:, :2])
    if prediction is not None and not prediction.empty:
        coordinates.append(prediction[["x", "y"]].to_numpy(float))
    if coordinates:
        xy = np.concatenate(coordinates)
        low, high = xy.min(axis=0), xy.max(axis=0)
        padding = np.maximum((high - low) * 0.05, 1.0)
        figure.update_xaxes(range=[low[0] - padding[0], high[0] + padding[0]], autorange=False)
        figure.update_yaxes(range=[low[1] - padding[1], high[1] + padding[1]], autorange=False)
