"""Coverage footprints, survey directions and transit paths in Cartesian metres."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shapely.geometry import MultiLineString, Polygon
from shapely.geometry.base import BaseGeometry, BaseMultipartGeometry

from core.result import AlgorithmResult
from visualization import BLUE, DARK, GRAY, ORANGE

TEAL = "#087766"
INDIGO = "#5540A5"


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


def add_area(
    figure: go.Figure,
    area: Polygon,
    result: AlgorithmResult | None,
    difference: bool,
    centre_limits: Polygon | None,
    covered_so_far: BaseGeometry | None = None,
) -> None:
    coverage = result.geometry if result is not None else None
    radius = result.metadata.get("working_radius_m") if result is not None else None
    if covered_so_far is not None:
        fills = [(covered_so_far, "Covered so far", "rgba(47,107,154,0.28)")]
    elif coverage is None:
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
        if radius:
            # Decimate round caps for display only, well below a pixel at full extent.
            xmin, ymin, xmax, ymax = area.bounds
            tolerance = min(radius / 100, max(xmax - xmin, ymax - ymin) / 10_000)
            geometry = geometry.simplify(tolerance, preserve_topology=False)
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
                legendgroup="obstacles" if i else None,
                hovertemplate="X: %{x:.2f} m<br>Y: %{y:.2f} m<extra>%{fullData.name}</extra>",
            )
        )
    if centre_limits is not None:
        figure.add_trace(
            _geometry_trace(centre_limits.boundary, "Centre limits", color=TEAL, dash="dash")
        )
    if coverage is not None and "sweep_seams" in coverage:
        figure.add_trace(
            _geometry_trace(coverage["sweep_seams"], "Sweep split", color=INDIGO, dash="dot")
        )
    if difference and coverage is not None:
        figure.add_trace(
            _geometry_trace(coverage["planned_sweeps"], "Planned passes", color=DARK, dash="dot")
        )


def add_survey_history(figure: go.Figure, plan: AlgorithmResult, history: pd.DataFrame) -> None:
    """Separate completed survey and transit legs, including the interpolated tip."""
    guide = _geometry_trace(plan.geometry["path"], "Planned route", color="#bfccd7", dash="dot")
    figure.add_trace(guide.update(line_width=1.5, hoverinfo="skip", hovertemplate=None))
    xy = history[["x", "y"]].to_numpy(float)
    labels = history["pass_id"].iloc[1:]
    working = labels.to_numpy() != ""
    edges = labels.isin([str(n) for n in plan.metadata.get("edge_pass_numbers", [])]).to_numpy()
    local = labels.isin([str(n) for n in plan.metadata.get("local_pass_numbers", [])]).to_numpy()
    for mask, name, color, dash in (
        (~working, "Transit", GRAY, "dash"),
        (edges, "Edge passes", TEAL, "solid"),
        (local, "Local passes", INDIGO, "solid"),
        (working & ~edges & ~local, "Survey passes", BLUE, "solid"),
    ):
        if not mask.any():
            continue
        # Break the line between disjoint legs without drawing shortcuts across holes.
        segments = np.full((mask.sum(), 3, 2), np.nan)
        segments[:, 0] = xy[:-1][mask]
        segments[:, 1] = xy[1:][mask]
        figure.add_trace(
            go.Scatter(
                x=segments[:, :, 0].ravel(),
                y=segments[:, :, 1].ravel(),
                name=name,
                mode="lines",
                line={"color": color, "width": 2.5, "dash": dash},
                hoverinfo="skip",
            )
        )


def _pass_directions(figure: go.Figure, sweeps: MultiLineString, color: str, group: str) -> None:
    """Keep very dense routes legible by omitting arrows below display scale."""
    if not 0 < len(sweeps.geoms) <= 40:
        return
    lines = np.array([line.coords for line in sweeps.geoms])
    delta = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    keep = lengths >= lengths.max() / 12
    middle = lines[keep].mean(axis=1)
    angles = np.degrees(np.arctan2(delta[keep, 0], delta[keep, 1]))
    figure.add_trace(
        go.Scatter(
            x=middle[:, 0],
            y=middle[:, 1],
            name="Pass direction",
            mode="markers",
            marker={"symbol": "triangle-up", "angle": angles, "size": 9, "color": color},
            hoverinfo="skip",
            showlegend=False,
            legendgroup=group,
        )
    )


def add_route(figure: go.Figure, result: AlgorithmResult) -> None:
    recorded = "planned_sweeps" in result.geometry
    sweeps = result.geometry["sweeps"]
    transits = result.geometry["transits"]
    home = result.geometry.get("return_path")
    if home is not None and isinstance(transits, MultiLineString):
        # The return is already counted as the last transit in the route totals.
        transits = transits.geoms[:-1]
    if not transits.is_empty:
        figure.add_trace(_geometry_trace(transits, "Transit", color=GRAY, dash="dash"))
    if recorded and not sweeps.is_empty:
        figure.add_trace(_geometry_trace(sweeps, "Recorded passes", color=BLUE, dash="solid"))
    elif isinstance(sweeps, MultiLineString):
        edges = set(result.metadata.get("edge_pass_numbers", []))
        local = set(result.metadata.get("local_pass_numbers", []))
        base = set(range(1, len(sweeps.geoms) + 1)) - edges - local
        for numbers, name, color, arrows in (
            (edges, "Edge passes", TEAL, False),
            (local, "Local passes", INDIGO, True),
            (base, "Survey passes", BLUE, True),
        ):
            if not numbers:
                continue
            group = sweeps
            if len(numbers) != len(sweeps.geoms):
                group = MultiLineString([sweeps.geoms[n - 1] for n in sorted(numbers)])
            trace = _geometry_trace(group, name, color=color, dash="solid")
            figure.add_trace(trace.update(legendgroup=name))
            if arrows:
                _pass_directions(figure, group, color, name)
    if home is not None:
        figure.add_trace(_geometry_trace(home, "Return", color=DARK, dash="dashdot"))
    outside = result.geometry.get("outside")
    if outside is not None and not outside.is_empty:
        figure.add_trace(_geometry_trace(outside, "Outside target", color=ORANGE, dash="dashdot"))
    if result.tracks is not None:
        endpoints = result.tracks.iloc[[0, -1]]
        closed = np.array_equal(endpoints[["x", "y"]].iloc[0], endpoints[["x", "y"]].iloc[1])
        if closed:
            endpoints = endpoints.iloc[:1]
        figure.add_trace(
            go.Scatter(
                x=endpoints["x"],
                y=endpoints["y"],
                text=["Start / finish"] if closed else ["Start", "End"],
                name="Start / finish" if closed else "Route endpoints",
                mode="markers",
                marker={
                    "symbol": "diamond" if closed else ["circle", "x"],
                    "size": 10,
                    "color": DARK,
                },
                hovertemplate="%{text}<br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
            )
        )


def add_working_disc(figure: go.Figure, result: AlgorithmResult, *, playback: bool) -> None:
    """Show the physical radius at the start, or at the current sample during playback."""
    radius = result.metadata.get("working_radius_m")
    route = result.tracks
    if radius is None or route is None or route.empty:
        return
    point = route.iloc[-1 if playback else 0]
    x, y = point["x"], point["y"]
    at_start = not playback or len(route) == 1
    active = (
        not result.metadata.get("starts_in_transit", False)
        if at_start
        else point.get("pass_id", "1") != ""
    )
    figure.add_shape(
        type="circle",
        name="Working disc" if active else "Transit disc",
        x0=x - radius,
        y0=y - radius,
        x1=x + radius,
        y1=y + radius,
        line={"color": TEAL if active else GRAY, "width": 2, "dash": "solid" if active else "dot"},
        fillcolor="rgba(8,119,102,0.18)" if active else "rgba(0,0,0,0)",
        layer="between",
    )
