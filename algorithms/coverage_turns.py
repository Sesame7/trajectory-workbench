"""Check whether a fixed-radius circular arc fits at each planned corner."""

import math

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point, Polygon

from algorithms.coverage import disc_centre_area
from algorithms.coverage_evaluation import coordinate_tolerance
from core.result import AlgorithmResult


def _arc_leaves_domain(
    domain: Polygon,
    corner: np.ndarray,
    incoming: np.ndarray,
    outgoing: np.ndarray,
    trim: float,
    signed_radius: float,
    tolerance: float,
) -> bool:
    start = corner - trim * incoming
    end = corner + trim * outgoing
    triangle = Polygon([start, corner, end])
    if domain.covers(triangle):
        return False

    # The circle meets the triangle only on the turn arc. An excluded component
    # cuts that arc if it has points on both sides of the circle. Its farthest
    # point is a vertex. Exact tangency is allowed.
    centre = start + signed_radius * np.array([-incoming[1], incoming[0]])
    point = Point(centre)
    radius = abs(signed_radius)
    for part in shapely.get_parts(triangle.difference(domain)):
        if part.area > 0 and part.distance(point) < radius - tolerance:
            offsets = shapely.get_coordinates(part) - centre
            if np.hypot(offsets[:, 0], offsets[:, 1]).max() > radius + tolerance:
                return True
    return False


def check_turn_radius(plan: AlgorithmResult, radius: float) -> pd.DataFrame:
    """Check tangent arcs on a completed plan, treating start and finish as stops.

    Consecutive turns share their intervening straight. A reversal cannot be
    rounded locally. Straight waypoints, including tool switches, use no length.
    The returned table locates corners on the original plan clock.
    """
    if isinstance(radius, bool) or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Turn radius must be finite and positive.")
    area = plan.geometry.get("area")
    route = plan.tracks
    if not isinstance(area, Polygon) or route is None or "speed_m_s" not in plan.metadata:
        raise ValueError("Turn checks require a planned coverage route.")
    clearance = plan.metadata.get("clearance_m")
    domain = disc_centre_area(area, clearance) if clearance else area
    tolerance = coordinate_tolerance(area)
    xy = route[["x", "y"]].to_numpy(float)
    legs = np.diff(xy, axis=0)
    headings = np.arctan2(legs[:, 1], legs[:, 0])
    turns = np.diff(np.unwrap(headings))
    angle_tolerance = 1e-9  # radians
    corners = np.flatnonzero(np.abs(turns) > angle_tolerance) + 1
    points = xy[np.r_[0, corners, len(xy) - 1]]
    vectors = np.diff(points, axis=0)
    lengths = np.hypot(vectors[:, 0], vectors[:, 1])
    units = vectors / lengths[:, None]

    angles = turns[corners - 1]
    reversals = np.pi - np.abs(angles) <= angle_tolerance
    # Each arc trims R tan(|heading change| / 2) from both adjacent legs.
    factors = np.where(reversals, 0.0, np.tan(np.abs(angles) / 2))
    needed = np.r_[0, factors] + np.r_[factors, 0]
    short = (lengths + tolerance) / radius < needed
    timestamps = route["timestamp"].to_numpy()
    rows = []
    for i, index in enumerate(corners):
        angle = angles[i]
        if reversals[i]:
            issue = "Reversal"
        elif short[i] or short[i + 1]:
            issue = "Insufficient straight length"
        elif _arc_leaves_domain(
            domain,
            xy[index],
            units[i],
            units[i + 1],
            radius * factors[i],
            math.copysign(radius, angle),
            tolerance,
        ):
            issue = "Arc outside centre limits"
        else:
            issue = ""
        rows.append((timestamps[index], *xy[index], math.degrees(angle), issue))
    return pd.DataFrame(rows, columns=["Time (s)", "X (m)", "Y (m)", "Turn (°)", "Issue"])
