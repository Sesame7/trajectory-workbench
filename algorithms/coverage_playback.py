"""Accumulate the surveyed footprint as a constant-speed plan is played."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.geometry.base import BaseGeometry

from algorithms.coverage_evaluation import coordinate_tolerance, pass_footprint
from core.playback import planned_history
from core.result import AlgorithmResult


@dataclass(frozen=True)
class SurveyFrame:
    history: pd.DataFrame
    covered: BaseGeometry
    phase: str


class PlanPlayback:
    """Cache only the union of completed passes. Partial passes never enter the cache."""

    def __init__(self, plan: AlgorithmResult):
        route = plan.tracks
        area, passes = plan.geometry["area"], plan.geometry["sweeps"]
        assert (
            route is not None and isinstance(area, Polygon) and isinstance(passes, MultiLineString)
        )
        self.route = route
        self.area = area
        self.passes = list(passes.geoms)
        # A curved boundary can have many segments with the same incoming ID.
        ids = route["pass_id"].to_numpy()
        changes = ids[:-1] != ids[1:]
        self.starts = np.flatnonzero(changes & (ids[1:] != ""))
        self.ends = route.loc[np.r_[changes, True] & (ids != ""), "timestamp"].to_numpy(float)
        self.edge_ids = {str(n) for n in plan.metadata.get("edge_pass_numbers", [])}
        self.local_ids = {str(n) for n in plan.metadata.get("local_pass_numbers", [])}
        self.final = plan.geometry["swath"]
        self.width = plan.metadata["swath_width_m"]
        self.radius = plan.metadata["working_radius_m"]
        self.grid = coordinate_tolerance(area) / 8
        self.completed = 0
        self.footprint: BaseGeometry = Polygon()

    def at(self, seconds: float) -> SurveyFrame:
        history = planned_history(self.route, seconds)
        count = int(self.ends.searchsorted(seconds, side="right"))
        total = len(self.ends)
        label = history["pass_id"].iloc[-1]
        phase_label = self.route["pass_id"].iloc[1] if seconds == 0 else label
        if seconds >= self.route["timestamp"].iloc[-1]:
            phase = "Complete"
        elif phase_label:
            phase = f"Pass {phase_label} of {total}"
            if phase_label in self.edge_ids:
                phase += " · Edge"
            elif phase_label in self.local_ids:
                phase += " · Local"
        else:
            phase = "Return" if count == total else "Transit"
        if count == total:
            return SurveyFrame(history, self.final, phase)

        if count < self.completed:
            self.footprint = Polygon()
            self.completed = 0
        if count > self.completed:
            new = [
                pass_footprint(line, self.width, self.radius)
                for line in self.passes[self.completed : count]
            ]
            self.footprint = shapely.union_all([self.footprint, *new], grid_size=self.grid)
            self.completed = count

        footprint = self.footprint
        if label and (count == 0 or self.ends[count - 1] != seconds):
            partial = LineString(history.iloc[self.starts[count] :][["x", "y"]].to_numpy(float))
            if partial.length:
                tip = pass_footprint(partial, self.width, self.radius)
                footprint = footprint.union(tip, grid_size=self.grid)
        return SurveyFrame(history, footprint.intersection(self.area), phase)
