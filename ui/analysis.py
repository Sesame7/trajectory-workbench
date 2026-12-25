"""Map workbench choices to algorithm calls without involving the playback clock."""

from dataclasses import dataclass
from time import perf_counter

import pandas as pd

from algorithms import tracking
from algorithms.association import ASSOCIATION_METHODS, associate_timeline
from algorithms.coasting import coast_track
from algorithms.coverage import compare_sweep_angles, plan_lawn_mower_coverage
from algorithms.coverage_evaluation import compare_coverage, compare_footprints
from algorithms.estimation import (
    ESTIMATORS,
    alpha_beta,
    compare_estimators,
    estimate_kalman_cv,
    kalman_ca,
)
from algorithms.gating import predict_gate_timeline
from algorithms.outliers import detect_outliers
from algorithms.patterns import detect_figure_eight
from algorithms.resampling import resample_uniform
from algorithms.simplification import simplify_lttb
from algorithms.smoothing import smooth_moving_average, smooth_savgol
from core.result import AlgorithmResult
from data.multi_target import MultiTargetScenario
from ui.inputs import Inputs

TRAJECTORY_METHODS = {
    "Simplification": {"LTTB": simplify_lttb},
    "Resampling": {"Linear interpolation": resample_uniform},
    "Smoothing": {"Moving Average": smooth_moving_average, "Savitzky–Golay": smooth_savgol},
    "Outlier detection": {"Thresholds": detect_outliers},
    "State estimation": dict(
        zip(ESTIMATORS, (alpha_beta, estimate_kalman_cv, kalman_ca), strict=True)
    ),
    "Pattern detection": {"Figure eight": detect_figure_eight},
}
TRACKING_MODES = ["Complete tracker", "Data association", "Euclidean gating"]
ASSIGNMENTS = {"Hungarian": ASSOCIATION_METHODS[1], "Greedy": ASSOCIATION_METHODS[0]}
COMPARE = "Compare all"


@dataclass
class Analysis:
    function: str
    method: str
    params: dict
    prediction_horizon: float | None = None

    def signature(self, data: Inputs) -> tuple:
        # Prediction follows the cursor and never changes the fitted states.
        return data.source, data.revision, self.function, self.method, tuple(self.params.items())


@dataclass
class Run:
    signature: tuple
    result: AlgorithmResult | None = None
    comparison: dict[str, AlgorithmResult] | None = None
    execution: AlgorithmResult | None = None
    single: Run | None = None


def _track_scans(data: Inputs, analysis: Analysis) -> AlgorithmResult:
    scans = data.scans
    assert scans is not None
    if analysis.function == "Complete tracker":
        return tracking.track_measurements(
            scans.measurements,
            scans.timestamps,
            method=ASSIGNMENTS[analysis.method],
            gate_radius=analysis.params["radius"],
        )
    assert isinstance(scans, MultiTargetScenario)
    gates = predict_gate_timeline(
        scans.initial_states, scans.timestamps, scans.measurements, **analysis.params
    )
    if analysis.function == "Data association":
        return associate_timeline(gates, scans.measurements, method=ASSIGNMENTS[analysis.method])
    return gates


def run_analysis(data: Inputs, analysis: Analysis) -> Run:
    started = perf_counter()
    run = Run(analysis.signature(data))
    params = analysis.params
    if data.scans is not None:
        run.result = _track_scans(data, analysis)
    elif data.area is not None:
        single = None
        if "minimum_coverage" in params:
            run.result, single = compare_sweep_angles(data.area, **params)
        else:
            run.result = plan_lawn_mower_coverage(data.area, **params)
        if data.recording is not None:
            run.execution = compare_coverage(run.result, data.recording)
        if single is not None:
            single.metadata["local_search"] = run.result.metadata["local_search"]
            run.single = Run((*run.signature, "single"), result=single)
            if run.execution is not None:
                run.single.execution = compare_footprints(single, run.execution)
    else:
        assert data.track is not None
        if data.truth is not None:
            timestamps = data.truth["timestamp"]
            assert isinstance(timestamps, pd.Series)
            run.result = coast_track(
                data.track, timestamps, estimator=analysis.method, truth=data.truth, **params
            )
        elif analysis.method == COMPARE:
            run.comparison = compare_estimators(data.track, **params)
        else:
            algorithm = TRAJECTORY_METHODS[analysis.function][analysis.method]
            run.result = algorithm(data.track, **params)
    if run.result is not None:
        elapsed = (perf_counter() - started) * 1000
        run.result.metrics["Runtime (ms)"] = elapsed
        if run.single and run.single.result:
            run.single.result.metrics["Runtime (ms)"] = elapsed
    return run
