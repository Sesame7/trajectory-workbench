"""Evaluate synthetic assignments with fixed-prior or birth-anchored identities."""

import numpy as np
import pandas as pd

from core.result import AlgorithmResult
from core.tracking_view import TrackerView


def _score_matches(scored: pd.DataFrame, expected_id: str) -> AlgorithmResult:
    clutter = scored["is_clutter"].eq(True).to_numpy(dtype=bool)
    same_target = scored["truth_target_id"].eq(scored[expected_id]).fillna(False)
    correct = same_target.to_numpy(dtype=bool) & ~clutter
    scored["evaluation"] = np.where(
        correct, "Correct", np.where(clutter, "Clutter", "Wrong target")
    )
    return AlgorithmResult(
        events=scored,
        metrics={
            "Correct associations": int(correct.sum()),
            "Incorrect associations": int((~correct).sum()),
            "Clutter assignments": int(clutter.sum()),
        },
    )


def evaluate_associations(
    matches: pd.DataFrame, labels: pd.DataFrame, track_truth: pd.DataFrame
) -> AlgorithmResult:
    """Score assignments using the synthetic target IDs of supplied priors."""
    if not {"measurement_id", "truth_target_id", "is_clutter"}.issubset(labels.columns):
        raise ValueError("Evaluation requires measurement truth/clutter labels.")
    if not {"track_id", "target_id"}.issubset(track_truth.columns):
        raise ValueError("Evaluation requires an explicit track-to-target mapping.")
    if (
        labels.measurement_id.isna().any()
        or labels.measurement_id.duplicated().any()
        or track_truth.track_id.isna().any()
        or track_truth.track_id.duplicated().any()
        or track_truth.target_id.isna().any()
    ):
        raise ValueError("Evaluation mappings require unique non-null observation/track IDs.")
    if (
        not matches.measurement_id.isin(labels.measurement_id).all()
        or not matches.track_id.isin(track_truth.track_id).all()
    ):
        raise ValueError("Evaluation mapping is missing a matched ID.")
    scored = matches.merge(labels, on="measurement_id", validate="many_to_one").merge(
        track_truth, on="track_id", validate="many_to_one"
    )
    if not scored.is_clutter.isin([True, False]).all() or (
        scored.loc[scored.is_clutter.eq(False), "truth_target_id"].isna().any()
    ):
        raise ValueError("Evaluation needs a clutter flag and a truth ID for each detection.")
    return _score_matches(scored, "target_id")


def evaluate_tracker(
    view: TrackerView, labels: pd.DataFrame, truth: pd.DataFrame
) -> AlgorithmResult:
    """Score the selected scan using the target of each track's first observation."""
    required = {"measurement_id", "truth_target_id", "is_clutter"}
    if not required.issubset(labels.columns):
        raise ValueError("Evaluation requires observation truth/clutter labels.")
    ids = labels["measurement_id"]
    assert isinstance(ids, pd.Series)
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Evaluation requires unique non-null observation IDs.")
    births = view.history.loc[
        view.history["update_kind"] == "initialized", ["track_id", "measurement_id"]
    ]
    needed = pd.concat([births["measurement_id"], view.matches["measurement_id"]])
    if not needed.isin(ids).to_numpy().all():
        raise ValueError("Evaluation labels are missing a birth or matched observation.")
    used = labels.loc[ids.isin(needed)]
    flags_valid = used["is_clutter"].isin([True, False]).to_numpy().all()
    detection_ids = used.loc[used["is_clutter"].eq(False), "truth_target_id"]
    if not flags_valid or detection_ids.isna().to_numpy().any():
        raise ValueError("Each detection requires a truth ID and every observation a clutter flag.")
    anchors = births.merge(labels, on="measurement_id", validate="one_to_one").rename(
        columns={"truth_target_id": "birth_target_id", "is_clutter": "birth_is_clutter"}
    )
    anchors.loc[anchors["birth_is_clutter"].eq(True), "birth_target_id"] = None
    identities = anchors[["track_id", "birth_target_id"]]
    scored = view.matches.merge(labels, on="measurement_id", validate="one_to_one").merge(
        identities, on="track_id", validate="one_to_one"
    )
    evaluation = _score_matches(scored, "birth_target_id")
    confirmed = view.active.loc[view.active["state"] == "Confirmed"].merge(
        identities.dropna(subset=["birth_target_id"]), on="track_id", validate="one_to_one"
    )
    positions = confirmed.merge(
        truth.loc[truth["timestamp"] == view.timestamp, ["target_id", "x_true", "y_true"]],
        left_on="birth_target_id",
        right_on="target_id",
        validate="many_to_one",
    )
    errors = np.linalg.norm(
        positions[["x", "y"]].to_numpy(float) - positions[["x_true", "y_true"]].to_numpy(float),
        axis=1,
    )
    positions["position_error_m"] = errors
    evaluation.metrics["Confirmed RMSE (m)"] = (
        float(np.sqrt(np.mean(errors**2))) if errors.size else "N/A"
    )
    evaluation.metadata.update(birth_identities=anchors, confirmed_errors=positions)
    return evaluation
