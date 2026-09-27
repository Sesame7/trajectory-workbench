"""Post-association synthetic scoring; never imported by association or gating."""

import pandas as pd

from core.result import AlgorithmResult


def evaluate_associations(
    matches: pd.DataFrame,
    labels: pd.DataFrame,
    track_truth: pd.DataFrame,
) -> AlgorithmResult:
    """Incorrect includes clutter; clutter assignments are also reported as a subset.

    The explicit prior-to-target mapping is evaluator-only, never inferred from IDs
    or from nearest truth positions. Every matched ID must have evaluation metadata.
    """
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
    scored = matches.merge(labels, on="measurement_id", how="left", validate="many_to_one").merge(
        track_truth, on="track_id", how="left", validate="many_to_one"
    )
    if not scored.is_clutter.isin([True, False]).all() or (
        scored.loc[scored.is_clutter.eq(False), "truth_target_id"].isna().any()
    ):
        raise ValueError("Evaluation needs a clutter flag and a truth ID for each detection.")
    clutter = scored.is_clutter.eq(True)
    correct = ~clutter & scored.truth_target_id.eq(scored.target_id)
    scored["evaluation"] = "Wrong target"
    scored.loc[correct, "evaluation"] = "Correct"
    scored.loc[clutter, "evaluation"] = "Clutter"
    return AlgorithmResult(
        events=scored,
        metrics={
            "Correct associations": int(correct.sum()),
            "Incorrect associations": int((~correct).sum()),
            "Clutter assignments": int(clutter.sum()),
        },
    )
