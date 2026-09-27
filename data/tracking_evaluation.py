"""Birth-anchored synthetic evaluation, downstream of tracker decisions only."""

import numpy as np
import pandas as pd

from core.result import AlgorithmResult
from core.tracking_view import TrackerView


def evaluate_tracker(
    view: TrackerView, labels: pd.DataFrame, truth: pd.DataFrame
) -> AlgorithmResult:
    """Score current-scan updates against the target of each track's birth observation.

    Births are not associations. The fixed evaluation identity never changes after
    birth, even after a wrong association. Clutter-born tracks have no identity and
    cannot score correct associations. Incorrect includes clutter assignments.
    Position RMSE uses only current Confirmed tracks with a non-clutter birth and
    truth at this exact timestamp. This is not a global track-to-truth assignment:
    duplicate tracks may share an identity, and unanchored tracks are not scored.
    No labels or derived mapping are returned to the tracker.
    """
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
    clutter = scored["is_clutter"].eq(True).to_numpy(dtype=bool)
    same_target = scored["truth_target_id"].eq(scored["birth_target_id"])
    correct = (scored["birth_target_id"].notna() & same_target).to_numpy(dtype=bool) & ~clutter
    scored["evaluation"] = np.where(
        correct, "Correct", np.where(clutter, "Clutter", "Wrong target")
    )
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
    return AlgorithmResult(
        events=scored,
        metrics={
            "Correct associations": int(correct.sum()),
            "Incorrect associations": int((~correct).sum()),
            "Clutter assignments": int(clutter.sum()),
            "Confirmed RMSE (m)": float(np.sqrt(np.mean(errors**2))) if len(errors) else "N/A",
        },
        metadata={"birth_identities": anchors, "confirmed_errors": positions},
    )
