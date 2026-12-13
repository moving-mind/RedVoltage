"""Role C (Muskan) - Task C5: AI/ML-based learned risk classification (triage).

Reads:
    - conjunctions.csv (all available modes: CAT_ONLY, FUSED_NO_LIDAR, FUSED_LIDAR)
    - tracks.parquet (for causal n_obs and sensors features per object & mode)
    - events.csv (ONLY for constructing ground-truth REAL labels & TEST scoring;
      NEVER used as model input features or at prediction time)
    - data/out/alerts.csv (existing Task C1 alerts — preserved intact; LEARNED rows appended)

Writes:
    - data/out/alerts.csv (preserves all BASELINE_5KM & PROB_RULE rows; adds/updates LEARNED)
    - data/out/triage_model.joblib (saved scikit-learn pipelines + preprocessing metadata)
    - data/out/triage_evaluation.json (structured TEST-only comparison for Task C6)

Features used (strictly observable — zero ground-truth leakage):
    - miss_km_est       : estimated miss distance from conjunctions.csv
    - sigma_km          : combined position uncertainty from conjunctions.csv
    - rel_speed_kms     : relative velocity magnitude from conjunctions.csv
    - p_within_1km      : analytical probability true miss < 1 km from conjunctions.csv
    - n_obs             : causal fused observation count across (obj_a, obj_b) from tracks.parquet
    - has_radar         : 1 if radar ("R") contributed to either object's track, else 0
    - has_optical       : 1 if optical ("O") contributed, else 0
    - has_lidar         : 1 if LiDAR ("L") contributed, else 0
    - n_sensor_types    : number of distinct sensor types contributing (0..3)

Event matching & split policy:
    - conjunctions.csv does not contain `event_id` in the Section 9 DATA CONTRACT.
    - Records are matched to `events.csv` (`CONJUNCTION`/`DECOY` rows with finite
      `true_miss_km`) by unordered object pair `{obj_a, obj_b}` within a documented
      TCA tolerance (`DEFAULT_TCA_TOL_S = 300.0 s`).
    - Unmatched rows are NEVER given invented event IDs or fabricated labels: they are
      excluded from supervised training and TEST evaluation, and reported transparently.
    - Matched rows are split 70% TRAIN / 30% TEST strictly by unique `matched_event_id`
      (stratified by REAL label, fixed SEED=42) so all modes and decision epochs of an
      event remain together in either TRAIN or TEST.
    - Model selection between LogisticRegression and GradientBoosting uses TRAIN-only
      group cross-validation; TEST labels are NEVER used to tune or select the model.
    - If neither learned model outperforms PROB_RULE on the TEST split, this is reported
      honestly and PROB_RULE remains the recommended default.

Usage:
    python -m intel.triage
    python -m intel.triage --input-dir data/sample --output-dir data/out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Ensure repository root is importable when run as a script or module.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402

# Exact Section 9 DATA CONTRACT columns
CONJUNCTIONS_REQUIRED_COLS = [
    "conj_id",
    "mode",
    "decision_t_sec",
    "obj_a",
    "obj_b",
    "tca_sec",
    "miss_km_est",
    "rel_speed_kms",
    "sigma_km",
    "p_within_1km",
    "probability_status",
]

TRACKS_MIN_COLS = ["mode", "t_sec", "object_id", "n_obs", "sensors"]

EVENTS_REQUIRED_COLS = [
    "event_id",
    "type",
    "obj_a",
    "obj_b",
    "t_sec",
    "true_miss_km",
    "delta_v_ms",
]

ALERTS_OUTPUT_COLS = [
    "alert_id",
    "conj_id",
    "method",
    "status",
    "risk_score",
    "first_flag_sec",
    "lead_time_min",
]

# Observable-only ML feature columns (strictly zero ground-truth fields)
FEATURE_COLUMNS = [
    "miss_km_est",
    "sigma_km",
    "rel_speed_kms",
    "p_within_1km",
    "n_obs",
    "has_radar",
    "has_optical",
    "has_lidar",
    "n_sensor_types",
]

# Forbidden ground-truth column names (checked by sanity & leakage tests)
FORBIDDEN_FEATURE_NAMES = {
    "true_miss_km",
    "y_real",
    "is_real",
    "event_id",
    "matched_event_id",
    "delta_v_ms",
    "true_object_id",
}

DEFAULT_TCA_TOL_S = 300.0
DEFAULT_TEST_FRACTION = 0.30
DEFAULT_ESCALATE_THRESHOLD = 0.50
DEFAULT_WATCH_THRESHOLD = 0.20


class InsufficientDataError(ValueError):
    """Raised when matched events cannot support a valid event-grouped train/test split."""


def _is_valid_id_value(val: object) -> bool:
    """Return True if `val` is a valid integer ID (not bool) or non-empty string ID."""
    if pd.isna(val):
        return False
    if isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (int, np.integer)):
        return True
    if isinstance(val, str):
        return len(val.strip()) > 0
    return False


def _normalize_scalar_id(val: object) -> object:
    """Convert NumPy scalar IDs to native Python ints while preserving strings as-is."""
    if isinstance(val, np.generic):
        return val.item()
    return val


def validate_conjunctions_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate `conjunctions.csv` columns, IDs, and mode (allows NaNs in numeric features for imputation)."""
    if df is None or df.empty:
        raise ValueError("conjunctions.csv is empty; cannot train or run learned triage.")

    missing = [c for c in CONJUNCTIONS_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"conjunctions.csv is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()
    if out["conj_id"].isna().any():
        raise ValueError("conjunctions.csv contains missing/NaN conj_id values.")
    if not pd.api.types.is_integer_dtype(out["conj_id"]):
        for v in out["conj_id"].tolist():
            if not _is_valid_id_value(v):
                raise ValueError(f"conjunctions.csv contains invalid conj_id {v!r}.")
    if out["conj_id"].duplicated().any():
        raise ValueError("conjunctions.csv contains duplicate conj_id values.")

    if out["mode"].isna().any():
        raise ValueError("conjunctions.csv contains missing/NaN values in column 'mode'.")
    if not all(isinstance(v, str) for v in out["mode"].tolist()):
        out["mode"] = out["mode"].astype(str)
    if (out["mode"].str.strip() == "").any():
        raise ValueError("conjunctions.csv contains blank/whitespace values in column 'mode'.")

    for col in ("decision_t_sec", "obj_a", "obj_b", "tca_sec"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any() or not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"conjunctions.csv contains missing or non-finite values in required key '{col}'."
            )

    for col in ("miss_km_est", "rel_speed_kms", "sigma_km", "p_within_1km"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        vals = out[col].to_numpy(dtype=float)
        if np.isinf(vals).any():
            raise ValueError(f"conjunctions.csv contains infinite values in '{col}'.")
        if col != "p_within_1km" and np.isnan(vals).all():
            raise ValueError(f"conjunctions.csv column '{col}' is entirely missing/NaN.")

    out["probability_status"] = out["probability_status"].astype(str).str.strip().str.upper()
    if not out["probability_status"].isin(["AVAILABLE", "UNAVAILABLE"]).all():
        raise ValueError("probability_status must contain only AVAILABLE or UNAVAILABLE.")

    available = out["probability_status"] == "AVAILABLE"
    unavailable = out["probability_status"] == "UNAVAILABLE"
    p_vals = out["p_within_1km"].to_numpy(dtype=float)

    if not np.isfinite(p_vals[available]).all() or not out.loc[available, "p_within_1km"].between(0.0, 1.0).all():
        raise ValueError("AVAILABLE probabilities must be finite and within [0, 1].")
    if out.loc[unavailable, "p_within_1km"].notna().any():
        raise ValueError("UNAVAILABLE probability rows must have null p_within_1km.")

    out["obj_a"] = out["obj_a"].astype(int)
    out["obj_b"] = out["obj_b"].astype(int)
    return out


def validate_events_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate `events.csv` against the Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("events.csv is empty; cannot derive ground-truth labels.")

    missing = [c for c in EVENTS_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"events.csv is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()
    if out["event_id"].isna().any():
        raise ValueError("events.csv contains missing/NaN event_id values.")
    if not pd.api.types.is_integer_dtype(out["event_id"]):
        for v in out["event_id"].tolist():
            if not _is_valid_id_value(v):
                raise ValueError(f"events.csv contains invalid event_id {v!r}.")
    if out["event_id"].duplicated().any():
        raise ValueError("events.csv contains duplicate event_id values.")

    out["obj_a"] = pd.to_numeric(out["obj_a"], errors="raise").astype(int)
    out["obj_b"] = pd.to_numeric(out["obj_b"], errors="raise").astype(int)
    out["t_sec"] = pd.to_numeric(out["t_sec"], errors="raise").astype(float)
    out["true_miss_km"] = pd.to_numeric(out["true_miss_km"], errors="coerce")
    out["type"] = out["type"].astype(str)
    return out


def _build_track_feature_index(
    tracks_df: Optional[pd.DataFrame],
) -> Optional[Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Index tracks by `(mode, object_id)` -> sorted `(t_sec, n_obs, sensors)`."""
    if tracks_df is None or tracks_df.empty:
        return None

    missing = [c for c in TRACKS_MIN_COLS if c not in tracks_df.columns]
    if missing:
        raise ValueError(
            f"tracks.parquet is missing required columns for triage features: {missing}"
        )

    work = tracks_df[TRACKS_MIN_COLS].copy()
    work["mode"] = work["mode"].astype(str)
    work["object_id"] = pd.to_numeric(work["object_id"], errors="raise").astype(int)
    work["t_sec"] = pd.to_numeric(work["t_sec"], errors="raise").astype(float)
    work["n_obs"] = pd.to_numeric(work["n_obs"], errors="coerce")

    index: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for (mode, oid), grp in work.groupby(["mode", "object_id"], sort=False):
        g = grp.sort_values("t_sec")
        index[(str(mode), int(oid))] = (
            g["t_sec"].to_numpy(dtype=float),
            g["n_obs"].to_numpy(dtype=float),
            g["sensors"].to_numpy(dtype=object),
        )
    return index


def _lookup_causal_track_obs_sensors(
    track_index: Optional[Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    mode: str,
    oid: int,
    decision_t_sec: float,
) -> Optional[Tuple[float, str]]:
    """Return latest causal `(n_obs, sensor_codes_upper)` at `t_sec <= decision_t_sec`."""
    if track_index is None:
        return None
    entry = track_index.get((mode, int(oid)))
    if entry is None:
        return None
    t_arr, n_obs_arr, sens_arr = entry
    pos = int(np.searchsorted(t_arr, decision_t_sec, side="right")) - 1
    if pos < 0:
        return None
    raw_sens = sens_arr[pos]
    sens_str = "" if (raw_sens is None or pd.isna(raw_sens)) else str(raw_sens).strip().upper()
    return float(n_obs_arr[pos]), sens_str


def build_feature_matrix(
    conjunctions_df: pd.DataFrame,
    tracks_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build observable-only feature DataFrame aligned 1-to-1 with `conjunctions_df`.

    Strictly excludes ground-truth fields (`events.csv` / `truth.parquet`).
    When `tracks_df` is missing or lacks rows for a conjunction's `(mode, object_id)`,
    track-derived columns (`n_obs`, sensor flags) are left as `np.nan` to be handled
    cleanly by training-fold imputation inside the scikit-learn Pipeline.
    """
    conj = validate_conjunctions_df(conjunctions_df)
    track_index = _build_track_feature_index(tracks_df)

    n = len(conj)
    n_obs_arr = np.full(n, np.nan, dtype=float)
    has_radar = np.full(n, np.nan, dtype=float)
    has_optical = np.full(n, np.nan, dtype=float)
    has_lidar = np.full(n, np.nan, dtype=float)
    n_sensor_types = np.full(n, np.nan, dtype=float)

    if track_index is not None:
        for i, row in enumerate(conj.itertuples(index=False)):
            mode = str(row.mode)
            dec_t = float(row.decision_t_sec)
            snap_a = _lookup_causal_track_obs_sensors(track_index, mode, int(row.obj_a), dec_t)
            snap_b = _lookup_causal_track_obs_sensors(track_index, mode, int(row.obj_b), dec_t)

            if snap_a is not None or snap_b is not None:
                obs_vals = []
                sens_combined = ""
                if snap_a is not None:
                    if np.isfinite(snap_a[0]):
                        obs_vals.append(snap_a[0])
                    sens_combined += snap_a[1]
                if snap_b is not None:
                    if np.isfinite(snap_b[0]):
                        obs_vals.append(snap_b[0])
                    sens_combined += snap_b[1]

                if obs_vals:
                    n_obs_arr[i] = float(sum(obs_vals))

                r_flag = 1.0 if "R" in sens_combined else 0.0
                o_flag = 1.0 if "O" in sens_combined else 0.0
                l_flag = 1.0 if "L" in sens_combined else 0.0
                has_radar[i] = r_flag
                has_optical[i] = o_flag
                has_lidar[i] = l_flag
                n_sensor_types[i] = r_flag + o_flag + l_flag

    features = pd.DataFrame(
        {
            "miss_km_est": conj["miss_km_est"].to_numpy(dtype=float),
            "sigma_km": conj["sigma_km"].to_numpy(dtype=float),
            "rel_speed_kms": conj["rel_speed_kms"].to_numpy(dtype=float),
            "p_within_1km": conj["p_within_1km"].to_numpy(dtype=float),
            "n_obs": n_obs_arr,
            "has_radar": has_radar,
            "has_optical": has_optical,
            "has_lidar": has_lidar,
            "n_sensor_types": n_sensor_types,
        },
        index=conj.index,
    )

    assert set(features.columns).isdisjoint(FORBIDDEN_FEATURE_NAMES), (
        "Ground-truth leakage detected in feature matrix!"
    )
    return features[FEATURE_COLUMNS]


def match_conjunctions_to_events(
    conjunctions_df: pd.DataFrame,
    events_df: pd.DataFrame,
    tca_tol_s: float = DEFAULT_TCA_TOL_S,
    screen_radius_km: float = config.SCREEN_RADIUS_KM,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Match conjunction rows to `events.csv` ground-truth events WITHOUT inventing unmatched labels.

    Matching rule:
        Matches unordered pair `{min(obj_a, obj_b), max(obj_a, obj_b)}` against
        `events.csv` rows with `type in {"CONJUNCTION", "DECOY"}` and finite
        `true_miss_km`, choosing the closest event with `|tca_sec - event.t_sec| <= tca_tol_s`.

    Unmatched records:
        Receive `matched_event_id = None` and `y_real = np.nan`. They are NEVER given
        invented event IDs or synthetic ground-truth labels, and are excluded from
        labeled training/test splits while being reported explicitly.
    """
    conj = validate_conjunctions_df(conjunctions_df)
    events = validate_events_df(events_df)

    pair_events = events[
        events["type"].isin(["CONJUNCTION", "DECOY"]) & events["true_miss_km"].notna()
    ].copy()
    pair_events["pair_low"] = np.minimum(pair_events["obj_a"], pair_events["obj_b"])
    pair_events["pair_high"] = np.maximum(pair_events["obj_a"], pair_events["obj_b"])

    # Index events by unordered object pair for fast matching
    events_by_pair: Dict[Tuple[int, int], List[Tuple[object, float, float]]] = {}
    for row in pair_events.itertuples(index=False):
        key = (int(row.pair_low), int(row.pair_high))
        events_by_pair.setdefault(key, []).append(
            (_normalize_scalar_id(row.event_id), float(row.t_sec), float(row.true_miss_km))
        )

    matched_event_ids: List[Optional[object]] = []
    matched_true_miss: List[float] = []
    matched_y_real: List[float] = []
    unmatched_pairs: Dict[Tuple[int, int, float], int] = {}

    for row in conj.itertuples(index=False):
        a, b = int(row.obj_a), int(row.obj_b)
        pair_key = (a, b) if a <= b else (b, a)
        tca = float(row.tca_sec)

        candidates = events_by_pair.get(pair_key, [])
        best_match: Optional[Tuple[object, float, float]] = None
        best_dt = float("inf")
        for ev_id, ev_t, ev_miss in candidates:
            dt = abs(tca - ev_t)
            if dt <= tca_tol_s and dt < best_dt:
                best_dt = dt
                best_match = (ev_id, ev_t, ev_miss)

        if best_match is None:
            matched_event_ids.append(None)
            matched_true_miss.append(np.nan)
            matched_y_real.append(np.nan)
            u_key = (pair_key[0], pair_key[1], round(tca, 1))
            unmatched_pairs[u_key] = unmatched_pairs.get(u_key, 0) + 1
        else:
            ev_id, _, ev_miss = best_match
            matched_event_ids.append(ev_id)
            matched_true_miss.append(ev_miss)
            matched_y_real.append(1.0 if ev_miss < screen_radius_km else 0.0)

    matched = pd.DataFrame(
        {
            "matched_event_id": pd.Series(matched_event_ids, index=conj.index, dtype=object),
            "true_miss_km": pd.Series(matched_true_miss, index=conj.index, dtype=float),
            "y_real": pd.Series(matched_y_real, index=conj.index, dtype=float),
        },
        index=conj.index,
    )

    is_matched = matched["matched_event_id"].notna()
    matched_sub = matched.loc[is_matched]

    unique_event_labels = (
        matched_sub.groupby("matched_event_id")["y_real"].first()
        if not matched_sub.empty
        else pd.Series(dtype=float)
    )

    summary = {
        "tca_tolerance_s": float(tca_tol_s),
        "screen_radius_km": float(screen_radius_km),
        "n_total_conjunction_rows": int(len(conj)),
        "n_matched_rows": int(is_matched.sum()),
        "n_unmatched_rows": int((~is_matched).sum()),
        "n_matched_events": int(len(unique_event_labels)),
        "n_real_events": int((unique_event_labels == 1.0).sum()),
        "n_non_real_events": int((unique_event_labels == 0.0).sum()),
        "unmatched_encounters": [
            {"obj_a": k[0], "obj_b": k[1], "tca_sec": k[2], "n_rows": int(cnt)}
            for k, cnt in sorted(unmatched_pairs.items())
        ],
        "unmatched_handling_policy": (
            "Excluded from supervised training and TEST evaluation (no event_id or ground-truth "
            "label invented). Included during inference when generating LEARNED rows in alerts.csv "
            "using observable features only."
        ),
    }
    return matched, summary


def split_events_train_test(
    matched_df: pd.DataFrame,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = config.SEED,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Split matched rows 70/30 strictly by `matched_event_id` (stratified by REAL label).

    Raises:
        InsufficientDataError if there are too few unique events or fewer than 2 events
        in either class (REAL / NOT_REAL) to guarantee both classes in train and test.
    """
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}.")

    labeled = matched_df[matched_df["matched_event_id"].notna()].copy()
    if labeled.empty:
        raise InsufficientDataError(
            "No conjunction rows matched any ground-truth event in events.csv; "
            "cannot perform event-level train/test split."
        )

    # Verify every matched event has a single consistent ground-truth label
    event_labels = labeled.groupby("matched_event_id")["y_real"].agg(["first", "nunique"])
    if (event_labels["nunique"] > 1).any():
        raise ValueError("Inconsistent y_real labels detected within the same matched_event_id.")

    pos_events = sorted(
        [_normalize_scalar_id(eid) for eid in event_labels[event_labels["first"] == 1.0].index],
        key=lambda x: str(x),
    )
    neg_events = sorted(
        [_normalize_scalar_id(eid) for eid in event_labels[event_labels["first"] == 0.0].index],
        key=lambda x: str(x),
    )

    if len(pos_events) < 2 or len(neg_events) < 2:
        raise InsufficientDataError(
            f"Need at least 2 REAL events and 2 non-REAL events for a stratified event-level "
            f"70/30 train/test split; found {len(pos_events)} REAL and {len(neg_events)} non-REAL."
        )

    rng = np.random.default_rng(int(seed))
    pos_perm = list(rng.permutation(len(pos_events)))
    neg_perm = list(rng.permutation(len(neg_events)))

    n_pos_test = max(1, min(len(pos_events) - 1, int(round(len(pos_events) * test_fraction))))
    n_neg_test = max(1, min(len(neg_events) - 1, int(round(len(neg_events) * test_fraction))))

    test_event_ids = sorted(
        [pos_events[i] for i in pos_perm[:n_pos_test]]
        + [neg_events[i] for i in neg_perm[:n_neg_test]],
        key=lambda x: str(x),
    )
    train_event_ids = sorted(
        [pos_events[i] for i in pos_perm[n_pos_test:]]
        + [neg_events[i] for i in neg_perm[n_neg_test:]],
        key=lambda x: str(x),
    )

    train_set = set(train_event_ids)
    test_set = set(test_event_ids)
    assert train_set.isdisjoint(test_set), "Event leakage between train and test splits!"

    train_idx = labeled.index[labeled["matched_event_id"].isin(train_set)].to_numpy()
    test_idx = labeled.index[labeled["matched_event_id"].isin(test_set)].to_numpy()

    split_summary = {
        "seed": int(seed),
        "target_test_fraction": float(test_fraction),
        "actual_test_event_fraction": round(
            len(test_event_ids) / float(len(train_event_ids) + len(test_event_ids)), 4
        ),
        "n_train_events": int(len(train_event_ids)),
        "n_test_events": int(len(test_event_ids)),
        "n_train_real_events": int(len(pos_events) - n_pos_test),
        "n_test_real_events": int(n_pos_test),
        "n_train_non_real_events": int(len(neg_events) - n_neg_test),
        "n_test_non_real_events": int(n_neg_test),
        "n_train_rows": int(len(train_idx)),
        "n_test_rows": int(len(test_idx)),
        "train_event_ids": train_event_ids,
        "test_event_ids": test_event_ids,
        "event_overlap_count": int(len(train_set.intersection(test_set))),
    }
    return train_idx, test_idx, split_summary


def _make_candidate_pipelines(seed: int = config.SEED) -> Dict[str, Pipeline]:
    """Create the two required scikit-learn candidate pipelines (fixed SEED=42)."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        random_state=int(seed),
                        max_iter=1000,
                    ),
                ),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    GradientBoostingClassifier(
                        random_state=int(seed),
                        n_estimators=100,
                        learning_rate=0.05,
                        max_depth=3,
                    ),
                ),
            ]
        ),
    }


def _select_model_on_train_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    seed: int = config.SEED,
    threshold: float = DEFAULT_ESCALATE_THRESHOLD,
) -> Tuple[str, Dict[str, Dict[str, object]]]:
    """Select between LogisticRegression and GradientBoosting using TRAIN-only group CV.

    Never touches TEST rows or TEST labels.
    """
    unique_groups = np.unique(groups_train.astype(str))
    n_splits = min(5, len(unique_groups))

    cv_scores: Dict[str, Dict[str, object]] = {}
    gkf = GroupKFold(n_splits=n_splits)

    for model_name in ("LogisticRegression", "GradientBoosting"):
        oof_probs = np.full(len(y_train), np.nan, dtype=float)
        valid_folds = 0
        for tr_pos, val_pos in gkf.split(X_train, y_train, groups=groups_train.astype(str)):
            # Skip fold if training portion contains only one class
            if len(np.unique(y_train[tr_pos])) < 2:
                continue
            pipe = _make_candidate_pipelines(seed=seed)[model_name]
            pipe.fit(X_train.iloc[tr_pos], y_train[tr_pos])
            oof_probs[val_pos] = pipe.predict_proba(X_train.iloc[val_pos])[:, 1]
            valid_folds += 1

        scored_mask = np.isfinite(oof_probs)
        if valid_folds > 0 and scored_mask.any():
            preds = (oof_probs[scored_mask] >= threshold).astype(int)
            yt = y_train[scored_mask].astype(int)
            prec = float(precision_score(yt, preds, zero_division=0))
            rec = float(recall_score(yt, preds, zero_division=0))
            f1 = float(f1_score(yt, preds, zero_division=0))
            fp = int(((preds == 1) & (yt == 0)).sum())
        else:
            prec, rec, f1, fp = 0.0, 0.0, 0.0, 0

        cv_scores[model_name] = {
            "cv_folds_scored": int(valid_folds),
            "cv_precision": round(prec, 4),
            "cv_recall": round(rec, 4),
            "cv_f1": round(f1, 4),
            "cv_false_alerts": int(fp),
        }

    # Pick higher TRAIN-CV F1, then fewer CV false alerts, tie-breaking toward simpler LogisticRegression
    lr_key = (
        cv_scores["LogisticRegression"]["cv_f1"],
        -cv_scores["LogisticRegression"]["cv_false_alerts"],
        1,
    )
    gb_key = (
        cv_scores["GradientBoosting"]["cv_f1"],
        -cv_scores["GradientBoosting"]["cv_false_alerts"],
        0,
    )
    selected_name = "LogisticRegression" if lr_key >= gb_key else "GradientBoosting"
    return selected_name, cv_scores


def _compute_row_and_encounter_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    modes: np.ndarray,
    event_ids: np.ndarray,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Compute row-level and encounter-level precision, recall, F1, and false alerts."""
    yt = y_true.astype(int)
    yp = y_pred.astype(int)

    tp = int(((yp == 1) & (yt == 1)).sum())
    fp = int(((yp == 1) & (yt == 0)).sum())
    fn = int(((yp == 0) & (yt == 1)).sum())

    row_metrics = {
        "n_test_rows": int(len(yt)),
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "true_alerts": tp,
        "false_alerts": fp,
        "missed_real": fn,
    }

    # Encounter-level aggregation per (mode, matched_event_id) — consistent with C1 scoring
    enc_df = pd.DataFrame(
        {
            "mode": modes,
            "event_id": event_ids.astype(str),
            "y_true": yt,
            "y_pred": yp,
        }
    )
    grouped = enc_df.groupby(["mode", "event_id"], as_index=False).agg(
        y_true=("y_true", "max"),
        y_pred=("y_pred", "max"),
    )
    g_yt = grouped["y_true"].to_numpy(dtype=int)
    g_yp = grouped["y_pred"].to_numpy(dtype=int)
    e_tp = int(((g_yp == 1) & (g_yt == 1)).sum())
    e_fp = int(((g_yp == 1) & (g_yt == 0)).sum())
    e_fn = int(((g_yp == 0) & (g_yt == 1)).sum())

    enc_metrics = {
        "n_test_encounters": int(len(g_yt)),
        "precision": round(float(precision_score(g_yt, g_yp, zero_division=0)), 4),
        "recall": round(float(recall_score(g_yt, g_yp, zero_division=0)), 4),
        "f1": round(float(f1_score(g_yt, g_yp, zero_division=0)), 4),
        "true_alerts": e_tp,
        "false_alerts": e_fp,
        "missed_real": e_fn,
    }
    return row_metrics, enc_metrics


def _assign_encounter_groups_for_alerts(
    conj_df: pd.DataFrame, tca_tol_s: float = DEFAULT_TCA_TOL_S
) -> pd.Series:
    """Group conjunction rows by `(mode, unordered_pair, tca_cluster)` for C1-consistent lead times."""
    pair_low = np.minimum(conj_df["obj_a"].to_numpy(), conj_df["obj_b"].to_numpy())
    pair_high = np.maximum(conj_df["obj_a"].to_numpy(), conj_df["obj_b"].to_numpy())

    work = pd.DataFrame(
        {
            "orig_idx": conj_df.index,
            "mode": conj_df["mode"].to_numpy(),
            "pair_low": pair_low,
            "pair_high": pair_high,
            "tca_sec": conj_df["tca_sec"].to_numpy(dtype=float),
        }
    ).sort_values(["mode", "pair_low", "pair_high", "tca_sec", "orig_idx"])

    group_ids = np.empty(len(work), dtype=int)
    current_group = -1
    prev_key: Optional[Tuple[str, int, int]] = None
    prev_tca = -np.inf

    for pos, row in enumerate(work.itertuples(index=False)):
        key = (row.mode, int(row.pair_low), int(row.pair_high))
        if key != prev_key or abs(float(row.tca_sec) - prev_tca) > tca_tol_s:
            current_group += 1
        group_ids[pos] = current_group
        prev_key = key
        prev_tca = float(row.tca_sec)

    work["encounter_group"] = group_ids
    return work.set_index("orig_idx")["encounter_group"].reindex(conj_df.index)


def generate_learned_alerts(
    conjunctions_df: pd.DataFrame,
    model_pipeline: Pipeline,
    tracks_df: Optional[pd.DataFrame] = None,
    baseline_rule_km: float = config.BASELINE_RULE_KM,
    escalate_threshold: float = DEFAULT_ESCALATE_THRESHOLD,
    watch_threshold: float = DEFAULT_WATCH_THRESHOLD,
    start_alert_id: int = 0,
) -> pd.DataFrame:
    """Generate `method='LEARNED'` alert rows using observable features ONLY.

    Follows the exact same Section 9 DATA CONTRACT schema and C1 status conventions:
        - prob >= escalate_threshold -> ESCALATE
        - watch_threshold <= prob < escalate_threshold -> WATCH
        - prob < watch_threshold and miss_km_est < baseline_rule_km -> DOWNGRADED
        - otherwise -> CLEAR
    """
    conj = validate_conjunctions_df(conjunctions_df)
    X_all = build_feature_matrix(conj, tracks_df=tracks_df)
    probs = np.clip(model_pipeline.predict_proba(X_all)[:, 1], 0.0, 1.0)

    miss_vals = conj["miss_km_est"].to_numpy(dtype=float)
    within_baseline = np.isfinite(miss_vals) & (miss_vals < baseline_rule_km)

    statuses = np.full(len(conj), "CLEAR", dtype=object)
    statuses[within_baseline & (probs < watch_threshold)] = "DOWNGRADED"
    statuses[(probs >= watch_threshold) & (probs < escalate_threshold)] = "WATCH"
    statuses[probs >= escalate_threshold] = "ESCALATE"

    enc_groups = _assign_encounter_groups_for_alerts(conj)

    learned = pd.DataFrame(
        {
            "conj_id": conj["conj_id"].to_numpy(),
            "method": "LEARNED",
            "status": statuses,
            "risk_score": np.round(probs, 6),
            "_encounter_group": enc_groups.to_numpy(),
            "_decision_t_sec": conj["decision_t_sec"].to_numpy(dtype=float),
            "_tca_sec": conj["tca_sec"].to_numpy(dtype=float),
        }
    )

    esc_mask = learned["status"] == "ESCALATE"
    first_flag_map = (
        learned.loc[esc_mask]
        .groupby("_encounter_group")["_decision_t_sec"]
        .min()
    )

    learned["first_flag_sec"] = np.nan
    learned["lead_time_min"] = np.nan

    if not first_flag_map.empty:
        matched_ff = np.array(
            [first_flag_map.loc[g] for g in learned.loc[esc_mask, "_encounter_group"]],
            dtype=float,
        )
        matched_tca = learned.loc[esc_mask, "_tca_sec"].to_numpy(dtype=float)
        lead_min = np.maximum(0.0, (matched_tca - matched_ff) / 60.0)
        learned.loc[esc_mask, "first_flag_sec"] = np.round(matched_ff, 2)
        learned.loc[esc_mask, "lead_time_min"] = np.round(lead_min, 2)

    try:
        learned = learned.sort_values("conj_id").reset_index(drop=True)
    except TypeError:
        learned = (
            learned.assign(_sort_k=learned["conj_id"].astype(str))
            .sort_values("_sort_k")
            .drop(columns=["_sort_k"])
            .reset_index(drop=True)
        )

    learned.insert(
        0,
        "alert_id",
        np.arange(int(start_alert_id), int(start_alert_id) + len(learned), dtype=int),
    )
    return learned[ALERTS_OUTPUT_COLS]


def merge_learned_into_alerts(
    existing_alerts_df: pd.DataFrame,
    learned_alerts_df: pd.DataFrame,
) -> pd.DataFrame:
    """Append LEARNED rows while preserving all existing C1 (BASELINE_5KM & PROB_RULE) rows & IDs."""
    missing = [c for c in ALERTS_OUTPUT_COLS if c not in existing_alerts_df.columns]
    if missing:
        raise ValueError(f"existing alerts.csv is missing DATA CONTRACT columns: {missing}")

    # Preserve all non-LEARNED rows identically (idempotent if C5 is re-run)
    preserved = existing_alerts_df[existing_alerts_df["method"] != "LEARNED"].copy()
    next_id = int(preserved["alert_id"].max()) + 1 if not preserved.empty else 0

    learned = learned_alerts_df.copy()
    learned["alert_id"] = np.arange(next_id, next_id + len(learned), dtype=int)

    combined = pd.concat([preserved[ALERTS_OUTPUT_COLS], learned[ALERTS_OUTPUT_COLS]], ignore_index=True)
    return combined[ALERTS_OUTPUT_COLS]


def train_and_evaluate_triage(
    conjunctions_df: pd.DataFrame,
    events_df: pd.DataFrame,
    tracks_df: Optional[pd.DataFrame] = None,
    tca_tol_s: float = DEFAULT_TCA_TOL_S,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    escalate_threshold: float = DEFAULT_ESCALATE_THRESHOLD,
    watch_threshold: float = DEFAULT_WATCH_THRESHOLD,
    baseline_rule_km: float = config.BASELINE_RULE_KM,
    seed: int = config.SEED,
    is_temp_sample_data: bool = False,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Train LogisticRegression & GradientBoosting on event-split TRAIN, evaluate on TEST only.

    Returns:
        `(model_bundle, evaluation_report)`
    """
    conj = validate_conjunctions_df(conjunctions_df)
    X_all = build_feature_matrix(conj, tracks_df=tracks_df)
    matched, matching_summary = match_conjunctions_to_events(
        conj, events_df, tca_tol_s=tca_tol_s, screen_radius_km=config.SCREEN_RADIUS_KM
    )

    train_idx, test_idx, split_summary = split_events_train_test(
        matched, test_fraction=test_fraction, seed=seed
    )

    X_train = X_all.loc[train_idx]
    y_train = matched.loc[train_idx, "y_real"].to_numpy(dtype=int)
    groups_train = matched.loc[train_idx, "matched_event_id"].to_numpy()

    X_test = X_all.loc[test_idx]
    y_test = matched.loc[test_idx, "y_real"].to_numpy(dtype=int)
    modes_test = conj.loc[test_idx, "mode"].to_numpy(dtype=str)
    events_test = matched.loc[test_idx, "matched_event_id"].to_numpy()

    # Step 1: Select between LogisticRegression and GradientBoosting using TRAIN-only CV
    selected_name, train_cv_scores = _select_model_on_train_cv(
        X_train, y_train, groups_train, seed=seed, threshold=escalate_threshold
    )

    # Step 2: Fit both candidate pipelines on full TRAIN split (never seeing TEST)
    pipelines = _make_candidate_pipelines(seed=seed)
    for pipe in pipelines.values():
        pipe.fit(X_train, y_train)

    # Step 3: Evaluate ALL 4 methods strictly on the untouched TEST split
    row_comparison: Dict[str, Dict[str, object]] = {}
    enc_comparison: Dict[str, Dict[str, object]] = {}

    for model_name, pipe in pipelines.items():
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= escalate_threshold).astype(int)
        rm, em = _compute_row_and_encounter_metrics(y_test, test_preds, modes_test, events_test)
        row_comparison[model_name] = rm
        enc_comparison[model_name] = em

    # PROB_RULE on exact same TEST split
    p_test = conj.loc[test_idx, "p_within_1km"].to_numpy(dtype=float)
    prob_rule_preds = (np.isfinite(p_test) & (p_test >= escalate_threshold)).astype(int)
    row_comparison["PROB_RULE"], enc_comparison["PROB_RULE"] = _compute_row_and_encounter_metrics(
        y_test, prob_rule_preds, modes_test, events_test
    )

    # BASELINE_5KM on exact same TEST split
    miss_test = conj.loc[test_idx, "miss_km_est"].to_numpy(dtype=float)
    base_rule_preds = (np.isfinite(miss_test) & (miss_test < baseline_rule_km)).astype(int)
    row_comparison["BASELINE_5KM"], enc_comparison["BASELINE_5KM"] = (
        _compute_row_and_encounter_metrics(y_test, base_rule_preds, modes_test, events_test)
    )

    # Step 4: Honest comparison — does selected learned model strictly beat PROB_RULE on TEST?
    sel_row = row_comparison[selected_name]
    pr_row = row_comparison["PROB_RULE"]
    sel_enc = enc_comparison[selected_name]
    pr_enc = enc_comparison["PROB_RULE"]

    # Require strict improvement on encounter-level or row-level without hurting false alerts or recall
    better_enc = (
        (sel_enc["false_alerts"] < pr_enc["false_alerts"] and sel_enc["recall"] >= pr_enc["recall"])
        or (sel_enc["recall"] > pr_enc["recall"] and sel_enc["false_alerts"] <= pr_enc["false_alerts"])
    )
    better_row_no_enc_regression = (
        sel_enc["false_alerts"] <= pr_enc["false_alerts"]
        and sel_enc["recall"] >= pr_enc["recall"]
        and (
            (sel_row["false_alerts"] < pr_row["false_alerts"] and sel_row["recall"] >= pr_row["recall"])
            or (sel_row["recall"] > pr_row["recall"] and sel_row["false_alerts"] <= pr_row["false_alerts"])
        )
    )
    learned_beats_prob_rule = bool(better_enc or better_row_no_enc_regression)

    if learned_beats_prob_rule:
        recommended_default = "LEARNED"
        rationale = (
            f"{selected_name} (selected via TRAIN-only group CV) outperformed PROB_RULE on the "
            f"held-out TEST split (row precision={sel_row['precision']} vs {pr_row['precision']}, "
            f"recall={sel_row['recall']} vs {pr_row['recall']}, false_alerts={sel_row['false_alerts']} "
            f"vs {pr_row['false_alerts']}; encounter recall={sel_enc['recall']} vs {pr_enc['recall']}, "
            f"false_alerts={sel_enc['false_alerts']} vs {pr_enc['false_alerts']}). "
            + (
                "NOTE: Evaluated on temporary sample data only — re-verify on Role A/B final data "
                "before changing production defaults; keep PROB_RULE as safety fallback."
                if is_temp_sample_data
                else "Keep PROB_RULE available as a deterministic fallback."
            )
        )
    else:
        recommended_default = "PROB_RULE"
        rationale = (
            f"{selected_name} (selected via TRAIN-only group CV) did NOT strictly outperform "
            f"PROB_RULE on the held-out TEST split (row precision={sel_row['precision']} vs "
            f"{pr_row['precision']}, recall={sel_row['recall']} vs {pr_row['recall']}, "
            f"false_alerts={sel_row['false_alerts']} vs {pr_row['false_alerts']}; "
            f"encounter recall={sel_enc['recall']} vs {pr_enc['recall']}, "
            f"false_alerts={sel_enc['false_alerts']} vs {pr_enc['false_alerts']}). "
            "Keeping PROB_RULE as the default alerting method."
        )

    model_bundle = {
        "selected_model_name": selected_name,
        "selected_pipeline": pipelines[selected_name],
        "all_pipelines": pipelines,
        "feature_columns": list(FEATURE_COLUMNS),
        "escalate_threshold": float(escalate_threshold),
        "watch_threshold": float(watch_threshold),
        "baseline_rule_km": float(baseline_rule_km),
        "seed": int(seed),
        "recommended_default_method": recommended_default,
        "is_temp_sample_data": bool(is_temp_sample_data),
    }

    eval_report = {
        "is_temp_sample_data": bool(is_temp_sample_data),
        "provenance_notice": (
            "TEMPORARY DEVELOPMENT SAMPLE DATA ONLY - NOT REAL EVALUATION RESULTS"
            if is_temp_sample_data
            else "PIPELINE DATA (data/out/)"
        ),
        "modes_included": sorted(conj["mode"].unique().tolist()),
        "feature_columns": list(FEATURE_COLUMNS),
        "event_matching_summary": matching_summary,
        "split_summary": split_summary,
        "train_cv_selection": train_cv_scores,
        "selected_learned_model": selected_name,
        "test_comparison_row_level": row_comparison,
        "test_comparison_encounter_level": enc_comparison,
        "learned_beats_prob_rule": learned_beats_prob_rule,
        "recommended_default_method": recommended_default,
        "selection_rationale": rationale,
    }
    return model_bundle, eval_report


def run_sanity_checks(
    combined_alerts_df: pd.DataFrame,
    existing_c1_alerts_df: pd.DataFrame,
    conjunctions_df: pd.DataFrame,
    eval_report: Dict[str, object],
) -> List[str]:
    """Run 3+ core sanity checks on Task C5 outputs (Section 0 / Section 13 / CHECKS)."""
    checks: List[str] = []

    # Check 1: Zero event overlap between train and test splits & zero forbidden features
    assert eval_report["split_summary"]["event_overlap_count"] == 0, (
        "Data leakage: train and test splits share an event_id!"
    )
    assert set(eval_report["feature_columns"]).isdisjoint(FORBIDDEN_FEATURE_NAMES), (
        "Ground-truth column detected in model features!"
    )
    checks.append(
        f"[PASS] Leakage & event-split check: 0 overlapping events across "
        f"{eval_report['split_summary']['n_train_events']} train / "
        f"{eval_report['split_summary']['n_test_events']} test events, and 0 ground-truth features."
    )

    # Check 2: Exact DATA CONTRACT schema & all existing C1 rows preserved intact
    assert list(combined_alerts_df.columns) == ALERTS_OUTPUT_COLS, (
        f"alerts.csv column mismatch: expected {ALERTS_OUTPUT_COLS}, got {list(combined_alerts_df.columns)}"
    )
    assert combined_alerts_df["alert_id"].is_unique, "alert_id must be unique in alerts.csv."
    c1_preserved = existing_c1_alerts_df[existing_c1_alerts_df["method"] != "LEARNED"]
    out_c1 = combined_alerts_df[combined_alerts_df["method"] != "LEARNED"]
    assert len(out_c1) == len(c1_preserved), (
        f"Existing C1 rows altered: expected {len(c1_preserved)}, got {len(out_c1)}."
    )
    out_learned = combined_alerts_df[combined_alerts_df["method"] == "LEARNED"]
    assert len(out_learned) == len(conjunctions_df), (
        f"LEARNED row count mismatch: expected {len(conjunctions_df)}, got {len(out_learned)}."
    )
    checks.append(
        f"[PASS] Alerts contract & preservation check: {len(out_c1)} C1 rows preserved intact + "
        f"{len(out_learned)} LEARNED rows appended (total {len(combined_alerts_df)})."
    )

    # Check 3: LEARNED status validity, risk_score bounds, and timing consistency
    assert set(out_learned["status"].unique()).issubset(
        {"ESCALATE", "WATCH", "DOWNGRADED", "CLEAR"}
    ), f"Unexpected LEARNED statuses: {out_learned['status'].unique()}"
    assert (
        out_learned["risk_score"].notna().all()
        and ((out_learned["risk_score"] >= 0.0) & (out_learned["risk_score"] <= 1.0)).all()
    ), "LEARNED risk_score must be in [0.0, 1.0]."
    esc = out_learned[out_learned["status"] == "ESCALATE"]
    if not esc.empty:
        assert esc["first_flag_sec"].notna().all() and (esc["lead_time_min"] >= 0.0).all(), (
            "LEARNED ESCALATE rows must have valid first_flag_sec and lead_time_min >= 0."
        )
    checks.append(
        f"[PASS] LEARNED prediction check: {len(esc)} ESCALATE rows with valid risk_score in [0, 1] and lead_time_min >= 0."
    )

    return checks


def resolve_source_dir(requested_dir: Optional[Path]) -> Tuple[Path, bool]:
    """Resolve directory containing Role A/B files (`conjunctions.csv`, `events.csv`, `tracks.parquet`)."""
    if requested_dir is not None:
        in_dir = Path(requested_dir)
        is_sample = in_dir.resolve() == config.SAMPLE_DIR.resolve()
        return in_dir, is_sample

    if (config.OUT_DIR / "conjunctions.csv").exists() and (config.OUT_DIR / "events.csv").exists():
        return config.OUT_DIR, False

    if (config.SAMPLE_DIR / "conjunctions.csv").exists() and (config.SAMPLE_DIR / "events.csv").exists():
        return config.SAMPLE_DIR, True

    raise FileNotFoundError(
        f"Could not find conjunctions.csv and events.csv in {config.OUT_DIR} or {config.SAMPLE_DIR}. "
        "Run `python -m intel.sample_data` for temporary dev sample data, or wait for Roles A & B."
    )


def run_c5_pipeline(
    input_dir: Optional[Path] = None,
    output_dir: Path = config.OUT_DIR,
    alerts_path: Optional[Path] = None,
    tca_tol_s: float = DEFAULT_TCA_TOL_S,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    escalate_threshold: float = DEFAULT_ESCALATE_THRESHOLD,
    watch_threshold: float = DEFAULT_WATCH_THRESHOLD,
    seed: int = config.SEED,
) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, Path], bool]:
    """Run Task C5 end-to-end: train/evaluate models, save joblib + JSON, update alerts.csv."""
    out_dir = Path(output_dir)
    src_dir, is_temp_sample = resolve_source_dir(input_dir)

    conj_path = src_dir / "conjunctions.csv"
    events_path = src_dir / "events.csv"
    tracks_path = src_dir / "tracks.parquet"

    if not conj_path.exists():
        raise FileNotFoundError(f"Required input file not found: {conj_path}")
    if not events_path.exists():
        raise FileNotFoundError(f"Required input file not found: {events_path}")

    resolved_alerts_path = Path(alerts_path) if alerts_path is not None else (out_dir / "alerts.csv")
    if not resolved_alerts_path.exists():
        raise FileNotFoundError(
            f"Existing alerts.csv not found at {resolved_alerts_path}. "
            "Run Task C1 (`python -m intel.alerts`) first."
        )

    conj_df = pd.read_csv(conj_path)
    events_df = pd.read_csv(events_path)
    tracks_df = pd.read_parquet(tracks_path) if tracks_path.exists() else None
    existing_alerts_df = pd.read_csv(resolved_alerts_path)

    model_bundle, eval_report = train_and_evaluate_triage(
        conjunctions_df=conj_df,
        events_df=events_df,
        tracks_df=tracks_df,
        tca_tol_s=tca_tol_s,
        test_fraction=test_fraction,
        escalate_threshold=escalate_threshold,
        watch_threshold=watch_threshold,
        seed=seed,
        is_temp_sample_data=is_temp_sample,
    )

    learned_df = generate_learned_alerts(
        conjunctions_df=conj_df,
        model_pipeline=model_bundle["selected_pipeline"],
        tracks_df=tracks_df,
        escalate_threshold=escalate_threshold,
        watch_threshold=watch_threshold,
    )

    combined_alerts_df = merge_learned_into_alerts(existing_alerts_df, learned_df)
    run_sanity_checks(combined_alerts_df, existing_alerts_df, conj_df, eval_report)

    out_dir.mkdir(parents=True, exist_ok=True)
    alerts_out_path = out_dir / "alerts.csv"
    model_out_path = out_dir / "triage_model.joblib"
    eval_out_path = out_dir / "triage_evaluation.json"

    combined_alerts_df.to_csv(alerts_out_path, index=False)
    joblib.dump(model_bundle, model_out_path)
    eval_out_path.write_text(
        json.dumps(eval_report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    written_paths = {
        "alerts_csv": alerts_out_path,
        "model_joblib": model_out_path,
        "evaluation_json": eval_out_path,
    }
    return combined_alerts_df, eval_report, written_paths, is_temp_sample


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task C5: Train & evaluate learned triage model and append LEARNED rows to alerts.csv."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory with conjunctions.csv, events.csv, tracks.parquet (defaults to data/out/ else data/sample/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUT_DIR,
        help=f"Output directory for alerts.csv, triage_model.joblib, triage_evaluation.json (default: {config.OUT_DIR}).",
    )
    parser.add_argument(
        "--alerts-path",
        type=Path,
        default=None,
        help="Optional path to existing C1 alerts.csv (defaults to <output-dir>/alerts.csv).",
    )
    parser.add_argument(
        "--tca-tol-s",
        type=float,
        default=DEFAULT_TCA_TOL_S,
        help=f"TCA tolerance in seconds when matching conjunctions to events.csv (default: {DEFAULT_TCA_TOL_S}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help=f"Random seed for event split and models (default: {config.SEED}).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    combined_alerts, eval_report, paths, is_temp_sample = run_c5_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        alerts_path=args.alerts_path,
        tca_tol_s=args.tca_tol_s,
        seed=args.seed,
    )

    if is_temp_sample:
        print("=" * 78)
        print("NOTICE: Running on TEMPORARY SAMPLE DATA (data/sample/) for development.")
        print("All model metrics below are for code verification ONLY — NOT real results.")
        print("=" * 78)

    em = eval_report["event_matching_summary"]
    sp = eval_report["split_summary"]
    print(f"Modes included: {eval_report['modes_included']}")
    print(
        f"Event matching (tca_tol={em['tca_tolerance_s']} s): "
        f"{em['n_matched_rows']}/{em['n_total_conjunction_rows']} rows matched "
        f"({em['n_matched_events']} events: {em['n_real_events']} REAL, {em['n_non_real_events']} non-REAL); "
        f"{em['n_unmatched_rows']} unmatched rows excluded from train/test (no labels invented)."
    )
    print(
        f"Event-level 70/30 split (SEED={sp['seed']}): "
        f"TRAIN={sp['n_train_events']} events ({sp['n_train_rows']} rows), "
        f"TEST={sp['n_test_events']} events ({sp['n_test_rows']} rows), "
        f"event_overlap={sp['event_overlap_count']}"
    )

    print("\nTRAIN-only group CV model selection:")
    for name, s in eval_report["train_cv_selection"].items():
        print(
            f"  {name:<20} | cv_f1={s['cv_f1']:.4f} | cv_prec={s['cv_precision']:.4f} | "
            f"cv_rec={s['cv_recall']:.4f} | cv_false_alerts={s['cv_false_alerts']}"
        )
    print(f"Selected learned model (from TRAIN CV): {eval_report['selected_learned_model']}")

    print("\nTEST-split comparison (ROW-LEVEL across all modes):")
    row_tbl = pd.DataFrame.from_dict(eval_report["test_comparison_row_level"], orient="index")
    print(row_tbl.to_string())

    print("\nTEST-split comparison (ENCOUNTER-LEVEL per mode x event):")
    enc_tbl = pd.DataFrame.from_dict(eval_report["test_comparison_encounter_level"], orient="index")
    print(enc_tbl.to_string())

    print(f"\nRecommended default method: {eval_report['recommended_default_method']}")
    print(f"Rationale: {eval_report['selection_rationale']}")

    print("\nSaved files:")
    for label, p in paths.items():
        print(f"  - {label}: {p}")

    # Run and display sanity checks
    src_dir, _ = resolve_source_dir(args.input_dir)
    conj_df = pd.read_csv(src_dir / "conjunctions.csv")
    c1_only = combined_alerts[combined_alerts["method"] != "LEARNED"]
    print("\nSanity checks:")
    for msg in run_sanity_checks(combined_alerts, c1_only, conj_df, eval_report):
        print(" ", msg)


if __name__ == "__main__":
    main()
