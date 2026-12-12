"""Role C (Muskan) - Task C2: Manoeuvre anomaly detection.

Reads:
    - tracks.parquet (from Role B, or temporary sample in data/sample/)
    - catalogue_pred.parquet (from Role A, or temporary sample in data/sample/)
    - events.csv (from Role A, ONLY for truth-based scoring — NEVER for detection)

Writes:
    - data/out/anomalies.csv with exact Section 9 DATA CONTRACT columns:
      anomaly_id, object_id, t_detect_sec, score, kind, method

Detection logic (Step 1 — primary rule-based detector, `RULE_3SIGMA`):
    1. Compute the 3D position gap between the fused track (`FUSED_LIDAR`, falling
       back to `FUSED_NO_LIDAR`) and `catalogue_pred.parquet` at each timestamp.
    2. Normalize the gap by the combined position uncertainty:
       `sigma_ref_km = sqrt(sigma_fused_km^2 + sigma_cat_km^2)`, where `sigma_cat_km`
       is taken from `CAT_ONLY` tracks if present, otherwise from `config.CATALOGUE_ERROR`.
    3. Flag an object as manoeuvring when its standardized deviation exceeds
       `sigma_threshold` (~3.0 sigma) WITH positive gap growth over at least
       `consecutive_steps` consecutive timestamps.
    4. Record `t_detect_sec` causally as the first timestamp where the streak
       reaches `consecutive_steps`.

Optional Step 2 (`ISOLATION_FOREST`, off by default, enable via `--include-iforest`):
    Small scikit-learn `IsolationForest` (seeded with `config.SEED = 42`) operating on
    per-object trajectory gap features (peak/mean z-score, growth rate, n_obs).

Usage:
    python -m intel.anomaly
    python -m intel.anomaly --input-dir data/sample --output-dir data/out
    python -m intel.anomaly --sigma-threshold 3.0 --consecutive-steps 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# Ensure repository root is importable when run as a script or module.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402

# Exact Section 9 DATA CONTRACT column definitions
TRACKS_REQUIRED_COLS = [
    "mode",
    "t_sec",
    "object_id",
    "x_km",
    "y_km",
    "z_km",
    "vx_kms",
    "vy_kms",
    "vz_kms",
    "sigma_km",
    "n_obs",
    "sensors",
]

CATALOGUE_REQUIRED_COLS = [
    "t_sec",
    "object_id",
    "x_km",
    "y_km",
    "z_km",
    "vx_kms",
    "vy_kms",
    "vz_kms",
]

EVENTS_REQUIRED_COLS = [
    "event_id",
    "type",
    "obj_a",
    "obj_b",
    "t_sec",
    "true_miss_km",
    "delta_v_ms",
]

ANOMALIES_OUTPUT_COLS = [
    "anomaly_id",
    "object_id",
    "t_detect_sec",
    "score",
    "kind",
    "method",
]

VALID_METHODS = {"RULE_3SIGMA", "ISOLATION_FOREST"}
VALID_KINDS = {"MANOEUVRE"}
PREFERRED_FUSED_MODES = ("FUSED_LIDAR", "FUSED_NO_LIDAR")

# Default rule-based detector parameters (Task C2: ~3 sigma for several consecutive steps)
DEFAULT_SIGMA_THRESHOLD = 3.0
DEFAULT_CONSECUTIVE_STEPS = 5
DEFAULT_GROWTH_WINDOW = 3
DEFAULT_MIN_GROWTH_RATE_KMS = 0.0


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


def validate_tracks_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that `tracks.parquet` conforms to the Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("tracks.parquet is empty; cannot detect anomalies.")

    missing = [c for c in TRACKS_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"tracks.parquet is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()

    # Validate mode before converting to string so NaN never turns into "nan"
    if out["mode"].isna().any():
        raise ValueError("tracks.parquet contains missing/NaN values in column 'mode'.")
    if not all(isinstance(v, str) for v in out["mode"].tolist()):
        out["mode"] = out["mode"].astype(str)
    if (out["mode"].str.strip() == "").any():
        raise ValueError("tracks.parquet contains blank/whitespace values in column 'mode'.")

    numeric_cols = [
        "t_sec",
        "object_id",
        "x_km",
        "y_km",
        "z_km",
        "vx_kms",
        "vy_kms",
        "vz_kms",
        "sigma_km",
        "n_obs",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any() or not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"tracks.parquet contains missing or non-finite values in column '{col}'."
            )

    if (out["sigma_km"] <= 0.0).any():
        raise ValueError("tracks.parquet contains non-positive sigma_km values.")

    if (out["n_obs"] < 0).any():
        raise ValueError("tracks.parquet contains negative n_obs values.")

    out["object_id"] = out["object_id"].astype(int)
    out["n_obs"] = out["n_obs"].astype(int)
    out["t_sec"] = out["t_sec"].astype(float)
    return out


def validate_catalogue_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that `catalogue_pred.parquet` conforms to the Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("catalogue_pred.parquet is empty; cannot detect anomalies.")

    missing = [c for c in CATALOGUE_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"catalogue_pred.parquet is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()
    for col in CATALOGUE_REQUIRED_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any() or not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"catalogue_pred.parquet contains missing or non-finite values in column '{col}'."
            )

    out["object_id"] = out["object_id"].astype(int)
    out["t_sec"] = out["t_sec"].astype(float)
    return out


def validate_events_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that `events.csv` conforms to the Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("events.csv is empty; cannot score anomalies against ground truth.")

    missing = [c for c in EVENTS_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"events.csv is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()
    if out["event_id"].isna().any():
        raise ValueError("events.csv contains missing/NaN values in column 'event_id'.")
    if not pd.api.types.is_integer_dtype(out["event_id"]):
        for val in out["event_id"].tolist():
            if not _is_valid_id_value(val):
                raise ValueError(
                    f"events.csv contains invalid event_id {val!r}; expected int or non-empty str."
                )
    if out["event_id"].duplicated().any():
        raise ValueError("events.csv contains duplicate event_id values.")

    out["obj_a"] = pd.to_numeric(out["obj_a"], errors="raise").astype(int)
    out["obj_b"] = pd.to_numeric(out["obj_b"], errors="raise").astype(int)
    out["t_sec"] = pd.to_numeric(out["t_sec"], errors="raise").astype(float)
    out["type"] = out["type"].astype(str)
    return out


def _select_fused_mode(tracks_df: pd.DataFrame, track_mode: str = "auto") -> str:
    """Choose which fused track mode to compare against catalogue predictions."""
    available_modes = set(tracks_df["mode"].unique().tolist())

    if track_mode != "auto":
        if track_mode not in available_modes:
            raise ValueError(
                f"Requested track_mode='{track_mode}' not found in tracks.parquet "
                f"(available modes: {sorted(available_modes)})."
            )
        return track_mode

    for candidate in PREFERRED_FUSED_MODES:
        if candidate in available_modes:
            return candidate

    raise ValueError(
        f"No fused track mode ({PREFERRED_FUSED_MODES}) found in tracks.parquet "
        f"(available modes: {sorted(available_modes)})."
    )


def _catalogue_model_sigma_km(t_sec: np.ndarray) -> np.ndarray:
    """Fallback Section 8 catalogue uncertainty curve (1.0 km -> 3.0 km over 24 h)."""
    start_km = float(config.CATALOGUE_ERROR["start_error_km"])
    end_km = float(config.CATALOGUE_ERROR["end_error_km"])
    horizon_s = float(config.CATALOGUE_ERROR["horizon_h"]) * 3600.0
    frac = np.clip(t_sec / max(horizon_s, 1.0), 0.0, None)
    return start_km + (end_km - start_km) * frac


def compute_track_catalogue_gaps(
    tracks_df: pd.DataFrame,
    catalogue_df: pd.DataFrame,
    track_mode: str = "auto",
    growth_window: int = DEFAULT_GROWTH_WINDOW,
    cat_sigma_km: Optional[float] = None,
) -> pd.DataFrame:
    """Compute time-series position gap, combined uncertainty, z-score, and growth rate.

    Args:
        tracks_df: Validated Section 9 `tracks.parquet` DataFrame.
        catalogue_df: Validated Section 9 `catalogue_pred.parquet` DataFrame.
        track_mode: "auto" (prefers FUSED_LIDAR then FUSED_NO_LIDAR) or explicit mode.
        growth_window: Number of prior steps over which to compute causal gap growth rate.
        cat_sigma_km: Optional explicit catalogue 1-sigma uncertainty override (km).
            If None, uses `CAT_ONLY` track `sigma_km` when available and falls back to
            `config.CATALOGUE_ERROR`.

    Returns:
        DataFrame sorted by `(object_id, t_sec)` with columns:
        `object_id, t_sec, mode, gap_km, sigma_fused_km, sigma_cat_km, sigma_ref_km,
         z_score, gap_growth_kms, n_obs`
    """
    if growth_window < 1:
        raise ValueError(f"growth_window must be >= 1, got {growth_window}.")
    if cat_sigma_km is not None and cat_sigma_km < 0.0:
        raise ValueError(f"cat_sigma_km must be >= 0.0, got {cat_sigma_km}.")

    tracks = validate_tracks_df(tracks_df)
    cat = validate_catalogue_df(catalogue_df)

    selected_mode = _select_fused_mode(tracks, track_mode=track_mode)
    fused = tracks[tracks["mode"] == selected_mode].copy()

    if fused.duplicated(subset=["t_sec", "object_id"]).any():
        raise ValueError(
            f"tracks.parquet contains duplicate (t_sec, object_id) rows in mode '{selected_mode}'."
        )
    if cat.duplicated(subset=["t_sec", "object_id"]).any():
        raise ValueError(
            "catalogue_pred.parquet contains duplicate (t_sec, object_id) rows."
        )

    merged = fused.merge(
        cat[["t_sec", "object_id", "x_km", "y_km", "z_km"]],
        on=["t_sec", "object_id"],
        how="inner",
        suffixes=("", "_cat"),
    )
    if merged.empty:
        raise ValueError(
            "No overlapping (t_sec, object_id) rows between fused tracks and catalogue_pred.parquet."
        )

    # Compute 3D Euclidean position gap (km)
    dx = merged["x_km"].to_numpy(dtype=float) - merged["x_km_cat"].to_numpy(dtype=float)
    dy = merged["y_km"].to_numpy(dtype=float) - merged["y_km_cat"].to_numpy(dtype=float)
    dz = merged["z_km"].to_numpy(dtype=float) - merged["z_km_cat"].to_numpy(dtype=float)
    merged["gap_km"] = np.sqrt(dx * dx + dy * dy + dz * dz)
    merged["sigma_fused_km"] = merged["sigma_km"].to_numpy(dtype=float)

    # Determine catalogue baseline uncertainty (sigma_cat_km)
    if cat_sigma_km is not None:
        merged["sigma_cat_km"] = float(cat_sigma_km)
    else:
        cat_only = tracks[tracks["mode"] == "CAT_ONLY"][
            ["t_sec", "object_id", "sigma_km"]
        ].drop_duplicates(subset=["t_sec", "object_id"])
        if not cat_only.empty:
            merged = merged.merge(
                cat_only.rename(columns={"sigma_km": "sigma_cat_km"}),
                on=["t_sec", "object_id"],
                how="left",
            )
            missing_mask = merged["sigma_cat_km"].isna()
            if missing_mask.any():
                merged.loc[missing_mask, "sigma_cat_km"] = _catalogue_model_sigma_km(
                    merged.loc[missing_mask, "t_sec"].to_numpy(dtype=float)
                )
        else:
            merged["sigma_cat_km"] = _catalogue_model_sigma_km(
                merged["t_sec"].to_numpy(dtype=float)
            )

    # Combined 1-sigma uncertainty of (fused - catalogue) in quadrature
    merged["sigma_ref_km"] = np.sqrt(
        merged["sigma_fused_km"].to_numpy(dtype=float) ** 2
        + merged["sigma_cat_km"].to_numpy(dtype=float) ** 2
    )
    merged["z_score"] = merged["gap_km"] / merged["sigma_ref_km"]

    # Sort chronologically per object and compute causal rolling gap growth rate (km/s)
    merged = merged.sort_values(["object_id", "t_sec"]).reset_index(drop=True)
    growth_rates = np.zeros(len(merged), dtype=float)

    for _, grp in merged.groupby("object_id", sort=False):
        idx = grp.index.to_numpy()
        t_arr = grp["t_sec"].to_numpy(dtype=float)
        g_arr = grp["gap_km"].to_numpy(dtype=float)
        n = len(idx)
        for i in range(1, n):
            prev_i = max(0, i - growth_window)
            dt = t_arr[i] - t_arr[prev_i]
            if dt > 0.0:
                growth_rates[idx[i]] = (g_arr[i] - g_arr[prev_i]) / dt

    merged["gap_growth_kms"] = growth_rates

    return merged[
        [
            "object_id",
            "t_sec",
            "mode",
            "gap_km",
            "sigma_fused_km",
            "sigma_cat_km",
            "sigma_ref_km",
            "z_score",
            "gap_growth_kms",
            "n_obs",
        ]
    ]


def detect_anomalies_rule(
    tracks_df: pd.DataFrame,
    catalogue_df: pd.DataFrame,
    track_mode: str = "auto",
    sigma_threshold: float = DEFAULT_SIGMA_THRESHOLD,
    consecutive_steps: int = DEFAULT_CONSECUTIVE_STEPS,
    growth_window: int = DEFAULT_GROWTH_WINDOW,
    min_growth_rate_kms: float = DEFAULT_MIN_GROWTH_RATE_KMS,
    cat_sigma_km: Optional[float] = None,
) -> pd.DataFrame:
    """Detect manoeuvre anomalies using the Task C2 ~3-sigma consecutive-step rule.

    Note:
        This detector intentionally accepts ONLY `tracks_df` and `catalogue_df`.
        Ground truth (`events.csv`) is never read here.

    Returns:
        DataFrame with exact Section 9 `anomalies.csv` columns:
        anomaly_id, object_id, t_detect_sec, score, kind, method
    """
    if sigma_threshold <= 0.0:
        raise ValueError(f"sigma_threshold must be positive, got {sigma_threshold}.")
    if consecutive_steps < 1:
        raise ValueError(f"consecutive_steps must be >= 1, got {consecutive_steps}.")

    gap_df = compute_track_catalogue_gaps(
        tracks_df=tracks_df,
        catalogue_df=catalogue_df,
        track_mode=track_mode,
        growth_window=growth_window,
        cat_sigma_km=cat_sigma_km,
    )

    records: List[Dict[str, object]] = []

    for obj_id, grp in gap_df.groupby("object_id", sort=True):
        t_arr = grp["t_sec"].to_numpy(dtype=float)
        z_arr = grp["z_score"].to_numpy(dtype=float)
        rate_arr = grp["gap_growth_kms"].to_numpy(dtype=float)

        # Condition at each timestamp: gap exceeds ~3 sigma AND gap is actively growing
        cond = (z_arr >= sigma_threshold) & (rate_arr > min_growth_rate_kms)

        streak = 0
        for i in range(len(t_arr)):
            if cond[i]:
                streak += 1
                if streak == consecutive_steps:
                    # Causal detection timestamp = step when consecutive requirement is met
                    win_start = i - consecutive_steps + 1
                    score_val = float(np.mean(z_arr[win_start : i + 1]))
                    records.append(
                        {
                            "object_id": int(obj_id),
                            "t_detect_sec": round(float(t_arr[i]), 2),
                            "score": round(score_val, 4),
                            "kind": "MANOEUVRE",
                            "method": "RULE_3SIGMA",
                        }
                    )
                    # Report one manoeuvre anomaly per object track (first causal trigger)
                    break
            else:
                streak = 0

    if not records:
        return pd.DataFrame(columns=ANOMALIES_OUTPUT_COLS)

    out = pd.DataFrame(records).sort_values(["t_detect_sec", "object_id"]).reset_index(
        drop=True
    )
    out.insert(0, "anomaly_id", np.arange(len(out), dtype=int))
    return out[ANOMALIES_OUTPUT_COLS]


def detect_anomalies_isolation_forest(
    tracks_df: pd.DataFrame,
    catalogue_df: pd.DataFrame,
    track_mode: str = "auto",
    growth_window: int = DEFAULT_GROWTH_WINDOW,
    cat_sigma_km: Optional[float] = None,
    contamination: float = 0.15,
    random_state: int = config.SEED,
) -> pd.DataFrame:
    """Optional Step 2 detector: scikit-learn IsolationForest on per-object gap features.

    Requires at least 5 distinct objects to fit an unsupervised isolation forest.
    """
    gap_df = compute_track_catalogue_gaps(
        tracks_df=tracks_df,
        catalogue_df=catalogue_df,
        track_mode=track_mode,
        growth_window=growth_window,
        cat_sigma_km=cat_sigma_km,
    )

    obj_features = (
        gap_df.groupby("object_id", as_index=False)
        .agg(
            max_z=("z_score", "max"),
            mean_z=("z_score", "mean"),
            max_gap_km=("gap_km", "max"),
            max_growth_kms=("gap_growth_kms", "max"),
            mean_n_obs=("n_obs", "mean"),
        )
        .sort_values("object_id")
        .reset_index(drop=True)
    )

    if len(obj_features) < 5:
        return pd.DataFrame(columns=ANOMALIES_OUTPUT_COLS)

    X = obj_features[
        ["max_z", "mean_z", "max_gap_km", "max_growth_kms", "mean_n_obs"]
    ].to_numpy(dtype=float)

    clf = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=int(random_state),
    )
    preds = clf.fit_predict(X)
    # decision_function is lower for anomalies -> invert so larger score = more anomalous
    raw_scores = -clf.decision_function(X)

    records: List[Dict[str, object]] = []
    for row_idx, is_anom in enumerate(preds == -1):
        if not is_anom:
            continue
        oid = int(obj_features.loc[row_idx, "object_id"])
        obj_ts = gap_df[gap_df["object_id"] == oid]
        # Report earliest step where z_score crossed 3.0 if any, else peak z_score step
        over_thr = obj_ts[obj_ts["z_score"] >= DEFAULT_SIGMA_THRESHOLD]
        if not over_thr.empty:
            t_det = float(over_thr["t_sec"].iloc[0])
        else:
            t_det = float(obj_ts.loc[obj_ts["z_score"].idxmax(), "t_sec"])

        records.append(
            {
                "object_id": oid,
                "t_detect_sec": round(t_det, 2),
                "score": round(float(max(raw_scores[row_idx], 0.0) + 1.0), 4),
                "kind": "MANOEUVRE",
                "method": "ISOLATION_FOREST",
            }
        )

    if not records:
        return pd.DataFrame(columns=ANOMALIES_OUTPUT_COLS)

    out = pd.DataFrame(records).sort_values(["t_detect_sec", "object_id"]).reset_index(
        drop=True
    )
    out.insert(0, "anomaly_id", np.arange(len(out), dtype=int))
    return out[ANOMALIES_OUTPUT_COLS]


def evaluate_anomalies(
    anomalies_df: pd.DataFrame,
    events_df: pd.DataFrame,
    method_filter: Optional[str] = None,
) -> Dict[str, object]:
    """Score detected anomalies against ground-truth MANOEUVRE events in `events.csv`.

    Rules:
        - A ground-truth manoeuvre `(obj_a, t_true_sec)` is DETECTED if there is an
          anomaly for `object_id == obj_a` with `t_detect_sec >= t_true_sec`.
        - Detection delay = `earliest_valid_t_detect_sec - t_true_sec` (in seconds & min).
        - False positives = detections on normal objects (no MANOEUVRE in events.csv)
          plus any premature detections (`t_detect_sec < t_true_sec`).
    """
    events = validate_events_df(events_df)
    manoeuvres = events[events["type"] == "MANOEUVRE"].copy()

    anom = anomalies_df.copy()
    if method_filter is not None and not anom.empty:
        anom = anom[anom["method"] == method_filter].copy()

    manoeuvre_obj_map: Dict[int, List[Tuple[object, float]]] = {}
    for _, row in manoeuvres.iterrows():
        oid = int(row["obj_a"])
        ev_id = _normalize_scalar_id(row["event_id"])
        manoeuvre_obj_map.setdefault(oid, []).append((ev_id, float(row["t_sec"])))

    detected_events: List[Dict[str, object]] = []
    missed_event_ids: List[object] = []
    matched_anomaly_ids: set = set()

    for _, row in manoeuvres.iterrows():
        ev_id = _normalize_scalar_id(row["event_id"])
        oid = int(row["obj_a"])
        t_true = float(row["t_sec"])

        if not anom.empty:
            cand = anom[(anom["object_id"] == oid) & (anom["t_detect_sec"] >= t_true)]
        else:
            cand = pd.DataFrame()

        if not cand.empty:
            best_row = cand.loc[cand["t_detect_sec"].idxmin()]
            t_det = float(best_row["t_detect_sec"])
            delay_s = t_det - t_true
            matched_anomaly_ids.add(int(best_row["anomaly_id"]))
            detected_events.append(
                {
                    "event_id": ev_id,
                    "object_id": oid,
                    "t_true_sec": t_true,
                    "t_detect_sec": t_det,
                    "delay_sec": round(delay_s, 2),
                    "delay_min": round(delay_s / 60.0, 2),
                }
            )
        else:
            missed_event_ids.append(ev_id)

    # Count false positives: detections on normal objects or premature detections (< t_true)
    false_positives_total = 0
    false_positives_normal_objects = 0
    false_positives_premature = 0

    if not anom.empty:
        for row in anom.itertuples(index=False):
            aid = int(row.anomaly_id)
            oid = int(row.object_id)
            if aid in matched_anomaly_ids:
                continue
            if oid not in manoeuvre_obj_map:
                false_positives_total += 1
                false_positives_normal_objects += 1
            else:
                # Either premature (t_detect < earliest true manoeuvre) or duplicate detection
                earliest_true = min(t for _, t in manoeuvre_obj_map[oid])
                if float(row.t_detect_sec) < earliest_true:
                    false_positives_total += 1
                    false_positives_premature += 1
                else:
                    false_positives_total += 1

    n_true = int(len(manoeuvres))
    n_detected = int(len(detected_events))
    detection_rate = round(n_detected / n_true, 4) if n_true > 0 else None

    if detected_events:
        avg_delay_sec = round(
            float(np.mean([d["delay_sec"] for d in detected_events])), 2
        )
        avg_delay_min = round(avg_delay_sec / 60.0, 2)
    else:
        avg_delay_sec = None
        avg_delay_min = None

    return {
        "method": method_filter or "ALL",
        "n_true_manoeuvres": n_true,
        "n_detected": n_detected,
        "n_missed": int(len(missed_event_ids)),
        "detection_rate": detection_rate,
        "avg_detection_delay_sec": avg_delay_sec,
        "avg_detection_delay_min": avg_delay_min,
        "false_positives": int(false_positives_total),
        "false_positives_normal_objects": int(false_positives_normal_objects),
        "false_positives_premature": int(false_positives_premature),
        "detected_events": detected_events,
        "missed_event_ids": missed_event_ids,
    }


def run_sanity_checks(
    anomalies_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    sigma_threshold: float = DEFAULT_SIGMA_THRESHOLD,
) -> List[str]:
    """Run 3 core sanity checks on generated anomalies (Section 0 / Section 13)."""
    checks: List[str] = []

    # Check 1: Exact Data Contract columns and unique anomaly_id
    assert list(anomalies_df.columns) == ANOMALIES_OUTPUT_COLS, (
        f"Column mismatch: expected {ANOMALIES_OUTPUT_COLS}, got {list(anomalies_df.columns)}"
    )
    assert anomalies_df["anomaly_id"].is_unique, "anomaly_id must be unique."
    checks.append(
        f"[PASS] Schema check: {len(anomalies_df)} rows across exact 6 DATA CONTRACT columns."
    )

    # Check 2: Valid enums, finite values, and object_ids exist in tracks.parquet
    if not anomalies_df.empty:
        assert set(anomalies_df["kind"].unique()).issubset(VALID_KINDS), (
            f"Unexpected anomaly kind(s): {anomalies_df['kind'].unique()}"
        )
        assert set(anomalies_df["method"].unique()).issubset(VALID_METHODS), (
            f"Unexpected method(s): {anomalies_df['method'].unique()}"
        )
        assert (anomalies_df["t_detect_sec"] >= 0.0).all(), "t_detect_sec must be >= 0."
        assert np.isfinite(anomalies_df["score"].to_numpy(dtype=float)).all(), (
            "score must be finite."
        )
        valid_objs = set(tracks_df["object_id"].astype(int).unique().tolist())
        assert set(anomalies_df["object_id"].astype(int).unique()).issubset(valid_objs), (
            "anomalies.csv contains object_id not present in tracks.parquet."
        )
    checks.append(
        "[PASS] Integrity check: valid kinds, methods, non-negative t_detect_sec, and known object_ids."
    )

    # Check 3: RULE_3SIGMA anomaly scores satisfy the >= sigma_threshold guarantee
    rule_rows = anomalies_df[anomalies_df["method"] == "RULE_3SIGMA"]
    if not rule_rows.empty:
        assert (rule_rows["score"] >= sigma_threshold).all(), (
            f"RULE_3SIGMA detections must have score >= {sigma_threshold}."
        )
    checks.append(
        f"[PASS] Rule threshold check: {len(rule_rows)} RULE_3SIGMA detections all have score >= {sigma_threshold}."
    )

    return checks


def resolve_input_dir(requested_dir: Optional[Path]) -> Tuple[Path, bool]:
    """Resolve input directory, warning clearly when falling back to temporary sample data."""
    if requested_dir is not None:
        in_dir = Path(requested_dir)
        is_sample = in_dir.resolve() == config.SAMPLE_DIR.resolve()
        return in_dir, is_sample

    if (config.OUT_DIR / "tracks.parquet").exists() and (
        config.OUT_DIR / "catalogue_pred.parquet"
    ).exists():
        return config.OUT_DIR, False

    if (config.SAMPLE_DIR / "tracks.parquet").exists() and (
        config.SAMPLE_DIR / "catalogue_pred.parquet"
    ).exists():
        return config.SAMPLE_DIR, True

    raise FileNotFoundError(
        f"Could not find tracks.parquet and catalogue_pred.parquet in {config.OUT_DIR} "
        f"or {config.SAMPLE_DIR}. Run `python -m intel.sample_data` for temporary dev "
        "sample data, or wait for Roles A & B to produce data/out/ files."
    )


def run_c2_pipeline(
    input_dir: Optional[Path] = None,
    output_dir: Path = config.OUT_DIR,
    track_mode: str = "auto",
    sigma_threshold: float = DEFAULT_SIGMA_THRESHOLD,
    consecutive_steps: int = DEFAULT_CONSECUTIVE_STEPS,
    growth_window: int = DEFAULT_GROWTH_WINDOW,
    min_growth_rate_kms: float = DEFAULT_MIN_GROWTH_RATE_KMS,
    include_iforest: bool = False,
) -> Tuple[pd.DataFrame, Optional[Dict[str, object]], Path, bool]:
    """Run Task C2 end-to-end: load inputs, detect anomalies, write anomalies.csv, score."""
    in_dir, is_temp_sample = resolve_input_dir(input_dir)
    tracks_path = in_dir / "tracks.parquet"
    cat_path = in_dir / "catalogue_pred.parquet"
    events_path = in_dir / "events.csv"

    if not tracks_path.exists():
        raise FileNotFoundError(f"Required input file not found: {tracks_path}")
    if not cat_path.exists():
        raise FileNotFoundError(f"Required input file not found: {cat_path}")

    tracks_df = pd.read_parquet(tracks_path)
    cat_df = pd.read_parquet(cat_path)

    rule_df = detect_anomalies_rule(
        tracks_df=tracks_df,
        catalogue_df=cat_df,
        track_mode=track_mode,
        sigma_threshold=sigma_threshold,
        consecutive_steps=consecutive_steps,
        growth_window=growth_window,
        min_growth_rate_kms=min_growth_rate_kms,
    )

    frames = [rule_df]
    if include_iforest:
        iforest_df = detect_anomalies_isolation_forest(
            tracks_df=tracks_df,
            catalogue_df=cat_df,
            track_mode=track_mode,
            growth_window=growth_window,
        )
        if not iforest_df.empty:
            frames.append(iforest_df)

    non_empty = [f for f in frames if not f.empty]
    if non_empty:
        anomalies_df = pd.concat(non_empty, ignore_index=True)
        anomalies_df["anomaly_id"] = np.arange(len(anomalies_df), dtype=int)
        anomalies_df = anomalies_df[ANOMALIES_OUTPUT_COLS]
    else:
        anomalies_df = pd.DataFrame(columns=ANOMALIES_OUTPUT_COLS)

    run_sanity_checks(anomalies_df, tracks_df, sigma_threshold=sigma_threshold)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "anomalies.csv"
    anomalies_df.to_csv(out_path, index=False)

    eval_summary: Optional[Dict[str, object]] = None
    if events_path.exists():
        events_df = pd.read_csv(events_path)
        eval_summary = {
            "RULE_3SIGMA": evaluate_anomalies(
                anomalies_df, events_df, method_filter="RULE_3SIGMA"
            )
        }
        if include_iforest:
            eval_summary["ISOLATION_FOREST"] = evaluate_anomalies(
                anomalies_df, events_df, method_filter="ISOLATION_FOREST"
            )

    return anomalies_df, eval_summary, out_path, is_temp_sample


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task C2: Detect orbital manoeuvre anomalies (anomalies.csv)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing tracks.parquet, catalogue_pred.parquet, and events.csv. "
        "Defaults to data/out/ if present, otherwise falls back to data/sample/ with a warning.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUT_DIR,
        help=f"Output directory for anomalies.csv (default: {config.OUT_DIR})",
    )
    parser.add_argument(
        "--track-mode",
        type=str,
        default="auto",
        help="Fused track mode to evaluate (default: auto -> FUSED_LIDAR else FUSED_NO_LIDAR).",
    )
    parser.add_argument(
        "--sigma-threshold",
        type=float,
        default=DEFAULT_SIGMA_THRESHOLD,
        help=f"Standardized gap threshold in sigma (default: {DEFAULT_SIGMA_THRESHOLD}).",
    )
    parser.add_argument(
        "--consecutive-steps",
        type=int,
        default=DEFAULT_CONSECUTIVE_STEPS,
        help=f"Consecutive steps required above threshold (default: {DEFAULT_CONSECUTIVE_STEPS}).",
    )
    parser.add_argument(
        "--include-iforest",
        action="store_true",
        help="Also run optional Step 2 IsolationForest detector alongside RULE_3SIGMA.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    anomalies_df, eval_summary, out_path, is_temp_sample = run_c2_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        track_mode=args.track_mode,
        sigma_threshold=args.sigma_threshold,
        consecutive_steps=args.consecutive_steps,
        include_iforest=args.include_iforest,
    )

    if is_temp_sample:
        print("=" * 78)
        print("NOTICE: Running on TEMPORARY SAMPLE DATA (data/sample/) for development.")
        print("These numbers are for code verification ONLY — NOT real evaluation results.")
        print("=" * 78)

    print(f"Wrote anomalies.csv -> {out_path} ({len(anomalies_df)} rows)")
    if not anomalies_df.empty:
        print("\nDetected anomalies:")
        print(anomalies_df.to_string(index=False))

    in_dir, _ = resolve_input_dir(args.input_dir)
    tracks_df = pd.read_parquet(in_dir / "tracks.parquet")
    print("\nSanity checks:")
    for msg in run_sanity_checks(
        anomalies_df, tracks_df, sigma_threshold=args.sigma_threshold
    ):
        print(" ", msg)

    if eval_summary is not None:
        print("\nTruth-based scoring against events.csv (MANOEUVRE events):")
        for method_name, stats in eval_summary.items():
            print(
                f"  {method_name:<16} | detected={stats['n_detected']}/{stats['n_true_manoeuvres']} "
                f"(rate={stats['detection_rate']}) | "
                f"avg_delay={stats['avg_detection_delay_min']} min "
                f"({stats['avg_detection_delay_sec']} s) | "
                f"false_positives={stats['false_positives']} "
                f"(normal_objs={stats['false_positives_normal_objects']}, "
                f"premature={stats['false_positives_premature']})"
            )


if __name__ == "__main__":
    main()
