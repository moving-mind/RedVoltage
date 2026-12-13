"""Role C (Muskan) - Task C1: Probability-based and baseline collision alerts.

Reads:
    - conjunctions.csv (from Role B, or temporary sample in data/sample/)
    - events.csv (from Role A, ONLY for truth-based scoring â€” NEVER for alert decisions)

Writes:
    - data/out/alerts.csv with exact Section 9 DATA CONTRACT columns:
      alert_id, conj_id, method, status, risk_score, first_flag_sec, lead_time_min

Methods implemented in C1:
    - BASELINE_5KM : Legacy fixed-distance rule (alert if miss_km_est < 5.0 km).
    - PROB_RULE    : Probability-based risk screening using p_within_1km from
                     estimated states with uncertainty (fixes Weakness W1).

Alert statuses:
    - ESCALATE   : High collision probability (or miss < 5 km for BASELINE_5KM).
    - WATCH      : Moderate collision probability (monitoring band in PROB_RULE).
    - DOWNGRADED : BASELINE_5KM would alert (miss < 5 km), but p_within_1km is low.
    - CLEAR      : Low risk and outside baseline distance threshold.

Usage:
    python -m intel.alerts
    python -m intel.alerts --input-dir data/sample --output-dir data/out
    python -m intel.alerts --prob-threshold 0.50 --watch-threshold 0.20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure repository root is importable when run as a script or module.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402

# Exact Section 9 DATA CONTRACT column definitions (do not alter without team agreement)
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

VALID_METHODS = {"BASELINE_5KM", "PROB_RULE", "LEARNED"}
VALID_STATUSES = {"ESCALATE", "WATCH", "DOWNGRADED", "CLEAR", "UNAVAILABLE"}

# Default PROB_RULE thresholds (tunable via CLI / function arguments)
DEFAULT_PROB_ESCALATE_THRESHOLD = 0.50
DEFAULT_PROB_WATCH_THRESHOLD = 0.20
DEFAULT_TCA_CLUSTER_TOL_S = 300.0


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


def _validate_id_column(
    series: pd.Series, col_name: str, source_name: str, check_unique: bool = True
) -> pd.Series:
    """Validate an ID column accepting either integers or non-empty strings without coercing dtype."""
    if series.isna().any():
        raise ValueError(f"{source_name} contains missing/NaN values in column '{col_name}'.")

    # Fast path for pure integer columns
    if pd.api.types.is_integer_dtype(series):
        out = series.copy()
    else:
        for val in series.tolist():
            if not _is_valid_id_value(val):
                raise ValueError(
                    f"{source_name} contains invalid ID value {val!r} in column '{col_name}'. "
                    "IDs must be integers or non-empty strings."
                )
        out = series.copy()

    if check_unique and out.duplicated().any():
        raise ValueError(f"{source_name} contains duplicate {col_name} values.")

    return out


def validate_conjunctions_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that `conjunctions.csv` conforms to the Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("conjunctions.csv is empty; cannot generate collision alerts.")

    missing_cols = [c for c in CONJUNCTIONS_REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"conjunctions.csv is missing required DATA CONTRACT columns: {missing_cols}"
        )

    out = df.copy()

    # Validate conj_id (integer or non-empty string; preserve original values & dtype)
    out["conj_id"] = _validate_id_column(
        out["conj_id"], "conj_id", "conjunctions.csv", check_unique=True
    )

    # Validate mode before string conversion so NaN is never turned into "nan"
    if out["mode"].isna().any():
        raise ValueError("conjunctions.csv contains missing/NaN values in column 'mode'.")
    if not all(isinstance(v, str) for v in out["mode"].tolist()):
        out["mode"] = out["mode"].astype(str)
    if (out["mode"].str.strip() == "").any():
        raise ValueError(
            "conjunctions.csv contains blank or whitespace-only values in column 'mode'."
        )

    numeric_cols = [
        "decision_t_sec",
        "obj_a",
        "obj_b",
        "tca_sec",
        "miss_km_est",
        "rel_speed_kms",
        "sigma_km",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any() or not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"conjunctions.csv contains missing or non-finite values in column '{col}'."
            )

    out["p_within_1km"] = pd.to_numeric(out["p_within_1km"], errors="coerce")
    if out["probability_status"].isna().any():
        raise ValueError("probability_status cannot contain missing values.")
    out["probability_status"] = out["probability_status"].astype(str).str.strip().str.upper()

    if not out["probability_status"].isin({"AVAILABLE", "UNAVAILABLE"}).all():
        raise ValueError("probability_status must be AVAILABLE or UNAVAILABLE.")

    available = out["probability_status"] == "AVAILABLE"
    unavailable = out["probability_status"] == "UNAVAILABLE"

    if out.loc[available, "p_within_1km"].isna().any():
        raise ValueError("AVAILABLE probability_status requires a valid p_within_1km.")
    if out.loc[unavailable, "p_within_1km"].notna().any():
        raise ValueError("UNAVAILABLE probability_status requires null p_within_1km.")

    available_probs = out.loc[available, "p_within_1km"].to_numpy(dtype=float)
    if not np.isfinite(available_probs).all():
        raise ValueError("AVAILABLE p_within_1km values must be finite.")
    if ((available_probs < 0.0) | (available_probs > 1.0)).any():
        raise ValueError("p_within_1km must be within [0.0, 1.0].")

    if (out["miss_km_est"] < 0.0).any():
        raise ValueError("conjunctions.csv contains negative miss_km_est values.")

    if (out["sigma_km"] <= 0.0).any():
        raise ValueError("conjunctions.csv contains non-positive sigma_km values.")

    out["obj_a"] = out["obj_a"].astype(int)
    out["obj_b"] = out["obj_b"].astype(int)
    return out


def validate_events_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that `events.csv` conforms to the Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("events.csv is empty; cannot score alerts against ground truth.")

    missing_cols = [c for c in EVENTS_REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"events.csv is missing required DATA CONTRACT columns: {missing_cols}"
        )

    out = df.copy()
    # Validate event_id (integer or non-empty string; preserve original values & dtype)
    out["event_id"] = _validate_id_column(
        out["event_id"], "event_id", "events.csv", check_unique=True
    )
    out["obj_a"] = pd.to_numeric(out["obj_a"], errors="raise").astype(int)
    out["obj_b"] = pd.to_numeric(out["obj_b"], errors="raise").astype(int)
    out["t_sec"] = pd.to_numeric(out["t_sec"], errors="raise").astype(float)
    out["true_miss_km"] = pd.to_numeric(out["true_miss_km"], errors="coerce")
    out["type"] = out["type"].astype(str)
    return out


def _assign_encounter_groups(
    conj_df: pd.DataFrame, tca_tol_s: float = DEFAULT_TCA_CLUSTER_TOL_S
) -> pd.Series:
    """Group multiple decision-epoch predictions belonging to the same physical encounter.

    Two conjunction rows are placed in the same encounter group if they share the
    same `mode`, the same unordered object pair `{obj_a, obj_b}`, and have
    `tca_sec` values within `tca_tol_s` seconds of each other.
    """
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


def _validate_thresholds(
    baseline_km: float, prob_escalate: float, prob_watch: float
) -> None:
    """Validate rule thresholds before generating alerts."""
    if baseline_km <= 0.0:
        raise ValueError(f"baseline_km must be positive, got {baseline_km}.")
    if not (0.0 < prob_escalate <= 1.0):
        raise ValueError(
            f"prob_escalate threshold must be in (0.0, 1.0], got {prob_escalate}."
        )
    if not (0.0 <= prob_watch <= prob_escalate):
        raise ValueError(
            f"prob_watch ({prob_watch}) must be in [0.0, prob_escalate={prob_escalate}]."
        )


def generate_alerts(
    conjunctions_df: pd.DataFrame,
    baseline_rule_km: float = config.BASELINE_RULE_KM,
    prob_escalate_threshold: float = DEFAULT_PROB_ESCALATE_THRESHOLD,
    prob_watch_threshold: float = DEFAULT_PROB_WATCH_THRESHOLD,
    tca_cluster_tol_s: float = DEFAULT_TCA_CLUSTER_TOL_S,
) -> pd.DataFrame:
    """Generate BASELINE_5KM and PROB_RULE alerts from estimated conjunctions ONLY.

    Note on Weakness W1:
        This function intentionally accepts ONLY `conjunctions_df` (estimated
        positions and uncertainties). Ground truth (`events.csv` / `truth.parquet`)
        is never read here.

    Returns:
        DataFrame with exact Section 9 `alerts.csv` columns:
        alert_id, conj_id, method, status, risk_score, first_flag_sec, lead_time_min
    """
    _validate_thresholds(baseline_rule_km, prob_escalate_threshold, prob_watch_threshold)
    conj = validate_conjunctions_df(conjunctions_df)
    conj["_encounter_group"] = _assign_encounter_groups(conj, tca_tol_s=tca_cluster_tol_s)

    method_frames: List[pd.DataFrame] = []

    # ------------------------------------------------------------------
    # Method 1: BASELINE_5KM (legacy fixed-distance alert rule)
    # ------------------------------------------------------------------
    base = pd.DataFrame(
        {
            "conj_id": conj["conj_id"].to_numpy(),
            "method": "BASELINE_5KM",
            "status": np.where(
                conj["miss_km_est"] < baseline_rule_km, "ESCALATE", "CLEAR"
            ),
            "risk_score": np.round(
                np.clip(1.0 - (conj["miss_km_est"] / baseline_rule_km), 0.0, 1.0), 6
            ),
            "_encounter_group": conj["_encounter_group"].to_numpy(),
            "_decision_t_sec": conj["decision_t_sec"].to_numpy(dtype=float),
            "_tca_sec": conj["tca_sec"].to_numpy(dtype=float),
        }
    )
    method_frames.append(base)

    # ------------------------------------------------------------------
    # Method 2: PROB_RULE (probability-based uncertainty-aware screening)
    # ------------------------------------------------------------------
    p_vals = conj["p_within_1km"].to_numpy(dtype=float)
    probability_available = conj["probability_status"].to_numpy() == "AVAILABLE"
    within_baseline = conj["miss_km_est"].to_numpy(dtype=float) < baseline_rule_km

    prob_status = np.full(len(conj), "UNAVAILABLE", dtype=object)
    # Apply probability rules only where validated probabilities are available.
    prob_status[probability_available] = "CLEAR"
    prob_status[probability_available & within_baseline & (p_vals < prob_watch_threshold)] = "DOWNGRADED"
    prob_status[
        probability_available
        & (p_vals >= prob_watch_threshold)
        & (p_vals < prob_escalate_threshold)
    ] = "WATCH"
    prob_status[probability_available & (p_vals >= prob_escalate_threshold)] = "ESCALATE"

    prob = pd.DataFrame(
        {
            "conj_id": conj["conj_id"].to_numpy(),
            "method": "PROB_RULE",
            "status": prob_status,
            "risk_score": np.round(np.clip(p_vals, 0.0, 1.0), 6),
            "_encounter_group": conj["_encounter_group"].to_numpy(),
            "_decision_t_sec": conj["decision_t_sec"].to_numpy(dtype=float),
            "_tca_sec": conj["tca_sec"].to_numpy(dtype=float),
        }
    )
    method_frames.append(prob)

    alerts = pd.concat(method_frames, ignore_index=True)

    # Compute first_flag_sec (earliest ESCALATE decision_t_sec per method & encounter)
    # and lead_time_min = max(0, (tca_sec - first_flag_sec) / 60).
    escalated_mask = alerts["status"] == "ESCALATE"
    first_flag_map = (
        alerts.loc[escalated_mask]
        .groupby(["method", "_encounter_group"])["_decision_t_sec"]
        .min()
    )

    alerts["first_flag_sec"] = np.nan
    alerts["lead_time_min"] = np.nan

    if not first_flag_map.empty:
        keys = list(
            zip(
                alerts.loc[escalated_mask, "method"],
                alerts.loc[escalated_mask, "_encounter_group"],
            )
        )
        matched_first_flag = np.array([first_flag_map.loc[k] for k in keys], dtype=float)
        matched_tca = alerts.loc[escalated_mask, "_tca_sec"].to_numpy(dtype=float)
        lead_min = np.maximum(0.0, (matched_tca - matched_first_flag) / 60.0)

        alerts.loc[escalated_mask, "first_flag_sec"] = np.round(matched_first_flag, 2)
        alerts.loc[escalated_mask, "lead_time_min"] = np.round(lead_min, 2)

    # Sort deterministically while preserving original conj_id values/types
    try:
        alerts = alerts.sort_values(["method", "conj_id"]).reset_index(drop=True)
    except TypeError:
        alerts = (
            alerts.assign(_conj_sort=alerts["conj_id"].astype(str))
            .sort_values(["method", "_conj_sort"])
            .drop(columns=["_conj_sort"])
            .reset_index(drop=True)
        )
    alerts.insert(0, "alert_id", np.arange(len(alerts), dtype=int))

    return alerts[ALERTS_OUTPUT_COLS]


def _normalize_scalar_id(val: object) -> object:
    """Convert NumPy scalar IDs to native Python ints while preserving strings as-is."""
    if isinstance(val, np.generic):
        return val.item()
    return val


def _match_encounter_to_event(
    pair: Tuple[int, int],
    tca_sec: float,
    pair_events: pd.DataFrame,
    tca_tol_s: float = DEFAULT_TCA_CLUSTER_TOL_S,
) -> Optional[pd.Series]:
    """Find the closest matching CONJUNCTION/DECOY truth event for an encounter."""
    candidates = pair_events[
        (pair_events["pair_low"] == pair[0])
        & (pair_events["pair_high"] == pair[1])
        & ((pair_events["t_sec"] - tca_sec).abs() <= tca_tol_s)
    ]
    if candidates.empty:
        return None
    best_idx = (candidates["t_sec"] - tca_sec).abs().idxmin()
    return candidates.loc[best_idx]


def evaluate_alerts(
    alerts_df: pd.DataFrame,
    conjunctions_df: pd.DataFrame,
    events_df: pd.DataFrame,
    screen_radius_km: float = config.SCREEN_RADIUS_KM,
    tca_tol_s: float = DEFAULT_TCA_CLUSTER_TOL_S,
) -> Dict[str, object]:
    """Score alerts against ground-truth `events.csv` (never against estimates).

    Computes per `(mode, method)`:
        - alerts_raised (distinct encounters escalated)
        - true_alerts (escalated encounters whose true_miss_km < screen_radius_km)
        - false_alerts (escalated encounters that are decoys or >= screen_radius_km)
        - missed_real_events (real events in events.csv never escalated)
        - downgraded_encounters (encounters downgraded by PROB_RULE)
        - hero_lead_time_min: (true_event_t_sec - earliest_first_flag_sec) / 60.0
          for the closest real CONJUNCTION event in events.csv
    """
    conj = validate_conjunctions_df(conjunctions_df)
    events = validate_events_df(events_df)

    conj["encounter_group"] = _assign_encounter_groups(conj, tca_tol_s=tca_tol_s)
    conj["pair_low"] = np.minimum(conj["obj_a"], conj["obj_b"])
    conj["pair_high"] = np.maximum(conj["obj_a"], conj["obj_b"])

    # Filter events.csv to pairwise approach events (CONJUNCTION / DECOY)
    pair_events = events[events["type"].isin(["CONJUNCTION", "DECOY"])].copy()
    pair_events["pair_low"] = np.minimum(pair_events["obj_a"], pair_events["obj_b"])
    pair_events["pair_high"] = np.maximum(pair_events["obj_a"], pair_events["obj_b"])

    real_events = pair_events[
        pair_events["true_miss_km"].notna()
        & (pair_events["true_miss_km"] < screen_radius_km)
    ].copy()
    real_event_ids = {_normalize_scalar_id(v) for v in real_events["event_id"].tolist()}

    # Identify HERO conjunction = closest real CONJUNCTION (smallest true_miss_km < 1 km)
    hero_event_id: Optional[object] = None
    hero_true_miss_km: Optional[float] = None
    hero_true_t_sec: Optional[float] = None
    if not real_events.empty:
        hero_row = real_events.loc[real_events["true_miss_km"].idxmin()]
        hero_event_id = _normalize_scalar_id(hero_row["event_id"])
        hero_true_miss_km = float(hero_row["true_miss_km"])
        hero_true_t_sec = float(hero_row["t_sec"])

    # Map each encounter_group to its ground-truth event (if any)
    enc_summary = (
        conj.groupby(["encounter_group", "mode", "pair_low", "pair_high"], as_index=False)
        .agg(mean_tca_sec=("tca_sec", "mean"))
    )
    matched_ids: List[Optional[object]] = []
    matched_is_real: List[bool] = []
    for row in enc_summary.itertuples(index=False):
        ev = _match_encounter_to_event(
            (int(row.pair_low), int(row.pair_high)),
            float(row.mean_tca_sec),
            pair_events,
            tca_tol_s=tca_tol_s,
        )
        if ev is None:
            matched_ids.append(None)
            matched_is_real.append(False)
        else:
            ev_id = _normalize_scalar_id(ev["event_id"])
            matched_ids.append(ev_id)
            matched_is_real.append(ev_id in real_event_ids)

    # Use object dtype so integer IDs are not upcast to float alongside None
    enc_summary["matched_event_id"] = pd.Series(matched_ids, dtype=object)
    enc_summary["is_real"] = matched_is_real

    # Join alerts with conjunction metadata and ground-truth encounter labels
    joined = alerts_df.merge(
        conj[["conj_id", "mode", "encounter_group", "tca_sec"]],
        on="conj_id",
        how="left",
    ).merge(
        enc_summary[["encounter_group", "matched_event_id", "is_real"]],
        on="encounter_group",
        how="left",
    )

    by_mode: Dict[str, Dict[str, Dict[str, object]]] = {}
    for mode in sorted(joined["mode"].dropna().unique().tolist()):
        by_mode[mode] = {}
        mode_df = joined[joined["mode"] == mode]

        for method in sorted(mode_df["method"].unique().tolist()):
            sub = mode_df[mode_df["method"] == method]

            # Aggregate per physical encounter group (avoids double-counting epochs)
            enc_alert = sub.groupby("encounter_group", as_index=False).agg(
                escalated=("status", lambda s: bool((s == "ESCALATE").any())),
                downgraded=(
                    "status",
                    lambda s: bool((s == "DOWNGRADED").any() and not (s == "ESCALATE").any()),
                ),
                matched_event_id=("matched_event_id", "first"),
                is_real=("is_real", "first"),
            )

            esc_df = enc_alert[enc_alert["escalated"]]
            true_alerts = int(esc_df["is_real"].sum())
            false_alerts = int((~esc_df["is_real"]).sum())
            detected_real_ids = {
                _normalize_scalar_id(v)
                for v in esc_df.loc[esc_df["is_real"], "matched_event_id"].dropna().tolist()
            }
            missed_real = int(len(real_event_ids - detected_real_ids))

            # Evaluated HERO lead time strictly uses true t_sec from events.csv
            # and earliest valid ESCALATE first_flag_sec for the matching HERO event.
            hero_lead_min: Optional[float] = None
            if hero_event_id is not None and hero_true_t_sec is not None:
                hero_flag_rows = sub[
                    (sub["status"] == "ESCALATE")
                    & (sub["matched_event_id"] == hero_event_id)
                    & sub["first_flag_sec"].notna()
                ]
                if not hero_flag_rows.empty:
                    earliest_flag_sec = float(hero_flag_rows["first_flag_sec"].min())
                    hero_lead_min = round(
                        max(0.0, (hero_true_t_sec - earliest_flag_sec) / 60.0), 2
                    )

            by_mode[mode][method] = {
                "total_encounters": int(len(enc_alert)),
                "real_events": int(len(real_event_ids)),
                "alerts_raised": int(len(esc_df)),
                "true_alerts": true_alerts,
                "false_alerts": false_alerts,
                "missed_real_events": missed_real,
                "downgraded_encounters": int(enc_alert["downgraded"].sum()),
                "hero_lead_time_min": hero_lead_min,
            }

    return {
        "screen_radius_km": float(screen_radius_km),
        "n_real_events": int(len(real_event_ids)),
        "hero_event_id": hero_event_id,
        "hero_true_miss_km": hero_true_miss_km,
        "hero_true_t_sec": hero_true_t_sec,
        "by_mode": by_mode,
    }


def sweep_prob_thresholds(
    conjunctions_df: pd.DataFrame,
    events_df: pd.DataFrame,
    thresholds: Iterable[float] = (0.30, 0.40, 0.50, 0.60, 0.70),
    focus_mode: str = "FUSED_LIDAR",
) -> pd.DataFrame:
    """Evaluate PROB_RULE across candidate probability thresholds for tuning diagnostics."""
    rows = []
    for thr in thresholds:
        watch_thr = min(DEFAULT_PROB_WATCH_THRESHOLD, thr * 0.5)
        alerts_df = generate_alerts(
            conjunctions_df,
            prob_escalate_threshold=float(thr),
            prob_watch_threshold=float(watch_thr),
        )
        summary = evaluate_alerts(alerts_df, conjunctions_df, events_df)
        mode_key = (
            focus_mode
            if focus_mode in summary["by_mode"]
            else next(iter(summary["by_mode"].keys()))
        )
        m = summary["by_mode"][mode_key]["PROB_RULE"]
        rows.append(
            {
                "mode": mode_key,
                "prob_threshold": float(thr),
                "alerts_raised": m["alerts_raised"],
                "true_alerts": m["true_alerts"],
                "false_alerts": m["false_alerts"],
                "missed_real_events": m["missed_real_events"],
                "hero_lead_time_min": m["hero_lead_time_min"],
            }
        )
    return pd.DataFrame(rows)


def run_sanity_checks(alerts_df: pd.DataFrame, conjunctions_df: pd.DataFrame) -> List[str]:
    """Run 3+ core sanity checks on generated alerts (Section 0 / Section 13)."""
    checks: List[str] = []

    # Sanity check 1: Exact Data Contract columns and row count (2 methods x N conjunctions)
    assert list(alerts_df.columns) == ALERTS_OUTPUT_COLS, (
        f"Column mismatch: expected {ALERTS_OUTPUT_COLS}, got {list(alerts_df.columns)}"
    )
    expected_rows = 2 * len(conjunctions_df)
    assert len(alerts_df) == expected_rows, (
        f"Row count mismatch: expected {expected_rows}, got {len(alerts_df)}"
    )
    assert alerts_df["alert_id"].is_unique, "alert_id must be unique."
    checks.append(
        f"[PASS] Schema & cardinality check: {len(alerts_df)} rows across exact 7 DATA CONTRACT columns."
    )

    # Sanity check 2: Valid enums & risk_score bounds [0, 1]
    assert set(alerts_df["method"].unique()) == {"BASELINE_5KM", "PROB_RULE"}, (
        f"Unexpected methods: {alerts_df['method'].unique()}"
    )
    assert set(alerts_df["status"].unique()).issubset(VALID_STATUSES), (
        f"Unexpected statuses: {alerts_df['status'].unique()}"
    )
    base_rows = alerts_df[alerts_df["method"] == "BASELINE_5KM"]
    prob_rows = alerts_df[alerts_df["method"] == "PROB_RULE"]

    assert base_rows["risk_score"].notna().all(), (
        "BASELINE_5KM risk_score must never be null."
    )
    assert base_rows["risk_score"].between(0.0, 1.0).all(), (
        "BASELINE_5KM risk_score must be within [0, 1]."
    )

    prob_check = prob_rows.merge(
        conjunctions_df[["conj_id", "probability_status"]],
        on="conj_id",
        how="left",
        validate="one_to_one",
    )
    unavailable = prob_check["probability_status"] == "UNAVAILABLE"
    available = prob_check["probability_status"] == "AVAILABLE"

    assert (prob_check.loc[unavailable, "status"] == "UNAVAILABLE").all(), (
        "Unavailable probabilities must produce UNAVAILABLE PROB_RULE status."
    )
    assert prob_check.loc[unavailable, "risk_score"].isna().all(), (
        "UNAVAILABLE PROB_RULE rows must have null risk_score."
    )
    assert prob_check.loc[available, "risk_score"].notna().all(), (
        "AVAILABLE PROB_RULE rows must have a risk_score."
    )
    assert prob_check.loc[available, "risk_score"].between(0.0, 1.0).all(), (
        "AVAILABLE PROB_RULE risk_score must be within [0, 1]."
    )
    assert not (alerts_df["status"].eq("UNAVAILABLE") & alerts_df["method"].ne("PROB_RULE")).any(), (
        "UNAVAILABLE status is only valid for PROB_RULE."
    )
    checks.append(
        "[PASS] Enum & score bounds check: baseline scores valid; PROB_RULE unavailable scores remain null."
    )

    # Sanity check 3: Escalated alerts have valid first_flag_sec and non-negative lead_time_min
    esc = alerts_df[alerts_df["status"] == "ESCALATE"]
    non_esc = alerts_df[alerts_df["status"] != "ESCALATE"]
    if not esc.empty:
        assert esc["first_flag_sec"].notna().all(), "ESCALATE rows must have first_flag_sec."
        assert esc["lead_time_min"].notna().all(), "ESCALATE rows must have lead_time_min."
        assert (esc["lead_time_min"] >= 0.0).all(), "lead_time_min must be non-negative."
    assert non_esc["first_flag_sec"].isna().all(), (
        "Non-ESCALATE rows should not carry an escalation first_flag_sec."
    )
    checks.append(
        f"[PASS] Timing consistency check: {len(esc)} ESCALATE rows have valid first_flag_sec & lead_time_min >= 0."
    )

    return checks


def resolve_input_dir(requested_dir: Optional[Path]) -> Tuple[Path, bool]:
    """Resolve input directory, clearly warning if falling back to temporary sample data."""
    if requested_dir is not None:
        in_dir = Path(requested_dir)
        is_sample = in_dir.resolve() == config.SAMPLE_DIR.resolve()
        return in_dir, is_sample

    if (config.OUT_DIR / "conjunctions.csv").exists():
        return config.OUT_DIR, False

    if (config.SAMPLE_DIR / "conjunctions.csv").exists():
        return config.SAMPLE_DIR, True

    raise FileNotFoundError(
        f"Could not find conjunctions.csv in {config.OUT_DIR} or {config.SAMPLE_DIR}. "
        "Run `python -m intel.sample_data` first for temporary dev sample data, "
        "or wait for Role B to produce data/out/conjunctions.csv."
    )


def run_c1_pipeline(
    input_dir: Optional[Path] = None,
    output_dir: Path = config.OUT_DIR,
    baseline_rule_km: float = config.BASELINE_RULE_KM,
    prob_escalate_threshold: float = DEFAULT_PROB_ESCALATE_THRESHOLD,
    prob_watch_threshold: float = DEFAULT_PROB_WATCH_THRESHOLD,
) -> Tuple[pd.DataFrame, Optional[Dict[str, object]], Path, bool]:
    """Run Task C1 end-to-end: load inputs, generate alerts.csv, run checks & scoring."""
    in_dir, is_temp_sample = resolve_input_dir(input_dir)
    conj_path = in_dir / "conjunctions.csv"
    events_path = in_dir / "events.csv"

    if not conj_path.exists():
        raise FileNotFoundError(f"Required input file not found: {conj_path}")

    conj_df = pd.read_csv(conj_path)
    alerts_df = generate_alerts(
        conj_df,
        baseline_rule_km=baseline_rule_km,
        prob_escalate_threshold=prob_escalate_threshold,
        prob_watch_threshold=prob_watch_threshold,
    )

    run_sanity_checks(alerts_df, conj_df)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alerts_out_path = out_dir / "alerts.csv"
    alerts_df.to_csv(alerts_out_path, index=False)

    eval_summary: Optional[Dict[str, object]] = None
    if events_path.exists():
        events_df = pd.read_csv(events_path)
        eval_summary = evaluate_alerts(alerts_df, conj_df, events_df)

    return alerts_df, eval_summary, alerts_out_path, is_temp_sample


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task C1: Generate BASELINE_5KM and PROB_RULE collision alerts (alerts.csv)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing conjunctions.csv (and events.csv for scoring). "
        "Defaults to data/out/ if present, otherwise falls back to data/sample/ with a warning.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUT_DIR,
        help=f"Output directory for alerts.csv (default: {config.OUT_DIR})",
    )
    parser.add_argument(
        "--baseline-km",
        type=float,
        default=config.BASELINE_RULE_KM,
        help=f"BASELINE_5KM alert distance threshold in km (default: {config.BASELINE_RULE_KM})",
    )
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=DEFAULT_PROB_ESCALATE_THRESHOLD,
        help=f"PROB_RULE ESCALATE threshold on p_within_1km (default: {DEFAULT_PROB_ESCALATE_THRESHOLD})",
    )
    parser.add_argument(
        "--watch-threshold",
        type=float,
        default=DEFAULT_PROB_WATCH_THRESHOLD,
        help=f"PROB_RULE WATCH threshold on p_within_1km (default: {DEFAULT_PROB_WATCH_THRESHOLD})",
    )
    parser.add_argument(
        "--show-sweep",
        action="store_true",
        help="Print PROB_RULE threshold tuning sweep diagnostics on events.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    alerts_df, eval_summary, alerts_path, is_temp_sample = run_c1_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        baseline_rule_km=args.baseline_km,
        prob_escalate_threshold=args.prob_threshold,
        prob_watch_threshold=args.watch_threshold,
    )

    if is_temp_sample:
        print("=" * 78)
        print("NOTICE: Running on TEMPORARY SAMPLE DATA (data/sample/) for development.")
        print("These numbers are for code verification ONLY â€” NOT real evaluation results.")
        print("=" * 78)

    print(f"Wrote alerts.csv -> {alerts_path} ({len(alerts_df)} rows)")
    print("\nStatus breakdown by method (all decision epochs):")
    print(pd.crosstab(alerts_df["method"], alerts_df["status"]))

    in_dir, _ = resolve_input_dir(args.input_dir)
    conj_df = pd.read_csv(in_dir / "conjunctions.csv")
    print("\nSanity checks:")
    for msg in run_sanity_checks(alerts_df, conj_df):
        print(" ", msg)

    if eval_summary is not None:
        print(
            f"\nTruth-based scoring against events.csv "
            f"(real event = true_miss_km < {eval_summary['screen_radius_km']} km; "
            f"HERO event_id={eval_summary['hero_event_id']}, "
            f"true_miss={eval_summary['hero_true_miss_km']} km):"
        )
        for mode, methods in eval_summary["by_mode"].items():
            print(f"\n  Mode: {mode}")
            for method_name, stats in methods.items():
                print(
                    f"    {method_name:<12} | alerts={stats['alerts_raised']:>2} "
                    f"(true={stats['true_alerts']:>2}, false={stats['false_alerts']:>2}) | "
                    f"missed_real={stats['missed_real_events']:>2} | "
                    f"downgraded={stats['downgraded_encounters']:>2} | "
                    f"hero_lead_min={stats['hero_lead_time_min']}"
                )

        if args.show_sweep and (in_dir / "events.csv").exists():
            events_df = pd.read_csv(in_dir / "events.csv")
            print("\nPROB_RULE threshold sweep:")
            print(sweep_prob_thresholds(conj_df, events_df).to_string(index=False))


if __name__ == "__main__":
    main()
