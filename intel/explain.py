"""Role C (Muskan) - Task C4: Plain-English explainable collision risk alerts.

Reads:
    - data/out/alerts.csv (required; from Task C1 / C5)
    - conjunctions.csv (required; from Role B in data/out/, or temporary data/sample/)
    - tracks.parquet (optional; sensor contributions & observation counts per mode)
    - data/out/anomalies.csv (optional; prior manoeuvre anomaly context from Task C2)
    - data/out/schedule.csv & lidar_candidates.parquet (optional; causal LiDAR return
      counts from Task C3 for FUSED_LIDAR alerts)
    - objects.csv (optional; object display names alongside integer object_ids)

NEVER reads ground-truth files (`events.csv` or `truth.parquet`).

Writes:
    - data/out/explanations.json matching the exact Section 9 DATA CONTRACT:
      {
          "<alert_id>": {
              "text": "<plain-English explanation built strictly from facts>",
              "facts": { ... }
          }
      }

Honesty & non-fabrication rules:
    - Generates explanations for every ESCALATE, WATCH, and DOWNGRADED alert.
    - Every number comes directly from alerts.csv, conjunctions.csv, tracks.parquet,
      anomalies.csv, or schedule.csv + lidar_candidates.parquet.
    - Whenever optional supporting data is unavailable (or not applicable to the
      track mode, e.g. LiDAR returns in CAT_ONLY / FUSED_NO_LIDAR), the fact is
      stored as `null` and the text explicitly states that it is unavailable or
      not used — values are never invented.

Usage:
    python -m intel.explain
    python -m intel.explain --input-dir data/sample --output-dir data/out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Ensure repository root is importable when run as a script or module.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402

# Exact Section 9 DATA CONTRACT columns
ALERTS_REQUIRED_COLS = [
    "alert_id",
    "conj_id",
    "method",
    "status",
    "risk_score",
    "first_flag_sec",
    "lead_time_min",
]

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

TRACKS_MIN_COLS = ["mode", "t_sec", "object_id", "sigma_km", "n_obs", "sensors"]
ANOMALIES_MIN_COLS = ["anomaly_id", "object_id", "t_detect_sec", "score", "kind", "method"]
SCHEDULE_MIN_COLS = ["slot_id", "t_sec", "object_id", "priority_score", "reason"]
LIDAR_CAND_MIN_COLS = ["slot_id", "t_sec", "object_id", "detected"]

DEFAULT_EXPLAINED_STATUSES = ("ESCALATE", "WATCH", "DOWNGRADED")
VALID_STATUSES = {"ESCALATE", "WATCH", "DOWNGRADED", "CLEAR", "UNAVAILABLE"}
VALID_METHODS = {"BASELINE_5KM", "PROB_RULE", "LEARNED"}

SENSOR_CODE_LABELS = {
    "R": "radar",
    "O": "optical",
    "L": "LiDAR",
}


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


def validate_alerts_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate `alerts.csv` against Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("alerts.csv is empty; cannot generate alert explanations.")

    missing = [c for c in ALERTS_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"alerts.csv is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()
    if out["alert_id"].isna().any():
        raise ValueError("alerts.csv contains missing/NaN alert_id values.")
    if out["alert_id"].duplicated().any():
        raise ValueError("alerts.csv contains duplicate alert_id values.")

    if out["conj_id"].isna().any():
        raise ValueError("alerts.csv contains missing/NaN conj_id values.")
    if not pd.api.types.is_integer_dtype(out["conj_id"]):
        for v in out["conj_id"].tolist():
            if not _is_valid_id_value(v):
                raise ValueError(f"alerts.csv contains invalid conj_id {v!r}.")

    for col in ("method", "status"):
        if out[col].isna().any():
            raise ValueError(f"alerts.csv contains missing/NaN values in '{col}'.")
        out[col] = out[col].astype(str)

    invalid_methods = set(out["method"].unique()) - VALID_METHODS
    if invalid_methods:
        raise ValueError(f"alerts.csv contains unknown method(s): {sorted(invalid_methods)}")

    invalid_statuses = set(out["status"].unique()) - VALID_STATUSES
    if invalid_statuses:
        raise ValueError(f"alerts.csv contains unknown status(es): {sorted(invalid_statuses)}")

    out["risk_score"] = pd.to_numeric(out["risk_score"], errors="coerce")
    unavailable = (
        out["method"].eq("PROB_RULE")
        & out["status"].eq("UNAVAILABLE")
    )
    if (out.loc[~unavailable, "risk_score"].isna().any()
            or not np.isfinite(out.loc[~unavailable, "risk_score"].to_numpy(dtype=float)).all()):
        raise ValueError("alerts.csv contains missing or non-finite risk_score values outside unavailable PROB_RULE rows.")
    if out.loc[unavailable, "risk_score"].notna().any():
        raise ValueError("UNAVAILABLE PROB_RULE rows must have null risk_score.")
    if (out["status"].eq("UNAVAILABLE") & ~unavailable).any():
        raise ValueError("UNAVAILABLE status is only valid for PROB_RULE.")

    out["first_flag_sec"] = pd.to_numeric(out["first_flag_sec"], errors="coerce")
    out["lead_time_min"] = pd.to_numeric(out["lead_time_min"], errors="coerce")
    return out


def validate_conjunctions_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate `conjunctions.csv` against Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("conjunctions.csv is empty; cannot explain alerts.")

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

    for col in (
        "decision_t_sec",
        "obj_a",
        "obj_b",
        "tca_sec",
        "miss_km_est",
        "rel_speed_kms",
        "sigma_km",
    ):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any() or not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"conjunctions.csv contains missing or non-finite values in '{col}'."
            )

    out["p_within_1km"] = pd.to_numeric(out["p_within_1km"], errors="coerce")
    out["probability_status"] = out["probability_status"].astype(str).str.strip().str.upper()
    if not out["probability_status"].isin({"AVAILABLE", "UNAVAILABLE"}).all():
        raise ValueError("conjunctions.csv contains invalid probability_status.")
    available = out["probability_status"].eq("AVAILABLE")
    unavailable = out["probability_status"].eq("UNAVAILABLE")
    if out.loc[available, "p_within_1km"].isna().any():
        raise ValueError("AVAILABLE probability rows must contain p_within_1km.")
    if out.loc[unavailable, "p_within_1km"].notna().any():
        raise ValueError("UNAVAILABLE probability rows must have null p_within_1km.")
    p_available = out.loc[available, "p_within_1km"].to_numpy(dtype=float)
    if not np.isfinite(p_available).all():
        raise ValueError("Available probabilities must be finite.")

    if (out["miss_km_est"] < 0.0).any():
        raise ValueError("conjunctions.csv contains negative miss_km_est values.")
    if (out["sigma_km"] <= 0.0).any():
        raise ValueError("conjunctions.csv contains non-positive sigma_km values.")
    if ((out.loc[available, "p_within_1km"] < 0.0) | (out.loc[available, "p_within_1km"] > 1.0)).any():
        raise ValueError("conjunctions.csv contains p_within_1km outside [0.0, 1.0].")

    out["obj_a"] = out["obj_a"].astype(int)
    out["obj_b"] = out["obj_b"].astype(int)
    return out


def decode_sensor_codes(sensor_text: object) -> List[str]:
    """Decode compact track sensor code text (e.g. 'R', 'RO', 'ROL') into readable names."""
    if sensor_text is None or pd.isna(sensor_text):
        return []
    raw = str(sensor_text).strip().upper()
    if not raw:
        return []
    labels: List[str] = []
    for ch in ("R", "O", "L"):
        if ch in raw:
            labels.append(SENSOR_CODE_LABELS[ch])
    return labels


def _format_sensor_list(labels: Sequence[str]) -> str:
    """Format sensor labels naturally: 'radar', 'radar and optical', 'radar, optical, and LiDAR'."""
    items = list(labels)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _build_track_index(
    tracks_df: Optional[pd.DataFrame],
) -> Optional[Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Index tracks by `(mode, object_id)` -> sorted `(t_sec, n_obs, sigma_km, sensors)`."""
    if tracks_df is None or tracks_df.empty:
        return None

    missing = [c for c in TRACKS_MIN_COLS if c not in tracks_df.columns]
    if missing:
        raise ValueError(
            f"tracks.parquet is missing required columns for explanations: {missing}"
        )

    index: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    work = tracks_df[TRACKS_MIN_COLS].copy()
    work["mode"] = work["mode"].astype(str)
    work["object_id"] = pd.to_numeric(work["object_id"], errors="raise").astype(int)
    work["t_sec"] = pd.to_numeric(work["t_sec"], errors="raise").astype(float)
    work["n_obs"] = pd.to_numeric(work["n_obs"], errors="raise").astype(int)
    work["sigma_km"] = pd.to_numeric(work["sigma_km"], errors="raise").astype(float)

    for (mode, oid), grp in work.groupby(["mode", "object_id"], sort=False):
        g = grp.sort_values("t_sec")
        index[(str(mode), int(oid))] = (
            g["t_sec"].to_numpy(dtype=float),
            g["n_obs"].to_numpy(dtype=int),
            g["sigma_km"].to_numpy(dtype=float),
            g["sensors"].to_numpy(dtype=object),
        )
    return index


def _lookup_track_snapshot(
    track_index: Optional[
        Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ],
    mode: str,
    oid: int,
    decision_t_sec: float,
) -> Optional[Tuple[int, float, List[str]]]:
    """Return latest causal `(n_obs, sigma_km, sensors_list)` at `t_sec <= decision_t_sec`."""
    if track_index is None:
        return None
    entry = track_index.get((mode, int(oid)))
    if entry is None:
        return None
    t_arr, n_obs_arr, sig_arr, sens_arr = entry
    pos = int(np.searchsorted(t_arr, decision_t_sec, side="right")) - 1
    if pos < 0:
        return None
    return (
        int(n_obs_arr[pos]),
        round(float(sig_arr[pos]), 4),
        decode_sensor_codes(sens_arr[pos]),
    )


def _build_anomaly_index(
    anomalies_df: Optional[pd.DataFrame],
) -> Optional[Dict[int, List[Dict[str, object]]]]:
    """Index anomalies by `object_id` sorted by `t_detect_sec`."""
    if anomalies_df is None:
        return None

    missing = [c for c in ANOMALIES_MIN_COLS if c not in anomalies_df.columns]
    if missing:
        raise ValueError(
            f"anomalies.csv is missing required DATA CONTRACT columns: {missing}"
        )

    index: Dict[int, List[Dict[str, object]]] = {}
    if anomalies_df.empty:
        return index

    for row in anomalies_df.sort_values("t_detect_sec").itertuples(index=False):
        oid = int(row.object_id)
        index.setdefault(oid, []).append(
            {
                "anomaly_id": int(row.anomaly_id),
                "object_id": oid,
                "t_detect_sec": round(float(row.t_detect_sec), 2),
                "score": round(float(row.score), 4),
                "kind": str(row.kind),
                "method": str(row.method),
            }
        )
    return index


def _build_lidar_index(
    schedule_df: Optional[pd.DataFrame],
    lidar_candidates_df: Optional[pd.DataFrame],
) -> Tuple[Optional[Dict[int, np.ndarray]], Optional[Dict[int, np.ndarray]]]:
    """Build causal sorted timestamp arrays for scheduled LiDAR slots and detected returns.

    Returns:
        `(scheduled_slot_times_by_obj, detected_return_times_by_obj)`
        Either element is `None` if its required input table was not supplied.
    """
    if schedule_df is None:
        return None, None

    missing_sched = [c for c in SCHEDULE_MIN_COLS if c not in schedule_df.columns]
    if missing_sched:
        raise ValueError(
            f"schedule.csv is missing required DATA CONTRACT columns: {missing_sched}"
        )

    sched_times: Dict[int, np.ndarray] = {}
    if not schedule_df.empty:
        for oid, grp in schedule_df.groupby("object_id", sort=False):
            sched_times[int(oid)] = np.sort(grp["t_sec"].to_numpy(dtype=float))

    if lidar_candidates_df is None:
        return sched_times, None

    missing_lc = [c for c in LIDAR_CAND_MIN_COLS if c not in lidar_candidates_df.columns]
    if missing_lc:
        raise ValueError(
            f"lidar_candidates.parquet is missing required columns: {missing_lc}"
        )

    det_times: Dict[int, np.ndarray] = {}
    if not schedule_df.empty and not lidar_candidates_df.empty:
        joined = schedule_df[["slot_id", "t_sec", "object_id"]].merge(
            lidar_candidates_df[["slot_id", "object_id", "detected"]],
            on=["slot_id", "object_id"],
            how="inner",
        )
        hits = joined[joined["detected"] == 1]
        for oid, grp in hits.groupby("object_id", sort=False):
            det_times[int(oid)] = np.sort(grp["t_sec"].to_numpy(dtype=float))

    return sched_times, det_times


def _count_causal_times(
    times_by_obj: Optional[Dict[int, np.ndarray]],
    obj_a: int,
    obj_b: int,
    decision_t_sec: float,
) -> Optional[int]:
    """Count timestamps <= decision_t_sec across obj_a and obj_b (returns None if unavailable)."""
    if times_by_obj is None:
        return None
    total = 0
    for oid in ({int(obj_a), int(obj_b)}):
        arr = times_by_obj.get(oid)
        if arr is not None and len(arr) > 0:
            total += int(np.searchsorted(arr, decision_t_sec, side="right"))
    return total


def _build_object_name_map(objects_df: Optional[pd.DataFrame]) -> Dict[int, str]:
    """Optional lookup `object_id -> name` from objects.csv (never fails if absent)."""
    if objects_df is None or objects_df.empty:
        return {}
    if "object_id" not in objects_df.columns or "name" not in objects_df.columns:
        return {}
    return {
        int(row.object_id): str(row.name)
        for row in objects_df[["object_id", "name"]].dropna().itertuples(index=False)
    }


def _format_object_ref(oid: int, name: Optional[str]) -> str:
    """Format object identifier as 'object 0 (NAME)' or 'object 0'."""
    if name:
        return f"object {oid} ({name})"
    return f"object {oid}"


def _build_explanation_text(facts: Dict[str, object]) -> str:
    """Render deterministic, plain-English explanation strictly from `facts`."""
    method = str(facts["method"])
    status = str(facts["status"])
    mode = str(facts["mode"])
    obj_a_ref = _format_object_ref(int(facts["obj_a"]), facts["obj_a_name"])
    obj_b_ref = _format_object_ref(int(facts["obj_b"]), facts["obj_b_name"])

    miss = float(facts["miss_km_est"])
    sigma = float(facts["sigma_km"])
    rel_speed = float(facts["rel_speed_kms"])
    p_1km = facts["p_within_1km"]
    risk_score = facts["risk_score"]
    baseline_km = float(config.BASELINE_RULE_KM)
    screen_km = float(config.SCREEN_RADIUS_KM)

    sentences: List[str] = []

    # 1. Why the alert was generated (or downgraded)
    if status == "DOWNGRADED":
        sentences.append(
            f"DOWNGRADED alert ({method}, {mode}) between {obj_a_ref} and {obj_b_ref}: "
            f"Baseline {baseline_km:.1f} km rule would alert because estimated miss is "
            f"{miss:.2f} km, but estimated probability within {screen_km:.1f} km is low "
            f"({p_1km:.2f}) with combined uncertainty +/-{sigma:.2f} km."
        )
    elif method == "BASELINE_5KM" and status == "ESCALATE":
        sentences.append(
            f"ESCALATE alert (BASELINE_5KM, {mode}) between {obj_a_ref} and {obj_b_ref}: "
            f"Estimated miss distance {miss:.2f} km is below the {baseline_km:.1f} km "
            f"legacy distance threshold."
        )
    elif method == "PROB_RULE" and status == "UNAVAILABLE":
        sentences.append(
            f"UNAVAILABLE probability result ({method}, {mode}) between "
            f"{obj_a_ref} and {obj_b_ref}: a validated collision probability "
            "is not available, so no probability-based risk score was generated."
        )
    elif method == "PROB_RULE" and status == "ESCALATE":
        sentences.append(
            f"ESCALATE alert (PROB_RULE, {mode}) between {obj_a_ref} and {obj_b_ref}: "
            f"High estimated collision probability ({p_1km:.2f}) within {screen_km:.1f} km."
        )
    elif method == "PROB_RULE" and status == "WATCH":
        sentences.append(
            f"WATCH alert (PROB_RULE, {mode}) between {obj_a_ref} and {obj_b_ref}: "
            f"Moderate estimated collision probability ({p_1km:.2f}) within {screen_km:.1f} km "
            f"requires monitoring."
        )
    elif method == "LEARNED":
        sentences.append(
            f"{status} alert (LEARNED, {mode}) between {obj_a_ref} and {obj_b_ref}: "
            f"Model risk score is {risk_score:.2f}."
        )
    else:
        sentences.append(
            f"{status} alert ({method}, {mode}) between {obj_a_ref} and {obj_b_ref}."
        )

    # 2. Estimated miss distance, uncertainty, relative speed, and probability
    probability_text = (
        f"{p_1km:.2f}" if p_1km is not None else "unavailable"
    )
    sentences.append(
        f"Predicted miss {miss:.2f} km (combined uncertainty +/-{sigma:.2f} km, "
        f"relative speed {rel_speed:.2f} km/s). Probability the true miss is under "
        f"{screen_km:.1f} km: {probability_text}."
    )

    # 3. Supporting sensor observations (honestly distinguishing measured vs unavailable)
    sensors_available = bool(facts["sensors_available"])
    sensors_list = facts["sensors_contributing"]
    n_obs_total = facts["n_obs_total"]
    lidar_returns = facts["lidar_returns_pre_decision"]
    lidar_slots = facts["lidar_scheduled_slots_pre_decision"]

    if not sensors_available:
        sentences.append("Supporting sensors: track sensor data unavailable.")
    elif not sensors_list:
        sentences.append(
            f"Supporting sensors: public catalogue prediction only (no direct sensor "
            f"observations in {mode} mode)."
        )
    else:
        sensor_str = _format_sensor_list(sensors_list)
        obs_part = (
            f"{n_obs_total} fused observations across both objects"
            if n_obs_total is not None
            else "observation count unavailable"
        )
        lidar_part = ""
        if mode == "FUSED_LIDAR":
            if lidar_returns is not None:
                lidar_part = f", including {lidar_returns} detected LiDAR return(s) before decision time"
            elif lidar_slots is not None:
                lidar_part = (
                    f", with {lidar_slots} scheduled LiDAR slot(s) before decision time "
                    "(detected return count unavailable)"
                )
        sentences.append(f"Seen by {sensor_str} ({obs_part}{lidar_part}).")

    # 4. Manoeuvre anomaly context (from C2 anomalies.csv, strictly causal)
    if not facts["anomalies_checked"]:
        sentences.append("Manoeuvre anomaly check: anomaly data unavailable.")
    else:
        prior_anoms = facts["prior_anomalies"] or []
        if prior_anoms:
            anom_desc = ", ".join(
                f"object {a['object_id']} ({a['kind']} detected at t={a['t_detect_sec']:.0f} s)"
                for a in prior_anoms
            )
            sentences.append(f"Prior manoeuvre anomaly context: {anom_desc}.")
        else:
            sentences.append(
                "Prior manoeuvre anomaly context: no manoeuvre anomalies detected on either "
                "object before decision time."
            )

    # 5. Warning / lead time (explicitly distinguishing available vs not applicable)
    lead_min = facts["lead_time_min"]
    first_flag_sec = facts["first_flag_sec"]
    tca_sec = float(facts["tca_sec"])
    decision_t_sec = float(facts["decision_t_sec"])
    if lead_min is not None and first_flag_sec is not None:
        sentences.append(
            f"Flagged {float(lead_min):.1f} minutes before estimated closest approach "
            f"(first flag at t={float(first_flag_sec):.0f} s, estimated TCA at t={tca_sec:.0f} s)."
        )
    else:
        sentences.append(
            f"Warning lead time: not applicable because status is {status} (not escalated; "
            f"decision at t={decision_t_sec:.0f} s, estimated TCA at t={tca_sec:.0f} s)."
        )

    return " ".join(sentences)


def generate_explanations(
    alerts_df: pd.DataFrame,
    conjunctions_df: pd.DataFrame,
    tracks_df: Optional[pd.DataFrame] = None,
    anomalies_df: Optional[pd.DataFrame] = None,
    schedule_df: Optional[pd.DataFrame] = None,
    lidar_candidates_df: Optional[pd.DataFrame] = None,
    objects_df: Optional[pd.DataFrame] = None,
    statuses: Iterable[str] = DEFAULT_EXPLAINED_STATUSES,
    is_temp_sample_data: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Generate plain-English explanations keyed by `str(alert_id)`.

    Never accesses ground truth (`events.csv` or `truth.parquet`).
    """
    alerts = validate_alerts_df(alerts_df)
    conj = validate_conjunctions_df(conjunctions_df)

    status_set = {str(s) for s in statuses}
    target_alerts = alerts[alerts["status"].isin(status_set)].copy()

    # Build fast conj_id lookup preserving exact int/str IDs
    conj_lookup: Dict[object, pd.Series] = {}
    for _, crow in conj.iterrows():
        conj_lookup[_normalize_scalar_id(crow["conj_id"])] = crow

    track_index = _build_track_index(tracks_df)
    anomaly_index = _build_anomaly_index(anomalies_df)
    sched_times, det_times = _build_lidar_index(schedule_df, lidar_candidates_df)
    obj_names = _build_object_name_map(objects_df)

    explanations: Dict[str, Dict[str, object]] = {}

    for _, arow in target_alerts.sort_values("alert_id").iterrows():
        alert_id = _normalize_scalar_id(arow["alert_id"])
        conj_id = _normalize_scalar_id(arow["conj_id"])

        if conj_id not in conj_lookup:
            raise ValueError(
                f"Alert {alert_id!r} references conj_id={conj_id!r}, which is missing from "
                "conjunctions.csv."
            )
        crow = conj_lookup[conj_id]

        mode = str(crow["mode"])
        obj_a = int(crow["obj_a"])
        obj_b = int(crow["obj_b"])
        decision_t_sec = float(crow["decision_t_sec"])
        tca_sec = float(crow["tca_sec"])

        # Causal track snapshot for obj_a and obj_b in this mode
        snap_a = _lookup_track_snapshot(track_index, mode, obj_a, decision_t_sec)
        snap_b = _lookup_track_snapshot(track_index, mode, obj_b, decision_t_sec)

        sensors_available = snap_a is not None or snap_b is not None
        if sensors_available:
            combined_sensors: List[str] = []
            for label in ("radar", "optical", "LiDAR"):
                in_a = snap_a is not None and label in snap_a[2]
                in_b = snap_b is not None and label in snap_b[2]
                if in_a or in_b:
                    combined_sensors.append(label)
            n_obs_a = snap_a[0] if snap_a is not None else None
            n_obs_b = snap_b[0] if snap_b is not None else None
            n_obs_total = (
                (n_obs_a + n_obs_b)
                if (n_obs_a is not None and n_obs_b is not None)
                else (n_obs_a if n_obs_a is not None else n_obs_b)
            )
            sigma_obj_a = snap_a[1] if snap_a is not None else None
            sigma_obj_b = snap_b[1] if snap_b is not None else None
        else:
            combined_sensors = None  # type: ignore[assignment]
            n_obs_a = None
            n_obs_b = None
            n_obs_total = None
            sigma_obj_a = None
            sigma_obj_b = None

        # Causal LiDAR counts ONLY for FUSED_LIDAR mode (honest: other modes did not use LiDAR)
        if mode == "FUSED_LIDAR":
            lidar_slots = _count_causal_times(sched_times, obj_a, obj_b, decision_t_sec)
            lidar_returns = _count_causal_times(det_times, obj_a, obj_b, decision_t_sec)
        else:
            lidar_slots = None
            lidar_returns = None

        # Causal anomaly context (t_detect_sec <= decision_t_sec)
        anomalies_checked = anomaly_index is not None
        prior_anomalies: Optional[List[Dict[str, object]]] = None
        if anomaly_index is not None:
            found: List[Dict[str, object]] = []
            for oid in sorted({obj_a, obj_b}):
                for rec in anomaly_index.get(oid, []):
                    if float(rec["t_detect_sec"]) <= decision_t_sec:
                        found.append(rec)
            prior_anomalies = found

        first_flag_sec = (
            round(float(arow["first_flag_sec"]), 2)
            if pd.notna(arow["first_flag_sec"])
            else None
        )
        lead_time_min = (
            round(float(arow["lead_time_min"]), 2)
            if pd.notna(arow["lead_time_min"])
            else None
        )

        facts: Dict[str, object] = {
            "alert_id": alert_id,
            "conj_id": conj_id,
            "method": str(arow["method"]),
            "status": str(arow["status"]),
            "mode": mode,
            "obj_a": obj_a,
            "obj_b": obj_b,
            "obj_a_name": obj_names.get(obj_a),
            "obj_b_name": obj_names.get(obj_b),
            "decision_t_sec": round(decision_t_sec, 2),
            "tca_sec": round(tca_sec, 2),
            "miss_km_est": round(float(crow["miss_km_est"]), 4),
            "sigma_km": round(float(crow["sigma_km"]), 4),
            "sigma_obj_a_km": sigma_obj_a,
            "sigma_obj_b_km": sigma_obj_b,
            "rel_speed_kms": round(float(crow["rel_speed_kms"]), 3),
            "p_within_1km": (
                round(float(crow["p_within_1km"]), 6)
                if pd.notna(crow["p_within_1km"]) else None
            ),
            "risk_score": (
                round(float(arow["risk_score"]), 6)
                if pd.notna(arow["risk_score"]) else None
            ),
            "first_flag_sec": first_flag_sec,
            "lead_time_min": lead_time_min,
            "sensors_available": sensors_available,
            "sensors_contributing": combined_sensors,
            "n_obs_obj_a": n_obs_a,
            "n_obs_obj_b": n_obs_b,
            "n_obs_total": n_obs_total,
            "lidar_scheduled_slots_pre_decision": lidar_slots,
            "lidar_returns_pre_decision": lidar_returns,
            "anomalies_checked": anomalies_checked,
            "prior_anomalies": prior_anomalies,
            "is_temp_sample_data": bool(is_temp_sample_data),
        }

        explanations[str(alert_id)] = {
            "text": _build_explanation_text(facts),
            "facts": facts,
        }

    return explanations


def run_sanity_checks(
    explanations: Dict[str, Dict[str, object]],
    alerts_df: pd.DataFrame,
    conjunctions_df: pd.DataFrame,
    statuses: Iterable[str] = DEFAULT_EXPLAINED_STATUSES,
) -> List[str]:
    """Run 3 core sanity checks on generated explanations.json (Section 0 / Section 13)."""
    checks: List[str] = []
    status_set = {str(s) for s in statuses}
    expected_alerts = alerts_df[alerts_df["status"].isin(status_set)]

    # Check 1: Exact Section 9 structure and 100% coverage of target alerts
    expected_keys = {str(_normalize_scalar_id(v)) for v in expected_alerts["alert_id"].tolist()}
    actual_keys = set(explanations.keys())
    assert actual_keys == expected_keys, (
        f"Alert coverage mismatch: expected {len(expected_keys)} keys, got {len(actual_keys)}."
    )
    for k, entry in explanations.items():
        assert set(entry.keys()) == {"text", "facts"}, (
            f"Explanation {k} must have exact keys {{'text', 'facts'}}, got {entry.keys()}."
        )
        assert isinstance(entry["text"], str) and len(entry["text"].strip()) > 0, (
            f"Explanation {k} has empty text."
        )
        assert isinstance(entry["facts"], dict), f"Explanation {k} facts must be a dict."
    checks.append(
        f"[PASS] Schema & coverage check: {len(explanations)} explanations cover 100% of {sorted(status_set)} alerts."
    )

    # Check 2: Numerical faithfulness against source alerts.csv & conjunctions.csv
    conj_by_id = {
        _normalize_scalar_id(row["conj_id"]): row
        for _, row in conjunctions_df.iterrows()
    }
    for _, arow in expected_alerts.iterrows():
        aid_key = str(_normalize_scalar_id(arow["alert_id"]))
        facts = explanations[aid_key]["facts"]
        crow = conj_by_id[_normalize_scalar_id(arow["conj_id"])]
        assert np.isclose(float(facts["miss_km_est"]), float(crow["miss_km_est"]), atol=1e-4)
        assert np.isclose(float(facts["sigma_km"]), float(crow["sigma_km"]), atol=1e-4)
        fact_probability = facts["p_within_1km"]
        source_probability = crow["p_within_1km"]
        if pd.isna(source_probability):
            assert fact_probability is None, "Unavailable probability must remain null in explanations."
        else:
            assert fact_probability is not None
            assert np.isclose(float(fact_probability), float(source_probability), atol=1e-6)
        assert int(facts["obj_a"]) == int(crow["obj_a"])
        assert int(facts["obj_b"]) == int(crow["obj_b"])
    checks.append(
        "[PASS] Fact faithfulness check: miss_km_est, sigma_km, p_within_1km, and object IDs match source tables."
    )

    # Check 3: Strict JSON serialization (no NaN/Inf) and zero ground-truth fields
    serialized = json.dumps(explanations, allow_nan=False)
    assert "true_miss_km" not in serialized, "Ground-truth field 'true_miss_km' leaked into explanations."
    checks.append(
        "[PASS] JSON & no-truth-leakage check: valid strict JSON (no NaN/Inf) and zero ground-truth fields."
    )

    return checks


def resolve_source_dir(requested_dir: Optional[Path]) -> Tuple[Path, bool]:
    """Resolve directory containing Role A/B tables (`conjunctions.csv`, `tracks.parquet`, etc.)."""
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


def run_c4_pipeline(
    input_dir: Optional[Path] = None,
    output_dir: Path = config.OUT_DIR,
    alerts_path: Optional[Path] = None,
    statuses: Iterable[str] = DEFAULT_EXPLAINED_STATUSES,
) -> Tuple[Dict[str, Dict[str, object]], Path, bool]:
    """Run Task C4 end-to-end: read alerts + context, write explanations.json, verify checks."""
    out_dir = Path(output_dir)
    src_dir, is_temp_sample = resolve_source_dir(input_dir)

    resolved_alerts_path = Path(alerts_path) if alerts_path is not None else (out_dir / "alerts.csv")
    if not resolved_alerts_path.exists():
        raise FileNotFoundError(
            f"Required alerts file not found: {resolved_alerts_path}. "
            "Run Task C1 (`python -m intel.alerts`) first."
        )

    conj_path = src_dir / "conjunctions.csv"
    if not conj_path.exists():
        raise FileNotFoundError(f"Required conjunctions file not found: {conj_path}")

    alerts_df = pd.read_csv(resolved_alerts_path)
    conj_df = pd.read_csv(conj_path)

    # Optional context tables (gracefully omitted if unavailable — never invented)
    tracks_path = src_dir / "tracks.parquet"
    tracks_df = pd.read_parquet(tracks_path) if tracks_path.exists() else None

    objects_path = src_dir / "objects.csv"
    objects_df = pd.read_csv(objects_path) if objects_path.exists() else None

    lidar_cand_path = src_dir / "lidar_candidates.parquet"
    lidar_cand_df = pd.read_parquet(lidar_cand_path) if lidar_cand_path.exists() else None

    # Role C outputs (C2 anomalies.csv, C3 schedule.csv) live in output_dir
    anomalies_path = out_dir / "anomalies.csv"
    anomalies_df = pd.read_csv(anomalies_path) if anomalies_path.exists() else None

    schedule_path = out_dir / "schedule.csv"
    schedule_df = pd.read_csv(schedule_path) if schedule_path.exists() else None

    explanations = generate_explanations(
        alerts_df=alerts_df,
        conjunctions_df=conj_df,
        tracks_df=tracks_df,
        anomalies_df=anomalies_df,
        schedule_df=schedule_df,
        lidar_candidates_df=lidar_cand_df,
        objects_df=objects_df,
        statuses=statuses,
        is_temp_sample_data=is_temp_sample,
    )

    run_sanity_checks(explanations, alerts_df, conj_df, statuses=statuses)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "explanations.json"
    out_path.write_text(
        json.dumps(explanations, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return explanations, out_path, is_temp_sample


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task C4: Generate plain-English alert explanations (explanations.json)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing Role A/B context tables (conjunctions.csv, tracks.parquet, etc.). "
        "Defaults to data/out/ if present, otherwise falls back to data/sample/ with a warning.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUT_DIR,
        help=f"Directory containing Role C outputs (alerts.csv, anomalies.csv, schedule.csv) "
        f"and destination for explanations.json (default: {config.OUT_DIR}).",
    )
    parser.add_argument(
        "--alerts-path",
        type=Path,
        default=None,
        help="Optional explicit path to alerts.csv (defaults to <output-dir>/alerts.csv).",
    )
    parser.add_argument(
        "--include-clear",
        action="store_true",
        help="Also generate explanations for CLEAR rows (default: ESCALATE, WATCH, DOWNGRADED only).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    statuses = (
        ("ESCALATE", "WATCH", "DOWNGRADED", "CLEAR")
        if args.include_clear
        else DEFAULT_EXPLAINED_STATUSES
    )
    explanations, out_path, is_temp_sample = run_c4_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        alerts_path=args.alerts_path,
        statuses=statuses,
    )

    if is_temp_sample:
        print("=" * 78)
        print("NOTICE: Running on TEMPORARY SAMPLE DATA (data/sample/) for development.")
        print("These explanations reflect temporary mock inputs — NOT real sensor observations.")
        print("=" * 78)

    print(f"Wrote explanations.json -> {out_path} ({len(explanations)} explained alerts)")

    # Print one sample explanation per status (ESCALATE, WATCH, DOWNGRADED) for inspection
    seen_statuses: set = set()
    print("\nSample explanations:")
    for aid, entry in explanations.items():
        st = entry["facts"]["status"]
        method = entry["facts"]["method"]
        mode = entry["facts"]["mode"]
        key = (method, st)
        if key not in seen_statuses and (mode == "FUSED_LIDAR" or st == "WATCH"):
            seen_statuses.add(key)
            print(f"  [alert_id={aid} | {method} | {st} | {mode}]")
            print(f"    {entry['text']}")

    src_dir, _ = resolve_source_dir(args.input_dir)
    alerts_file = args.alerts_path if args.alerts_path is not None else (args.output_dir / "alerts.csv")
    alerts_df = pd.read_csv(alerts_file)
    conj_df = pd.read_csv(src_dir / "conjunctions.csv")
    print("\nSanity checks:")
    for msg in run_sanity_checks(explanations, alerts_df, conj_df, statuses=statuses):
        print(" ", msg)


if __name__ == "__main__":
    main()
