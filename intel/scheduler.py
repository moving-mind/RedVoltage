"""Role C (Muskan) - Task C3: Intelligent cost-aware LiDAR scheduler.

Reads:
    - lidar_candidates.parquet (from Role A, or temporary sample in data/sample/)
    - conjunctions.csv (from Role B, pre-LiDAR risk mode: FUSED_NO_LIDAR else CAT_ONLY)
    - tracks.parquet (from Role B, pre-LiDAR uncertainty mode: FUSED_NO_LIDAR else CAT_ONLY)
    - events.csv & truth.parquet (ONLY for post-hoc evaluation & baseline comparison;
      NEVER used for scheduling decisions)

Writes:
    - data/out/schedule.csv with exact Section 9 DATA CONTRACT columns:
      slot_id, t_sec, object_id, priority_score, reason

Scheduling constraint (Section 8):
    - Single steerable LiDAR beam: AT MOST ONE visible object per 10-second slot.

Greedy priority rule (Task C3):
    For each slot `t_sec`, among all visible candidates in that slot:
      - If the object participates in one or more active conjunctions
        (`decision_t_sec <= t_sec <= tca_sec`) using pre-LiDAR tracks
        (`FUSED_NO_LIDAR` or `CAT_ONLY`):
            priority = max(p_within_1km) * current_sigma_km
      - Otherwise (object in no active conjunction):
            priority = small_sigma_weight * current_sigma_km
    After a detected LiDAR return (`detected == 1`), the scheduler causally reduces
    that object's effective uncertainty for subsequent slots (gradually recovering
    toward the track's baseline `sigma_km`), preventing beam lock-in on one object
    when multiple high-risk objects are simultaneously visible.

Baselines implemented for comparison:
    - GREEDY_PRIORITY : Cost-aware risk x uncertainty greedy scheduler (written to schedule.csv)
    - RANDOM          : Uniform random visible candidate per slot (seeded with SEED=42)
    - ROUND_ROBIN     : Fair least-recently-scheduled rotation among visible candidates

Usage:
    python -m intel.scheduler
    python -m intel.scheduler --input-dir data/sample --output-dir data/out
    python -m intel.scheduler --risk-mode CAT_ONLY
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ncx2

# Ensure repository root is importable when run as a script or module.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402

# Exact Section 9 DATA CONTRACT columns
LIDAR_CANDIDATES_REQUIRED_COLS = [
    "slot_id",
    "t_sec",
    "object_id",
    "x_km",
    "y_km",
    "z_km",
    "sigma_km",
    "detected",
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

SCHEDULE_OUTPUT_COLS = [
    "slot_id",
    "t_sec",
    "object_id",
    "priority_score",
    "reason",
]

# Pre-LiDAR risk modes only (never use FUSED_LIDAR to avoid circular scheduling leakage)
PREFERRED_RISK_MODES = ("FUSED_NO_LIDAR", "CAT_ONLY")

# Default scheduler hyperparameters
DEFAULT_SMALL_SIGMA_WEIGHT = 1e-3  # Small sigma-only weight when object has no active conjunction
DEFAULT_REVISIT_RECOVERY_S = 300.0  # Time (s) for post-LiDAR effective sigma to recover to track sigma
DEFAULT_POST_LIDAR_SIGMA_FLOOR_FRAC = 0.15
DEFAULT_EVAL_LIDAR_VALIDITY_S = 60.0  # Window (s) over which a LiDAR hit refines track state in proxy eval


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


def validate_lidar_candidates_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate `lidar_candidates.parquet` against the Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("lidar_candidates.parquet is empty; cannot build LiDAR schedule.")

    missing = [c for c in LIDAR_CANDIDATES_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"lidar_candidates.parquet is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()
    for col in LIDAR_CANDIDATES_REQUIRED_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any() or not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"lidar_candidates.parquet contains missing or non-finite values in '{col}'."
            )

    if (out["t_sec"] < 0.0).any():
        raise ValueError("lidar_candidates.parquet contains negative t_sec values.")
    if (out["sigma_km"] <= 0.0).any():
        raise ValueError("lidar_candidates.parquet contains non-positive sigma_km values.")
    if not set(out["detected"].astype(int).unique()).issubset({0, 1}):
        raise ValueError("lidar_candidates.parquet 'detected' column must contain only 0 or 1.")

    out["slot_id"] = out["slot_id"].astype(int)
    out["object_id"] = out["object_id"].astype(int)
    out["detected"] = out["detected"].astype(int)
    out["t_sec"] = out["t_sec"].astype(float)

    if out.duplicated(subset=["slot_id", "object_id"]).any():
        raise ValueError(
            "lidar_candidates.parquet contains duplicate (slot_id, object_id) entries."
        )

    # Every row sharing a slot_id must refer to the same slot timestamp
    t_per_slot = out.groupby("slot_id")["t_sec"].nunique()
    if (t_per_slot > 1).any():
        raise ValueError(
            "lidar_candidates.parquet has inconsistent t_sec values within the same slot_id."
        )

    return out.sort_values(["slot_id", "object_id"]).reset_index(drop=True)


def validate_tracks_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate `tracks.parquet` against the Section 9 DATA CONTRACT."""
    if df is None or df.empty:
        raise ValueError("tracks.parquet is empty; cannot compute object uncertainties.")

    missing = [c for c in TRACKS_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"tracks.parquet is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()
    if out["mode"].isna().any():
        raise ValueError("tracks.parquet contains missing/NaN values in column 'mode'.")
    if not all(isinstance(v, str) for v in out["mode"].tolist()):
        out["mode"] = out["mode"].astype(str)
    if (out["mode"].str.strip() == "").any():
        raise ValueError("tracks.parquet contains blank/whitespace values in column 'mode'.")

    for col in ["t_sec", "object_id", "x_km", "y_km", "z_km", "sigma_km"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any() or not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"tracks.parquet contains missing or non-finite values in '{col}'."
            )

    if (out["sigma_km"] <= 0.0).any():
        raise ValueError("tracks.parquet contains non-positive sigma_km values.")

    out["object_id"] = out["object_id"].astype(int)
    out["t_sec"] = out["t_sec"].astype(float)
    return out


def validate_conjunctions_df(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Validate `conjunctions.csv` against Section 9 (allows 0 rows if no conjunctions)."""
    if df is None:
        raise ValueError("conjunctions_df must be a DataFrame (may be empty if no conjunctions).")

    missing = [c for c in CONJUNCTIONS_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"conjunctions.csv is missing required DATA CONTRACT columns: {missing}"
        )

    out = df.copy()
    if out.empty:
        return out

    if out["conj_id"].isna().any():
        raise ValueError("conjunctions.csv contains missing/NaN conj_id values.")
    if not pd.api.types.is_integer_dtype(out["conj_id"]):
        for v in out["conj_id"].tolist():
            if not _is_valid_id_value(v):
                raise ValueError(f"conjunctions.csv contains invalid conj_id {v!r}.")

    if out["mode"].isna().any():
        raise ValueError("conjunctions.csv contains missing/NaN values in column 'mode'.")
    if not all(isinstance(v, str) for v in out["mode"].tolist()):
        out["mode"] = out["mode"].astype(str)
    if (out["mode"].str.strip() == "").any():
        raise ValueError("conjunctions.csv contains blank/whitespace values in column 'mode'.")

    for col in ["decision_t_sec", "obj_a", "obj_b", "tca_sec", "miss_km_est", "sigma_km"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any() or not np.isfinite(out[col].to_numpy(dtype=float)).all():
            raise ValueError(
                f"conjunctions.csv contains missing or non-finite values in '{col}'."
            )

    out["p_within_1km"] = pd.to_numeric(out["p_within_1km"], errors="coerce")
    out["probability_status"] = out["probability_status"].astype("string").str.strip().str.upper()

    if out["probability_status"].isna().any():
        raise ValueError("conjunctions.csv contains missing probability_status values.")

    valid_statuses = {"AVAILABLE", "UNAVAILABLE"}
    if not set(out["probability_status"].unique()).issubset(valid_statuses):
        raise ValueError("probability_status must be AVAILABLE or UNAVAILABLE.")

    available = out["probability_status"] == "AVAILABLE"
    unavailable = out["probability_status"] == "UNAVAILABLE"

    if out.loc[available, "p_within_1km"].isna().any():
        raise ValueError("AVAILABLE probability_status requires a non-null probability.")

    available_probs = out.loc[available, "p_within_1km"].to_numpy(dtype=float)
    if not np.isfinite(available_probs).all() or ((available_probs < 0.0) | (available_probs > 1.0)).any():
        raise ValueError("AVAILABLE p_within_1km values must be finite and within [0.0, 1.0].")

    if out.loc[unavailable, "p_within_1km"].notna().any():
        raise ValueError("UNAVAILABLE probability_status requires a null probability.")

    if (out["sigma_km"] <= 0.0).any():
        raise ValueError("conjunctions.csv contains non-positive sigma_km values.")

    out["obj_a"] = out["obj_a"].astype(int)
    out["obj_b"] = out["obj_b"].astype(int)
    return out


def _select_pre_lidar_mode(available_modes: Set[str], risk_mode: str = "auto") -> str:
    """Select a pre-LiDAR mode (FUSED_NO_LIDAR or CAT_ONLY) to avoid circular leakage."""
    if risk_mode != "auto":
        if risk_mode == "FUSED_LIDAR":
            raise ValueError(
                "risk_mode='FUSED_LIDAR' is disallowed for scheduling to avoid circular "
                "data leakage; use 'FUSED_NO_LIDAR', 'CAT_ONLY', or 'auto'."
            )
        if risk_mode not in available_modes:
            raise ValueError(
                f"Requested risk_mode='{risk_mode}' not found (available: {sorted(available_modes)})."
            )
        return risk_mode

    for cand in PREFERRED_RISK_MODES:
        if cand in available_modes:
            return cand

    raise ValueError(
        f"No pre-LiDAR risk mode ({PREFERRED_RISK_MODES}) found (available: {sorted(available_modes)})."
    )


def _build_sigma_lookup(
    tracks_mode_df: pd.DataFrame,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Build per-object sorted (t_sec, sigma_km) arrays for fast O(log T) lookup."""
    lookup: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for oid, grp in tracks_mode_df.groupby("object_id", sort=False):
        g = grp.sort_values("t_sec")
        lookup[int(oid)] = (
            g["t_sec"].to_numpy(dtype=float),
            g["sigma_km"].to_numpy(dtype=float),
        )
    return lookup


def _lookup_track_sigma(
    oid: int,
    t_sec: float,
    sigma_lookup: Dict[int, Tuple[np.ndarray, np.ndarray]],
    default_sigma_km: float = float(config.CATALOGUE_ERROR["start_sigma_km"]),
) -> float:
    """Return the latest causal track sigma_km at or before `t_sec` (or earliest if t < t0)."""
    entry = sigma_lookup.get(oid)
    if entry is None:
        return default_sigma_km
    t_arr, s_arr = entry
    pos = int(np.searchsorted(t_arr, t_sec, side="right")) - 1
    if pos < 0:
        return float(s_arr[0])
    return float(s_arr[pos])


def _build_conjunction_risk_index(
    conj_mode_df: pd.DataFrame,
) -> Dict[int, Dict[Tuple[int, int, int], Tuple[np.ndarray, float, np.ndarray]]]:
    """Index active conjunctions per object: obj_id -> encounter_key -> (dec_ts, tca, p_vals).

    Using `encounter_key = (min(obj_a, obj_b), max(obj_a, obj_b), round(tca_sec / 300))`
    allows O(log E) causal lookup of the most recent `p_within_1km` for each active
    conjunction involving `obj_id`.
    """
    index: Dict[int, Dict[Tuple[int, int, int], List[Tuple[float, float, float]]]] = {}
    if conj_mode_df.empty:
        return {}

    for row in conj_mode_df.itertuples(index=False):
        a, b = int(row.obj_a), int(row.obj_b)
        pair_lo, pair_hi = (a, b) if a <= b else (b, a)
        tca_bucket = int(round(float(row.tca_sec) / 300.0))
        enc_key = (pair_lo, pair_hi, tca_bucket)
        p_value = float(row.p_within_1km) if pd.notna(row.p_within_1km) else float("nan")
        rec = (float(row.decision_t_sec), float(row.tca_sec), p_value)
        for oid in (a, b):
            index.setdefault(oid, {}).setdefault(enc_key, []).append(rec)

    compiled: Dict[int, Dict[Tuple[int, int, int], Tuple[np.ndarray, float, np.ndarray]]] = {}
    for oid, enc_map in index.items():
        compiled[oid] = {}
        for enc_key, recs in enc_map.items():
            recs.sort(key=lambda r: r[0])
            dec_ts = np.array([r[0] for r in recs], dtype=float)
            max_tca = max(r[1] for r in recs)
            p_vals = np.array([r[2] for r in recs], dtype=float)
            compiled[oid][enc_key] = (dec_ts, max_tca, p_vals)
    return compiled


def _lookup_max_active_p(
    oid: int,
    t_sec: float,
    risk_index: Dict[int, Dict[Tuple[int, int, int], Tuple[np.ndarray, float, np.ndarray]]],
) -> Tuple[float, bool]:
    """Return `(max_p_within_1km, has_active_conjunction)` causally at slot time `t_sec`.

    An encounter is active if `t_sec <= tca_sec` and at least one risk screening
    decision has been produced at `decision_t_sec <= t_sec`.
    """
    enc_map = risk_index.get(oid)
    if not enc_map:
        return 0.0, False

    max_p = 0.0
    has_active = False
    for dec_ts, tca_sec, p_vals in enc_map.values():
        if t_sec > tca_sec:
            continue
        pos = int(np.searchsorted(dec_ts, t_sec, side="right")) - 1
        if pos < 0:
            continue
        has_active = True
        p_latest = float(p_vals[pos])
        if np.isfinite(p_latest) and p_latest > max_p:
            max_p = p_latest
    return max_p, has_active


def schedule_greedy(
    lidar_candidates_df: pd.DataFrame,
    conjunctions_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    risk_mode: str = "auto",
    small_sigma_weight: float = DEFAULT_SMALL_SIGMA_WEIGHT,
    revisit_recovery_s: float = DEFAULT_REVISIT_RECOVERY_S,
) -> pd.DataFrame:
    """Greedy cost-aware LiDAR scheduler (Task C3 primary strategy).

    At each 10-second slot, picks the single visible object maximizing:
        priority = max_p_within_1km * current_sigma_km   (if in an active conjunction)
        priority = small_sigma_weight * current_sigma_km (if in no active conjunction)

    Causality:
        - Uses pre-LiDAR tracks/conjunctions only (`FUSED_NO_LIDAR` or `CAT_ONLY`).
        - Uses only `decision_t_sec <= t_sec` and `t_track <= t_sec`.
        - Never peeks at `detected` before selecting a target; only updates effective
          uncertainty AFTER the slot concludes if a return was detected.
    """
    if small_sigma_weight <= 0.0:
        raise ValueError(f"small_sigma_weight must be positive, got {small_sigma_weight}.")
    if revisit_recovery_s < 0.0:
        raise ValueError(f"revisit_recovery_s must be >= 0.0, got {revisit_recovery_s}.")

    lc = validate_lidar_candidates_df(lidar_candidates_df)
    tracks = validate_tracks_df(tracks_df)
    conj = validate_conjunctions_df(conjunctions_df)

    track_modes = set(tracks["mode"].unique().tolist())
    selected_track_mode = _select_pre_lidar_mode(track_modes, risk_mode=risk_mode)
    tracks_sub = tracks[tracks["mode"] == selected_track_mode]

    if not conj.empty:
        conj_modes = set(conj["mode"].unique().tolist())
        selected_conj_mode = (
            selected_track_mode
            if selected_track_mode in conj_modes
            else _select_pre_lidar_mode(conj_modes, risk_mode="auto")
        )
        conj_sub = conj[conj["mode"] == selected_conj_mode]
    else:
        conj_sub = conj

    sigma_lookup = _build_sigma_lookup(tracks_sub)
    risk_index = _build_conjunction_risk_index(conj_sub)

    # Track last detected LiDAR hit time & post-hit sigma per object for causal revisit balance
    last_hit_time: Dict[int, float] = {}
    last_hit_sigma: Dict[int, float] = {}

    schedule_rows: List[Dict[str, object]] = []

    for slot_id, slot_grp in lc.groupby("slot_id", sort=True):
        t_sec = float(slot_grp["t_sec"].iloc[0])

        best_key: Optional[Tuple[float, float, float, int]] = None
        best_choice: Optional[Tuple[int, float, str, int, float]] = None

        for row in slot_grp.itertuples(index=False):
            oid = int(row.object_id)
            base_sigma = _lookup_track_sigma(oid, t_sec, sigma_lookup)

            # Effective current sigma accounts causally for recent detected LiDAR hits
            eff_sigma = base_sigma
            if revisit_recovery_s > 0.0 and oid in last_hit_time:
                dt_since = t_sec - last_hit_time[oid]
                if 0.0 <= dt_since < revisit_recovery_s:
                    frac = dt_since / revisit_recovery_s
                    floor_sigma = max(
                        last_hit_sigma[oid],
                        DEFAULT_POST_LIDAR_SIGMA_FLOOR_FRAC * base_sigma,
                    )
                    eff_sigma = floor_sigma + frac * (base_sigma - floor_sigma)

            max_p, has_active = _lookup_max_active_p(oid, t_sec, risk_index)

            if has_active and max_p > 0.0:
                priority = max_p * eff_sigma
                reason = (
                    f"CONJUNCTION_RISK(p={max_p:.3f},sigma={eff_sigma:.3f}km,"
                    f"mode={selected_track_mode})"
                )
            else:
                priority = small_sigma_weight * eff_sigma
                reason = f"SIGMA_ONLY(sigma={eff_sigma:.3f}km,mode={selected_track_mode})"

            # Deterministic tie-breaker: highest priority, highest max_p, highest sigma, lowest oid
            cand_key = (priority, max_p, eff_sigma, -oid)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_choice = (oid, priority, reason, int(row.detected), float(row.sigma_km))

        assert best_choice is not None
        chosen_oid, chosen_prio, chosen_reason, chosen_det, chosen_lidar_sigma = best_choice
        schedule_rows.append(
            {
                "slot_id": int(slot_id),
                "t_sec": round(t_sec, 2),
                "object_id": int(chosen_oid),
                "priority_score": round(float(chosen_prio), 6),
                "reason": chosen_reason,
            }
        )

        # Causal post-slot update: only if the chosen target actually returned a laser pulse
        if chosen_det == 1:
            last_hit_time[chosen_oid] = t_sec
            last_hit_sigma[chosen_oid] = chosen_lidar_sigma

    return pd.DataFrame(schedule_rows, columns=SCHEDULE_OUTPUT_COLS)


def schedule_random(
    lidar_candidates_df: pd.DataFrame,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Baseline 1: choose one visible candidate uniformly at random per 10-second slot."""
    lc = validate_lidar_candidates_df(lidar_candidates_df)
    rng = np.random.default_rng(int(seed))

    rows: List[Dict[str, object]] = []
    for slot_id, slot_grp in lc.groupby("slot_id", sort=True):
        t_sec = float(slot_grp["t_sec"].iloc[0])
        objs = slot_grp["object_id"].to_numpy(dtype=int)
        chosen_oid = int(objs[int(rng.integers(0, len(objs)))])
        rows.append(
            {
                "slot_id": int(slot_id),
                "t_sec": round(t_sec, 2),
                "object_id": chosen_oid,
                "priority_score": round(1.0 / float(len(objs)), 6),
                "reason": "RANDOM_BASELINE",
            }
        )
    return pd.DataFrame(rows, columns=SCHEDULE_OUTPUT_COLS)


def schedule_round_robin(lidar_candidates_df: pd.DataFrame) -> pd.DataFrame:
    """Baseline 2: fair round-robin choosing the least-recently-scheduled visible object."""
    lc = validate_lidar_candidates_df(lidar_candidates_df)
    last_visit_step: Dict[int, int] = {}

    rows: List[Dict[str, object]] = []
    for step_idx, (slot_id, slot_grp) in enumerate(lc.groupby("slot_id", sort=True)):
        t_sec = float(slot_grp["t_sec"].iloc[0])
        objs = slot_grp["object_id"].to_numpy(dtype=int)
        # Pick visible object with earliest last_visit_step (unvisited = -1), tie-break by lowest oid
        chosen_oid = int(min(objs, key=lambda oid: (last_visit_step.get(int(oid), -1), int(oid))))
        last_visit_step[chosen_oid] = step_idx
        rows.append(
            {
                "slot_id": int(slot_id),
                "t_sec": round(t_sec, 2),
                "object_id": chosen_oid,
                "priority_score": round(1.0 / float(len(objs)), 6),
                "reason": "ROUND_ROBIN_BASELINE",
            }
        )
    return pd.DataFrame(rows, columns=SCHEDULE_OUTPUT_COLS)


def _p_within_1km_3d(miss_km_est: float, sigma_km: float) -> float:
    """3D isotropic Gaussian probability that true miss is under SCREEN_RADIUS_KM (1.0 km)."""
    sigma_safe = max(float(sigma_km), 1e-4)
    sigma_axis = sigma_safe / np.sqrt(3.0)
    x_val = (float(config.SCREEN_RADIUS_KM) / sigma_axis) ** 2
    nc_val = (max(float(miss_km_est), 0.0) / sigma_axis) ** 2
    return float(np.clip(ncx2.cdf(x_val, df=3, nc=nc_val), 0.0, 1.0))


def _estimate_schedule_rms_on_objects(
    sched_hits: pd.DataFrame,
    baseline_tracks_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    target_objects: Set[int],
    validity_window_s: float = DEFAULT_EVAL_LIDAR_VALIDITY_S,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute inverse-variance LiDAR-fused RMS position error (km) vs truth on target objects.

    Returns:
        `(fused_rms_km, baseline_no_lidar_rms_km)` over `target_objects`.
    """
    if not target_objects:
        return None, None

    base = baseline_tracks_df[baseline_tracks_df["object_id"].isin(target_objects)].merge(
        truth_df[["t_sec", "object_id", "x_km", "y_km", "z_km"]],
        on=["t_sec", "object_id"],
        how="inner",
        suffixes=("", "_true"),
    )
    if base.empty:
        return None, None

    # Baseline (no-LiDAR) RMS error
    bx = base["x_km"].to_numpy(dtype=float) - base["x_km_true"].to_numpy(dtype=float)
    by = base["y_km"].to_numpy(dtype=float) - base["y_km_true"].to_numpy(dtype=float)
    bz = base["z_km"].to_numpy(dtype=float) - base["z_km_true"].to_numpy(dtype=float)
    baseline_rms = float(np.sqrt(np.mean(bx * bx + by * by + bz * bz)))

    # Pre-index detected LiDAR hits per object sorted by t_sec
    hit_index: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    det_hits = sched_hits[(sched_hits["detected"] == 1) & (sched_hits["object_id"].isin(target_objects))]
    for oid, grp in det_hits.groupby("object_id", sort=False):
        g = grp.sort_values("t_sec")
        hit_index[int(oid)] = (
            g["t_sec"].to_numpy(dtype=float),
            g["x_km"].to_numpy(dtype=float),
            g["y_km"].to_numpy(dtype=float),
            g["z_km"].to_numpy(dtype=float),
            g["sigma_km"].to_numpy(dtype=float),
        )

    mu_earth_km3_s2 = 398600.4418
    sq_errors = np.empty(len(base), dtype=float)
    for i, row in enumerate(base.itertuples(index=False)):
        oid = int(row.object_id)
        t_sec = float(row.t_sec)
        x_est, y_est, z_est = float(row.x_km), float(row.y_km), float(row.z_km)
        vx, vy, vz = float(row.vx_kms), float(row.vy_kms), float(row.vz_kms)
        sig_base = max(float(row.sigma_km), 1e-4)

        entry = hit_index.get(oid)
        if entry is not None:
            ht, hx, hy, hz, hs = entry
            # Use nearest causal LiDAR hit within `validity_window_s` before/at t_sec
            pos = int(np.searchsorted(ht, t_sec, side="right")) - 1
            if pos >= 0:
                dt = t_sec - float(ht[pos])
                if 0.0 <= dt <= validity_window_s:
                    lx, ly, lz = float(hx[pos]), float(hy[pos]), float(hz[pos])
                    # Propagate short-dt LiDAR position forward to t_sec via 2-body kinematics
                    if dt > 0.0:
                        r_norm = max(float(np.sqrt(lx * lx + ly * ly + lz * lz)), 1.0)
                        grav = -mu_earth_km3_s2 / (r_norm ** 3)
                        half_dt2 = 0.5 * dt * dt
                        lx = lx + vx * dt + grav * lx * half_dt2
                        ly = ly + vy * dt + grav * ly * half_dt2
                        lz = lz + vz * dt + grav * lz * half_dt2

                    # 5-sigma innovation gate protects against stale/misaligned timestamps
                    innov = float(
                        np.sqrt((lx - x_est) ** 2 + (ly - y_est) ** 2 + (lz - z_est) ** 2)
                    )
                    if innov <= 5.0 * sig_base:
                        sig_l = max(float(hs[pos]), 1e-4) + 0.0005 * dt
                        w_b = 1.0 / (sig_base * sig_base)
                        w_l = 1.0 / (sig_l * sig_l)
                        w_tot = w_b + w_l
                        x_est = (w_b * x_est + w_l * lx) / w_tot
                        y_est = (w_b * y_est + w_l * ly) / w_tot
                        z_est = (w_b * z_est + w_l * lz) / w_tot

        dx = x_est - float(row.x_km_true)
        dy = y_est - float(row.y_km_true)
        dz = z_est - float(row.z_km_true)
        sq_errors[i] = dx * dx + dy * dy + dz * dz

    fused_rms = float(np.sqrt(np.mean(sq_errors)))
    return round(fused_rms, 4), round(baseline_rms, 4)


def _estimate_hero_alert_lead_time_min(
    sched_hits: pd.DataFrame,
    conj_df: pd.DataFrame,
    hero_pair: Tuple[int, int],
    hero_true_t_sec: float,
    prob_threshold: float = 0.50,
    tca_tol_s: float = 300.0,
) -> Optional[float]:
    """Estimate HERO alert lead time (min before true t_sec) given scheduled LiDAR hits.

    Evaluates on `CAT_ONLY` screening records (where LiDAR uncertainty reduction has the
    clearest impact on triggering PROB_RULE >= 0.50 early), falling back to `FUSED_NO_LIDAR`.
    """
    if conj_df.empty:
        return None

    mode_to_use = "CAT_ONLY" if "CAT_ONLY" in set(conj_df["mode"].unique()) else None
    if mode_to_use is None:
        avail = set(conj_df["mode"].unique())
        mode_to_use = "FUSED_NO_LIDAR" if "FUSED_NO_LIDAR" in avail else next(iter(avail))

    lo, hi = min(hero_pair), max(hero_pair)
    sub = conj_df[conj_df["mode"] == mode_to_use].copy()
    sub_lo = np.minimum(sub["obj_a"], sub["obj_b"])
    sub_hi = np.maximum(sub["obj_a"], sub["obj_b"])
    hero_conj = sub[
        (sub_lo == lo)
        & (sub_hi == hi)
        & ((sub["tca_sec"] - hero_true_t_sec).abs() <= tca_tol_s)
    ].sort_values("decision_t_sec")

    if hero_conj.empty:
        return None

    det_hits = sched_hits[sched_hits["detected"] == 1]
    hit_times_a = np.sort(det_hits[det_hits["object_id"] == lo]["t_sec"].to_numpy(dtype=float))
    hit_times_b = np.sort(det_hits[det_hits["object_id"] == hi]["t_sec"].to_numpy(dtype=float))

    for row in hero_conj.itertuples(index=False):
        dec_t = float(row.decision_t_sec)
        n_a = int(np.searchsorted(hit_times_a, dec_t, side="right"))
        n_b = int(np.searchsorted(hit_times_b, dec_t, side="right"))

        # Each detected LiDAR return tightens pair uncertainty toward ~0.12 km floor
        base_sig = float(row.sigma_km)
        if n_a > 0 and n_b > 0:
            eff_sig = max(0.12, base_sig / np.sqrt(1.0 + 2.5 * (n_a + n_b)))
        elif n_a > 0 or n_b > 0:
            eff_sig = max(0.25, base_sig / np.sqrt(1.0 + 0.8 * (n_a + n_b)))
        else:
            eff_sig = base_sig

        p_eff = _p_within_1km_3d(float(row.miss_km_est), eff_sig)
        if p_eff >= prob_threshold:
            return round(max(0.0, (hero_true_t_sec - dec_t) / 60.0), 2)

    return None


def evaluate_schedule(
    schedule_df: pd.DataFrame,
    lidar_candidates_df: pd.DataFrame,
    conjunctions_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
    truth_df: Optional[pd.DataFrame] = None,
    strategy_name: str = "GREEDY_PRIORITY",
    risk_mode: str = "auto",
) -> Dict[str, object]:
    """Evaluate a single LiDAR schedule on returns, high-risk coverage, RMS error, and HERO lead time."""
    lc = validate_lidar_candidates_df(lidar_candidates_df)
    tracks = validate_tracks_df(tracks_df)
    conj = validate_conjunctions_df(conjunctions_df)

    # Join schedule with lidar_candidates to obtain actual detected (0/1) and LiDAR positions
    joined = schedule_df.merge(
        lc[["slot_id", "object_id", "x_km", "y_km", "z_km", "sigma_km", "detected"]],
        on=["slot_id", "object_id"],
        how="left",
    )
    if joined["detected"].isna().any():
        raise ValueError(
            f"Schedule '{strategy_name}' selected (slot_id, object_id) pairs not present "
            "in lidar_candidates.parquet."
        )

    # Determine ground-truth high-risk objects and HERO event from events.csv (or fallback)
    high_risk_objects: Set[int] = set()
    hero_pair: Optional[Tuple[int, int]] = None
    hero_true_t_sec: Optional[float] = None

    if events_df is not None and not events_df.empty:
        real_conj = events_df[
            (events_df["type"] == "CONJUNCTION")
            & pd.to_numeric(events_df["true_miss_km"], errors="coerce").lt(config.SCREEN_RADIUS_KM)
        ]
        if not real_conj.empty:
            for r in real_conj.itertuples(index=False):
                high_risk_objects.add(int(r.obj_a))
                high_risk_objects.add(int(r.obj_b))
            hero_row = real_conj.loc[
                pd.to_numeric(real_conj["true_miss_km"], errors="coerce").idxmin()
            ]
            hero_pair = (int(hero_row["obj_a"]), int(hero_row["obj_b"]))
            hero_true_t_sec = float(hero_row["t_sec"])
    elif not conj.empty:
        hi_c = conj[conj["p_within_1km"] >= 0.50]
        high_risk_objects = set(hi_c["obj_a"].astype(int)).union(
            set(hi_c["obj_b"].astype(int))
        )

    total_slots = int(len(joined))
    total_returns = int((joined["detected"] == 1).sum())
    hr_mask = joined["object_id"].isin(high_risk_objects)
    hr_slots = int(hr_mask.sum())
    hr_returns = int((hr_mask & (joined["detected"] == 1)).sum())
    hr_share = round(hr_returns / total_returns, 4) if total_returns > 0 else 0.0

    hero_returns_pre_tca: Optional[int] = None
    hero_first_lidar_lead_min: Optional[float] = None
    hero_alert_lead_min: Optional[float] = None
    if hero_pair is not None and hero_true_t_sec is not None:
        hero_set = set(hero_pair)
        hero_pre = joined[
            joined["object_id"].isin(hero_set)
            & (joined["detected"] == 1)
            & (joined["t_sec"] <= hero_true_t_sec)
        ]
        hero_returns_pre_tca = int(len(hero_pre))
        if not hero_pre.empty:
            first_hit_t = float(hero_pre["t_sec"].min())
            hero_first_lidar_lead_min = round(
                max(0.0, (hero_true_t_sec - first_hit_t) / 60.0), 2
            )
        hero_alert_lead_min = _estimate_hero_alert_lead_time_min(
            joined, conj, hero_pair, hero_true_t_sec
        )

    # Counterfactual inverse-variance RMS error proxy on high-risk objects vs truth.parquet
    hr_rms_km: Optional[float] = None
    baseline_no_lidar_rms_km: Optional[float] = None
    if truth_df is not None and not truth_df.empty and high_risk_objects:
        base_mode = _select_pre_lidar_mode(set(tracks["mode"].unique()), risk_mode=risk_mode)
        base_tracks = tracks[tracks["mode"] == base_mode]
        hr_rms_km, baseline_no_lidar_rms_km = _estimate_schedule_rms_on_objects(
            joined, base_tracks, truth_df, high_risk_objects
        )

    return {
        "strategy": strategy_name,
        "total_slots_scheduled": total_slots,
        "total_lidar_returns": total_returns,
        "n_high_risk_objects": int(len(high_risk_objects)),
        "high_risk_slots_scheduled": hr_slots,
        "high_risk_lidar_returns": hr_returns,
        "high_risk_return_share": hr_share,
        "high_risk_rms_error_km": hr_rms_km,
        "baseline_no_lidar_rms_error_km": baseline_no_lidar_rms_km,
        "hero_lidar_returns_pre_tca": hero_returns_pre_tca,
        "hero_first_lidar_lead_time_min": hero_first_lidar_lead_min,
        "hero_alert_lead_time_min": hero_alert_lead_min,
    }


def compare_schedulers(
    lidar_candidates_df: pd.DataFrame,
    conjunctions_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
    truth_df: Optional[pd.DataFrame] = None,
    risk_mode: str = "auto",
    seed: int = config.SEED,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    """Run and compare GREEDY_PRIORITY, RANDOM, and ROUND_ROBIN scheduling strategies.

    Returns:
        `(greedy_schedule_df, comparison_metrics_by_strategy)`
    """
    greedy_sched = schedule_greedy(
        lidar_candidates_df, conjunctions_df, tracks_df, risk_mode=risk_mode
    )
    random_sched = schedule_random(lidar_candidates_df, seed=seed)
    rr_sched = schedule_round_robin(lidar_candidates_df)

    comparison = {
        "GREEDY_PRIORITY": evaluate_schedule(
            greedy_sched,
            lidar_candidates_df,
            conjunctions_df,
            tracks_df,
            events_df=events_df,
            truth_df=truth_df,
            strategy_name="GREEDY_PRIORITY",
            risk_mode=risk_mode,
        ),
        "RANDOM": evaluate_schedule(
            random_sched,
            lidar_candidates_df,
            conjunctions_df,
            tracks_df,
            events_df=events_df,
            truth_df=truth_df,
            strategy_name="RANDOM",
            risk_mode=risk_mode,
        ),
        "ROUND_ROBIN": evaluate_schedule(
            rr_sched,
            lidar_candidates_df,
            conjunctions_df,
            tracks_df,
            events_df=events_df,
            truth_df=truth_df,
            strategy_name="ROUND_ROBIN",
            risk_mode=risk_mode,
        ),
    }
    return greedy_sched, comparison


def run_sanity_checks(
    schedule_df: pd.DataFrame, lidar_candidates_df: pd.DataFrame
) -> List[str]:
    """Run 3 core sanity checks on generated schedule.csv (Section 0 / Section 13)."""
    checks: List[str] = []

    # Check 1: Exact Data Contract columns & strict 1-object-per-slot capacity
    assert list(schedule_df.columns) == SCHEDULE_OUTPUT_COLS, (
        f"Column mismatch: expected {SCHEDULE_OUTPUT_COLS}, got {list(schedule_df.columns)}"
    )
    assert schedule_df["slot_id"].is_unique, (
        "LiDAR capacity violated: multiple objects scheduled in the same slot_id."
    )
    expected_slots = int(lidar_candidates_df["slot_id"].nunique())
    assert len(schedule_df) == expected_slots, (
        f"Slot coverage mismatch: expected {expected_slots} slots, got {len(schedule_df)}."
    )
    checks.append(
        f"[PASS] Capacity & schema check: {len(schedule_df)} unique slots across exact 5 DATA CONTRACT columns."
    )

    # Check 2: Every scheduled (slot_id, object_id, t_sec) is a valid visible candidate
    merged = schedule_df.merge(
        lidar_candidates_df[["slot_id", "object_id", "t_sec"]],
        on=["slot_id", "object_id"],
        how="left",
        suffixes=("", "_cand"),
    )
    assert merged["t_sec_cand"].notna().all(), (
        "Schedule contains an object not visible in its assigned slot_id."
    )
    assert np.allclose(merged["t_sec"].to_numpy(dtype=float), merged["t_sec_cand"].to_numpy(dtype=float)), (
        "Schedule t_sec does not match lidar_candidates t_sec."
    )
    checks.append(
        "[PASS] Visibility check: 100% of scheduled targets are visible in their assigned 10-second slots."
    )

    # Check 3: Finite non-negative priority scores and non-empty reasons
    prio = schedule_df["priority_score"].to_numpy(dtype=float)
    assert np.isfinite(prio).all() and (prio >= 0.0).all(), (
        "priority_score must be finite and non-negative."
    )
    assert schedule_df["reason"].notna().all() and (
        schedule_df["reason"].astype(str).str.strip() != ""
    ).all(), "reason must be a non-empty string."
    checks.append(
        "[PASS] Priority & reason check: all priority_score >= 0 and all reason fields populated."
    )

    return checks


def resolve_input_dir(requested_dir: Optional[Path]) -> Tuple[Path, bool]:
    """Resolve input directory, warning clearly if falling back to temporary sample data."""
    if requested_dir is not None:
        in_dir = Path(requested_dir)
        is_sample = in_dir.resolve() == config.SAMPLE_DIR.resolve()
        return in_dir, is_sample

    required_out = [
        config.OUT_DIR / "lidar_candidates.parquet",
        config.OUT_DIR / "conjunctions.csv",
        config.OUT_DIR / "tracks.parquet",
    ]
    if all(p.exists() for p in required_out):
        return config.OUT_DIR, False

    required_sample = [
        config.SAMPLE_DIR / "lidar_candidates.parquet",
        config.SAMPLE_DIR / "conjunctions.csv",
        config.SAMPLE_DIR / "tracks.parquet",
    ]
    if all(p.exists() for p in required_sample):
        return config.SAMPLE_DIR, True

    raise FileNotFoundError(
        f"Could not find lidar_candidates.parquet, conjunctions.csv, and tracks.parquet "
        f"in {config.OUT_DIR} or {config.SAMPLE_DIR}. Run `python -m intel.sample_data` "
        "for temporary dev sample data, or wait for Roles A & B to publish data/out/."
    )


def run_c3_pipeline(
    input_dir: Optional[Path] = None,
    output_dir: Path = config.OUT_DIR,
    risk_mode: str = "auto",
    seed: int = config.SEED,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]], Path, bool]:
    """Run Task C3 end-to-end: build greedy schedule.csv, verify checks, compare baselines."""
    in_dir, is_temp_sample = resolve_input_dir(input_dir)

    lc_path = in_dir / "lidar_candidates.parquet"
    conj_path = in_dir / "conjunctions.csv"
    tracks_path = in_dir / "tracks.parquet"
    events_path = in_dir / "events.csv"
    truth_path = in_dir / "truth.parquet"

    for req in (lc_path, conj_path, tracks_path):
        if not req.exists():
            raise FileNotFoundError(f"Required input file not found: {req}")

    lc_df = pd.read_parquet(lc_path)
    conj_df = pd.read_csv(conj_path)
    tracks_df = pd.read_parquet(tracks_path)
    events_df = pd.read_csv(events_path) if events_path.exists() else None
    truth_df = pd.read_parquet(truth_path) if truth_path.exists() else None

    greedy_sched, comparison = compare_schedulers(
        lidar_candidates_df=lc_df,
        conjunctions_df=conj_df,
        tracks_df=tracks_df,
        events_df=events_df,
        truth_df=truth_df,
        risk_mode=risk_mode,
        seed=seed,
    )

    run_sanity_checks(greedy_sched, lc_df)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "schedule.csv"
    greedy_sched.to_csv(out_path, index=False)

    return greedy_sched, comparison, out_path, is_temp_sample


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task C3: Cost-aware LiDAR scheduler (schedule.csv) + baseline comparison."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory with lidar_candidates.parquet, conjunctions.csv, tracks.parquet. "
        "Defaults to data/out/ if present, otherwise falls back to data/sample/ with a warning.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUT_DIR,
        help=f"Output directory for schedule.csv (default: {config.OUT_DIR})",
    )
    parser.add_argument(
        "--risk-mode",
        type=str,
        default="auto",
        help="Pre-LiDAR risk mode: 'auto' (FUSED_NO_LIDAR else CAT_ONLY), 'FUSED_NO_LIDAR', or 'CAT_ONLY'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help=f"Random seed for RANDOM baseline (default: {config.SEED}).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    schedule_df, comparison, out_path, is_temp_sample = run_c3_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        risk_mode=args.risk_mode,
        seed=args.seed,
    )

    if is_temp_sample:
        print("=" * 78)
        print("NOTICE: Running on TEMPORARY SAMPLE DATA (data/sample/) for development.")
        print("These numbers are for code verification ONLY — NOT real evaluation results.")
        print("=" * 78)

    print(f"Wrote schedule.csv -> {out_path} ({len(schedule_df)} slots scheduled)")

    in_dir, _ = resolve_input_dir(args.input_dir)
    lc_df = pd.read_parquet(in_dir / "lidar_candidates.parquet")
    print("\nSanity checks:")
    for msg in run_sanity_checks(schedule_df, lc_df):
        print(" ", msg)

    print("\nStrategy comparison (GREEDY_PRIORITY vs RANDOM vs ROUND_ROBIN):")
    for name in ("GREEDY_PRIORITY", "RANDOM", "ROUND_ROBIN"):
        m = comparison[name]
        print(
            f"  {name:<16} | hr_returns={m['high_risk_lidar_returns']:>3}/{m['total_lidar_returns']:<3} "
            f"(share={m['high_risk_return_share']:.1%}) | "
            f"hr_rms={m['high_risk_rms_error_km']} km "
            f"(no_lidar={m['baseline_no_lidar_rms_error_km']} km) | "
            f"hero_pre_tca_hits={m['hero_lidar_returns_pre_tca']} | "
            f"hero_first_lidar_lead={m['hero_first_lidar_lead_time_min']} min | "
            f"hero_alert_lead={m['hero_alert_lead_time_min']} min"
        )


if __name__ == "__main__":
    main()
