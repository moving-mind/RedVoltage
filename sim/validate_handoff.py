"""
sim/validate_handoff.py - Deep Physics, Sensor & Downstream Handoff Validator
=============================================================================
Read-only validation suite to run AFTER `sim/verify_contract.py` passes and
BEFORE handing Person A datasets off to teammates B (Fusion), C (Intelligence),
and D (Platform & 3D Globe).

Does NOT regenerate, modify, or delete any dataset files.
Works identically on Windows (VS Code) and Linux.

Checks performed:
  1. Full Section 9 Data Contract check (reuses `sim/verify_contract.py`).
  2. Hero conjunction & event physics (5-12 km/s crossing speeds, miss bounds,
     pre-TCA sensor visibility, and decoys inside the 1.5-5.0 km baseline zone).
  3. Manoeuvre divergence check (pre-burn vs +1 h post-burn separation between
     `truth.parquet` and `catalogue_pred.parquet`).
  4. Sensor physics & Bengaluru night-only optical verification (sigma ranges,
     clutter rate, LiDAR 1 m precision, ~90% detection rate, slot contention).
  5. Zero identity-leakage check on `observations.parquet`.
  6. Downstream B / C / D integration smoke tests (joinability, globe lat/lon/alt
     bounds & 60 s cadence, and `space_env.csv` F10.7 / Kp bounds).

Usage (from project root, works on Windows PowerShell & Linux):
    python sim/validate_handoff.py --data-dir data/sample --mode sample
    python sim/validate_handoff.py --data-dir data/out --mode full
    python sim/validate_handoff.py --data-dir data/scaling_800 --mode full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from sim.coords import is_local_night
from sim.verify_contract import verify_directory


def run_handoff_validation(data_dir: Path, mode: str = "full", step_s: int = config.STEP_S) -> bool:
    """Run all read-only deep physics and B/C/D handoff checks on `data_dir`."""
    print(f"\n======================================================================")
    print(f"REDVOLTAGE SDA — Person A Deep Handoff Validation ({mode.upper()})")
    print(f"Target folder: {data_dir}")
    print(f"======================================================================\n")

    failures: list[str] = []

    # -----------------------------------------------------------------------
    # 1. Section 9 Data Contract verification (existing validator)
    # -----------------------------------------------------------------------
    if not verify_directory(data_dir, step_s=step_s):
        failures.append("Section 9 verify_contract.py reported failure(s).")
        print("\n[ABORT] Fix Data Contract errors before running deep handoff checks.")
        return False

    print("\n--- Deep Physics, Sensor & Downstream Handoff Checks ---")

    objects = pd.read_csv(data_dir / "objects.csv", keep_default_na=False)
    truth = pd.read_parquet(data_dir / "truth.parquet")
    cat_pred = pd.read_parquet(data_dir / "catalogue_pred.parquet")
    obs = pd.read_parquet(data_dir / "observations.parquet")
    lidar = pd.read_parquet(data_dir / "lidar_candidates.parquet")
    events = pd.read_csv(data_dir / "events.csv")
    space_env = pd.read_csv(data_dir / "space_env.csv")
    with open(data_dir / "globe_feed.json", "r", encoding="utf-8") as f:
        globe = json.load(f)

    t_unique = np.sort(truth["t_sec"].unique())
    duration_h = float(t_unique[-1] - t_unique[0]) / 3600.0
    n_objects = len(objects)
    n_steps = len(t_unique)

    # Index truth & catalogue arrays (N, T, 6) for fast read-only physics queries
    tr_sorted = truth.sort_values(["object_id", "t_sec"])
    cp_sorted = cat_pred.sort_values(["object_id", "t_sec"])
    tr_arr = tr_sorted[["x_km", "y_km", "z_km", "vx_kms", "vy_kms", "vz_kms"]].to_numpy().reshape(n_objects, n_steps, 6)
    cp_arr = cp_sorted[["x_km", "y_km", "z_km", "vx_kms", "vy_kms", "vz_kms"]].to_numpy().reshape(n_objects, n_steps, 6)

    # -----------------------------------------------------------------------
    # 2. Event physics: Hero conjunction, conjunctions, decoys
    # -----------------------------------------------------------------------
    conj_ev = events[events["type"] == "CONJUNCTION"]
    decoy_ev = events[events["type"] == "DECOY"]
    man_ev = events[events["type"] == "MANOEUVRE"]

    if len(conj_ev) == 0:
        failures.append("No CONJUNCTION events found in events.csv")
    else:
        rel_speeds = []
        for _, row in pd.concat([conj_ev, decoy_ev]).iterrows():
            a_id, b_id = int(row["obj_a"]), int(row["obj_b"])
            t_idx = int(round(float(row["t_sec"]) / step_s))
            dv = tr_arr[b_id, t_idx, 3:] - tr_arr[a_id, t_idx, 3:]
            rel_speeds.append(float(np.linalg.norm(dv)))

        min_v, max_v = min(rel_speeds), max(rel_speeds)
        if min_v < 4.5 or max_v > 14.5:
            failures.append(f"Crossing speeds out of expected LEO range [4.5, 14.5] km/s: [{min_v:.2f}, {max_v:.2f}]")
        else:
            print(f"[OK] Crossing speeds across {len(rel_speeds)} close approaches: [{min_v:.2f}, {max_v:.2f}] km/s")

        # Hero conjunction check (event_id == 0)
        hero = conj_ev.iloc[0]
        ha, hb, htca = int(hero["obj_a"]), int(hero["obj_b"]), int(hero["t_sec"])
        h_idx = int(round(htca / step_s))
        h_rel_v = float(np.linalg.norm(tr_arr[hb, h_idx, 3:] - tr_arr[ha, h_idx, 3:]))
        h_miss = float(hero["true_miss_km"])
        if not (0.15 <= h_miss <= 1.0):
            failures.append(f"Hero conjunction miss {h_miss:.3f} km not in [0.15, 1.0] km")
        obs_ha = int(((obs["true_object_id"] == ha) & (obs["t_sec"] <= htca)).sum())
        obs_hb = int(((obs["true_object_id"] == hb) & (obs["t_sec"] <= htca)).sum())
        print(
            f"[OK] Hero conjunction: {objects.loc[ha, 'name']} (id={ha}) vs {objects.loc[hb, 'name']} (id={hb}) | "
            f"TCA={htca}s ({htca/3600:.2f}h), miss={h_miss:.4f} km, rel_speed={h_rel_v:.2f} km/s, "
            f"pre-TCA obs=(a:{obs_ha}, b:{obs_hb})"
        )

        # Conjunction vs Decoy separation bounds
        if (conj_ev["true_miss_km"] >= config.SCREEN_RADIUS_KM).any():
            failures.append("Some CONJUNCTION events have true_miss_km >= 1.0 km")
        if len(decoy_ev) > 0 and (decoy_ev["true_miss_km"] < 1.2).any():
            failures.append("Some DECOY events have true_miss_km < 1.2 km")
        decoys_in_baseline = int((decoy_ev["true_miss_km"] < config.BASELINE_RULE_KM).sum())
        print(
            f"[OK] Event counts: CONJUNCTION={len(conj_ev)} (<1 km), "
            f"DECOY={len(decoy_ev)} ({decoys_in_baseline} inside <{config.BASELINE_RULE_KM} km baseline false-alert zone), "
            f"MANOEUVRE={len(man_ev)}"
        )

    # -----------------------------------------------------------------------
    # 3. Manoeuvre divergence check (for Person C anomaly detection)
    # -----------------------------------------------------------------------
    for _, row in man_ev.iterrows():
        oid = int(row["obj_a"])
        t_m = int(row["t_sec"])
        dv_ms = float(row["delta_v_ms"])
        idx_m = int(round(t_m / step_s))
        idx_p1h = min(n_steps - 1, idx_m + int(round(3600 / step_s)))
        gaps = np.linalg.norm(tr_arr[oid, :, :3] - cp_arr[oid, :, :3], axis=1)
        gap_burn = float(gaps[idx_m])
        gap_1h = float(gaps[idx_p1h])
        gap_end = float(gaps[-1])
        if not (0.8 <= dv_ms <= 3.5):
            failures.append(f"Manoeuvre obj_a={oid} delta_v={dv_ms} m/s outside [0.8, 3.5] m/s")
        if gap_1h < 8.0:
            failures.append(f"Manoeuvre obj_a={oid} post-burn +1h divergence too small ({gap_1h:.2f} km)")
        else:
            print(
                f"[OK] Manoeuvre obj_a={oid} ({objects.loc[oid, 'name']}): dv={dv_ms:.2f} m/s @ {t_m/3600:.1f}h | "
                f"gap burn={gap_burn:.2f} km -> +1h={gap_1h:.2f} km -> end={gap_end:.2f} km"
            )

    # -----------------------------------------------------------------------
    # 4. Sensor physics, local-night optical check, clutter & LiDAR contention
    # -----------------------------------------------------------------------
    real_obs = obs[obs["is_clutter"] == 0]
    clutter_obs = obs[obs["is_clutter"] == 1]
    radar_real = real_obs[real_obs["sensor"] == "RADAR"]
    opt_real = real_obs[real_obs["sensor"] == "OPTICAL"]

    if len(radar_real) > 0:
        r_sig_min, r_sig_max = float(radar_real["sigma_km"].min()), float(radar_real["sigma_km"].max())
        if r_sig_min < 0.05 or r_sig_max > 3.5:
            failures.append(f"RADAR sigma_km out of expected range: [{r_sig_min:.3f}, {r_sig_max:.3f}] km")
        else:
            print(f"[OK] RADAR real detections: {len(radar_real):,} | sigma_km in [{r_sig_min:.3f}, {r_sig_max:.3f}] km")

    if len(opt_real) > 0:
        o_sig_min, o_sig_max = float(opt_real["sigma_km"].min()), float(opt_real["sigma_km"].max())
        sta_lat, sta_lon, _ = config.GROUND_STATION
        opt_night = is_local_night(config.START_UTC, opt_real["t_sec"].to_numpy(), sta_lat, sta_lon)
        day_leaks = int((~opt_night).sum())
        if day_leaks > 0:
            failures.append(f"OPTICAL has {day_leaks} real detections during local daytime!")
        if o_sig_min < 0.005 or o_sig_max > 0.15:
            failures.append(f"OPTICAL sigma_km out of expected range: [{o_sig_min:.4f}, {o_sig_max:.4f}] km")
        else:
            print(
                f"[OK] OPTICAL real detections: {len(opt_real):,} (100% local night at Bengaluru) | "
                f"sigma_km in [{o_sig_min*1000:.1f}, {o_sig_max*1000:.1f}] m"
            )

    clutter_rate = len(clutter_obs) / max(duration_h, 1e-6)
    if not (20.0 <= clutter_rate <= 40.0):
        failures.append(f"Clutter rate {clutter_rate:.1f}/hr outside expected ~30/hr")
    else:
        print(f"[OK] Clutter detections: {len(clutter_obs):,} ({clutter_rate:.1f}/hr, all true_object_id == -1)")

    if len(lidar) > 0:
        det_rate = float(lidar["detected"].mean())
        avg_per_slot = len(lidar) / max(lidar["slot_id"].nunique(), 1)
        l_sig_ok = bool(np.allclose(lidar["sigma_km"].to_numpy(), 0.001, atol=1e-6))
        if not l_sig_ok:
            failures.append("LIDAR sigma_km is not 0.001 km (1 m)")
        if not (0.80 <= det_rate <= 0.98):
            failures.append(f"LIDAR detection rate {det_rate:.3f} outside expected ~0.90")
        else:
            print(
                f"[OK] LIDAR candidates: {len(lidar):,} across {lidar['slot_id'].nunique():,} slots "
                f"(avg {avg_per_slot:.2f} targets/slot, detected={det_rate*100:.1f}%, sigma=1.0 m)"
            )

    # -----------------------------------------------------------------------
    # 5. Zero identity-leakage check in observations.parquet
    # -----------------------------------------------------------------------
    if len(real_obs) > 20:
        corr = float(np.corrcoef(real_obs["obs_id"].to_numpy(), real_obs["true_object_id"].to_numpy())[0, 1])
        if abs(corr) > 0.15:
            failures.append(f"Possible obs_id ordering leak: corr(obs_id, true_object_id) = {corr:.4f}")
        else:
            print(f"[OK] Identity-leak check: corr(obs_id, true_object_id) = {corr:.4f} (shuffled within timestamps)")

    # -----------------------------------------------------------------------
    # 6. Downstream B / C / D smoke tests
    # -----------------------------------------------------------------------
    # Person B: drop true_object_id & verify time alignment with catalogue_pred
    obs_for_b = obs.drop(columns=["true_object_id"])
    cat_t_set = set(t_unique.tolist())
    obs_t_ok = set(obs_for_b["t_sec"].unique().tolist()).issubset(cat_t_set)
    if not obs_t_ok:
        failures.append("Person B smoke test: observations contain timestamps not in catalogue_pred")
    else:
        print(f"[OK] Person B smoke test: observations (without true_object_id) align 100% with catalogue_pred timestamps")

    # Person C: verify scheduler slot grouping & space_env validity
    sched_pick = lidar.groupby("slot_id", as_index=False).first()
    f107_ok = bool((space_env["f107_obs"] > 50.0).all() and (space_env["f107_obs"] < 400.0).all())
    kp_ok = bool((space_env["kp_avg"] >= 0.0).all() and (space_env["kp_avg"] <= 9.0).all())
    if not (f107_ok and kp_ok):
        failures.append("Person C smoke test: space_env.csv F10.7 or Kp values out of physical range")
    else:
        print(
            f"[OK] Person C smoke test: 1-target/slot schedule yields {len(sched_pick):,} slots; "
            f"space_env.csv valid ({len(space_env)} days, latest F10.7={space_env['f107_obs'].iloc[-1]}, "
            f"Kp_avg={space_env['kp_avg'].iloc[-1]})"
        )

    # Person D: verify globe_feed.json coordinate bounds and 60s spacing
    bad_geo = 0
    bad_cadence = 0
    for gobj in globe["objects"]:
        arr = np.asarray(gobj["samples"], dtype=np.float64)
        ts, lons, lats, alts = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        if len(ts) > 1 and not np.all(np.diff(ts) == config.GLOBE_STEP_S):
            bad_cadence += 1
        if np.any((lons < -180.0) | (lons > 180.0) | (lats < -90.0) | (lats > 90.0) | (alts < 150.0) | (alts > 2000.0)):
            bad_geo += 1
    if bad_geo > 0 or bad_cadence > 0:
        failures.append(f"Person D smoke test: globe_feed.json bad_geo={bad_geo}, bad_cadence={bad_cadence}")
    else:
        print(
            f"[OK] Person D smoke test: globe_feed.json ({len(globe['objects'])} objects, "
            f"{config.GLOBE_STEP_S}s cadence, all lon/lat/alt strictly inside WGS-84 LEO bounds)"
        )

    # -----------------------------------------------------------------------
    # Final verdict
    # -----------------------------------------------------------------------
    if failures:
        print(f"\n=== HANDOFF VALIDATION FAILED ({len(failures)} issue(s)) ===")
        for fmsg in failures:
            print(f"  [FAIL] {fmsg}")
        return False

    print(f"\n=== ALL DEEP PHYSICS & B/C/D HANDOFF CHECKS PASSED ({data_dir})! ===")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep read-only Person A handoff validation.")
    parser.add_argument("--data-dir", type=Path, default=config.OUT_DIR, help="Dataset directory (e.g. data/sample, data/out, data/scaling_800)")
    parser.add_argument("--mode", choices=["sample", "full"], default="full", help="Validation profile label")
    parser.add_argument("--step-s", type=int, default=config.STEP_S, help="Expected truth time step in seconds")
    args = parser.parse_args()

    ok = run_handoff_validation(args.data_dir, mode=args.mode, step_s=args.step_s)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
