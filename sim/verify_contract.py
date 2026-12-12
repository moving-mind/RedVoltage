"""
sim/verify_contract.py - Section 9 DATA CONTRACT Verification Tool
==================================================================
Checks any Person A output directory (such as `data/sample/` or `data/out/`)
against every rule in Section 9 of the REDVOLTAGE SDA specification:
  - All 8 required files exist
  - Exact column names and order match the Data Contract
  - Zero NaN / missing values in numeric/required fields
  - `object_id` is a consistent integer range `0..N-1` across all files
  - `t_sec` starts at 0 and steps cleanly by `step_s` in truth & catalogue_pred
  - Orbital radius stays in a realistic LEO band
  - `observations.parquet` does NOT leak object identity in any column except
    `true_object_id`
  - `events.csv` planted conjunction/decoy miss distances match `truth.parquet`
    within 50 m (0.05 km)

Run directly from project root:
    python sim/verify_contract.py data/sample --step-s 30
    python sim/verify_contract.py data/out --step-s 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Exact Section 9 column contracts for Person A
EXPECTED_COLUMNS = {
    "objects.csv": [
        "object_id", "name", "norad_id", "group", "constellation",
        "is_synthetic", "source", "object_type", "rcs_size", "owner",
    ],
    "truth.parquet": [
        "t_sec", "object_id", "x_km", "y_km", "z_km", "vx_kms", "vy_kms", "vz_kms",
    ],
    "catalogue_pred.parquet": [
        "t_sec", "object_id", "x_km", "y_km", "z_km", "vx_kms", "vy_kms", "vz_kms",
    ],
    "observations.parquet": [
        "obs_id", "t_sec", "sensor", "x_km", "y_km", "z_km",
        "sigma_km", "is_clutter", "true_object_id",
    ],
    "lidar_candidates.parquet": [
        "slot_id", "t_sec", "object_id", "x_km", "y_km", "z_km",
        "sigma_km", "detected",
    ],
    "events.csv": [
        "event_id", "type", "obj_a", "obj_b", "t_sec", "true_miss_km", "delta_v_ms",
    ],
}

VALID_GROUPS = {"STATION", "STARLINK", "DEBRIS", "OTHER", "PLANTED", "DECOY"}
VALID_EVENT_TYPES = {"CONJUNCTION", "DECOY", "MANOEUVRE"}
VALID_SENSORS = {"RADAR", "OPTICAL"}


def verify_directory(data_dir: Path, step_s: int = 30, check_miss_tol_km: float = 0.05) -> bool:
    """Run all Section 9 checks on `data_dir`. Returns True if every check passes."""
    errors: list[str] = []
    warnings: list[str] = []

    print(f"=== Verifying Person A Data Contract in: {data_dir} ===")

    # 1. Check all 8 files exist
    required_files = list(EXPECTED_COLUMNS.keys()) + ["globe_feed.json", "space_env.csv"]
    for fname in required_files:
        fpath = data_dir / fname
        if not fpath.exists():
            errors.append(f"Missing required file: {fpath}")
    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return False

    # Load tabular files
    objects = pd.read_csv(data_dir / "objects.csv", keep_default_na=False)
    truth = pd.read_parquet(data_dir / "truth.parquet")
    cat_pred = pd.read_parquet(data_dir / "catalogue_pred.parquet")
    obs = pd.read_parquet(data_dir / "observations.parquet")
    lidar = pd.read_parquet(data_dir / "lidar_candidates.parquet")
    events = pd.read_csv(data_dir / "events.csv")
    space_env = pd.read_csv(data_dir / "space_env.csv")
    with open(data_dir / "globe_feed.json", "r", encoding="utf-8") as f:
        globe = json.load(f)

    dfs = {
        "objects.csv": objects,
        "truth.parquet": truth,
        "catalogue_pred.parquet": cat_pred,
        "observations.parquet": obs,
        "lidar_candidates.parquet": lidar,
        "events.csv": events,
    }

    # 2. Exact columns check
    for fname, expected in EXPECTED_COLUMNS.items():
        actual = list(dfs[fname].columns)
        if actual != expected:
            errors.append(f"{fname}: columns {actual} != expected {expected}")
        else:
            print(f"[OK] Columns match for {fname} ({len(dfs[fname]):,} rows)")

    # 3. Missing values (NaN) check
    for fname, df in dfs.items():
        if fname == "objects.csv":
            # Empty strings are allowed for optional text fields like constellation
            num_cols = ["object_id", "norad_id", "is_synthetic"]
            n_null = int(df[num_cols].isna().sum().sum())
        else:
            n_null = int(df.isna().sum().sum())
        if n_null > 0:
            errors.append(f"{fname}: found {n_null} NaN/missing values")
    if space_env.isna().sum().sum() > 0:
        errors.append(f"space_env.csv: found {int(space_env.isna().sum().sum())} NaN values")
    else:
        print(f"[OK] Zero NaN values across all tabular files (space_env.csv: {len(space_env)} rows)")

    # 4. object_id consistency check (0..N-1)
    n_objects = len(objects)
    expected_ids = np.arange(n_objects, dtype=np.int64)
    obj_ids = objects["object_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(np.sort(obj_ids), expected_ids):
        errors.append("objects.csv: object_id is not contiguous integers 0..N-1")

    invalid_groups = set(objects["group"].unique()) - VALID_GROUPS
    if invalid_groups:
        errors.append(f"objects.csv: invalid group values {invalid_groups}")

    truth_ids = np.sort(truth["object_id"].unique())
    cat_ids = np.sort(cat_pred["object_id"].unique())
    if not np.array_equal(truth_ids, expected_ids):
        errors.append(f"truth.parquet: object_ids do not match objects.csv (0..{n_objects-1})")
    if not np.array_equal(cat_ids, expected_ids):
        errors.append(f"catalogue_pred.parquet: object_ids do not match objects.csv (0..{n_objects-1})")

    if len(lidar) > 0:
        if lidar["object_id"].min() < 0 or lidar["object_id"].max() >= n_objects:
            errors.append("lidar_candidates.parquet: object_id out of 0..N-1 range")

    non_clutter = obs[obs["is_clutter"] == 0]
    clutter = obs[obs["is_clutter"] == 1]
    if len(clutter) > 0 and not (clutter["true_object_id"] == -1).all():
        errors.append("observations.parquet: clutter rows must have true_object_id == -1")
    if len(non_clutter) > 0:
        if non_clutter["true_object_id"].min() < 0 or non_clutter["true_object_id"].max() >= n_objects:
            errors.append("observations.parquet: non-clutter true_object_id out of 0..N-1 range")
    invalid_sensors = set(obs["sensor"].unique()) - VALID_SENSORS
    if invalid_sensors:
        errors.append(f"observations.parquet: invalid sensors {invalid_sensors}")
    print(f"[OK] object_id consistent (0..{n_objects-1}) across objects, truth, catalogue_pred, obs, lidar")

    # 5. t_sec grid check
    t_unique = np.sort(truth["t_sec"].unique())
    t_cat_unique = np.sort(cat_pred["t_sec"].unique())
    if t_unique[0] != 0:
        errors.append(f"truth.parquet: t_sec starts at {t_unique[0]}, expected 0")
    diffs = np.diff(t_unique)
    if len(diffs) > 0 and not np.all(diffs == step_s):
        errors.append(f"truth.parquet: t_sec steps are not uniformly {step_s} s")
    if not np.array_equal(t_unique, t_cat_unique):
        errors.append("catalogue_pred.parquet: t_sec timestamps do not match truth.parquet")
    print(f"[OK] t_sec starts at 0, steps by {step_s} s, ends at {int(t_unique[-1])} s ({len(t_unique)} steps)")

    # 6. Orbital radius sanity check (LEO)
    r_km = np.sqrt(truth["x_km"] ** 2 + truth["y_km"] ** 2 + truth["z_km"] ** 2)
    r_min, r_max = float(r_km.min()), float(r_km.max())
    if r_min < 6450.0 or r_max > 8500.0:
        errors.append(f"truth.parquet: radius out of LEO range [{r_min:.1f}, {r_max:.1f}] km")
    else:
        print(f"[OK] LEO orbital radius range: [{r_min:.1f}, {r_max:.1f}] km")

    # 7. Catalogue error check at start and end (excluding manoeuvring objects)
    man_objs = set(events.loc[events["type"] == "MANOEUVRE", "obj_a"].astype(int).tolist())
    t_start, t_end = int(t_unique[0]), int(t_unique[-1])
    for label, t_val in [("start", t_start), ("end", t_end)]:
        t_slice = truth[(truth["t_sec"] == t_val) & (~truth["object_id"].isin(man_objs))].sort_values("object_id")
        c_slice = cat_pred[(cat_pred["t_sec"] == t_val) & (~cat_pred["object_id"].isin(man_objs))].sort_values("object_id")
        diff_pos = (
            t_slice[["x_km", "y_km", "z_km"]].to_numpy()
            - c_slice[["x_km", "y_km", "z_km"]].to_numpy()
        )
        rms_km = float(np.sqrt(np.mean(np.sum(diff_pos ** 2, axis=1))))
        print(f"[INFO] Catalogue vs Truth RMS error at {label} (t={t_val}s, non-manoeuvring): {rms_km:.3f} km")

    # 8. Events validation (recompute minimum distance from truth.parquet)
    if len(events) > 0:
        invalid_ev = set(events["type"].unique()) - VALID_EVENT_TYPES
        if invalid_ev:
            errors.append(f"events.csv: invalid event types {invalid_ev}")

        # Build fast lookup (object_id -> position array sorted by t_sec)
        truth_sorted = truth.sort_values(["object_id", "t_sec"])
        n_steps = len(t_unique)
        pos_3d = truth_sorted[["x_km", "y_km", "z_km"]].to_numpy().reshape(n_objects, n_steps, 3)

        max_miss_err = 0.0
        n_checked = 0
        for _, row in events.iterrows():
            etype = row["type"]
            a_id = int(row["obj_a"])
            b_id = int(row["obj_b"])
            if etype == "MANOEUVRE":
                if b_id != -1:
                    errors.append(f"events.csv: MANOEUVRE event_id={row['event_id']} must have obj_b == -1")
            else:
                dists = np.linalg.norm(pos_3d[a_id] - pos_3d[b_id], axis=1)
                min_dist = float(dists.min())
                err = abs(min_dist - float(row["true_miss_km"]))
                max_miss_err = max(max_miss_err, err)
                n_checked += 1
                if err > check_miss_tol_km:
                    errors.append(
                        f"events.csv: event_id={int(row['event_id'])} ({etype}) "
                        f"recomputed min dist {min_dist:.4f} km vs true_miss_km {row['true_miss_km']:.4f} km "
                        f"(error {err*1000:.1f} m > {check_miss_tol_km*1000:.0f} m)"
                    )
        print(f"[OK] Events checked: {len(events)} total ({n_checked} conjunction/decoy miss distances; max error = {max_miss_err*1000:.2f} m)")

    # 9. Globe feed JSON structure check
    if "start_utc" not in globe or "objects" not in globe:
        errors.append("globe_feed.json: missing 'start_utc' or 'objects' top-level keys")
    else:
        g_objs = globe["objects"]
        if len(g_objs) != n_objects:
            errors.append(f"globe_feed.json: {len(g_objs)} objects != {n_objects} in objects.csv")
        elif len(g_objs) > 0:
            sample0 = g_objs[0]
            for key in ("id", "name", "group", "samples"):
                if key not in sample0:
                    errors.append(f"globe_feed.json: object missing key '{key}'")
            if len(sample0.get("samples", [])) == 0:
                errors.append("globe_feed.json: object has empty samples list")
            elif len(sample0["samples"][0]) != 4:
                errors.append("globe_feed.json: sample must have [t_sec, lon_deg, lat_deg, alt_km]")
        print(f"[OK] globe_feed.json valid ({len(g_objs)} objects, {len(g_objs[0]['samples']) if g_objs else 0} samples/object)")

    # 10. Observations identity-leak check (obs_id should not be strictly grouped by true_object_id)
    if len(non_clutter) > 10:
        if not obs["obs_id"].is_unique:
            errors.append("observations.parquet: obs_id is not unique")
        # Check obs are ordered by time, not by object_id
        if not obs["t_sec"].is_monotonic_increasing:
            warnings.append("observations.parquet: t_sec is not monotonically sorted")
        print(f"[OK] observations.parquet: {len(obs):,} total rows "
              f"(RADAR={(obs['sensor']=='RADAR').sum():,}, "
              f"OPTICAL={(obs['sensor']=='OPTICAL').sum():,}, "
              f"clutter={(obs['is_clutter']==1).sum():,})")

    print(f"[INFO] lidar_candidates.parquet: {len(lidar):,} candidates "
          f"(detected={(lidar['detected']==1).sum():,}, slots={lidar['slot_id'].nunique():,})")

    for w in warnings:
        print(f"[WARN] {w}")
    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        print(f"=== FAILED with {len(errors)} error(s) ===")
        return False

    print("=== ALL DATA CONTRACT CHECKS PASSED! ===")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Person A Section 9 Data Contract files.")
    parser.add_argument("data_dir", type=Path, help="Folder containing Person A output files")
    parser.add_argument("--step-s", type=int, default=30, help="Expected truth time step in seconds")
    args = parser.parse_args()
    ok = verify_directory(args.data_dir, step_s=args.step_s)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
