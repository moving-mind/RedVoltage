"""
sim/make_dataset.py - Task A10: One-Command End-to-End Person A Pipeline (A3-A8)
================================================================================
Runs the complete Person A (Data & Simulation) pipeline using saved raw
CelesTrak files in `data/raw/` (NO new downloads by default!) and writes all 8
Section 9 DATA CONTRACT files into `data/out/` (or a custom `--out-dir`):

  1. A3: Load real LEO catalogue + SATCAT federation (`sim/load_catalogue.py`)
  2. A4: Propagate real satellites via vectorized SGP4 (`sim/propagate.py`)
  3. A6: Plant 1 Hero conjunction + 29 conjunctions + 150 decoys + 3 manoeuvres
         (`sim/events.py`)
  4. A5: Generate `catalogue_pred.parquet` (1 km -> 3 km growing error,
         pre-manoeuvre orbits for manoeuvring satellites) (`sim/propagate.py`)
  5. A7: Simulate Bengaluru RADAR, OPTICAL, CLUTTER, and 10 s LIDAR candidates
         (`sim/sensors.py`)
  6. A8: Generate 60 s `globe_feed.json` and `space_env.csv`
         (`sim/globe_federation.py`)

Usage (from project root):
    python sim/make_dataset.py                         # default 800 real objects, 24 h, 30 s
    python sim/make_dataset.py --n-objects 50          # quick scaling test (50 real objects)
    python sim/make_dataset.py --n-objects 300         # medium scaling test
    python sim/make_dataset.py --download              # download missing raw CelesTrak files once first
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from sim.load_catalogue import download_raw_catalogues, load_real_catalogue
from sim.propagate import propagate_satrecs, add_catalogue_error, states_to_dataframe
from sim.events import plant_events
from sim.sensors import simulate_sensors
from sim.globe_federation import build_globe_feed, build_space_env


def run_pipeline(
    n_real_objects: int = config.N_REAL_OBJECTS,
    duration_h: float = config.DURATION_H,
    step_s: int = config.STEP_S,
    seed: int = config.SEED,
    raw_dir: Path = config.RAW_DIR,
    out_dir: Path = config.OUT_DIR,
    download_if_missing: bool = False,
) -> dict:
    """Execute Tasks A3-A8 end-to-end and return timing & summary statistics."""
    t0_all = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    if download_if_missing:
        download_raw_catalogues(raw_dir=raw_dir, force=False)

    print(f"=== REDVOLTAGE SDA Person A Pipeline ===")
    print(f"Settings: N_REAL_OBJECTS={n_real_objects}, DURATION_H={duration_h}, STEP_S={step_s}, SEED={seed}")
    print(f"Output:   {out_dir}\n")

    # --- A3: Load real CelesTrak LEO catalogue + SATCAT federation ---
    t0 = time.perf_counter()
    real_objects_df, satrecs = load_real_catalogue(
        n_real_objects=n_real_objects,
        raw_dir=raw_dir,
        start_utc=config.START_UTC,
        duration_h=duration_h,
        seed=seed,
        allow_download=False,
    )
    timings["A3_load_catalogue_s"] = round(time.perf_counter() - t0, 2)
    print(f"[A3] Loaded {len(real_objects_df)} real LEO objects in {timings['A3_load_catalogue_s']:.2f} s")

    # --- A4: Vectorized SGP4 propagation ---
    t0 = time.perf_counter()
    t_grid, real_states = propagate_satrecs(
        satrecs, start_utc=config.START_UTC, duration_h=duration_h, step_s=step_s
    )
    timings["A4_propagate_s"] = round(time.perf_counter() - t0, 2)
    r_real = np.linalg.norm(real_states[:, :, :3], axis=2)
    print(
        f"[A4] Propagated {len(satrecs)} real objects x {len(t_grid)} steps "
        f"in {timings['A4_propagate_s']:.2f} s (radius {r_real.min():.1f}-{r_real.max():.1f} km)"
    )

    # --- A6: Plant Hero + 29 conjunctions + 150 decoys + 3 manoeuvres ---
    t0 = time.perf_counter()
    all_objects_df, truth_states, cat_base_states, events_df = plant_events(
        real_objects_df, real_states, t_grid, seed=seed
    )
    timings["A6_plant_events_s"] = round(time.perf_counter() - t0, 2)
    print(
        f"[A6] Planted {len(events_df)} events "
        f"(CONJUNCTION={(events_df['type']=='CONJUNCTION').sum()}, "
        f"DECOY={(events_df['type']=='DECOY').sum()}, "
        f"MANOEUVRE={(events_df['type']=='MANOEUVRE').sum()}) "
        f"-> {len(all_objects_df)} total objects in {timings['A6_plant_events_s']:.2f} s"
    )

    # --- A5: Add growing catalogue prediction error (1 km -> 3 km over 24 h) ---
    t0 = time.perf_counter()
    cat_states = add_catalogue_error(cat_base_states, t_grid, seed=seed)
    truth_df = states_to_dataframe(truth_states, t_grid)
    cat_df = states_to_dataframe(cat_states, t_grid)

    all_objects_df.to_csv(out_dir / "objects.csv", index=False)
    truth_df.to_parquet(out_dir / "truth.parquet", index=False)
    cat_df.to_parquet(out_dir / "catalogue_pred.parquet", index=False)
    events_df.to_csv(out_dir / "events.csv", index=False)
    timings["A5_catalogue_and_write_s"] = round(time.perf_counter() - t0, 2)

    # Print RMS check excluding the 3 manoeuvring satellites
    man_ids = set(events_df.loc[events_df["type"] == "MANOEUVRE", "obj_a"].astype(int).tolist())
    keep = np.array([i not in man_ids for i in range(len(all_objects_df))])
    rms0 = float(np.sqrt(np.mean(np.sum((cat_states[keep, 0, :3] - truth_states[keep, 0, :3]) ** 2, axis=1))))
    rms_end = float(np.sqrt(np.mean(np.sum((cat_states[keep, -1, :3] - truth_states[keep, -1, :3]) ** 2, axis=1))))
    print(
        f"[A5] Wrote truth & catalogue_pred in {timings['A5_catalogue_and_write_s']:.2f} s "
        f"(RMS error: start={rms0:.3f} km, end={rms_end:.3f} km)"
    )

    # --- A7: Simulate Bengaluru RADAR, OPTICAL, CLUTTER & 10s LIDAR ---
    t0 = time.perf_counter()
    obs_df, lidar_df = simulate_sensors(
        truth_states, t_grid, start_utc=config.START_UTC, seed=seed
    )
    obs_df.to_parquet(out_dir / "observations.parquet", index=False)
    lidar_df.to_parquet(out_dir / "lidar_candidates.parquet", index=False)
    timings["A7_sensors_s"] = round(time.perf_counter() - t0, 2)
    print(
        f"[A7] Simulated sensors in {timings['A7_sensors_s']:.2f} s: "
        f"RADAR={(obs_df['sensor']=='RADAR').sum():,}, "
        f"OPTICAL={(obs_df['sensor']=='OPTICAL').sum():,}, "
        f"CLUTTER={(obs_df['is_clutter']==1).sum():,}, "
        f"LIDAR_CANDIDATES={len(lidar_df):,} "
        f"(detected={(lidar_df['detected']==1).sum():,}, slots={lidar_df['slot_id'].nunique():,})"
    )

    # --- A8: Globe feed (60 s) & Space weather federation ---
    t0 = time.perf_counter()
    build_globe_feed(
        all_objects_df, truth_states, t_grid,
        out_path=out_dir / "globe_feed.json",
        start_utc=config.START_UTC,
        globe_step_s=config.GLOBE_STEP_S,
    )
    sw_df = build_space_env(raw_dir=raw_dir, out_path=out_dir / "space_env.csv")
    timings["A8_globe_and_fed_s"] = round(time.perf_counter() - t0, 2)
    print(f"[A8] Wrote globe_feed.json & space_env.csv ({len(sw_df)} days) in {timings['A8_globe_and_fed_s']:.2f} s")

    timings["total_s"] = round(time.perf_counter() - t0_all, 2)

    # Compute output file sizes
    file_sizes_mb = {}
    for fname in [
        "objects.csv", "truth.parquet", "catalogue_pred.parquet",
        "observations.parquet", "lidar_candidates.parquet",
        "events.csv", "globe_feed.json", "space_env.csv",
    ]:
        fpath = out_dir / fname
        file_sizes_mb[fname] = round(fpath.stat().st_size / (1024 * 1024), 3) if fpath.exists() else 0.0

    total_mb = round(sum(file_sizes_mb.values()), 2)
    print(f"\n=== DONE in {timings['total_s']:.2f} s | Total output size: {total_mb:.2f} MB ===")
    return {
        "n_real_objects": len(real_objects_df),
        "n_total_objects": len(all_objects_df),
        "n_steps": len(t_grid),
        "n_obs": len(obs_df),
        "n_radar": int((obs_df["sensor"] == "RADAR").sum()),
        "n_optical": int((obs_df["sensor"] == "OPTICAL").sum()),
        "n_clutter": int((obs_df["is_clutter"] == 1).sum()),
        "n_lidar_candidates": len(lidar_df),
        "n_lidar_slots": int(lidar_df["slot_id"].nunique()),
        "rms_start_km": round(rms0, 3),
        "rms_end_km": round(rms_end, 3),
        "timings": timings,
        "file_sizes_mb": file_sizes_mb,
        "total_mb": total_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task A10: Run full Person A pipeline (A3-A8).")
    parser.add_argument("--n-objects", type=int, default=config.N_REAL_OBJECTS, help="Number of real LEO objects")
    parser.add_argument("--duration-h", type=float, default=config.DURATION_H, help="Simulation duration (hours)")
    parser.add_argument("--step-s", type=int, default=config.STEP_S, help="Time step (seconds)")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed")
    parser.add_argument("--out-dir", type=Path, default=config.OUT_DIR, help="Output directory")
    parser.add_argument("--download", action="store_true", help="Download missing CelesTrak raw files once first")
    args = parser.parse_args()

    run_pipeline(
        n_real_objects=args.n_objects,
        duration_h=args.duration_h,
        step_s=args.step_s,
        seed=args.seed,
        out_dir=args.out_dir,
        download_if_missing=args.download,
    )


if __name__ == "__main__":
    main()
