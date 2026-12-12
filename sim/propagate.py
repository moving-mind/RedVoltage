"""
sim/propagate.py - Tasks A4 & A5: SGP4 Truth Propagation & Catalogue Error Model
================================================================================
Task A4:
  Uses the `sgp4` library's fast vectorized `SatrecArray.sgp4(jd, fr)` to
  propagate all selected real satellites over `DURATION_H` hours at `STEP_S`
  second intervals in the TEME coordinate frame (km, km/s).

Task A5:
  Generates `catalogue_pred.parquet` ("what the public catalogue predicts") by
  adding realistic position error growing from ~1.0 km at t = 0 to ~3.0 km at
  t = 24 h (mostly along-track, just like real LEO orbital drag uncertainty),
  plus small velocity noise.

Can be imported by `sim/make_dataset.py` OR run standalone to test A4 & A5:
    python sim/propagate.py --n-objects 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sgp4.api import Satrec, SatrecArray

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from sim.coords import utc_to_jd_arrays

STATE_COLUMNS = [
    "t_sec", "object_id", "x_km", "y_km", "z_km", "vx_kms", "vy_kms", "vz_kms",
]


def propagate_satrecs(
    satrecs: list[Satrec],
    start_utc: str = config.START_UTC,
    duration_h: float = config.DURATION_H,
    step_s: int = config.STEP_S,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Task A4: Vectorized SGP4 propagation for all `satrecs`.

    Returns:
        t_grid:     1D int64 array of timestamps [0, step_s, ..., duration_s].
        states_arr: 3D float64 array of shape (N_objects, N_steps, 6)
                    containing [x_km, y_km, z_km, vx_kms, vy_kms, vz_kms] in TEME.
    """
    duration_s = int(round(duration_h * 3600))
    t_grid = np.arange(0, duration_s + 1, step_s, dtype=np.int64)
    jd, fr = utc_to_jd_arrays(start_utc, t_grid)

    sat_array = SatrecArray(satrecs)
    e_arr, r_arr, v_arr = sat_array.sgp4(jd, fr)  # shapes: (N, T), (N, T, 3), (N, T, 3)

    bad_count = int(np.sum(e_arr != 0))
    if bad_count > 0:
        raise RuntimeError(f"SGP4 returned {bad_count} non-zero error codes during propagation.")
    if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(v_arr))):
        raise RuntimeError("SGP4 propagation produced NaN or Inf values.")

    states_arr = np.concatenate([r_arr, v_arr], axis=2).astype(np.float64)
    return t_grid, states_arr


def add_catalogue_error(
    base_states: np.ndarray,
    t_grid: np.ndarray,
    seed: int = config.SEED,
    start_sigma_km: float = config.CATALOGUE_ERROR["start_sigma_km"],
    end_sigma_km: float = config.CATALOGUE_ERROR["end_sigma_km"],
) -> np.ndarray:
    """
    Task A5: Create `catalogue_pred` by adding growing position error
    (1.0 km at t=0 -> 3.0 km at t=24 h, mostly along-track) and small velocity
    error to `base_states` (shape: N_objects, N_steps, 6).

    Why mostly along-track?
      In Low Earth Orbit, tiny uncertainties in atmospheric drag slowly push a
      satellite ahead or behind along its flight path much faster than sideways
      or up/down.
    """
    rng = np.random.default_rng(seed + 101)
    n_obj, n_t, _ = base_states.shape

    # Target 3D RMS error grows linearly from start_sigma_km (t=0) to end_sigma_km (t=24h)
    frac_24h = t_grid.astype(np.float64) / (24.0 * 3600.0)
    sigma_t = start_sigma_km + (end_sigma_km - start_sigma_km) * frac_24h  # (T,)

    # Compute local RTN (Radial, Along-Track, Cross-Track) unit vectors for all objects & times
    r_vec = base_states[:, :, :3]
    v_vec = base_states[:, :, 3:]
    r_norm = np.linalg.norm(r_vec, axis=2, keepdims=True)
    v_norm = np.linalg.norm(v_vec, axis=2, keepdims=True)

    r_hat = r_vec / np.maximum(r_norm, 1e-9)
    t_hat = v_vec / np.maximum(v_norm, 1e-9)
    n_vec = np.cross(r_hat, t_hat)
    n_hat = n_vec / np.maximum(np.linalg.norm(n_vec, axis=2, keepdims=True), 1e-9)

    # Error variance split: ~77.4% along-track, 9.0% radial, 13.6% cross-track
    # (0.88^2 + 0.30^2 + 0.3682^2 = 1.0000 -> expected 3D RMS equals sigma_t)
    w_t, w_r, w_n = 0.88, 0.30, np.sqrt(1.0 - 0.88**2 - 0.30**2)

    # Initial offset at t=0 (normalized so sample RMS is very close to target)
    z0_t = rng.normal(0.0, w_t, size=(n_obj, 1))
    z0_r = rng.normal(0.0, w_r, size=(n_obj, 1))
    z0_n = rng.normal(0.0, w_n, size=(n_obj, 1))

    # Independent drift component that grows with time so error is not purely static
    zd_t = rng.normal(0.0, w_t, size=(n_obj, 1))
    zd_r = rng.normal(0.0, w_r, size=(n_obj, 1))
    zd_n = rng.normal(0.0, w_n, size=(n_obj, 1))

    # Combine initial + growing drift with exact target variance sigma_t^2:
    # Var(a * Z0 + b * Zd) = a^2 + b^2 = sigma_t^2 when a = start_sigma, b = sqrt(sigma_t^2 - start_sigma^2)
    a_t = np.full_like(sigma_t, start_sigma_km)[None, :, None]
    b_t = np.sqrt(np.maximum(sigma_t**2 - start_sigma_km**2, 0.0))[None, :, None]

    err_t = a_t * z0_t[:, :, None] + b_t * zd_t[:, :, None]
    err_r = a_t * z0_r[:, :, None] + b_t * zd_r[:, :, None]
    err_n = a_t * z0_n[:, :, None] + b_t * zd_n[:, :, None]

    pos_err = err_t * t_hat + err_r * r_hat + err_n * n_hat

    # Small velocity error (~0.5 m/s per axis -> ~0.87 m/s 3D RMS)
    vel_bias = rng.normal(0.0, 0.0004, size=(n_obj, 1, 3))
    vel_jitter = rng.normal(0.0, 0.0002, size=(n_obj, n_t, 3))

    cat_states = base_states.copy()
    cat_states[:, :, :3] += pos_err
    cat_states[:, :, 3:] += vel_bias + vel_jitter
    return cat_states


def states_to_dataframe(states_arr: np.ndarray, t_grid: np.ndarray) -> pd.DataFrame:
    """Convert 3D array (N_objects, N_steps, 6) into a Section 9 DataFrame."""
    n_obj, n_t, _ = states_arr.shape
    return pd.DataFrame({
        "t_sec": np.tile(t_grid, n_obj),
        "object_id": np.repeat(np.arange(n_obj, dtype=np.int32), n_t),
        "x_km": states_arr[:, :, 0].ravel(),
        "y_km": states_arr[:, :, 1].ravel(),
        "z_km": states_arr[:, :, 2].ravel(),
        "vx_kms": states_arr[:, :, 3].ravel(),
        "vy_kms": states_arr[:, :, 4].ravel(),
        "vz_kms": states_arr[:, :, 5].ravel(),
    }, columns=STATE_COLUMNS)


def main() -> None:
    from sim.load_catalogue import load_real_catalogue

    parser = argparse.ArgumentParser(description="Tasks A4 & A5: Propagate truth and catalogue predictions.")
    parser.add_argument("--n-objects", type=int, default=50, help="Number of real LEO objects")
    parser.add_argument("--duration-h", type=float, default=config.DURATION_H, help="Duration in hours")
    parser.add_argument("--step-s", type=int, default=config.STEP_S, help="Time step in seconds")
    parser.add_argument("--out-dir", type=Path, default=config.OUT_DIR, help="Output directory")
    args = parser.parse_args()

    objects_df, satrecs = load_real_catalogue(
        n_real_objects=args.n_objects,
        duration_h=args.duration_h,
    )
    t_grid, truth_states = propagate_satrecs(
        satrecs, start_utc=config.START_UTC, duration_h=args.duration_h, step_s=args.step_s
    )
    cat_states = add_catalogue_error(truth_states, t_grid, seed=config.SEED)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    truth_df = states_to_dataframe(truth_states, t_grid)
    cat_df = states_to_dataframe(cat_states, t_grid)
    truth_df.to_parquet(args.out_dir / "truth.parquet", index=False)
    cat_df.to_parquet(args.out_dir / "catalogue_pred.parquet", index=False)

    # Sanity checks
    r_km = np.linalg.norm(truth_states[:, :, :3], axis=2)
    diff0 = np.linalg.norm(cat_states[:, 0, :3] - truth_states[:, 0, :3], axis=1)
    diff_end = np.linalg.norm(cat_states[:, -1, :3] - truth_states[:, -1, :3], axis=1)
    print(f"Propagated {len(satrecs)} objects over {args.duration_h} h ({len(t_grid)} steps).")
    print("Sanity checks:")
    print(f"  1. Radius range: [{r_km.min():.1f}, {r_km.max():.1f}] km (all finite: {np.isfinite(r_km).all()})")
    print(f"  2. Catalogue RMS error at t=0:   {np.sqrt(np.mean(diff0**2)):.3f} km (target ~1.0 km)")
    print(f"  3. Catalogue RMS error at t=end: {np.sqrt(np.mean(diff_end**2)):.3f} km (target ~3.0 km for 24 h)")


if __name__ == "__main__":
    main()
