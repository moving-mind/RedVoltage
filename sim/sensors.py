"""
sim/sensors.py - Task A7: Simulated Sensor Observation & LiDAR Candidate Generator
==================================================================================
Generates SIMULATED measurements from a Bengaluru ground station
(12.9716 N, 77.5946 E, 0.9 km altitude) in the TEME coordinate frame:

1. `observations.parquet` (RADAR + OPTICAL + CLUTTER):
   - RADAR:   visible when elevation > 10 deg, ~10% missed detections,
              position sigma from 50 m range + 0.05 deg angle (~0.5 - 1.6 km).
   - OPTICAL: visible when elevation > 15 deg AND local night at Bengaluru
              (Sun elevation < -6 deg), ~10% missed detections,
              position sigma from 2 arcsec angle + radar-aided range (~25 - 40 m).
   - CLUTTER: ~30 false detections per hour (is_clutter=1, true_object_id=-1).
   - Identity-leak check: rows are sorted by `t_sec` and shuffled within each
     timestamp before assigning `obs_id`, so NO column except `true_object_id`
     reveals object identity.

2. `lidar_candidates.parquet` (steerable scarce laser ranging resource):
   - Evaluated every 10 seconds (`LIDAR_SLOT_S = 10`, `slot_id = t_sec // 10`).
   - Uses cubic Hermite interpolation (matching both position and velocity from
     30 s truth) so 10 s positions stay accurate to ~centimeters along curved
     LEO orbits.
   - Visible when elevation > 20 deg, position sigma = 1 m (0.001 km),
     detected=1 with probability 0.90 (~10% missed returns).
   - Person C's scheduler selects at most ONE candidate per 10-second slot.

HONESTY NOTE: All sensor measurements generated here are SIMULATED from
propagated orbital trajectories; they are NOT live physical sensor streams.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from sim.coords import (
    utc_to_jd_arrays,
    gmst_rad_from_jd,
    compute_elev_range_from_station,
    is_local_night,
)

OBS_COLUMNS = [
    "obs_id", "t_sec", "sensor", "x_km", "y_km", "z_km",
    "sigma_km", "is_clutter", "true_object_id",
]

LIDAR_COLUMNS = [
    "slot_id", "t_sec", "object_id", "x_km", "y_km", "z_km",
    "sigma_km", "detected",
]


def _hermite_interp_positions(
    states_chunk: np.ndarray,
    t_grid: np.ndarray,
    t_target: np.ndarray,
) -> np.ndarray:
    """
    Cubic Hermite interpolation of satellite positions from `t_grid` (30 s step)
    onto finer `t_target` (10 s LiDAR slots) using both position and velocity.

    Why Hermite instead of linear interpolation?
      Over 30 s, a curved LEO orbit bends by ~900 m from a straight line.
      Using velocity at both endpoints keeps 10 s positions accurate to ~1 cm,
      which is essential for 1-meter LiDAR simulation.

    Args:
        states_chunk: (M, T_grid, 6) array of [x, y, z, vx, vy, vz].
        t_grid:       (T_grid,) uniform timestamps in seconds.
        t_target:     (T_target,) target timestamps within [t_grid[0], t_grid[-1]].

    Returns:
        pos_target:   (M, T_target, 3) interpolated positions in km.
    """
    dt = float(t_grid[1] - t_grid[0])
    idx0 = np.clip(((t_target - t_grid[0]) // dt).astype(np.int64), 0, len(t_grid) - 2)
    idx1 = idx0 + 1
    u = ((t_target - t_grid[idx0]) / dt).astype(np.float64)  # normalized in [0, 1]

    u2 = u * u
    u3 = u2 * u
    # Standard cubic Hermite basis functions
    h00 = (2.0 * u3 - 3.0 * u2 + 1.0)[None, :, None]
    h10 = (u3 - 2.0 * u2 + u)[None, :, None] * dt
    h01 = (-2.0 * u3 + 3.0 * u2)[None, :, None]
    h11 = (u3 - u2)[None, :, None] * dt

    p0 = states_chunk[:, idx0, :3]
    v0 = states_chunk[:, idx0, 3:]
    p1 = states_chunk[:, idx1, :3]
    v1 = states_chunk[:, idx1, 3:]

    return h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1


def simulate_sensors(
    truth_states: np.ndarray,
    t_grid: np.ndarray,
    start_utc: str = config.START_UTC,
    seed: int = config.SEED,
    station: tuple[float, float, float] = config.GROUND_STATION,
    lidar_slot_s: int = config.LIDAR_SLOT_S,
    clutter_per_hour: float = config.CLUTTER_PER_HOUR,
    chunk_size: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simulate RADAR, OPTICAL, CLUTTER (`observations.parquet`) and 10-second
    steerable LIDAR candidates (`lidar_candidates.parquet`) from `truth_states`.
    """
    rng = np.random.default_rng(seed + 303)
    n_obj, n_t, _ = truth_states.shape
    sta_lat, sta_lon, sta_alt = station

    # Precompute GMST & local night mask for the truth time grid
    jd_grid, fr_grid = utc_to_jd_arrays(start_utc, t_grid)
    gmst_grid = gmst_rad_from_jd(jd_grid, fr_grid)
    night_grid = is_local_night(start_utc, t_grid, sta_lat, sta_lon)

    r_cfg = config.SENSORS["RADAR"]
    o_cfg = config.SENSORS["OPTICAL"]
    l_cfg = config.SENSORS["LIDAR"]

    r_range_km = r_cfg["range_sigma_m"] / 1000.0
    r_ang_rad = np.radians(r_cfg["angle_sigma_deg"])
    o_ang_rad = np.radians(o_cfg["angle_sigma_arcsec"] / 3600.0)
    o_range_aid_km = 0.025  # 25 m radar/track-aided range uncertainty for optical
    l_sigma_km = l_cfg["range_sigma_m"] / 1000.0  # 0.001 km (1 meter)

    obs_chunks: list[pd.DataFrame] = []

    # -----------------------------------------------------------------------
    # 1. RADAR & OPTICAL observations (processed in chunks for low RAM usage)
    # -----------------------------------------------------------------------
    for start_i in range(0, n_obj, chunk_size):
        end_i = min(start_i + chunk_size, n_obj)
        m = end_i - start_i
        pos = truth_states[start_i:end_i, :, :3]  # (m, T, 3)

        gmst_2d = np.broadcast_to(gmst_grid[None, :], (m, n_t))
        night_2d = np.broadcast_to(night_grid[None, :], (m, n_t))

        elev_deg, slant_km = compute_elev_range_from_station(
            pos[:, :, 0], pos[:, :, 1], pos[:, :, 2],
            gmst_2d, sta_lat, sta_lon, sta_alt,
        )

        obj_ids_2d = np.broadcast_to(np.arange(start_i, end_i, dtype=np.int32)[:, None], (m, n_t))
        t_2d = np.broadcast_to(t_grid[None, :], (m, n_t))

        # --- RADAR ---
        r_mask = (elev_deg > r_cfg["min_elev_deg"]) & (rng.random((m, n_t)) < r_cfg["detect_prob"])
        if np.any(r_mask):
            n_r = int(np.sum(r_mask))
            r_sig = np.sqrt(r_range_km**2 + (slant_km[r_mask] * r_ang_rad) ** 2)
            noise = rng.normal(0.0, 1.0, size=(n_r, 3)) * (r_sig[:, None] / np.sqrt(3.0))
            p_sel = pos[r_mask]
            obs_chunks.append(pd.DataFrame({
                "t_sec": t_2d[r_mask],
                "sensor": "RADAR",
                "x_km": p_sel[:, 0] + noise[:, 0],
                "y_km": p_sel[:, 1] + noise[:, 1],
                "z_km": p_sel[:, 2] + noise[:, 2],
                "sigma_km": r_sig,
                "is_clutter": np.zeros(n_r, dtype=np.int8),
                "true_object_id": obj_ids_2d[r_mask],
            }))

        # --- OPTICAL (local night only) ---
        o_mask = (
            (elev_deg > o_cfg["min_elev_deg"])
            & night_2d
            & (rng.random((m, n_t)) < o_cfg["detect_prob"])
        )
        if np.any(o_mask):
            n_o = int(np.sum(o_mask))
            o_sig = np.sqrt(o_range_aid_km**2 + (slant_km[o_mask] * o_ang_rad) ** 2)
            noise = rng.normal(0.0, 1.0, size=(n_o, 3)) * (o_sig[:, None] / np.sqrt(3.0))
            p_sel = pos[o_mask]
            obs_chunks.append(pd.DataFrame({
                "t_sec": t_2d[o_mask],
                "sensor": "OPTICAL",
                "x_km": p_sel[:, 0] + noise[:, 0],
                "y_km": p_sel[:, 1] + noise[:, 1],
                "z_km": p_sel[:, 2] + noise[:, 2],
                "sigma_km": o_sig,
                "is_clutter": np.zeros(n_o, dtype=np.int8),
                "true_object_id": obj_ids_2d[o_mask],
            }))

    real_obs_df = pd.concat(obs_chunks, ignore_index=True) if obs_chunks else pd.DataFrame(columns=OBS_COLUMNS[1:])

    # -----------------------------------------------------------------------
    # 2. CLUTTER (~30 false detections per hour, is_clutter=1, true_object_id=-1)
    # -----------------------------------------------------------------------
    duration_h = float(t_grid[-1] - t_grid[0]) / 3600.0
    n_clutter = max(1, int(round(clutter_per_hour * duration_h)))

    if len(real_obs_df) > 0:
        # Anchor clutter near real visible passes (+/- 15 km) so clutter falls in
        # the ground station's actual field of view and challenges association.
        sample_idx = rng.integers(0, len(real_obs_df), size=n_clutter)
        base_c = real_obs_df.iloc[sample_idx]
        c_pos = base_c[["x_km", "y_km", "z_km"]].to_numpy() + rng.normal(0.0, 15.0, size=(n_clutter, 3))
        c_t = base_c["t_sec"].to_numpy(dtype=np.int64)
        c_sensor = base_c["sensor"].to_numpy()
        c_sigma = base_c["sigma_km"].to_numpy(dtype=np.float64)
    else:
        c_t = rng.choice(t_grid, size=n_clutter)
        rand_o = rng.integers(0, n_obj, size=n_clutter)
        rand_t = rng.integers(0, n_t, size=n_clutter)
        c_pos = truth_states[rand_o, rand_t, :3] + rng.normal(0.0, 15.0, size=(n_clutter, 3))
        c_sensor = np.full(n_clutter, "RADAR")
        c_sigma = np.full(n_clutter, 0.9, dtype=np.float64)

    clutter_df = pd.DataFrame({
        "t_sec": c_t,
        "sensor": c_sensor,
        "x_km": c_pos[:, 0],
        "y_km": c_pos[:, 1],
        "z_km": c_pos[:, 2],
        "sigma_km": c_sigma,
        "is_clutter": np.ones(n_clutter, dtype=np.int8),
        "true_object_id": np.full(n_clutter, -1, dtype=np.int32),
    })

    obs_df = pd.concat([real_obs_df, clutter_df], ignore_index=True)
    # Shuffle within each timestamp so obs_id NEVER reveals object_id ordering
    obs_df["_tie"] = rng.random(len(obs_df))
    obs_df = obs_df.sort_values(["t_sec", "_tie"]).drop(columns=["_tie"]).reset_index(drop=True)
    obs_df.insert(0, "obs_id", np.arange(len(obs_df), dtype=np.int64))
    obs_df = obs_df[OBS_COLUMNS]

    # -----------------------------------------------------------------------
    # 3. LIDAR candidates on every 10-second slot (elev > 20 deg)
    # -----------------------------------------------------------------------
    t_lidar = np.arange(int(t_grid[0]), int(t_grid[-1]) + 1, lidar_slot_s, dtype=np.int64)
    n_tl = len(t_lidar)
    slot_ids = (t_lidar // lidar_slot_s).astype(np.int64)
    jd_l, fr_l = utc_to_jd_arrays(start_utc, t_lidar)
    gmst_l = gmst_rad_from_jd(jd_l, fr_l)

    lidar_chunks: list[pd.DataFrame] = []
    for start_i in range(0, n_obj, chunk_size):
        end_i = min(start_i + chunk_size, n_obj)
        m = end_i - start_i
        pos_l = _hermite_interp_positions(truth_states[start_i:end_i], t_grid, t_lidar)

        gmst_2d = np.broadcast_to(gmst_l[None, :], (m, n_tl))
        elev_l, _ = compute_elev_range_from_station(
            pos_l[:, :, 0], pos_l[:, :, 1], pos_l[:, :, 2],
            gmst_2d, sta_lat, sta_lon, sta_alt,
        )
        vis = elev_l > l_cfg["min_elev_deg"]
        if np.any(vis):
            n_v = int(np.sum(vis))
            obj_ids_2d = np.broadcast_to(np.arange(start_i, end_i, dtype=np.int32)[:, None], (m, n_tl))
            t_2d = np.broadcast_to(t_lidar[None, :], (m, n_tl))
            slot_2d = np.broadcast_to(slot_ids[None, :], (m, n_tl))

            p_sel = pos_l[vis]
            noise = rng.normal(0.0, l_sigma_km / np.sqrt(3.0), size=(n_v, 3))
            detected = (rng.random(n_v) < l_cfg["detect_prob"]).astype(np.int8)

            lidar_chunks.append(pd.DataFrame({
                "slot_id": slot_2d[vis],
                "t_sec": t_2d[vis],
                "object_id": obj_ids_2d[vis],
                "x_km": p_sel[:, 0] + noise[:, 0],
                "y_km": p_sel[:, 1] + noise[:, 1],
                "z_km": p_sel[:, 2] + noise[:, 2],
                "sigma_km": np.full(n_v, l_sigma_km, dtype=np.float64),
                "detected": detected,
            }))

    lidar_df = (
        pd.concat(lidar_chunks, ignore_index=True)
        .sort_values(["slot_id", "object_id"])
        .reset_index(drop=True)[LIDAR_COLUMNS]
        if lidar_chunks
        else pd.DataFrame(columns=LIDAR_COLUMNS)
    )

    return obs_df, lidar_df
