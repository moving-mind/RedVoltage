"""
sim/make_sample.py - Task A2: Mock / Sample Dataset Generator (Checkpoint 1)
============================================================================
Generates a small, fast, self-contained 20-object, 2-hour, 30-second-step
dataset in `data/sample/` containing ALL 8 Person A Data Contract files:
  - objects.csv
  - truth.parquet
  - catalogue_pred.parquet
  - observations.parquet
  - lidar_candidates.parquet
  - events.csv
  - globe_feed.json
  - space_env.csv

Purpose: Gives teammates B, C, and D an immediately usable, Git-friendly
dataset with exact Section 9 column names before the full 800-object run.

Run from project root:
    python sim/make_sample.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Allow running directly as `python sim/make_sample.py` from any directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from sim.coords import (
    MU_EARTH_KM3_S2,
    R_EARTH_KM,
    J2_EARTH,
    utc_to_jd_arrays,
    gmst_rad_from_jd,
    teme_to_ecef,
    ecef_to_geodetic,
    geodetic_to_ecef,
    compute_elev_range_from_station,
    is_local_night,
)


def _accel_two_body_j2(r: np.ndarray) -> np.ndarray:
    """Gravitational acceleration (two-body + Earth J2 oblateness) in km/s^2."""
    x, y, z = r[0], r[1], r[2]
    r2 = x * x + y * y + z * z
    r_norm = np.sqrt(r2)
    r3 = r2 * r_norm
    mu = MU_EARTH_KM3_S2
    # Basic Newtonian gravity
    a = -mu * r / r3
    # J2 correction (Earth is slightly wider at the equator than the poles)
    z2_r2 = (z * z) / r2
    factor = 1.5 * J2_EARTH * mu * (R_EARTH_KM ** 2) / (r2 * r3)
    a[0] += factor * x * (5.0 * z2_r2 - 1.0)
    a[1] += factor * y * (5.0 * z2_r2 - 1.0)
    a[2] += factor * z * (5.0 * z2_r2 - 3.0)
    return a


def _rk4_step(state: np.ndarray, dt: float) -> np.ndarray:
    """Advance a 6-element state [x, y, z, vx, vy, vz] by `dt` seconds using RK4."""
    def deriv(s: np.ndarray) -> np.ndarray:
        out = np.empty(6, dtype=np.float64)
        out[:3] = s[3:]
        out[3:] = _accel_two_body_j2(s[:3])
        return out

    k1 = deriv(state)
    k2 = deriv(state + 0.5 * dt * k1)
    k3 = deriv(state + 0.5 * dt * k2)
    k4 = deriv(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def propagate_rk4(state0: np.ndarray, t_grid: np.ndarray, t_anchor_idx: int, substeps: int = 3) -> np.ndarray:
    """
    Propagate a 6-element state forward and backward from `t_grid[t_anchor_idx]`
    across all timestamps in `t_grid`. Returns array of shape (len(t_grid), 6).
    """
    n_t = len(t_grid)
    traj = np.zeros((n_t, 6), dtype=np.float64)
    traj[t_anchor_idx] = state0

    # Forward from anchor
    curr = state0.copy()
    for i in range(t_anchor_idx, n_t - 1):
        dt = float(t_grid[i + 1] - t_grid[i]) / substeps
        for _ in range(substeps):
            curr = _rk4_step(curr, dt)
        traj[i + 1] = curr

    # Backward from anchor
    curr = state0.copy()
    for i in range(t_anchor_idx, 0, -1):
        dt = float(t_grid[i - 1] - t_grid[i]) / substeps  # negative dt
        for _ in range(substeps):
            curr = _rk4_step(curr, dt)
        traj[i - 1] = curr

    return traj


def _make_circular_state(
    alt_km: float,
    inc_deg: float,
    raan_deg: float,
    u_deg: float,
) -> np.ndarray:
    """Create initial TEME position and velocity for a circular LEO orbit."""
    r_mag = R_EARTH_KM + alt_km
    v_mag = np.sqrt(MU_EARTH_KM3_S2 / r_mag)

    inc = np.radians(inc_deg)
    raan = np.radians(raan_deg)
    u = np.radians(u_deg)

    # Position & velocity in orbital plane -> rotated into TEME
    cos_u, sin_u = np.cos(u), np.sin(u)
    cos_o, sin_o = np.cos(raan), np.sin(raan)
    cos_i, sin_i = np.cos(inc), np.sin(inc)

    px = cos_o * cos_u - sin_o * sin_u * cos_i
    py = sin_o * cos_u + cos_o * sin_u * cos_i
    pz = sin_u * sin_i

    vx = -cos_o * sin_u - sin_o * cos_u * cos_i
    vy = -sin_o * sin_u + cos_o * cos_u * cos_i
    vz = cos_u * sin_i

    return np.array([
        r_mag * px, r_mag * py, r_mag * pz,
        v_mag * vx, v_mag * vy, v_mag * vz,
    ], dtype=np.float64)


def _make_crossing_debris_state(
    target_state: np.ndarray,
    miss_km: float,
    rel_speed_kms: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Place a synthetic debris object at `miss_km` from `target_state` at TCA,
    moving at a crossing speed `rel_speed_kms` (keeping a valid LEO circular speed).
    The offset is placed perpendicular to the relative velocity so TCA is an
    exact minimum of the separation distance.
    """
    r_a = target_state[:3]
    v_a = target_state[3:]
    r_hat = r_a / np.linalg.norm(r_a)
    v_mag = np.linalg.norm(v_a)
    t_hat = v_a / v_mag
    n_hat = np.cross(r_hat, t_hat)
    n_hat /= np.linalg.norm(n_hat)

    # Crossing angle theta in horizontal orbital plane: |v_b - v_a| = 2*v*sin(theta/2)
    sin_half = np.clip(rel_speed_kms / (2.0 * v_mag), 0.15, 0.95)
    theta = 2.0 * np.arcsin(sin_half) * rng.choice([-1.0, 1.0])
    v_b = v_mag * (np.cos(theta) * t_hat + np.sin(theta) * n_hat)

    # Unit vector perpendicular to relative velocity (v_b - v_a)
    v_rel = v_b - v_a
    v_rel_hat = v_rel / np.linalg.norm(v_rel)
    # Build two orthonormal axes perpendicular to v_rel_hat
    perp1 = r_hat - np.dot(r_hat, v_rel_hat) * v_rel_hat
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(v_rel_hat, perp1)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    offset_dir = np.cos(phi) * perp1 + np.sin(phi) * perp2

    r_b = r_a + miss_km * offset_dir
    return np.concatenate([r_b, v_b])


def generate_sample_dataset(out_dir: Path = config.SAMPLE_DIR) -> None:
    """Generate the complete 20-object, 2-hour, 30-second sample dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.SEED)

    duration_s = 2 * 3600  # 2 hours = 7200 s
    step_s = config.STEP_S  # 30 s
    t_grid = np.arange(0, duration_s + 1, step_s, dtype=np.int64)
    n_t = len(t_grid)

    # Compute Bengaluru ground station longitude in TEME at t=0 so several mock
    # orbits pass right over Bengaluru during this 2-hour sample window.
    jd_grid, fr_grid = utc_to_jd_arrays(config.START_UTC, t_grid)
    gmst_grid = gmst_rad_from_jd(jd_grid, fr_grid)
    sta_lat, sta_lon, sta_alt = config.GROUND_STATION
    bengaluru_teme_lon0 = (sta_lon + np.degrees(gmst_grid[0])) % 360.0

    # Define 17 base mock satellites + 3 synthetic debris (1 PLANTED + 2 DECOY) = 20 objects
    base_specs = [
        ("ISS (ZARYA) [MOCK]", 25544, "STATION", "", "PAY", "LARGE", "ISS", 418.0, 51.6),
        ("STARLINK-1001 [MOCK]", 44713, "STARLINK", "STARLINK", "PAY", "MEDIUM", "US", 550.0, 53.0),
        ("STARLINK-1002 [MOCK]", 44714, "STARLINK", "STARLINK", "PAY", "MEDIUM", "US", 552.0, 53.0),
        ("STARLINK-1003 [MOCK]", 44715, "STARLINK", "STARLINK", "PAY", "MEDIUM", "US", 548.0, 53.2),
        ("STARLINK-1004 [MOCK]", 44716, "STARLINK", "STARLINK", "PAY", "MEDIUM", "US", 555.0, 53.2),
        ("STARLINK-1005 [MOCK]", 44717, "STARLINK", "STARLINK", "PAY", "MEDIUM", "US", 545.0, 43.0),
        ("STARLINK-1006 [MOCK]", 44718, "STARLINK", "STARLINK", "PAY", "MEDIUM", "US", 560.0, 43.0),
        ("STARLINK-1007 [MOCK]", 44719, "STARLINK", "STARLINK", "PAY", "MEDIUM", "US", 540.0, 33.0),
        ("STARLINK-1008 [MOCK]", 44720, "STARLINK", "STARLINK", "PAY", "MEDIUM", "US", 542.0, 33.0),
        ("COSMOS 2251 DEB [MOCK]", 34454, "DEBRIS", "", "DEBRIS", "SMALL", "CIS", 620.0, 74.0),
        ("IRIDIUM 33 DEB [MOCK]", 33771, "DEBRIS", "", "DEBRIS", "SMALL", "US", 640.0, 86.4),
        ("FENGYUN 1C DEB [MOCK]", 31114, "DEBRIS", "", "DEBRIS", "SMALL", "PRC", 680.0, 98.8),
        ("SL-16 R/B DEB [MOCK]", 26070, "DEBRIS", "", "DEBRIS", "SMALL", "CIS", 610.0, 71.0),
        ("CARTOSAT-3 [MOCK]", 44804, "OTHER", "", "PAY", "MEDIUM", "IND", 509.0, 97.5),
        ("EOS-06 [MOCK]", 54361, "OTHER", "", "PAY", "MEDIUM", "IND", 740.0, 98.3),
        ("SENTINEL-2A [MOCK]", 40697, "OTHER", "", "PAY", "LARGE", "ESA", 786.0, 98.6),
        ("NOAA 20 [MOCK]", 43013, "OTHER", "", "PAY", "LARGE", "US", 825.0, 98.7),
    ]

    objects_rows = []
    truth_trajs = []

    for obj_id, spec in enumerate(base_specs):
        name, norad, grp, const, otype, rcs, owner, alt_km, inc_deg = spec
        # Spread orbits so many pass directly over Bengaluru during the 2-hour run
        raan_deg = (bengaluru_teme_lon0 + (obj_id - 8) * 6.5) % 360.0
        u_deg = (12.0 + (obj_id % 6) * 28.0) % 360.0
        s0 = _make_circular_state(alt_km, inc_deg, raan_deg, u_deg)
        traj = propagate_rk4(s0, t_grid, t_anchor_idx=0, substeps=2)
        truth_trajs.append(traj)
        objects_rows.append({
            "object_id": obj_id,
            "name": name,
            "norad_id": norad,
            "group": grp,
            "constellation": const,
            "is_synthetic": 0,
            "source": "SAMPLE_MOCK",
            "object_type": otype,
            "rcs_size": rcs,
            "owner": owner,
        })

    # Keep pre-manoeuvre copy for catalogue_pred before applying 1 sample manoeuvre
    cat_base_trajs = [tr.copy() for tr in truth_trajs]

    # Plant 1 MANOEUVRE on object_id=1 (STARLINK-1001) at t = 2400 s (40 min)
    man_obj = 1
    man_idx = int(2400 // step_s)
    man_dv_ms = 2.0
    s_man = truth_trajs[man_obj][man_idx].copy()
    v_dir = s_man[3:] / np.linalg.norm(s_man[3:])
    s_man[3:] += (man_dv_ms / 1000.0) * v_dir
    post_traj = propagate_rk4(s_man, t_grid[man_idx:], t_anchor_idx=0, substeps=2)
    truth_trajs[man_obj][man_idx:] = post_traj

    events_rows = []
    event_id = 0

    # Plant 1 HERO CONJUNCTION (obj_a=0 ISS, obj_b=17) at t = 3600 s (1 h), miss 0.48 km
    conj_specs = [
        ("CONJUNCTION", "PLANTED", "HERO-DEB-001", 990001, 0, int(3600 // step_s), 0.48, 8.5),
        ("DECOY", "DECOY", "DECOY-DEB-001", 990002, 2, int(2700 // step_s), 3.20, 7.2),
        ("DECOY", "DECOY", "DECOY-DEB-002", 990003, 13, int(5400 // step_s), 6.50, 9.8),
    ]

    for etype, grp, dname, dnorad, target_id, tca_idx, miss_km, rel_spd in conj_specs:
        deb_id = len(objects_rows)
        deb_state_tca = _make_crossing_debris_state(
            truth_trajs[target_id][tca_idx], miss_km, rel_spd, rng
        )
        deb_traj = propagate_rk4(deb_state_tca, t_grid, t_anchor_idx=tca_idx, substeps=2)
        truth_trajs.append(deb_traj)
        cat_base_trajs.append(deb_traj.copy())

        objects_rows.append({
            "object_id": deb_id,
            "name": dname,
            "norad_id": dnorad,
            "group": grp,
            "constellation": "",
            "is_synthetic": 1,
            "source": "SYNTHETIC_DEBRIS",
            "object_type": "DEBRIS",
            "rcs_size": "SMALL",
            "owner": "SYNTH",
        })
        events_rows.append({
            "event_id": event_id,
            "type": etype,
            "obj_a": target_id,
            "obj_b": deb_id,
            "t_sec": int(t_grid[tca_idx]),
            "true_miss_km": float(miss_km),
            "delta_v_ms": 0.0,
        })
        event_id += 1

    # Record the planted manoeuvre in events.csv
    events_rows.append({
        "event_id": event_id,
        "type": "MANOEUVRE",
        "obj_a": man_obj,
        "obj_b": -1,
        "t_sec": int(t_grid[man_idx]),
        "true_miss_km": 0.0,
        "delta_v_ms": float(man_dv_ms),
    })

    n_objects = len(objects_rows)
    assert n_objects == 20, f"Expected 20 objects in sample dataset, got {n_objects}"

    # Build truth.parquet and catalogue_pred.parquet
    truth_arr = np.stack(truth_trajs, axis=0)      # (N, T, 6)
    cat_arr = np.stack(cat_base_trajs, axis=0)     # (N, T, 6)

    # Add realistic growing catalogue error (1.0 km -> 3.0 km over 24 h; scaled smoothly here)
    frac_24h = t_grid / (24.0 * 3600.0)
    sigma_pos_t = (
        config.CATALOGUE_ERROR["start_sigma_km"]
        + (config.CATALOGUE_ERROR["end_sigma_km"] - config.CATALOGUE_ERROR["start_sigma_km"]) * frac_24h
    )

    cat_noisy = cat_arr.copy()
    for i in range(n_objects):
        # Smooth random bias + drift mostly along-track so RMS matches sigma_pos_t
        v_norm = np.linalg.norm(cat_arr[i, :, 3:], axis=1, keepdims=True)
        t_hat = cat_arr[i, :, 3:] / np.maximum(v_norm, 1e-9)
        r_norm = np.linalg.norm(cat_arr[i, :, :3], axis=1, keepdims=True)
        r_hat = cat_arr[i, :, :3] / np.maximum(r_norm, 1e-9)
        n_hat = np.cross(r_hat, t_hat)

        # Draw unit-RMS 3D error components (mostly along-track: 0.85, radial: 0.35, cross: 0.39 -> norm=1)
        z_t = rng.normal(0.0, 0.85)
        z_r = rng.normal(0.0, 0.35)
        z_n = rng.normal(0.0, 0.39)
        err_pos = sigma_pos_t[:, None] * (z_t * t_hat + z_r * r_hat + z_n * n_hat)
        cat_noisy[i, :, :3] += err_pos
        cat_noisy[i, :, 3:] += rng.normal(0.0, 0.0005, size=(n_t, 3))

    # Flatten into Section 9 DataFrames
    obj_id_col = np.repeat(np.arange(n_objects, dtype=np.int32), n_t)
    t_sec_col = np.tile(t_grid, n_objects)

    truth_df = pd.DataFrame({
        "t_sec": t_sec_col,
        "object_id": obj_id_col,
        "x_km": truth_arr[:, :, 0].ravel(),
        "y_km": truth_arr[:, :, 1].ravel(),
        "z_km": truth_arr[:, :, 2].ravel(),
        "vx_kms": truth_arr[:, :, 3].ravel(),
        "vy_kms": truth_arr[:, :, 4].ravel(),
        "vz_kms": truth_arr[:, :, 5].ravel(),
    })

    cat_df = pd.DataFrame({
        "t_sec": t_sec_col,
        "object_id": obj_id_col,
        "x_km": cat_noisy[:, :, 0].ravel(),
        "y_km": cat_noisy[:, :, 1].ravel(),
        "z_km": cat_noisy[:, :, 2].ravel(),
        "vx_kms": cat_noisy[:, :, 3].ravel(),
        "vy_kms": cat_noisy[:, :, 4].ravel(),
        "vz_kms": cat_noisy[:, :, 5].ravel(),
    })

    # Simulate RADAR + OPTICAL observations and clutter
    gmst_rep = np.tile(gmst_grid, n_objects)
    night_mask_t = is_local_night(config.START_UTC, t_grid, sta_lat, sta_lon)
    night_rep = np.tile(night_mask_t, n_objects)

    elev_deg, slant_km = compute_elev_range_from_station(
        truth_df["x_km"].to_numpy(),
        truth_df["y_km"].to_numpy(),
        truth_df["z_km"].to_numpy(),
        gmst_rep,
        sta_lat, sta_lon, sta_alt,
    )

    obs_parts = []
    # RADAR
    r_cfg = config.SENSORS["RADAR"]
    r_vis = (elev_deg > r_cfg["min_elev_deg"]) & (rng.random(len(truth_df)) < r_cfg["detect_prob"])
    if r_vis.any():
        r_ang_rad = np.radians(r_cfg["angle_sigma_deg"])
        r_range_km = r_cfg["range_sigma_m"] / 1000.0
        r_sigma = np.sqrt(r_range_km ** 2 + (slant_km[r_vis] * r_ang_rad) ** 2)
        n_r = int(r_vis.sum())
        noise = rng.normal(0.0, 1.0, size=(n_r, 3)) * (r_sigma[:, None] / np.sqrt(3.0))
        obs_parts.append(pd.DataFrame({
            "t_sec": truth_df["t_sec"].to_numpy()[r_vis],
            "sensor": "RADAR",
            "x_km": truth_df["x_km"].to_numpy()[r_vis] + noise[:, 0],
            "y_km": truth_df["y_km"].to_numpy()[r_vis] + noise[:, 1],
            "z_km": truth_df["z_km"].to_numpy()[r_vis] + noise[:, 2],
            "sigma_km": r_sigma,
            "is_clutter": np.zeros(n_r, dtype=np.int8),
            "true_object_id": truth_df["object_id"].to_numpy()[r_vis],
        }))

    # OPTICAL (night only)
    o_cfg = config.SENSORS["OPTICAL"]
    o_vis = (elev_deg > o_cfg["min_elev_deg"]) & night_rep & (rng.random(len(truth_df)) < o_cfg["detect_prob"])
    if o_vis.any():
        o_ang_rad = np.radians(o_cfg["angle_sigma_arcsec"] / 3600.0)
        # Optical cross-track sigma ~ slant_range * 2 arcsec, plus small range uncertainty (~20 m)
        o_sigma = np.sqrt((0.020) ** 2 + (slant_km[o_vis] * o_ang_rad) ** 2)
        n_o = int(o_vis.sum())
        noise = rng.normal(0.0, 1.0, size=(n_o, 3)) * (o_sigma[:, None] / np.sqrt(3.0))
        obs_parts.append(pd.DataFrame({
            "t_sec": truth_df["t_sec"].to_numpy()[o_vis],
            "sensor": "OPTICAL",
            "x_km": truth_df["x_km"].to_numpy()[o_vis] + noise[:, 0],
            "y_km": truth_df["y_km"].to_numpy()[o_vis] + noise[:, 1],
            "z_km": truth_df["z_km"].to_numpy()[o_vis] + noise[:, 2],
            "sigma_km": o_sigma,
            "is_clutter": np.zeros(n_o, dtype=np.int8),
            "true_object_id": truth_df["object_id"].to_numpy()[o_vis],
        }))

    # Clutter (~30 per hour -> 60 in 2 hours)
    n_clutter = int(config.CLUTTER_PER_HOUR * (duration_s / 3600.0))
    clut_t = rng.choice(t_grid, size=n_clutter)
    # Place clutter near random real truth positions (+/- 15 km) so it looks realistic in LEO
    rand_rows = rng.integers(0, len(truth_df), size=n_clutter)
    clut_pos = truth_df.iloc[rand_rows][["x_km", "y_km", "z_km"]].to_numpy() + rng.normal(0.0, 15.0, size=(n_clutter, 3))
    clut_sensors = rng.choice(["RADAR", "OPTICAL"], size=n_clutter, p=[0.75, 0.25])
    clut_sigma = np.where(clut_sensors == "RADAR", 0.85, 0.03)
    obs_parts.append(pd.DataFrame({
        "t_sec": clut_t,
        "sensor": clut_sensors,
        "x_km": clut_pos[:, 0],
        "y_km": clut_pos[:, 1],
        "z_km": clut_pos[:, 2],
        "sigma_km": clut_sigma,
        "is_clutter": np.ones(n_clutter, dtype=np.int8),
        "true_object_id": np.full(n_clutter, -1, dtype=np.int32),
    }))

    obs_df = pd.concat(obs_parts, ignore_index=True)
    # Shuffle within each timestamp and sort by t_sec so obs_id NEVER leaks object_id
    obs_df["_rand"] = rng.random(len(obs_df))
    obs_df = obs_df.sort_values(["t_sec", "_rand"]).drop(columns=["_rand"]).reset_index(drop=True)
    obs_df.insert(0, "obs_id", np.arange(len(obs_df), dtype=np.int64))

    # Simulate LIDAR candidates on 10-second slots (linearly interpolated from 30s truth)
    l_cfg = config.SENSORS["LIDAR"]
    t_lidar = np.arange(0, duration_s + 1, config.LIDAR_SLOT_S, dtype=np.int64)
    jd_l, fr_l = utc_to_jd_arrays(config.START_UTC, t_lidar)
    gmst_l = gmst_rad_from_jd(jd_l, fr_l)
    lidar_rows = []
    l_sigma_km = l_cfg["range_sigma_m"] / 1000.0  # 0.001 km = 1 m

    for obj_id in range(n_objects):
        # Fast cubic/linear interpolation of truth positions onto 10-second slots
        x_l = np.interp(t_lidar, t_grid, truth_arr[obj_id, :, 0])
        y_l = np.interp(t_lidar, t_grid, truth_arr[obj_id, :, 1])
        z_l = np.interp(t_lidar, t_grid, truth_arr[obj_id, :, 2])
        el_l, _ = compute_elev_range_from_station(x_l, y_l, z_l, gmst_l, sta_lat, sta_lon, sta_alt)
        vis = el_l > l_cfg["min_elev_deg"]
        if vis.any():
            n_v = int(vis.sum())
            noise = rng.normal(0.0, l_sigma_km / np.sqrt(3.0), size=(n_v, 3))
            det = (rng.random(n_v) < l_cfg["detect_prob"]).astype(np.int8)
            lidar_rows.append(pd.DataFrame({
                "slot_id": (t_lidar[vis] // config.LIDAR_SLOT_S).astype(np.int64),
                "t_sec": t_lidar[vis],
                "object_id": np.full(n_v, obj_id, dtype=np.int32),
                "x_km": x_l[vis] + noise[:, 0],
                "y_km": y_l[vis] + noise[:, 1],
                "z_km": z_l[vis] + noise[:, 2],
                "sigma_km": np.full(n_v, l_sigma_km, dtype=np.float64),
                "detected": det,
            }))

    lidar_df = (
        pd.concat(lidar_rows, ignore_index=True)
        .sort_values(["slot_id", "object_id"])
        .reset_index(drop=True)
        if lidar_rows
        else pd.DataFrame(columns=["slot_id", "t_sec", "object_id", "x_km", "y_km", "z_km", "sigma_km", "detected"])
    )

    # Build globe_feed.json (decimated to 60 s)
    globe_idx = np.where(t_grid % config.GLOBE_STEP_S == 0)[0]
    globe_objects = []
    for row in objects_rows:
        oid = row["object_id"]
        xs = truth_arr[oid, globe_idx, 0]
        ys = truth_arr[oid, globe_idx, 1]
        zs = truth_arr[oid, globe_idx, 2]
        xe, ye, ze = teme_to_ecef(xs, ys, zs, gmst_grid[globe_idx])
        lon, lat, alt = ecef_to_geodetic(xe, ye, ze)
        samples = [
            [int(t_grid[idx]), round(float(lo), 4), round(float(la), 4), round(float(al), 2)]
            for idx, lo, la, al in zip(globe_idx, lon, lat, alt)
        ]
        globe_objects.append({
            "id": int(oid),
            "name": row["name"],
            "group": row["group"],
            "samples": samples,
        })
    globe_feed = {"start_utc": config.START_UTC, "objects": globe_objects}

    # Build sample space_env.csv (mock values; real CelesTrak space weather is fetched in A8)
    space_env_df = pd.DataFrame([
        {"date": "2026-12-10", "f107_obs": 148.2, "f107_adj": 143.9, "kp_sum": 18, "kp_avg": 2.25, "ap_avg": 9, "source": "SAMPLE_MOCK"},
        {"date": "2026-12-11", "f107_obs": 151.0, "f107_adj": 146.5, "kp_sum": 21, "kp_avg": 2.63, "ap_avg": 12, "source": "SAMPLE_MOCK"},
        {"date": "2026-12-12", "f107_obs": 149.5, "f107_adj": 145.1, "kp_sum": 16, "kp_avg": 2.00, "ap_avg": 8, "source": "SAMPLE_MOCK"},
    ])

    # Write all 8 Data Contract files
    pd.DataFrame(objects_rows).to_csv(out_dir / "objects.csv", index=False)
    truth_df.to_parquet(out_dir / "truth.parquet", index=False)
    cat_df.to_parquet(out_dir / "catalogue_pred.parquet", index=False)
    obs_df.to_parquet(out_dir / "observations.parquet", index=False)
    lidar_df.to_parquet(out_dir / "lidar_candidates.parquet", index=False)
    pd.DataFrame(events_rows).to_csv(out_dir / "events.csv", index=False)
    with open(out_dir / "globe_feed.json", "w", encoding="utf-8") as f:
        json.dump(globe_feed, f)
    space_env_df.to_csv(out_dir / "space_env.csv", index=False)

    print(f"Sample dataset generated in: {out_dir}")
    print(f"  objects: {n_objects}, truth rows: {len(truth_df):,}, obs rows: {len(obs_df):,}, lidar rows: {len(lidar_df):,}")


if __name__ == "__main__":
    generate_sample_dataset()
