"""
sim/events.py - Task A6: Plant Conjunctions, Decoys, and Manoeuvres
===================================================================
Creates realistic ground-truth orbital events and writes `events.csv`:
  1. 1 HERO CONJUNCTION near the middle of the run:
     - Miss distance ~0.5 km (e.g. 0.48 km)
     - Realistic high crossing speed: 5 - 12 km/s
  2. 29 MORE TRUE CONJUNCTIONS (type='CONJUNCTION', group='PLANTED'):
     - Miss distance: 0.2 - 0.9 km, crossing speed: 5 - 12 km/s
  3. 150 DECOYS (type='DECOY', group='DECOY'):
     - Miss distance: 1.5 - 10.0 km, crossing speed: 5 - 12 km/s
     - Used by Person C to prove the probability-based risk model avoids
       false alerts from the naive 5 km distance rule.
  4. 3 MANOEUVRES (type='MANOEUVRE', obj_b=-1):
     - Pick 3 real satellites; apply 1 - 3 m/s along-track delta-v at a known time.
     - `truth` switches to the NEW orbit after the burn; `catalogue_pred` stays
       on the OLD orbit so the position gap grows over time.

Physics:
  Synthetic debris orbits are integrated forward and backward from their exact
  Time of Closest Approach (TCA) using a vectorized 4th-order Runge-Kutta (RK4)
  integrator with Earth two-body gravity + J2 oblateness perturbation.

Done check from A6:
  Recomputing the minimum distance between obj_a and obj_b from `truth.parquet`
  reproduces every `true_miss_km` within 50 m (typically < 1 m).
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
from sim.coords import MU_EARTH_KM3_S2, R_EARTH_KM, J2_EARTH
from sim.load_catalogue import OBJECTS_COLUMNS

EVENTS_COLUMNS = [
    "event_id", "type", "obj_a", "obj_b", "t_sec", "true_miss_km", "delta_v_ms",
]


def _accel_two_body_j2_batch(r: np.ndarray) -> np.ndarray:
    """
    Vectorized two-body + J2 gravitational acceleration (km/s^2)
    for a batch of positions `r` with shape (M, 3).
    """
    x = r[:, 0]
    y = r[:, 1]
    z = r[:, 2]
    r2 = x * x + y * y + z * z
    r_norm = np.sqrt(r2)
    r3 = r2 * r_norm
    r5 = r3 * r2

    mu = MU_EARTH_KM3_S2
    # Main central gravity term: -mu * r / |r|^3
    ax = -mu * x / r3
    ay = -mu * y / r3
    az = -mu * z / r3

    # J2 oblateness perturbation (Earth's equatorial bulge)
    z2_r2 = (z * z) / r2
    j2_coeff = 1.5 * J2_EARTH * mu * (R_EARTH_KM ** 2) / r5
    ax += j2_coeff * x * (5.0 * z2_r2 - 1.0)
    ay += j2_coeff * y * (5.0 * z2_r2 - 1.0)
    az += j2_coeff * z * (5.0 * z2_r2 - 3.0)

    return np.stack([ax, ay, az], axis=1)


def _rk4_step_batch(states: np.ndarray, dt: float) -> np.ndarray:
    """Advance a batch of states of shape (M, 6) by `dt` seconds with RK4."""
    def deriv(s: np.ndarray) -> np.ndarray:
        out = np.empty_like(s)
        out[:, :3] = s[:, 3:]
        out[:, 3:] = _accel_two_body_j2_batch(s[:, :3])
        return out

    k1 = deriv(states)
    k2 = deriv(states + 0.5 * dt * k1)
    k3 = deriv(states + 0.5 * dt * k2)
    k4 = deriv(states + dt * k3)
    return states + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def propagate_debris_batch(
    states_tca: np.ndarray,
    tca_indices: np.ndarray,
    t_grid: np.ndarray,
    substeps: int = 2,
) -> np.ndarray:
    """
    Propagate M debris objects forward AND backward from their individual
    TCA anchor indices `tca_indices` across the full `t_grid`.

    Args:
        states_tca:  (M, 6) state [x, y, z, vx, vy, vz] at each object's TCA.
        tca_indices: (M,) integer indices into `t_grid`.
        t_grid:      (T,) timestamps in seconds (uniform step).
        substeps:    Number of RK4 substeps per `t_grid` interval (2 => 15 s substeps).

    Returns:
        trajs: (M, T, 6) float64 trajectories.
    """
    n_deb = len(states_tca)
    n_t = len(t_grid)
    trajs = np.empty((n_deb, n_t, 6), dtype=np.float64)
    dt_step = float(t_grid[1] - t_grid[0])
    dt_sub = dt_step / substeps

    # Set exact TCA states
    for i in range(n_deb):
        trajs[i, tca_indices[i]] = states_tca[i]

    # Forward sweep from each object's TCA to the end of the run
    curr = states_tca.copy()
    for k in range(0, n_t - 1):
        active = k >= tca_indices
        if np.any(active):
            s = curr[active]
            for _ in range(substeps):
                s = _rk4_step_batch(s, dt_sub)
            curr[active] = s
            trajs[active, k + 1] = s

    # Backward sweep from each object's TCA to t = 0
    curr = states_tca.copy()
    for k in range(n_t - 1, 0, -1):
        active = k <= tca_indices
        if np.any(active):
            s = curr[active]
            for _ in range(substeps):
                s = _rk4_step_batch(s, -dt_sub)
            curr[active] = s
            trajs[active, k - 1] = s

    return trajs


def _build_crossing_debris_state(
    target_state: np.ndarray,
    miss_km: float,
    rel_speed_kms: float,
    rng: np.random.Generator,
    speed_scale: float = 1.0,
) -> np.ndarray:
    """
    Construct a crossing debris state at TCA:
      - Offset by `miss_km` perpendicular to the relative velocity vector
        so that TCA is the exact local minimum of separation distance.
      - Crossing speed `rel_speed_kms` (5-12 km/s).
      - Slight speed perturbation (`speed_scale` ~ 1.008-1.018) shifts the debris
        orbital period by ~2-4 minutes so it stays in a valid LEO orbit without
        accidentally re-encountering the same target closer on a later orbit.
    """
    r_a = target_state[:3]
    v_a = target_state[3:]
    r_mag = np.linalg.norm(r_a)
    r_hat = r_a / r_mag

    # Local horizontal unit vectors at target position
    v_horiz = v_a - np.dot(v_a, r_hat) * r_hat
    t_hat = v_horiz / np.linalg.norm(v_horiz)
    n_hat = np.cross(r_hat, t_hat)
    n_hat /= np.linalg.norm(n_hat)

    v_circ = np.sqrt(MU_EARTH_KM3_S2 / r_mag)
    v_deb_mag = v_circ * speed_scale

    # Choose horizontal crossing angle theta so |v_b - v_a| matches rel_speed_kms
    v_a_mag = np.linalg.norm(v_a)
    cos_theta = (v_a_mag**2 + v_deb_mag**2 - rel_speed_kms**2) / (2.0 * v_a_mag * v_deb_mag)
    cos_theta = float(np.clip(cos_theta, -0.85, 0.75))
    theta = np.arccos(cos_theta) * float(rng.choice([-1.0, 1.0]))

    v_b = v_deb_mag * (np.cos(theta) * t_hat + np.sin(theta) * n_hat)

    # Place miss vector perpendicular to v_rel = v_b - v_a
    v_rel = v_b - v_a
    v_rel_hat = v_rel / np.linalg.norm(v_rel)
    perp1 = r_hat - np.dot(r_hat, v_rel_hat) * v_rel_hat
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(v_rel_hat, perp1)
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    offset_dir = np.cos(phi) * perp1 + np.sin(phi) * perp2

    r_b = r_a + miss_km * offset_dir
    return np.concatenate([r_b, v_b])


def _apply_manoeuvre_encke(
    base_traj: np.ndarray,
    t_grid: np.ndarray,
    man_idx: int,
    delta_v_ms: float,
    substeps: int = 2,
) -> np.ndarray:
    """
    Apply an along-track delta-v (`delta_v_ms` m/s) at `man_idx` using Encke's
    perturbation difference:
        delta(t) = RK4(state_with_burn) - RK4(state_without_burn)
        new_truth(t) = sgp4_base(t) + delta(t)

    This preserves exact continuity with SGP4 at t = t_man while capturing the
    true orbital-mechanics drift caused by the burn (growing smoothly over time).
    """
    n_t = len(t_grid)
    new_traj = base_traj.copy()
    if man_idx >= n_t - 1:
        return new_traj

    s_nom = base_traj[man_idx].copy()
    s_burn = s_nom.copy()
    v_hat = s_burn[3:] / np.linalg.norm(s_burn[3:])
    s_burn[3:] += (delta_v_ms / 1000.0) * v_hat  # convert m/s -> km/s

    # Propagate nominal and burned states side-by-side in a 2-row batch
    pair = np.stack([s_nom, s_burn], axis=0)
    dt_sub = float(t_grid[1] - t_grid[0]) / substeps

    # At man_idx itself, velocity jumps instantaneously by delta_v
    new_traj[man_idx, 3:] += (delta_v_ms / 1000.0) * v_hat

    for k in range(man_idx, n_t - 1):
        for _ in range(substeps):
            pair = _rk4_step_batch(pair, dt_sub)
        delta_state = pair[1] - pair[0]
        new_traj[k + 1] = base_traj[k + 1] + delta_state

    return new_traj


def plant_events(
    objects_df: pd.DataFrame,
    real_states: np.ndarray,
    t_grid: np.ndarray,
    seed: int = config.SEED,
    n_hero: int = config.EVENTS_CONFIG["n_hero_conjunctions"],
    n_other_conj: int = config.EVENTS_CONFIG["n_other_conjunctions"],
    n_decoys: int = config.EVENTS_CONFIG["n_decoys"],
    n_manoeuvres: int = config.EVENTS_CONFIG["n_manoeuvres"],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Plant all Task A6 events onto the propagated real catalogue.

    Returns:
        all_objects_df: Updated objects DataFrame (real + synthetic debris).
        truth_states:   (N_total, T, 6) truth trajectories (WITH manoeuvres & debris).
        cat_base_states:(N_total, T, 6) pre-noise catalogue trajectories
                        (WITHOUT manoeuvres, WITH debris — ready for A5 noise).
        events_df:      DataFrame matching Section 9 `events.csv`.
    """
    rng = np.random.default_rng(seed + 202)
    n_real, n_t, _ = real_states.shape

    truth_real = real_states.copy()
    cat_base_real = real_states.copy()

    # -----------------------------------------------------------------------
    # 1. Pick target for HERO conjunction (prefer STATION like ISS, else ID 0)
    # -----------------------------------------------------------------------
    station_ids = objects_df.loc[objects_df["group"] == "STATION", "object_id"].to_numpy()
    hero_target = int(station_ids[0]) if len(station_ids) > 0 else 0

    # -----------------------------------------------------------------------
    # 2. Plant 3 MANOEUVRES on non-hero real satellites (prefer STARLINK/OTHER)
    # -----------------------------------------------------------------------
    man_candidates = objects_df.loc[
        (objects_df["object_id"] != hero_target)
        & (objects_df["group"].isin(["STARLINK", "OTHER"])),
        "object_id",
    ].to_numpy()
    if len(man_candidates) < n_manoeuvres:
        man_candidates = np.array([i for i in range(n_real) if i != hero_target])

    man_targets = rng.choice(man_candidates, size=min(n_manoeuvres, len(man_candidates)), replace=False)
    man_targets = [int(x) for x in np.sort(man_targets)]
    man_target_set = set(man_targets)

    # Spread manoeuvre times at ~25%, 50%, 75% of the simulation window
    man_fracs = np.linspace(0.25, 0.75, len(man_targets))
    manoeuvre_events = []
    for obj_a, frac in zip(man_targets, man_fracs):
        man_idx = int(round(frac * (n_t - 1)))
        dv_ms = round(float(rng.uniform(1.2, 2.8)), 2)
        truth_real[obj_a] = _apply_manoeuvre_encke(truth_real[obj_a], t_grid, man_idx, dv_ms, substeps=2)
        manoeuvre_events.append({
            "type": "MANOEUVRE",
            "obj_a": obj_a,
            "obj_b": -1,
            "t_sec": int(t_grid[man_idx]),
            "true_miss_km": 0.0,
            "delta_v_ms": dv_ms,
        })

    # -----------------------------------------------------------------------
    # 3. Build crossing debris specifications (1 HERO + 29 CONJ + 150 DECOYS)
    # -----------------------------------------------------------------------
    # Pick targets for conjunctions/decoys from non-manoeuvring real objects
    non_man_ids = np.array([i for i in range(n_real) if i not in man_target_set], dtype=np.int64)
    if len(non_man_ids) == 0:
        non_man_ids = np.arange(n_real, dtype=np.int64)

    # Keep TCA away from the very first/last 5% of the run so B/C have lead time
    idx_lo = max(4, int(round(0.06 * (n_t - 1))))
    idx_hi = min(n_t - 4, int(round(0.94 * (n_t - 1))))

    debris_specs = []
    # 3a. HERO conjunction near exact midpoint of run, miss ~0.5 km, speed 5-12 km/s
    for h in range(n_hero):
        mid_idx = int(round(0.50 * (n_t - 1))) + h * 10
        debris_specs.append({
            "type": "CONJUNCTION",
            "group": "PLANTED",
            "name": f"HERO-DEB-{h+1:03d}",
            "obj_a": hero_target,
            "tca_idx": int(np.clip(mid_idx, idx_lo, idx_hi)),
            "miss_km": 0.48,
            "rel_speed_kms": round(float(rng.uniform(7.5, 11.0)), 2),
        })

    # 3b. 29 more true conjunctions (miss 0.2 - 0.9 km) spread across the day
    conj_indices = np.linspace(idx_lo, idx_hi, max(n_other_conj, 1)).astype(int)
    rng.shuffle(conj_indices)
    for k in range(n_other_conj):
        target_id = int(rng.choice(non_man_ids))
        tca_idx = int(np.clip(conj_indices[k] + int(rng.integers(-15, 16)), idx_lo, idx_hi))
        debris_specs.append({
            "type": "CONJUNCTION",
            "group": "PLANTED",
            "name": f"PLANTED-DEB-{k+1:03d}",
            "obj_a": target_id,
            "tca_idx": tca_idx,
            "miss_km": round(float(rng.uniform(0.20, 0.90)), 4),
            "rel_speed_kms": round(float(rng.uniform(5.2, 11.8)), 2),
        })

    # 3c. 150 decoys (miss 1.5 - 10.0 km; ~half in 1.5-5.0 km to test false-alert reduction!)
    decoy_indices = np.linspace(idx_lo, idx_hi, max(n_decoys, 1)).astype(int)
    rng.shuffle(decoy_indices)
    for k in range(n_decoys):
        target_id = int(rng.choice(non_man_ids))
        tca_idx = int(np.clip(decoy_indices[k] + int(rng.integers(-10, 11)), idx_lo, idx_hi))
        # Balanced split: 1.5-5.0 km (triggers old 5 km rule!) and 5.0-10.0 km
        if k < n_decoys // 2:
            miss_km = round(float(rng.uniform(1.50, 4.95)), 4)
        else:
            miss_km = round(float(rng.uniform(5.00, 10.00)), 4)
        debris_specs.append({
            "type": "DECOY",
            "group": "DECOY",
            "name": f"DECOY-DEB-{k+1:03d}",
            "obj_a": target_id,
            "tca_idx": tca_idx,
            "miss_km": miss_km,
            "rel_speed_kms": round(float(rng.uniform(5.2, 11.8)), 2),
        })

    # -----------------------------------------------------------------------
    # 4. Build initial debris states & batch-propagate forward/backward (RK4+J2)
    # -----------------------------------------------------------------------
    n_deb = len(debris_specs)
    states_tca = np.zeros((n_deb, 6), dtype=np.float64)
    tca_indices = np.zeros(n_deb, dtype=np.int64)

    for i, sp in enumerate(debris_specs):
        t_idx = sp["tca_idx"]
        tca_indices[i] = t_idx
        # Slight speed factor (1.010..1.018) shifts orbital period by ~2-4 min so
        # the debris stays in LEO (~6700-7350 km) without a closer second crossing.
        speed_scale = float(rng.uniform(1.010, 1.018))
        states_tca[i] = _build_crossing_debris_state(
            truth_real[sp["obj_a"], t_idx],
            sp["miss_km"],
            sp["rel_speed_kms"],
            rng,
            speed_scale=speed_scale,
        )

    deb_trajs = propagate_debris_batch(states_tca, tca_indices, t_grid, substeps=2)

    # Verify every single debris trajectory reproduces true_miss_km as the GLOBAL
    # minimum over the run (within 50 m). If any debris happens to pass slightly
    # closer on another orbit or dip outside LEO radius, re-draw that single debris.
    for i, sp in enumerate(debris_specs):
        a_traj = truth_real[sp["obj_a"], :, :3]
        for attempt in range(5):
            dists = np.linalg.norm(deb_trajs[i, :, :3] - a_traj, axis=1)
            radii = np.linalg.norm(deb_trajs[i, :, :3], axis=1)
            min_d = float(dists.min())
            if abs(min_d - sp["miss_km"]) <= 0.01 and radii.min() >= 6520.0 and radii.max() <= 7900.0:
                break
            # Re-draw with slightly different speed scale and crossing direction
            alt_scale = float(rng.uniform(1.006, 1.014)) if attempt % 2 == 0 else float(rng.uniform(0.986, 0.994))
            new_s0 = _build_crossing_debris_state(
                truth_real[sp["obj_a"], sp["tca_idx"]],
                sp["miss_km"],
                sp["rel_speed_kms"],
                rng,
                speed_scale=alt_scale,
            )
            deb_trajs[i] = propagate_debris_batch(
                new_s0[None, :], np.array([sp["tca_idx"]], dtype=np.int64), t_grid, substeps=2
            )[0]

        # Record exact recomputed minimum (should match sp["miss_km"] to < 1 m)
        dists = np.linalg.norm(deb_trajs[i, :, :3] - a_traj, axis=1)
        min_idx = int(np.argmin(dists))
        sp["tca_idx"] = min_idx
        sp["true_miss_km"] = round(float(dists[min_idx]), 5)

    # -----------------------------------------------------------------------
    # 5. Assemble combined objects.csv, truth, cat_base, and events.csv
    # -----------------------------------------------------------------------
    deb_obj_rows = []
    events_rows = []
    event_id = 0

    for i, sp in enumerate(debris_specs):
        deb_obj_id = n_real + i
        deb_obj_rows.append({
            "object_id": deb_obj_id,
            "name": sp["name"],
            "norad_id": 990001 + i,
            "group": sp["group"],
            "constellation": "",
            "is_synthetic": 1,
            "source": "SYNTHETIC_DEBRIS",
            "object_type": "DEBRIS",
            "rcs_size": "SMALL",
            "owner": "SYNTH",
        })
        events_rows.append({
            "event_id": event_id,
            "type": sp["type"],
            "obj_a": int(sp["obj_a"]),
            "obj_b": int(deb_obj_id),
            "t_sec": int(t_grid[sp["tca_idx"]]),
            "true_miss_km": float(sp["true_miss_km"]),
            "delta_v_ms": 0.0,
        })
        event_id += 1

    for mev in manoeuvre_events:
        events_rows.append({
            "event_id": event_id,
            "type": mev["type"],
            "obj_a": int(mev["obj_a"]),
            "obj_b": -1,
            "t_sec": int(mev["t_sec"]),
            "true_miss_km": 0.0,
            "delta_v_ms": float(mev["delta_v_ms"]),
        })
        event_id += 1

    all_objects_df = pd.concat(
        [objects_df, pd.DataFrame(deb_obj_rows, columns=OBJECTS_COLUMNS)],
        ignore_index=True,
    )
    truth_states = np.concatenate([truth_real, deb_trajs], axis=0)
    cat_base_states = np.concatenate([cat_base_real, deb_trajs], axis=0)
    events_df = pd.DataFrame(events_rows, columns=EVENTS_COLUMNS)

    return all_objects_df, truth_states, cat_base_states, events_df
