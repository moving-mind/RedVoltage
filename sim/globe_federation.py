"""
sim/globe_federation.py - Task A8: 3D Globe Feed & Space-Weather Federation
===========================================================================
1. `build_globe_feed(...)` -> `globe_feed.json`:
   Converts propagated truth positions from TEME (space-fixed) to geodetic
   (longitude, latitude, altitude in km) using GMST Earth rotation and WGS-84,
   decimated to 60-second intervals for Person D's offline CesiumJS 3D globe.

2. `build_space_env(...)` -> `space_env.csv`:
   Parses the cached CelesTrak space-weather CSV (`data/raw/space_weather.csv`)
   to extract daily F10.7 solar flux (which drives upper-atmosphere drag in LEO)
   and Kp / Ap geomagnetic storm indices.

Note: SATCAT federation (`object_type`, `rcs_size`, `owner`) is merged into
`objects.csv` during catalogue loading in `sim/load_catalogue.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from sim.coords import utc_to_jd_arrays, gmst_rad_from_jd, teme_to_ecef, ecef_to_geodetic


def build_globe_feed(
    objects_df: pd.DataFrame,
    truth_states: np.ndarray,
    t_grid: np.ndarray,
    out_path: Path,
    start_utc: str = config.START_UTC,
    globe_step_s: int = config.GLOBE_STEP_S,
) -> dict:
    """
    Create `globe_feed.json` matching Section 9 DATA CONTRACT:
      {"start_utc": ..., "objects": [{"id":.., "name":.., "group":..,
       "samples": [[t_sec, lon_deg, lat_deg, alt_km], ...]}]}
    """
    keep_idx = np.where((t_grid % globe_step_s) == 0)[0]
    t_sub = t_grid[keep_idx]
    jd_sub, fr_sub = utc_to_jd_arrays(start_utc, t_sub)
    gmst_sub = gmst_rad_from_jd(jd_sub, fr_sub)

    n_obj = len(objects_df)
    pos_sub = truth_states[:, keep_idx, :3]  # (N, T_sub, 3)

    # Vectorized TEME -> ECEF -> Geodetic across all objects & 60s timestamps
    gmst_2d = np.broadcast_to(gmst_sub[None, :], (n_obj, len(keep_idx)))
    xe, ye, ze = teme_to_ecef(pos_sub[:, :, 0], pos_sub[:, :, 1], pos_sub[:, :, 2], gmst_2d)
    lon_deg, lat_deg, alt_km = ecef_to_geodetic(xe, ye, ze)

    lon_r = np.round(lon_deg, 4)
    lat_r = np.round(lat_deg, 4)
    alt_r = np.round(alt_km, 2)
    t_list = [int(t) for t in t_sub]

    globe_objects = []
    for row in objects_df.itertuples(index=False):
        oid = int(row.object_id)
        samples = [
            [t_list[j], float(lon_r[oid, j]), float(lat_r[oid, j]), float(alt_r[oid, j])]
            for j in range(len(t_list))
        ]
        globe_objects.append({
            "id": oid,
            "name": str(row.name),
            "group": str(row.group),
            "samples": samples,
        })

    payload = {
        "start_utc": start_utc,
        "objects": globe_objects,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return payload


def build_space_env(
    raw_dir: Path = config.RAW_DIR,
    out_path: Path = config.OUT_DIR / "space_env.csv",
    n_recent_days: int = 90,
) -> pd.DataFrame:
    """
    Parse CelesTrak `space_weather.csv` (SW-Last5Years.csv) into a clean,
    zero-NaN `space_env.csv` with daily F10.7 and Kp/Ap space-weather metrics.
    """
    raw_sw = raw_dir / "space_weather.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_sw.exists() and raw_sw.stat().st_size > 100:
        df = pd.read_csv(raw_sw, low_memory=False)
        cols = {c.upper().strip(): c for c in df.columns}

        date_col = cols.get("DATE")
        f107_obs_col = cols.get("F10.7_OBS")
        f107_adj_col = cols.get("F10.7_ADJ")
        kp_sum_col = cols.get("KP_SUM")
        ap_avg_col = cols.get("AP_AVG")

        if date_col and f107_obs_col and kp_sum_col:
            work = pd.DataFrame()
            work["date"] = df[date_col].astype(str).str.strip()
            work["f107_obs"] = pd.to_numeric(df[f107_obs_col], errors="coerce")
            work["f107_adj"] = (
                pd.to_numeric(df[f107_adj_col], errors="coerce")
                if f107_adj_col
                else work["f107_obs"]
            )
            # In CelesTrak SW CSV, KP_SUM is sum of 8 three-hour Kp*10 values (e.g., 180 -> sum 18.0, avg 2.25)
            kp_raw = pd.to_numeric(df[kp_sum_col], errors="coerce")
            # Detect scale: CelesTrak stores Kp*10 summed over 8 intervals (typically 0..720)
            kp_scale = 10.0 if kp_raw.dropna().median() > 30.0 else 1.0
            work["kp_sum"] = (kp_raw / kp_scale).round(2)
            work["kp_avg"] = (work["kp_sum"] / 8.0).round(3)
            work["ap_avg"] = (
                pd.to_numeric(df[ap_avg_col], errors="coerce")
                if ap_avg_col
                else 0.0
            )
            work["source"] = "CELESTRAK_SW"

            # Keep observed rows (valid positive F10.7 and non-null Kp)
            valid = work.dropna(subset=["f107_obs", "kp_sum"]).copy()
            valid = valid[valid["f107_obs"] > 0]
            valid["f107_adj"] = valid["f107_adj"].fillna(valid["f107_obs"])
            valid["ap_avg"] = valid["ap_avg"].fillna(0.0)

            # Take the most recent `n_recent_days` observed entries
            if len(valid) > 0:
                out_df = valid.tail(n_recent_days).reset_index(drop=True)
                out_df.to_csv(out_path, index=False)
                return out_df

    # Option 2: Real official NOAA SWPC daily solar (F10.7) + geomagnetic (Kp/Ap) files
    noaa_solar = raw_dir / "noaa_daily_solar_indices.txt"
    noaa_geomag = raw_dir / "noaa_daily_geomagnetic_indices.txt"
    if noaa_solar.exists() and noaa_geomag.exists():
        solar_map: dict[str, float] = {}
        for line in noaa_solar.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith(":") or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 4 and parts[0].isdigit() and len(parts[0]) == 4:
                date_str = f"{parts[0]}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
                try:
                    f107 = float(parts[3])
                    if f107 > 0:
                        solar_map[date_str] = f107
                except ValueError:
                    pass

        rows = []
        for line in noaa_geomag.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith(":") or s.startswith("#"):
                continue
            parts = s.split()
            # Format: YYYY MM DD  MidA (8 MidK)  HighA (8 HighK)  PlanetaryAp  (8 PlanetaryKp)
            if len(parts) >= 30 and parts[0].isdigit() and len(parts[0]) == 4:
                date_str = f"{parts[0]}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
                if date_str not in solar_map:
                    continue
                try:
                    ap_val = float(parts[21])
                    kp_vals = [float(x) for x in parts[22:30] if float(x) >= 0.0]
                    if ap_val < 0 or not kp_vals:
                        continue
                    kp_avg = float(np.mean(kp_vals))
                    kp_sum = kp_avg * 8.0
                    f107 = solar_map[date_str]
                    rows.append({
                        "date": date_str,
                        "f107_obs": round(f107, 1),
                        "f107_adj": round(f107, 1),
                        "kp_sum": round(kp_sum, 2),
                        "kp_avg": round(kp_avg, 3),
                        "ap_avg": round(ap_val, 1),
                        "source": "NOAA_SWPC",
                    })
                except ValueError:
                    continue

        if rows:
            out_df = pd.DataFrame(rows).tail(n_recent_days).reset_index(drop=True)
            out_df.to_csv(out_path, index=False)
            return out_df

    # Fallback only if neither CelesTrak nor NOAA SWPC files exist locally
    fallback = pd.DataFrame([
        {
            "date": "2026-12-10", "f107_obs": 148.2, "f107_adj": 143.9,
            "kp_sum": 18.0, "kp_avg": 2.25, "ap_avg": 9.0, "source": "FALLBACK_LOCAL",
        },
        {
            "date": "2026-12-11", "f107_obs": 151.0, "f107_adj": 146.5,
            "kp_sum": 21.0, "kp_avg": 2.625, "ap_avg": 12.0, "source": "FALLBACK_LOCAL",
        },
        {
            "date": "2026-12-12", "f107_obs": 149.5, "f107_adj": 145.1,
            "kp_sum": 16.0, "kp_avg": 2.0, "ap_avg": 8.0, "source": "FALLBACK_LOCAL",
        },
    ])
    fallback.to_csv(out_path, index=False)
    return fallback
