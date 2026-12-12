"""
sim/load_catalogue.py - Task A3: Load Real CelesTrak Orbital Catalogues
=======================================================================
Downloads real public orbital catalogues from CelesTrak in modern OMM JSON
format (NOT the old 5-digit TLE text format) ONCE into `data/raw/`, plus the
CelesTrak SATCAT (object type, RCS size, owner) and Space Weather CSVs for
Task A8 federation.

Key rules followed:
  - Downloads each file ONCE and saves it in `data/raw/`. If the file already
    exists locally, it is reused without hitting CelesTrak again.
  - Parses OMM JSON using `sgp4.omm.initialize(...)`.
  - Keeps only healthy LEO objects (MEAN_MOTION > 11.25 rev/day, zero SGP4
    propagation errors, valid LEO radius).
  - Selects `N_REAL_OBJECTS` in a repeatable (SEED=42) mix:
      STATION + STARLINK (constellation) + DEBRIS + OTHER active satellites.
  - Produces `objects.csv` matching Section 9 DATA CONTRACT exactly.

Run from project root:
    python sim/load_catalogue.py --download --n-objects 800
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sgp4.api import Satrec
from sgp4 import omm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from sim.coords import utc_to_jd_arrays

# Exact Section 9 columns for objects.csv
OBJECTS_COLUMNS = [
    "object_id", "name", "norad_id", "group", "constellation",
    "is_synthetic", "source", "object_type", "rcs_size", "owner",
]

USER_AGENT = "RedVoltage-SDA-StudentProject/1.0 (Educational CODERED26)"


def _download_once(
    url: str,
    dest: Path,
    fallback_url: str | None = None,
    force: bool = False,
    connect_timeout: int = 8,
    read_timeout: int = 30,
) -> bool:
    """
    Download a single URL to `dest` only if it does not already exist.
    If the primary URL (celestrak.org) times out (common on shared cloud NAT IPs),
    automatically tries `fallback_url` (public CelesTrak mirror / NOAA SWPC).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100 and not force:
        print(f"[CACHE] Using existing file: {dest.name} ({dest.stat().st_size / 1024:.1f} KB)", flush=True)
        return True

    candidates = [url] + ([fallback_url] if fallback_url else [])
    for idx, candidate in enumerate(candidates):
        tag = "PRIMARY" if idx == 0 else "FALLBACK"
        print(f"[GET]   ({tag}) Downloading {dest.name} from {candidate} ...", flush=True)
        try:
            resp = requests.get(
                candidate,
                headers={"User-Agent": USER_AGENT},
                timeout=(connect_timeout, read_timeout),
            )
            resp.raise_for_status()
            text = resp.text.strip()
            if not text or text.startswith("No GP data found"):
                print(f"[WARN]  Empty or 'No GP data found' response for {dest.name}", flush=True)
                continue
            dest.write_text(text, encoding="utf-8")
            print(f"[SAVED] {dest.name} ({dest.stat().st_size / 1024:.1f} KB)", flush=True)
            time.sleep(0.3)
            return True
        except Exception as exc:
            print(f"[WARN]  ({tag}) Failed for {dest.name}: {exc}", flush=True)
    return False


def download_raw_catalogues(raw_dir: Path = config.RAW_DIR, force: bool = False) -> dict[str, Path]:
    """
    Download all CelesTrak GP JSON groups, SATCAT/SatNOGS metadata, and
    Space Weather files ONCE into `raw_dir`. Never downloads in a loop.
    """
    saved: dict[str, Path] = {}
    celestrak_reachable = True

    for grp_name, url in config.CELESTRAK_GP_GROUPS.items():
        dest = raw_dir / f"gp_{grp_name}.json"
        mirror = config.CELESTRAK_MIRROR_GP_GROUPS.get(grp_name)
        if celestrak_reachable:
            ok = _download_once(url, dest, fallback_url=None, force=force, connect_timeout=6)
            if not ok and mirror:
                celestrak_reachable = False
                ok = _download_once(mirror, dest, fallback_url=None, force=force)
        else:
            ok = _download_once(mirror or url, dest, fallback_url=None, force=force)
        if ok:
            saved[grp_name] = dest

    # Federation 1: SATCAT (primary: CelesTrak satcat.csv; fallback: SatNOGS catalog JSON)
    satcat_path = raw_dir / "satcat.csv"
    if celestrak_reachable and _download_once(config.CELESTRAK_SATCAT_URL, satcat_path, force=force, connect_timeout=6):
        saved["satcat"] = satcat_path
    elif config.SATNOGS_CATALOG_FALLBACK_URL:
        satnogs_path = raw_dir / "satnogs.json"
        if _download_once(config.SATNOGS_CATALOG_FALLBACK_URL, satnogs_path, force=force):
            saved["satnogs"] = satnogs_path
    else:
        print("[INFO] SatNOGS fallback disabled in config.")

    # Federation 2: Space Weather (primary: CelesTrak SW-Last5Years.csv; fallback: official NOAA SWPC)
    sw_path = raw_dir / "space_weather.csv"
    if celestrak_reachable and _download_once(config.CELESTRAK_SPACE_WEATHER_URL, sw_path, force=force, connect_timeout=6):
        saved["space_weather"] = sw_path
    else:
        solar_path = raw_dir / "noaa_daily_solar_indices.txt"
        geomag_path = raw_dir / "noaa_daily_geomagnetic_indices.txt"
        if _download_once(config.NOAA_SWPC_SOLAR_URL, solar_path, force=force):
            saved["noaa_solar"] = solar_path
        if _download_once(config.NOAA_SWPC_GEOMAG_URL, geomag_path, force=force):
            saved["noaa_geomag"] = geomag_path

    return saved


def _infer_owner_from_name(name: str, group: str) -> str:
    """Fallback owner code when SATCAT/SatNOGS has no country entry for an object."""
    u = name.upper()
    if group == "STARLINK" or "STARLINK" in u or "IRIDIUM" in u or "NOAA" in u or "USA " in u:
        return "US"
    if "COSMOS" in u or "METEOR" in u or "SL-" in u or "ZARYA" in u or "NAUKA" in u or "POISK" in u:
        return "CIS"
    if "FENGYUN" in u or "CSS" in u or "TIANHE" in u or "WENTIAN" in u or "MENGTIAN" in u or "CZ-" in u or "YAOGAN" in u:
        return "PRC"
    if any(k in u for k in ("CARTOSAT", "EOS-", "RISAT", "RESOURCESAT", "OCEANSAT", "ISRO", "INSAT", "GSAT", "ADITYA", "SCATSAT")):
        return "IND"
    if "ONEWEB" in u:
        return "UK"
    if "SENTINEL" in u or "GALILEO" in u:
        return "ESA"
    if "ISS" in u:
        return "ISS"
    return ""


def load_satcat_lookup(raw_dir: Path = config.RAW_DIR) -> dict[int, tuple[str, str, str]]:
    """
    Read federated satellite metadata from `data/raw/satcat.csv` (CelesTrak SATCAT)
    or fallback `data/raw/satnogs.json` (SatNOGS DB) and return:
        norad_id -> (object_type, rcs_size, owner)
    """
    satcat_path = raw_dir / "satcat.csv"
    if satcat_path.exists() and satcat_path.stat().st_size > 100:
        df = pd.read_csv(satcat_path, low_memory=False)
        cols = {c.upper(): c for c in df.columns}
        id_col = cols.get("NORAD_CAT_ID")
        type_col = cols.get("OBJECT_TYPE")
        rcs_col = cols.get("RCS_SIZE") or cols.get("RCS")
        owner_col = cols.get("OWNER")
        if id_col:
            lookup: dict[int, tuple[str, str, str]] = {}
            for _, row in df.iterrows():
                try:
                    nid = int(row[id_col])
                except (ValueError, TypeError):
                    continue
                otype = str(row[type_col]).strip() if type_col and pd.notna(row[type_col]) else ""
                owner = str(row[owner_col]).strip() if owner_col and pd.notna(row[owner_col]) else ""
                rcs_raw = row[rcs_col] if rcs_col and pd.notna(row[rcs_col]) else ""
                rcs_str = str(rcs_raw).strip()
                try:
                    rcs_val = float(rcs_str)
                    rcs_str = "SMALL" if rcs_val < 0.1 else ("MEDIUM" if rcs_val < 1.0 else "LARGE")
                except ValueError:
                    pass
                lookup[nid] = (otype, rcs_str, owner)
            return lookup

    # Fallback: SatNOGS catalog JSON (keys are NORAD IDs, entry["sat"][5] is country/owner)
    satnogs_path = raw_dir / "satnogs.json"
    if satnogs_path.exists() and satnogs_path.stat().st_size > 100:
        raw = json.loads(satnogs_path.read_text(encoding="utf-8"))
        iso2_to_satcat = {"IN": "IND", "CN": "PRC", "RU": "CIS", "GB": "UK", "JP": "JPN", "DE": "GER", "FR": "FR"}
        lookup = {}
        for k, entry in raw.items():
            try:
                nid = int(k)
            except ValueError:
                continue
            sat_meta = entry.get("sat", []) if isinstance(entry, dict) else []
            country = str(sat_meta[5]).strip() if len(sat_meta) > 5 and sat_meta[5] else ""
            # Handle multi-country strings like "US,CA" -> take primary country
            if "," in country:
                country = country.split(",")[0].strip()
            owner = iso2_to_satcat.get(country.upper(), country.upper())
            lookup[nid] = ("", "", owner)
        return lookup

    return {}


def _record_to_satrec(rec: dict) -> Satrec | None:
    """Convert one CelesTrak OMM JSON dictionary into an sgp4 Satrec object."""
    try:
        sat = Satrec()
        omm.initialize(sat, rec)
        return sat
    except Exception:
        return None


def _is_healthy_leo(
    sat: Satrec,
    jd_check: np.ndarray,
    fr_check: np.ndarray,
    r_min_km: float = 6550.0,
    r_max_km: float = 7350.0,
) -> bool:
    """
    Verify that propagating `sat` at check timestamps across the simulation window
    gives zero SGP4 error codes, finite positions, and stays cleanly in LEO.
    """
    e_arr, r_arr, v_arr = sat.sgp4_array(jd_check, fr_check)
    if np.any(e_arr != 0):
        return False
    if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(v_arr))):
        return False
    radii = np.linalg.norm(r_arr, axis=1)
    if np.any((radii < r_min_km) | (radii > r_max_km)):
        return False
    return True


def load_real_catalogue(
    n_real_objects: int = config.N_REAL_OBJECTS,
    raw_dir: Path = config.RAW_DIR,
    start_utc: str = config.START_UTC,
    duration_h: float = config.DURATION_H,
    seed: int = config.SEED,
    allow_download: bool = False,
) -> tuple[pd.DataFrame, list[Satrec]]:
    """
    Load real CelesTrak OMM JSON files from `raw_dir`, filter to healthy LEO
    objects (`MEAN_MOTION > 11.25`), merge SATCAT metadata, and select
    `n_real_objects` in a balanced, deterministic mix.

    Returns:
        objects_df: DataFrame with exact Section 9 `objects.csv` columns.
        satrecs:    List of `sgp4.api.Satrec` objects aligned with `object_id` 0..N-1.
    """
    if allow_download:
        download_raw_catalogues(raw_dir=raw_dir, force=False)

    # Check timestamps at start, middle, and end of run to guarantee error-free propagation
    t_checks = np.linspace(0.0, duration_h * 3600.0, 9)
    jd_check, fr_check = utc_to_jd_arrays(start_utc, t_checks)

    satcat = load_satcat_lookup(raw_dir)

    # Load groups in priority order so duplicates keep the most specific group label
    group_files = [
        ("STATION", "gp_stations.json"),
        ("STARLINK", "gp_starlink.json"),
        ("DEBRIS", "gp_cosmos-2251-debris.json"),
        ("DEBRIS", "gp_iridium-33-debris.json"),
        ("DEBRIS", "gp_fengyun-1c-debris.json"),
        ("OTHER", "gp_active.json"),
    ]

    seen_norad: set[int] = set()
    buckets: dict[str, list[tuple[dict, Satrec, str, str, str]]] = {
        "STATION": [],
        "STARLINK": [],
        "DEBRIS": [],
        "OTHER": [],
    }

    for group_label, fname in group_files:
        fpath = raw_dir / fname
        if not fpath.exists():
            print(f"[WARN]  Raw catalogue file missing (skipping): {fpath}")
            continue
        records = json.loads(fpath.read_text(encoding="utf-8"))
        for rec in records:
            try:
                norad_id = int(rec["NORAD_CAT_ID"])
                mean_motion = float(rec["MEAN_MOTION"])
            except (KeyError, ValueError, TypeError):
                continue

            # Rule from A3: keep ONLY LEO objects (mean motion > 11.25 rev/day)
            if mean_motion <= 11.25:
                continue
            if norad_id in seen_norad:
                continue

            sat = _record_to_satrec(rec)
            if sat is None or not _is_healthy_leo(sat, jd_check, fr_check):
                continue

            seen_norad.add(norad_id)
            name = str(rec.get("OBJECT_NAME", f"OBJ-{norad_id}")).strip()
            otype, rcs_size, owner = satcat.get(norad_id, ("", "", ""))
            if not otype:
                otype = "DEBRIS" if group_label == "DEBRIS" else "PAY"
            if not rcs_size:
                rcs_size = "LARGE" if group_label == "STATION" else ("SMALL" if group_label == "DEBRIS" else "MEDIUM")
            if not owner:
                owner = _infer_owner_from_name(name, group_label)
            buckets[group_label].append((rec, sat, otype, rcs_size, owner))

    total_avail = sum(len(v) for v in buckets.values())
    if total_avail == 0:
        raise FileNotFoundError(
            f"No valid CelesTrak GP JSON files found in {raw_dir}. "
            "Run `python sim/load_catalogue.py --download` once first."
        )

    print(
        f"[CAT]   Healthy LEO candidates available: "
        f"STATION={len(buckets['STATION'])}, STARLINK={len(buckets['STARLINK'])}, "
        f"DEBRIS={len(buckets['DEBRIS'])}, OTHER={len(buckets['OTHER'])}"
    )

    rng = np.random.default_rng(seed)

    # Sort each bucket by NORAD_CAT_ID before sampling so order is 100% OS-independent
    for g in buckets:
        buckets[g].sort(key=lambda item: int(item[0]["NORAD_CAT_ID"]))

    # Choose balanced quotas matching Task A3:
    # all stations (capped sensibly for very small N), large Starlink slice (~55%),
    # debris (~20%), other active satellites (~20-25%, prioritizing Indian satellites).
    n_target = min(n_real_objects, total_avail)
    n_station = min(len(buckets["STATION"]), max(5, min(len(buckets["STATION"]), int(round(n_target * 0.10)))) if n_target < 150 else len(buckets["STATION"]))
    remaining = n_target - n_station
    n_starlink = min(len(buckets["STARLINK"]), int(round(remaining * 0.58)))
    n_debris = min(len(buckets["DEBRIS"]), int(round(remaining * 0.22)))
    n_other = min(len(buckets["OTHER"]), n_target - n_station - n_starlink - n_debris)

    selected: list[tuple[str, tuple[dict, Satrec, str, str, str]]] = []

    def _pick(grp: str, k: int, prioritize_india: bool = False) -> list[tuple[str, tuple]]:
        pool = buckets[grp]
        if k <= 0 or not pool:
            return []
        if k >= len(pool):
            return [(grp, item) for item in pool]
        if prioritize_india:
            ind_items = [it for it in pool if it[4] == "IND"]
            non_ind = [it for it in pool if it[4] != "IND"]
            chosen = ind_items[:k]
            need = k - len(chosen)
            if need > 0 and non_ind:
                idx = np.sort(rng.choice(len(non_ind), size=min(need, len(non_ind)), replace=False))
                chosen.extend(non_ind[i] for i in idx)
            return [(grp, item) for item in chosen]
        idx = np.sort(rng.choice(len(pool), size=k, replace=False))
        return [(grp, pool[i]) for i in idx]

    selected.extend(_pick("STATION", n_station))
    selected.extend(_pick("STARLINK", n_starlink))
    selected.extend(_pick("DEBRIS", n_debris))
    selected.extend(_pick("OTHER", n_other, prioritize_india=True))

    # Top up from any remaining pool if a bucket had fewer objects than its quota
    picked_ids = {int(item[0]["NORAD_CAT_ID"]) for _, item in selected}
    if len(selected) < n_target:
        for grp in ("STARLINK", "OTHER", "DEBRIS", "STATION"):
            for item in buckets[grp]:
                if len(selected) >= n_target:
                    break
                nid = int(item[0]["NORAD_CAT_ID"])
                if nid not in picked_ids:
                    picked_ids.add(nid)
                    selected.append((grp, item))

    rows = []
    satrecs: list[Satrec] = []
    for obj_id, (grp, (rec, sat, otype, rcs_size, owner)) in enumerate(selected):
        name = str(rec.get("OBJECT_NAME", f"OBJ-{rec['NORAD_CAT_ID']}")).strip()
        constellation = "STARLINK" if grp == "STARLINK" or "STARLINK" in name.upper() else ""
        rows.append({
            "object_id": obj_id,
            "name": name,
            "norad_id": int(rec["NORAD_CAT_ID"]),
            "group": grp,
            "constellation": constellation,
            "is_synthetic": 0,
            "source": "CELESTRAK_GP",
            "object_type": otype,
            "rcs_size": rcs_size,
            "owner": owner,
        })
        satrecs.append(sat)

    objects_df = pd.DataFrame(rows, columns=OBJECTS_COLUMNS)
    return objects_df, satrecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Task A3: Download and load CelesTrak LEO catalogues.")
    parser.add_argument("--download", action="store_true", help="Download missing files into data/raw/ once")
    parser.add_argument("--force-download", action="store_true", help="Force re-download into data/raw/")
    parser.add_argument("--n-objects", type=int, default=config.N_REAL_OBJECTS, help="Number of real LEO objects")
    parser.add_argument("--out-dir", type=Path, default=config.OUT_DIR, help="Output folder for objects.csv")
    args = parser.parse_args()

    if args.download or args.force_download:
        download_raw_catalogues(raw_dir=config.RAW_DIR, force=args.force_download)

    objects_df, satrecs = load_real_catalogue(
        n_real_objects=args.n_objects,
        raw_dir=config.RAW_DIR,
        allow_download=False,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "objects.csv"
    objects_df.to_csv(out_path, index=False)

    print(f"\nSaved {len(objects_df)} real objects to {out_path}")
    print("Group breakdown:")
    print(objects_df["group"].value_counts().to_string())
    print("\nSanity checks:")
    print(f"  1. Unique object_id 0..{len(objects_df)-1}: {objects_df['object_id'].nunique() == len(objects_df)}")
    print(f"  2. Unique NORAD IDs: {objects_df['norad_id'].nunique() == len(objects_df)}")
    print(f"  3. Constellation filled for STARLINK: {(objects_df.loc[objects_df['group']=='STARLINK', 'constellation'] == 'STARLINK').all()}")
    print(f"  4. Indian satellites included: {(objects_df['owner'] == 'IND').sum()}")


if __name__ == "__main__":
    main()
