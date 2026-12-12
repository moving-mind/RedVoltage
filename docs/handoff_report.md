# REDVOLTAGE SDA — Person A Handoff & QA Verification Report

This report confirms that Person A's (**Arshia — Data & Simulation**) pipeline and generated datasets have passed both **Section 9 Data Contract checks** (`sim/verify_contract.py`) and **Deep Physics & Downstream Handoff checks** (`sim/validate_handoff.py`) without errors.

---

## 1. Verified QA Summary (Sample vs. Full 800-Object Dataset)

| Check | `data/sample` (20 obj, 2 h) | `data/out` / `data/scaling_800` (980 obj, 24 h) | Status |
| :--- | :---: | :---: | :---: |
| Section 9 exact columns & zero NaNs | 8 / 8 files | 8 / 8 files | PASS |
| Contiguous `object_id` across all files | `0..19` | `0..979` | PASS |
| Uniform `t_sec` step (`30 s`) | `0..7200 s` (241 steps) | `0..86400 s` (2,881 steps) | PASS |
| Catalogue vs. Truth RMS error (non-manoeuvring) | `0.991 → 1.156 km` | `1.004 → 3.029 km` | PASS |
| Close-approach crossing speeds | `7.20 – 9.80 km/s` | `5.43 – 11.79 km/s` | PASS |
| Max recomputed miss-distance error (`truth` vs `events`) | `0.00 m` | `0.00 m` | PASS |
| True conjunctions (`< 1.0 km`) / Decoys (`1.5–10 km`) | `1` / `2` (`1` under 5 km) | `30` / `150` (`75` under 5 km) | PASS |
| Planted manoeuvres (`1–3 m/s`, +1 h gap) | `1` (`27.56 km` @ +1 h) | `3` (`17.07 – 31.12 km` @ +1 h) | PASS |
| RADAR real detections (`sigma_km`) | `160` (`0.449–1.950 km`) | `38,632` (`0.224–3.082 km`) | PASS |
| OPTICAL real detections (100% Bengaluru local night) | `21` (`20.6–24.5 m`) | `13,251` (`25.1–39.4 m`) | PASS |
| Clutter detections (`true_object_id == -1`) | `60` (`30.0/hr`) | `720` (`30.0/hr`) | PASS |
| LiDAR candidates (`1.0 m` sigma, 10 s slots) | `285` / `247` slots (`1.15`/slot, `88.4%` det) | `61,391` / `8,633` slots (`7.11`/slot, `90.0%` det) | PASS |
| Observations identity-leak check (`corr(obs_id, true_object_id)`) | `0.0354` | `0.0238` | PASS |
| `globe_feed.json` (60 s WGS-84 LEO bounds) | `20` obj × `121` pts | `980` obj × `1,441` pts | PASS |
| `space_env.csv` (F10.7 & Kp bounds) | `3` days (mock) | `29` days (real NOAA SWPC) | PASS |

---

## 2. Key Demo Events in the 800-Object Dataset

- **Hero Conjunction (`event_id = 0`):**
  - Target: `ISS (ZARYA)` (`object_id = 0`, `STATION`) vs. `HERO-DEB-001` (`object_id = 800`, `PLANTED`)
  - TCA: `t_sec = 43200` (`12.00 h` into the run)
  - True miss distance: `0.4800 km` | Crossing speed: `9.00 km/s`
  - Pre-TCA sensor coverage: `14` observations on `ISS (ZARYA)`, `11` observations on `HERO-DEB-001`
- **Planted Manoeuvres (for Person C's Anomaly Detector):**
  - `STARLINK-3976` (`id = 73`): `2.25 m/s` at `6.0 h` (`|truth - cat_pred|`: `0.32 km` → `31.12 km` at +1 h → `439.28 km` at end)
  - `STARLINK-35700` (`id = 362`): `1.60 m/s` at `12.0 h` (`|truth - cat_pred|`: `1.16 km` → `22.12 km` at +1 h → `212.26 km` at end)
  - `STARLINK-38243` (`id = 787`): `1.25 m/s` at `18.0 h` (`|truth - cat_pred|`: `1.08 km` → `17.07 km` at +1 h → `84.18 km` at end)
- **False-Alert Reduction Benchmark:**
  - `75` of the `150` planted decoys have true miss distances between `1.5 km` and `5.0 km`, intentionally triggering the legacy `BASELINE_RULE_KM = 5.0` distance rule while allowing Person B + C's uncertainty-aware probability engine to downgrade them cleanly.

---

## 3. Quick Integration Snippets for Teammates (Windows & Linux)

### Person B (Fusion & Risk — Thejas)
```python
from pathlib import Path
import pandas as pd

data_dir = Path("data/sample")  # Switch to Path("data/out") for the 800-object run
objects = pd.read_csv(data_dir / "objects.csv", keep_default_na=False)
cat_pred = pd.read_parquet(data_dir / "catalogue_pred.parquet")

# Drop true_object_id before association/fusion (keep it only for metrics_tracking.json)
obs_all = pd.read_parquet(data_dir / "observations.parquet")
obs_blind = obs_all.drop(columns=["true_object_id"])

# Only use LiDAR returns selected by Person C's schedule.csv AND where detected == 1
lidar = pd.read_parquet(data_dir / "lidar_candidates.parquet")
lidar_valid = lidar[lidar["detected"] == 1]
```

### Person C (Intelligence, Scheduler & Evaluation — Muskan)
```python
from pathlib import Path
import pandas as pd

data_dir = Path("data/sample")  # Switch to Path("data/out") for the 800-object run
events = pd.read_csv(data_dir / "events.csv")
lidar = pd.read_parquet(data_dir / "lidar_candidates.parquet")
space_env = pd.read_csv(data_dir / "space_env.csv")

# Scarce LiDAR constraint: choose at most ONE object_id per slot_id
slots = lidar.groupby("slot_id")
```

### Person D (Platform & 3D Globe — Bhuvan)
```python
from pathlib import Path
import json

with open(Path("data/sample") / "globe_feed.json", "r", encoding="utf-8") as f:
    globe = json.load(f)

# globe["start_utc"] -> "2026-12-12T00:00:00Z"
# globe["objects"][i]["samples"] -> [[t_sec, lon_deg, lat_deg, alt_km], ...] every 60 s
```

---

## 4. Re-Running This Validation in Windows VS Code

Run read-only (does **not** regenerate or modify any data):
```powershell
python sim/validate_handoff.py --data-dir data/sample --mode sample
python sim/validate_handoff.py --data-dir data/scaling_800 --mode full
```
