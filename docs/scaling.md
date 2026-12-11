# REDVOLTAGE SDA — Task A9 Scaling Benchmarks

Measured end-to-end run times and output file sizes for `sim/make_dataset.py` across **50**, **300**, and **800** real LEO objects (+ 180 planted synthetic debris = 230, 480, and 980 total objects) over the full **24-hour** window at **30-second** steps (`2,881` timestamps, `SEED = 42`, offline using cached `data/raw/`).

## Summary Table

| Metric | Sample (`data/sample/`) | 50 Real Objects | 300 Real Objects | 800 Real Objects (Default) |
| :--- | :---: | :---: | :---: | :---: |
| Simulation window | 2 h (241 steps) | 24 h (2,881 steps) | 24 h (2,881 steps) | 24 h (2,881 steps) |
| Real / Synthetic / Total objects | 17 / 3 / **20** | 50 / 180 / **230** | 300 / 180 / **480** | 800 / 180 / **980** |
| `truth.parquet` rows | 4,820 | 662,630 | 1,382,880 | 2,823,380 |
| `observations.parquet` rows | 241 | 20,106 | 31,459 | 52,603 |
| — RADAR / OPTICAL / Clutter | 200 / 41 / 60 | 14,779 / 5,327 / 720 | 23,285 / 8,174 / 720 | 39,166 / 13,437 / 720 |
| `lidar_candidates.parquet` rows | 285 (247 slots) | 23,507 (8,123 slots) | 36,694 (8,503 slots) | 61,391 (8,633 slots) |
| Catalogue RMS error (start → end) | 0.991 → 1.156 km | 1.075 → 3.175 km | 1.009 → 2.878 km | 1.004 → 3.029 km |
| Max event miss-distance error | 0.00 m | 0.00 m | 0.00 m | 0.00 m |
| **Total wall-clock runtime** | **< 1 s** | **15.36 s** | **24.12 s** | **42.19 s** |
| **Total output folder size** | **0.67 MB** | **77.39 MB** | **159.53 MB** | **322.37 MB** |
| Section 9 Contract Verification | PASS | PASS | PASS | PASS |

## Per-Stage Runtime Breakdown (Seconds)

| Stage | 50 Real | 300 Real | 800 Real |
| :--- | :---: | :---: | :---: |
| A3 Load CelesTrak OMM JSON + metadata | 2.07 s | 1.97 s | 2.23 s |
| A4 Vectorized SGP4 propagation (`SatrecArray`) | 0.15 s | 1.41 s | 3.80 s |
| A6 Plant 183 events (batch RK4 + J2) | 5.71 s | 6.07 s | 7.41 s |
| A5 Catalogue error + Parquet export | 2.28 s | 4.59 s | 7.41 s |
| A7 Simulate Radar, Optical, Clutter & 10 s LiDAR | 1.87 s | 3.03 s | 3.71 s |
| A8 Export 60 s `globe_feed.json` & `space_env.csv` | 3.25 s | 6.98 s | 17.50 s |
| **Total** | **15.36 s** | **24.12 s** | **42.19 s** |

## Per-File Sizes (`data/out/`)

| File | 50 Real | 300 Real | 800 Real |
| :--- | :---: | :---: | :---: |
| `objects.csv` | 16 KB | 33 KB | 66 KB |
| `truth.parquet` | 33 MB | 68 MB | 137 MB |
| `catalogue_pred.parquet` | 33 MB | 69 MB | 139 MB |
| `observations.parquet` | 940 KB | 1.5 MB | 2.4 MB |
| `lidar_candidates.parquet` | 829 KB | 1.3 MB | 2.0 MB |
| `events.csv` | 6.1 KB | 6.3 KB | 6.4 KB |
| `globe_feed.json` | 11 MB | 22 MB | 43 MB |
| `space_env.csv` | 1.5 KB | 1.5 KB | 1.5 KB |

## Scaling Conclusion
- The full **800 real objects + 180 planted debris = 980 objects** run over **24 hours at 30-second steps** finishes in **42.19 seconds** and stays well within an 8 GB RAM laptop budget (sensors are processed in 120-object chunks).
- **No reduction** of `DURATION_H` (24 h) or `STEP_S` (30 s) was needed!
- Note for Git: `data/out/` is listed in `.gitignore` because `truth.parquet` (137 MB) and `catalogue_pred.parquet` (139 MB) exceed GitHub's 90 MB file limit. Share `data/out/` with teammates via the shared Google Drive folder, or let them regenerate it locally in 42 s using `python sim/make_dataset.py` with the cached `data/raw/` files.
