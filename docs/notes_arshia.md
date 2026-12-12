# Person A (Arshia) — Progress Notes

1. Completed A1 (venv + 9 required packages + project structure + `requirements.txt` + `.gitignore`).
2. Completed A2 (`sim/make_sample.py`): generated 20-object, 2-hour, 30 s sample dataset in `data/sample/` (688 KB) passing all Section 9 checks.
3. Completed A3 (`sim/load_catalogue.py`): downloaded real Dec 2026 CelesTrak OMM JSON groups (`stations`, `starlink`, `active`, `cosmos-2251-debris`, `iridium-33-debris`, `fengyun-1c-debris`), SatNOGS catalog metadata, and official NOAA SWPC space weather once into `data/raw/` (16,594 healthy LEO candidates; 800 selected including 37 Indian satellites).
4. Completed A4 & A5 (`sim/propagate.py`): vectorized SGP4 propagation (`SatrecArray`) + growing along-track catalogue error (RMS 1.004 km at start → 3.029 km at 24 h).
5. Completed A6 (`sim/events.py`): planted 1 Hero conjunction (ISS vs HERO-DEB-001, 0.48 km miss, 9.00 km/s crossing at 12.0 h), 29 other conjunctions (0.2–0.9 km), 150 decoys (1.5–10 km), and 3 manoeuvres (1.25–2.25 m/s) using vectorized RK4 + J2 and Encke perturbation; max miss-distance error = 0.00 m.
6. Completed A7 (`sim/sensors.py`): simulated Bengaluru RADAR (39,166), night-only OPTICAL (13,437), CLUTTER (720), and 10 s Hermite-interpolated LIDAR candidates (61,391 across 8,633 slots); zero identity leakage.
7. Completed A8 (`sim/globe_federation.py`): exported 60 s WGS-84 `globe_feed.json` and 29-day real NOAA SWPC `space_env.csv`.
8. Completed A9 & A10 (`sim/make_dataset.py` + `sim/verify_contract.py`): verified 50 (15.36 s), 300 (24.12 s), and 800 (42.19 s) real objects, plus 100% byte-for-byte reproducibility (`SEED = 42`).
9. Documented assumptions in `docs/assumptions.md` and benchmarks in `docs/scaling.md`.
10. Next: Transfer `sim/`, `data/sample/`, and `docs/` into the team GitHub repo (`moving-mind/RedVoltage`) on branch `a-arshia` via Windows VS Code / GitHub Desktop, share `data/out/` via Google Drive, and assist Person D / Person C.
