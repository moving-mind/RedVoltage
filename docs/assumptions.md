# REDVOLTAGE SDA — Person A Simulation Assumptions & Honesty Notes

This document records every modeling assumption made in Person A's (`sim/`) pipeline so Team RedVoltage can answer judge questions accurately and honestly.

## 1. Real Data vs. Simulated Data (Honesty Statement)
- **Orbital catalogue (REAL public data):** Real LEO satellite orbital elements come from public **CelesTrak GP (OMM JSON)** datasets (`stations`, `starlink`, `active`, `cosmos-2251-debris`, `iridium-33-debris`, `fengyun-1c-debris`), federated with CelesTrak **SATCAT** (`object_type`, `rcs_size`, `owner`) and **Space Weather** (`F10.7`, `Kp`, `Ap`).
- **Sensor observations (SIMULATED):** There are no live radar, optical, or LiDAR streams provided for the challenge. All rows in `observations.parquet` and `lidar_candidates.parquet` are **simulated** from propagated orbits as seen from our Bengaluru ground station (`12.9716 N, 77.5946 E, 0.9 km` altitude).
- **Planted events (SYNTHETIC):** The 1 Hero conjunction, 29 additional close conjunctions, 150 decoys, and 3 orbital manoeuvres are synthetically planted so downstream fusion, anomaly detection, scheduling, and evaluation have known ground-truth labels (`events.csv`).

## 2. Coordinate Frame & Time Reference
- **Frame:** TEME (True Equator Mean Equinox) in `km` and `km/s`, directly matching SGP4 output.
- **Fixed Epoch:** `START_UTC = "2026-12-12T00:00:00Z"` with `SEED = 42` so every run is 100% reproducible.
- **Earth Rotation:** TEME → ECEF uses Greenwich Mean Sidereal Time (IAU-82 / Vallado polynomial). Polar motion and nutation refinements (~10–30 m at Earth's surface) are omitted because they are negligible compared to radar (~0.5–1.6 km) and catalogue (~1–3 km) uncertainties.
- **Geodetic Conversion:** WGS-84 ellipsoid (`R = 6378.137 km`, `f = 1/298.257223563`) for `globe_feed.json` (decimated to 60 s steps).

## 3. Catalogue Prediction Error Model (Task A5)
- `catalogue_pred.parquet` represents the public catalogue baseline tracker before local sensor fusion.
- Position error grows smoothly from **~1.0 km RMS at `t = 0`** to **~3.0 km RMS at `t = 24 h`**, weighted mostly **along-track** (~77.4% along-track, 9.0% radial, 13.6% cross-track variance) to match real LEO atmospheric drag drift, plus small velocity noise (~0.5 m/s per axis).
- For the 3 manoeuvring satellites, `catalogue_pred.parquet` deliberately stays on the **pre-manoeuvre** orbit (because the public catalogue does not know about unannounced burns).

## 4. Planted Debris & Manoeuvre Physics (Task A6)
- Synthetic debris orbits are initialized at their exact Time of Closest Approach (TCA) with a miss vector perpendicular to the relative velocity vector (`5–12 km/s` crossing speed) and propagated forward and backward using a vectorized **4th-order Runge-Kutta (RK4)** integrator under Earth **two-body gravity + J2 oblateness**.
- Manoeuvres (`1–3 m/s` along-track delta-v) are applied via **Encke's perturbation difference** (`RK4(burn) - RK4(no_burn)` added to the SGP4 trajectory) so there is zero artificial discontinuity between SGP4 and RK4 at the burn epoch.

## 5. Simulated Sensor Noise & Visibility Models (Task A7)
- **Visibility:** Computed using elevation angle and slant range from Bengaluru (`12.9716 N, 77.5946 E, 0.9 km`):
  - **RADAR:** `elevation > 10°`, 90% detection probability (~10% missed detections).
  - **OPTICAL:** `elevation > 15°`, local night only (Sun elevation `< -6°`, i.e., darker than civil twilight at Bengaluru), 90% detection probability.
  - **LIDAR:** `elevation > 20°`, evaluated on every 10-second slot (`slot_id = t_sec // 10`), 90% return probability. Positions on 10 s slots are computed via **cubic Hermite interpolation** from 30 s truth (position + velocity), preserving ~1 cm geometric accuracy along curved LEO orbits.
- **Noise simplification (as documented in Task A7):** Instead of full nonlinear range/azimuth/elevation covariance matrices, sensor range and angular uncertainties are combined into an equivalent 3D position `sigma_km` and applied as isotropic 3D Gaussian noise (`sigma_km / sqrt(3)` per axis) directly in TEME `(x_km, y_km, z_km)`:
  - **RADAR:** `sigma_km = sqrt((0.050 km)^2 + (slant_range_km * 0.05 deg)^2)` → typically `0.5–1.6 km`.
  - **OPTICAL:** `sigma_km = sqrt((0.025 km)^2 + (slant_range_km * 2 arcsec)^2)` → typically `25–40 m` (assuming radar/track range aiding for optical angles).
  - **LIDAR:** `sigma_km = 0.001 km` (1 m).
- **Clutter:** ~30 false detections per hour (`is_clutter = 1`, `true_object_id = -1`) placed near real visible passes (`±15 km` Gaussian offset) to realistically test Person B's observation-to-track association.
- **No Identity Leakage:** `observations.parquet` is sorted by `t_sec` and shuffled within each timestamp before assigning `obs_id`. No column other than `true_object_id` (evaluation only) reveals which object produced a measurement.
