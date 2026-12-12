# RedVoltage SDA — Predictive Intelligence Report

**Project:** RedVoltage Space Domain Awareness (SDA) Platform (CODERED '26 — Round 2)  
**Author / Role:** Muskan — Role C (Intelligence, Scheduling & Evaluation)  
**Single Source of Metrics:** `data/out/metrics.json` (`schema_version: 1.0.0`, `SEED = 42`, `START_UTC = 2026-12-12T00:00:00Z`)  
**Supporting Artifacts:** `data/out/alerts.csv`, `data/out/anomalies.csv`, `data/out/schedule.csv`, `data/out/explanations.json`, `data/out/triage_evaluation.json`, and `docs/plots/01–05_*.png`

> **DATA PROVENANCE NOTICE — TEMPORARY SAMPLE DATA (`TEMPORARY_SAMPLE_DATA_DEV_ONLY`)**  
> Every prediction, alert, anomaly, schedule, and metric in this draft report was generated from **temporary synthetic development datasets in `data/sample/`** (20 synthetic circular-orbit objects over a 2-hour window, `SEED = 42`) because Role A (`sim/`) and Role B (`fusion/`) pipeline outputs are not yet delivered to `data/out/`.  
> These numbers verify the Role C intelligence and evaluation pipeline end-to-end; they are **NOT real operational results**, **NOT live sensor tracking**, and **MUST NOT be cited as final competition performance** until regenerated on Role A and Role B's full CelesTrak OMM + SGP4 dataset.

---

## 1. Executive Summary

### Project Objective
RedVoltage SDA is an indigenous, on-premises, AI/ML-assisted Space Domain Awareness (SDA) prototype designed to fuse simulated multi-sensor observations (Radar, Optical, and steerable LiDAR from a Bengaluru ground station) with public orbital catalogues into a single **catalogue-driven, near-real-time tracking picture**. Within this pipeline, Role C transforms fused orbital tracks and close-approach estimates into actionable collision-risk alerts, manoeuvre anomaly detections, cost-aware LiDAR observation schedules, plain-English alert explanations, and auditable evaluation metrics.

### Why Space Domain Awareness and LEO Tracking Matter
Low Earth Orbit (LEO) is increasingly congested with active constellations, crewed stations, inactive payloads, and untracked or poorly tracked debris traveling at roughly `7.5–7.7 km/s` (closing speeds of `7–14 km/s`). At these velocities, even centimeter-scale debris can disable an operational spacecraft, and a single collision can generate thousands of new fragments. Relying solely on public orbital catalogues leaves position uncertainties of `1–3 km` over 24 hours and misses unannounced satellite manoeuvres entirely.

### Why Uncertainty-Aware Collision-Risk Screening Is Needed
Legacy conjunction screening rules that trigger whenever predicted miss distance falls below a fixed threshold (such as `< 5.0 km`) produce heavy alert fatigue on safe passes while ignoring how confident the underlying orbit estimate actually is. By combining estimated miss distance (`miss_km_est`) with quantified position uncertainty (`sigma_km`), RedVoltage SDA estimates the probability that the true separation falls inside a `1.0 km` screening sphere (`p_within_1km`), focuses scarce LiDAR beam time on the highest-risk objects, flags unannounced orbital manoeuvres, and explains every actionable alert in plain English.

---

## 2. Top 10 Closest Approaches (Estimated Predictions Only)

### Selection Methodology (Strict Ground-Truth Separation)
To prevent duplicate entries across tracking modes and time steps — and without ever consulting `events.csv` or `truth.parquet` — the Top 10 close approaches below were selected strictly from observable estimated outputs:
1. Filtered `conjunctions.csv` to the primary fused tracking mode (`FUSED_LIDAR`, `84` rows) and explicitly filtered out any post-TCA records by keeping only pre-TCA rows satisfying `decision_t_sec < tca_sec` (`84/84` rows in current temporary sample data; `14` distinct physical encounters).
2. Retained the **latest remaining pre-TCA decision epoch** for each unique unordered object pair and TCA (representing the most refined, lowest-uncertainty prediction available prior to closest approach).
3. Ranked encounters by smallest estimated miss distance (`miss_km_est`, ascending), tie-broken by highest `p_within_1km` (descending), and kept up to `10` valid encounters (without inventing records if fewer than `10` exist).
4. Joined each selected `conj_id` to `objects.csv` (display names), `data/out/alerts.csv` (`PROB_RULE` default status vs. legacy `BASELINE_5KM` status), and `data/out/explanations.json`.

*All values in Table 1 are **estimated predictions** from temporary mock data (`data/sample/`), not ground-truth miss distances or confirmed collisions.*

### Table 1: Top 10 Closest Approaches (`FUSED_LIDAR`, Latest Pre-TCA Epoch)

| Rank | `conj_id` | Object A (ID & Name) | Object B (ID & Name) | Est. Miss (`km`) | Combined $\sigma$ (`km`) | Est. $P(<1\text{ km})$ | Rel. Speed (`km/s`) | Est. TCA (`t_sec` / UTC) | Mode | Alert Status (`PROB_RULE` / `BASELINE_5KM`) | Lead Time (`min`) |
|---:|---:|---|---|---:|---:|---:|---:|---|---|---|---|
| **1** | 173 | `0` (`TEMP_ISS_STATION_00`) | `14` (`TEMP_HERO_DEBRIS_14`) | **0.4544** | ±0.0784 | **1.0000** | 8.716 | `5400 s` (`01:30:00Z`) | `FUSED_LIDAR` | **ESCALATE** / ESCALATE | 55.0 |
| **2** | 179 | `1` (`TEMP_STARLINK_01`) | `15` (`TEMP_PLANTED_15`) | **0.6419** | ±0.0783 | **1.0000** | 10.930 | `4500 s` (`01:15:00Z`) | `FUSED_LIDAR` | **ESCALATE** / ESCALATE | 55.0 |
| **3** | 185 | `2` (`TEMP_STARLINK_02`) | `13` (`TEMP_PLANTED_13`) | **0.7593** | ±0.0857 | **1.0000** | 12.577 | `6000 s` (`01:40:00Z`) | `FUSED_LIDAR` | **ESCALATE** / ESCALATE | 55.0 |
| **4** | 191 | `3` (`TEMP_STARLINK_03`) | `12` (`TEMP_PLANTED_12`) | **0.8831** | ±0.0737 | **0.9966** | 11.675 | `6600 s` (`01:50:00Z`) | `FUSED_LIDAR` | **ESCALATE** / ESCALATE | 55.0 |
| **5** | 221 | `5` (`TEMP_STARLINK_05`) | `16` (`TEMP_DECOY_16`) | **1.9951** | ±0.0814 | **0.0000** | 7.689 | `5700 s` (`01:35:00Z`) | `FUSED_LIDAR` | **DOWNGRADED** / ESCALATE | N/A |
| **6** | 197 | `0` (`TEMP_ISS_STATION_00`) | `16` (`TEMP_DECOY_16`) | **2.3782** | ±0.0828 | **0.0000** | 10.967 | `3900 s` (`01:05:00Z`) | `FUSED_LIDAR` | **DOWNGRADED** / ESCALATE | N/A |
| **7** | 239 | `8` (`TEMP_OTHER_SAT_08`) | `19` (`TEMP_DECOY_19`) | **2.6245** | ±0.0801 | **0.0000** | 9.673 | `3600 s` (`01:00:00Z`) | `FUSED_LIDAR` | **DOWNGRADED** / ESCALATE | N/A |
| **8** | 209 | `2` (`TEMP_STARLINK_02`) | `18` (`TEMP_DECOY_18`) | **2.8499** | ±0.0752 | **0.0000** | 11.938 | `4800 s` (`01:20:00Z`) | `FUSED_LIDAR` | **DOWNGRADED** / ESCALATE | N/A |
| **9** | 203 | `1` (`TEMP_STARLINK_01`) | `17` (`TEMP_DECOY_17`) | **3.0937** | ±0.0799 | **0.0000** | 9.879 | `4200 s` (`01:10:00Z`) | `FUSED_LIDAR` | **DOWNGRADED** / ESCALATE | N/A |
| **10** | 233 | `7` (`TEMP_OTHER_SAT_07`) | `18` (`TEMP_DECOY_18`) | **3.4551** | ±0.0847 | **0.0000** | 11.174 | `6900 s` (`01:55:00Z`) | `FUSED_LIDAR` | **DOWNGRADED** / ESCALATE | N/A |

*Note: All 10 encounters also received the same status (`ESCALATE` for #1–#4, `DOWNGRADED` for #5–#10) from the `LEARNED` method in `FUSED_LIDAR` mode.*

### Risk Explanations (Derived Directly from `data/out/explanations.json`)
- **#1 (`alert_id=425`, Objects `0` & `14` — Primary Priority Close Approach):** `ESCALATE` under `PROB_RULE`. Predicted miss `0.45 km ± 0.08 km` (`rel_speed = 8.72 km/s`, `p_within_1km = 1.00`). Supported by radar, optical, and LiDAR (`20` fused observations across both objects, including `288` detected LiDAR returns before `t = 5100 s`). No prior manoeuvre anomalies detected; first flagged `55.0 min` before estimated TCA (`t = 2100 s`).
- **#2 (`alert_id=431`, Objects `1` & `15`):** `ESCALATE` under `PROB_RULE`. Predicted miss `0.64 km ± 0.08 km` (`10.93 km/s`, `p = 1.00`). Supported by radar, optical, and LiDAR (`20` fused observations, `45` detected LiDAR returns before `t = 4200 s`). No prior manoeuvre anomalies; flagged `55.0 min` before estimated TCA (`t = 1200 s`).
- **#3 (`alert_id=437`, Objects `2` & `13`):** `ESCALATE` under `PROB_RULE`. Predicted miss `0.76 km ± 0.09 km` (`12.58 km/s`, `p = 1.00`). Supported by radar, optical, and LiDAR (`20` fused observations, `44` detected LiDAR returns before `t = 5700 s`). No prior manoeuvre anomalies; flagged `55.0 min` before estimated TCA (`t = 2700 s`).
- **#4 (`alert_id=443`, Objects `3` & `12`):** `ESCALATE` under `PROB_RULE`. Predicted miss `0.88 km ± 0.07 km` (`11.68 km/s`, `p = 1.00`). Supported by radar, optical, and LiDAR (`20` fused observations, `48` detected LiDAR returns before `t = 6300 s`). No prior manoeuvre anomalies; flagged `55.0 min` before estimated TCA (`t = 3300 s`).
- **#5–#9 (`alert_id=473, 449, 491, 461, 455`):** `DOWNGRADED` under `PROB_RULE`. All five encounters have estimated miss distances between `2.00 km` and `3.09 km` — triggering the legacy `5.0 km` rule (`BASELINE_5KM = ESCALATE`) — but because fused uncertainty is tightly constrained (`±0.08 km`), the estimated probability of passing inside `1.0 km` drops to `0.00`, suppressing unnecessary alerts without losing visibility. Supporting sensors include radar and optical (`12–20` fused observations) plus `11–90` pre-decision LiDAR returns on monitored targets; no prior manoeuvre anomalies were detected.
- **#10 (`alert_id=485`, Objects `7` & `18`):** `DOWNGRADED` under `PROB_RULE` (predicted miss `3.46 km ± 0.08 km`, `p = 0.00`, `12` radar+optical observations and `13` pre-decision LiDAR returns). Notably, the explanation surfaces a **causal manoeuvre anomaly context**: Object `7` had a `MANOEUVRE` anomaly detected at `t = 5940 s` (prior to the `t = 6600 s` screening epoch), alerting operators that Object `7` recently changed trajectory even though this specific pass remains low risk.

---

## 3. Predictive Intelligence & Evaluation Findings *(Temporary Sample Data)*

> **Evaluation Separation Note:** All metrics in this section come directly from `data/out/metrics.json`. Ground-truth files (`events.csv`, `truth.parquet`) were used **strictly for post-hoc evaluation and supervised C5 label creation**, never for generating alerts, anomalies, schedules, or explanations.

### 3.1 Baseline vs. Probability-Based Collision Alerting (C1)
Across the `14` distinct encounters screened in temporary sample data (`4` real `< 1.0 km` conjunctions, `8` decoys in `1.0–5.0 km`, and `2` safe `> 5.0 km` passes):

| Tracking Mode | Method | Alerts Raised | True Alerts | False Alerts | Missed Real | Downgraded | Precision | Recall | F1 | HERO Lead Time (`min`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CAT_ONLY` | `BASELINE_5KM` | 12 | 4 | 8 | 0 | 0 | 0.3333 | 1.0000 | 0.5000 | 55.0 |
| `CAT_ONLY` | `PROB_RULE` | 1 | 1 | 0 | 3 | 11 | 1.0000 | 0.2500 | 0.4000 | `null` *(missed)* |
| `FUSED_NO_LIDAR` | `BASELINE_5KM` | 12 | 4 | 8 | 0 | 0 | 0.3333 | 1.0000 | 0.5000 | 55.0 |
| `FUSED_NO_LIDAR` | `PROB_RULE` | **4** | **4** | **0** | **0** | **8** | **1.0000** | **1.0000** | **1.0000** | **55.0** |
| `FUSED_LIDAR` | `BASELINE_5KM` | 12 | 4 | 8 | 0 | 0 | 0.3333 | 1.0000 | 0.5000 | 55.0 |
| `FUSED_LIDAR` | `PROB_RULE` | **4** | **4** | **0** | **0** | **8** | **1.0000** | **1.0000** | **1.0000** | **55.0** |

**Key Observations:**
- **False-alert elimination with sensor fusion:** In both `FUSED_NO_LIDAR` and `FUSED_LIDAR`, `PROB_RULE` reduced false alerts from **`8 -> 0`** compared to `BASELINE_5KM` (precision rising from `0.3333` to `1.0000`) while maintaining `100%` recall (`0` missed real events) and flagging the HERO conjunction (`event_id = 0`, true miss `0.42 km` at `t = 5400 s`) **`55.0 minutes` before true TCA**.
- **Why multi-sensor fusion is critical:** In `CAT_ONLY` mode (catalogue uncertainty `1.0–1.6 km`), `PROB_RULE` missed `3` of `4` real events (including the HERO event) because excessive position uncertainty spread probability mass outside the `1.0 km` screening sphere. Tracking error dropped from `2.4921 km` (`CAT_ONLY`) to `0.1797 km` (`FUSED_NO_LIDAR`) and `0.1343 km` overall / `0.0600 km` on LiDAR-tracked objects (`FUSED_LIDAR`), enabling `PROB_RULE` to separate real threats from decoys cleanly.
- **Explainability coverage (C4):** `data/out/explanations.json` generated factual plain-English explanations for all `645` non-`CLEAR` alerts across all three methods (`330 ESCALATE`, `17 WATCH`, `298 DOWNGRADED`).

### 3.2 Manoeuvre Anomaly Detection Findings (C2)
Comparing `FUSED_LIDAR` tracks against `catalogue_pred.parquet` using the causal `RULE_3SIGMA` detector (`z_score >= 3.0` with positive rolling gap growth across `5` consecutive steps):
- **Detection Rate:** **`3 / 3` (`100.0%`)** of planted manoeuvres caught (`0` missed).
- **False Positives:** **`0`** across all `17` normal objects (`0` normal-object false positives, `0` premature `< t_true` detections).
- **Average Detection Delay:** **`19.0 minutes` (`1140.0 s`)** after manoeuvre onset:
  - Object `4` (`event_id = 12`, true onset `2400 s`): detected at `3870 s` (`delay = 24.5 min`, `score = 3.1901`).
  - Object `6` (`event_id = 13`, true onset `3600 s`): detected at `4410 s` (`delay = 13.5 min`, `score = 3.2297`).
  - Object `7` (`event_id = 14`, true onset `4800 s`): detected at `5940 s` (`delay = 19.0 min`, `score = 3.4335`).

### 3.3 Cost-Aware LiDAR Scheduling Findings (C3)
With one steerable LiDAR beam limited to **one target per 10-second slot** (`720` slots over `2` hours; `397` slots allocated by `CONJUNCTION_RISK` and `323` by `SIGMA_ONLY` before screening windows opened):

| Strategy | Total Returns (`detected=1`) | High-Risk Returns | High-Risk Share | HERO Pre-TCA Returns | High-Risk Proxy RMS (`km`) | No-LiDAR Baseline RMS (`km`) |
|---|---:|---:|---:|---:|---:|---:|
| **`GREEDY_PRIORITY`** | 657 | **530** | **80.67%** | **314** | **0.1712** | 0.1793 |
| `RANDOM` (`SEED=42`) | 638 | 391 | 61.29% | 205 | 0.1728 | 0.1793 |
| `ROUND_ROBIN` | 640 | 356 | 55.63% | 165 | 0.1735 | 0.1793 |

`GREEDY_PRIORITY` delivered **`+139` more high-risk LiDAR returns than `RANDOM`** and **`+174` more than `ROUND_ROBIN`**, concentrated `314` pre-TCA returns onto the HERO conjunction pair (vs. `205` and `165`), and achieved the lowest counterfactual high-risk RMS error (`0.1712 km`).

### 3.4 Learned Triage Model Findings (C5)
Using observable-only features across all 3 modes (`216/252` matched rows across `12` events; `36` unmatched rows excluded without inventing labels), split strictly by event (`9` TRAIN / `3` TEST events, `0` overlap, `SEED = 42`), `GradientBoosting` was selected via TRAIN-only group CV (`cv_f1 = 0.9720` vs. `0.9307` for `LogisticRegression`).

| Method (Held-Out TEST Split) | Row Precision | Row Recall | Row F1 | Row False Alerts | Encounter Precision | Encounter Recall | Encounter F1 | Encounter False Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LogisticRegression` | 0.9412 | 0.8889 | 0.9143 | 1 | 0.7500 | 1.0000 | 0.8571 | 1 |
| `GradientBoosting` *(selected)* | 0.9375 | 0.8333 | 0.8824 | 1 | 0.7500 | 1.0000 | 0.8571 | 1 |
| **`PROB_RULE` *(default)*** | **1.0000** | 0.5000 | 0.6667 | **0** | **1.0000** | 0.6667 | 0.8000 | **0** |
| `BASELINE_5KM` | 0.3333 | 1.0000 | 0.5000 | 36 | 0.3333 | 1.0000 | 0.5000 | 6 |

**Honest Model Recommendation:** Although both ML models recovered real events on noisy `CAT_ONLY` rows that `PROB_RULE` missed, **both introduced `1` false alert on TEST vs. `0` false alerts for `PROB_RULE`**. Because minimizing false alerts is a primary requirement and the temporary TEST split contains only `3` events, **`PROB_RULE` remains the recommended default method** until re-evaluated on Role A & B's full dataset.

---

## 4. Understanding Uncertainty Honestly

1. **Estimates vs. Ground Truth:** Every column in Table 1 (`miss_km_est`, `sigma_km`, `p_within_1km`, `tca_sec`) is an **estimate derived from noisy sensor measurements and orbit propagation**, not ground truth. For example, Encounter #1's estimated miss is `0.4544 km ± 0.0784 km`, whereas ground-truth scoring in `events.csv` (`0.42 km`) is never visible to an operational SDA system and is used only to audit performance afterward.
2. **Why Uncertainty Drives Decisions:** Two encounters with identical `0.90 km` estimated miss distances do not carry identical risk. With tight fused uncertainty (`±0.08 km`), the objects are almost certainly passing within `1.0 km` (`p ≈ 0.99+`); with wide catalogue-only uncertainty (`±1.40 km`), the true separation could easily be `2–3 km`, lowering `p_within_1km` and signaling that additional sensor observations (e.g., tasking LiDAR) are needed before acting.
3. **High Screening Probability ≠ Confirmed Collision:** An `ESCALATE` alert or `p_within_1km = 1.00` does **not** mean a physical collision is confirmed or guaranteed. It means the estimated pass distance has high probability of falling within the **`1.0 km` screening sphere**, which is orders of magnitude larger than a physical spacecraft (`1–100 m`). Escalated alerts indicate high-priority events requiring closer tracking, covariance refinement, and operator review — not confirmed impact predictions.

---

## 5. Limitations & Missing Information

1. **Temporary Sample Data vs. Real Orbital Catalogue Data:** Current outputs come from `data/sample/` (`20` synthetic circular-orbit objects over `2` hours) rather than Role A's real CelesTrak OMM JSON catalogues (`300–800` objects over `24` hours) propagated with SGP4. Real orbital mechanics (eccentricity, perturbations, non-linear manoeuvre drift) will materially affect alert thresholds, anomaly delays, and ML generalization.
2. **Simulated Sensor Observations Only:** Even in the full pipeline, Radar, Optical, and LiDAR data are simulated from Bengaluru (`12.9716 N, 77.5946 E, 0.9 km`). RedVoltage SDA delivers a **catalogue-driven, near-real-time tracking picture**, never live physical sensor tracking.
3. **Small Sample Size & Simplified Visibility:** With only `12` matched events (`3` held-out TEST events), ML precision/recall estimates have high variance (one misclassified decoy changes encounter precision by `25%`). Additionally, temporary `lidar_candidates.parquet` kept HERO objects visible across all slots and snapped 10-second positions to 30-second steps, masking Greedy's lead-time advantage and capping the proxy RMS reduction.
4. **Missing / Unavailable Metrics:**
   - `tracking.association_accuracy` is currently `null` (Role B's `associate.py` has not yet run).
   - Official Role B `FUSED_LIDAR` reruns under `RANDOM` and `ROUND_ROBIN` schedules are unavailable; C3 RMS comparisons currently use a documented inverse-variance 2-body propagation proxy.
   - Space-weather drag effects (`space_env.csv`: F10.7 / Kp) are not yet coupled into uncertainty growth.
5. **Collision-Risk Modeling Simplifications:** Current screening uses an isotropic 3D Gaussian `1.0 km` screening sphere (`p_within_1km`) rather than full anisotropic 3×3 covariance-ellipsoid hard-body collision probability ($P_c$) and does not yet model conjunction avoidance manoeuvre planning.

---

## 6. Conclusion & Operational Value

Even under temporary development verification, the Role C pipeline demonstrates an end-to-end decision-support workflow that directly addresses the core weaknesses of fixed-threshold SDA systems:
- **Prioritizing scarce sensors:** The cost-aware LiDAR scheduler concentrates the single 10-second laser beam onto high-risk conjunction objects (`80.7%` of returns vs. `61.3%` random and `55.6%` round-robin), maximizing accuracy where it matters most.
- **Reducing operator alert fatigue:** Uncertainty-aware `PROB_RULE` screening eliminates false alerts on well-tracked decoys (`8 -> 0` in `FUSED_LIDAR`) while preserving early warning lead time (`55.0 min` on the HERO close approach) and retaining `PROB_RULE` as a deterministic fallback over ML.
- **Early manoeuvre awareness and transparency:** Rule-based anomaly detection catches unannounced orbital deviations (`3/3`, `0` false positives) and automatically surfaces them inside plain-English alert explanations (`explanations.json`).

All supporting evaluation charts are stored under `docs/plots/` (`01_rms_error_comparison.png` through `05_hero_lead_time_comparison.png`). Once Role A and Role B publish full simulation and fusion outputs to `data/out/`, re-running `C1 -> C2 -> C3 -> [B FUSED_LIDAR] -> C1 -> C5 -> C4 -> C6` and refreshing this report from the updated `data/out/metrics.json` will produce the final judge-ready Round 2 deliverable.
