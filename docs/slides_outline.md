# RedVoltage SDA — Presentation Slides Outline (Task C8)

**Team:** RedVoltage — BMS Institute of Technology & Management (CSE) | **Event:** CODERED '26 (Round 2)  
**Slide Count:** 10 Slides (~6 minutes presentation + Q&A)  
**Single Source of Numbers:** `data/out/metrics.json` (documented in `docs/metrics_keys.md`)

> **PROVENANCE RULE FOR SLIDES 5–8:**  
> All evaluation numbers and plots currently referenced below come from **`TEMPORARY_SAMPLE_DATA_DEV_ONLY`** (`data/sample/`, 20 synthetic circular-orbit objects over 2 hours, `SEED = 42`). Every slide displaying current metrics MUST carry the visible footnote: *"Development verification on temporary sample data (`data/sample/`) — simulated sensors only, not live tracking or final evaluation results."* Once Roles A & B deliver real `data/out/` outputs, re-run `python -m intel.evaluate` and refresh Slides 5–8 directly from the updated `data/out/metrics.json`.

---

## Slide 1 — Title & Problem Statement
- **Title:** RedVoltage SDA — Indigenous AI/ML-Powered Space Domain Awareness
- **Subtitle:** Uncertainty-Aware Collision Screening, Manoeuvre Detection & Cost-Aware LiDAR Scheduling
- **Team:** Bhuvan (Role D), Arshia (Role A), Thejas (Role B), Muskan (Role C) — BMSIT&M, CSE
- **Key Points (Problem Statement):**
  - Low Earth Orbit (LEO) is crowded with satellites, constellations, and debris moving at `~7.5 km/s`.
  - Public orbital catalogues drift by `1–3 km` over 24 hours and do not report unannounced manoeuvres.
  - Legacy fixed-distance rules (`< 5 km`) trigger heavy false alerts while ignoring position uncertainty.
  - High-precision LiDAR is a scarce resource (one target per 10-second slot) that cannot track every object at once.
- **Speaker:** Arshia (`0:00 – 0:35`)

---

## Slide 2 — Motivation & Project Objectives
- **Title:** Motivation & Round 2 Objectives
- **Why It Matters:** Protecting active satellites and stations requires knowing *both* where objects are and *how uncertain* those estimates are — on-premises, explainably, and without cloud lock-in.
- **Core Objectives (Fixing Round 1 Weaknesses W1–W6):**
  1. **Catalogue-Driven Simulation:** Move from 20-object TLEs to `300–800` CelesTrak OMM (JSON) objects + SGP4 + simulated Bengaluru sensors (Radar, Optical, LiDAR).
  2. **Automatic Association & Multi-Sensor Fusion:** Match observations without truth IDs and fuse tracks with quantified uncertainty (`sigma_km`).
  3. **Uncertainty-Aware Alerting:** Replace true-distance & 5 km rules with probability screening (`p_within_1km`) to cut false alerts.
  4. **Manoeuvre Anomaly Detection & Cost-Aware LiDAR Scheduling:** Catch unannounced orbital burns and point scarce LiDAR where risk × uncertainty is highest.
  5. **Explainable On-Premises Command Platform:** Plain-English alert reasons, offline 3D CesiumJS globe, and reproducible `metrics.json` evaluation.
- **Honest Scope Box:** *Simulated sensors only (no physical sensor hardware) — a catalogue-driven, near-real-time tracking picture, not live sensor tracking.*
- **Speaker:** Arshia (`0:35 – 1:00`)

---

## Slide 3 — System Architecture & Pipeline Workflow
- **Title:** Decoupled 4-Role Pipeline & Shared Data Contract
- **Visual Diagram (clean horizontal 4-box flow):**
  `[Role A: sim/]` -> `objects.csv, observations.parquet, lidar_candidates.parquet, catalogue_pred.parquet`  
  `-> [Role B: fusion/]` -> `tracks.parquet (CAT_ONLY | FUSED_NO_LIDAR | FUSED_LIDAR), conjunctions.csv`  
  `-> [Role C: intel/]` -> `alerts.csv, anomalies.csv, schedule.csv, explanations.json, metrics.json`  
  `-> [Role D: api/ + dashboard/]` -> `FastAPI + Offline CesiumJS 3D Globe + Docker Compose`
- **Key Architectural Strengths:**
  - Strict separation of responsibilities via **Section 9 Data Contract** (`docs/data_contract.md`).
  - **Zero ground-truth leakage:** `events.csv` and `truth.parquet` are used *only* for post-hoc evaluation and C5 supervised labeling.
  - **Repeatable & lightweight:** Fixed `SEED = 42`, fixed `START_UTC = 2026-12-12T00:00:00Z`, runs offline on an 8 GB RAM laptop.
- **Speaker:** Arshia (`1:00 – 1:15`) -> handoff to Thejas

---

## Slide 4 — Simulation & Data Sources (Role A — Arshia)
- **Title:** Orbital Data Sources & Bengaluru Sensor Simulation
- **Target Orbital Catalogue Design:**
  - Public CelesTrak OMM JSON catalogues propagated with SGP4 (replacing deprecated 5-digit TLEs), scaling `50 -> 300 -> 800` real objects + synthetic debris, decoys, and 3 planted manoeuvres.
  - Baseline catalogue error model (`config.py`): `1.0 km` at `t = 0` growing to `3.0 km` at `24 h` (unaware of manoeuvres).
- **Simulated Ground Station (`12.9716° N, 77.5946° E, 0.9 km` — Bengaluru):**
  - **Radar:** range $\sigma = 50\text{ m}$, angle $\sigma = 0.05^\circ$, min elevation `10°`.
  - **Optical:** angle $\sigma = 2''$, min elevation `15°`, night-only.
  - **LiDAR:** range $\sigma = 1\text{ m}$, min elevation `20°`, **1 target per 10-second slot**, ~10% missed returns.
- **Current Repo Status Note:** `sim/` modules are scaffolded placeholders; current Role C verification uses clearly labelled `data/sample/` (`20` objects, `2 h`, `TEMP_SAMPLE_DEV_ONLY`).
- **Speaker:** Arshia / Thejas bridge

---

## Slide 5 — Multi-Sensor Fusion & Collision-Risk Screening (Role B — Thejas)
- **Title:** Sensor Fusion & Uncertainty-Aware Conjunction Screening
- **How Role B Works (`fusion/`):**
  - `associate.py`: automatic measurement-to-track association (handles clutter, ignores `true_object_id`).
  - `fuse.py`: fuses Radar, Optical, and scheduled LiDAR into `tracks.parquet` across 3 modes (`CAT_ONLY`, `FUSED_NO_LIDAR`, `FUSED_LIDAR`) with 1-sigma uncertainty `sigma_km`.
  - `conjunctions.py`: screens close approaches across multiple pre-TCA decision epochs (`decision_t_sec < tca_sec`), estimating `miss_km_est`, `sigma_km`, and `p_within_1km`.
- **Visual:** Embed `docs/plots/01_rms_error_comparison.png`
- **Sample Verification Callout *(TEMPORARY SAMPLE DATA — DEV ONLY)*:**
  - Overall 3D RMS error: `2.492 km` (`CAT_ONLY`) -> `0.180 km` (`FUSED_NO_LIDAR`) -> `0.134 km` (`FUSED_LIDAR`).
  - LiDAR-tracked objects RMS error: `1.088 km` -> `0.180 km` -> `0.060 km`.
  - `association_accuracy`: `null` (pending Role B integration).
- **Speaker:** Thejas (`1:15 – 2:30`)

---

## Slide 6 — Intelligence, Alert Generation & Explainability (Role C — Muskan)
- **Title:** Probability-Based Alerts, Plain-English Explanations & ML Triage
- **C1 Collision Alerting (`intel/alerts.py` -> `alerts.csv`):**
  - Compares legacy `BASELINE_5KM` (`miss_km_est < 5.0 km`) against `PROB_RULE` (`p_within_1km >= 0.50` -> `ESCALATE`; `0.20–0.50` -> `WATCH`; `< 0.20` & `< 5 km` -> `DOWNGRADED`; else `CLEAR`).
  - Sample dev result (`FUSED_LIDAR`): false alerts cut **`8 -> 0`**, `0` missed real events, precision **`0.33 -> 1.00`**, HERO lead time **`55.0 min`**.
- **C4 Explainable Alerts (`intel/explain.py` -> `explanations.json`):**
  - Template-driven factual text for all `645` non-`CLEAR` alerts (no LLM required, no invented values).
  - Example: *"Predicted miss 0.45 km (±0.08 km). Probability under 1.0 km: 1.00. Seen by radar, optical, and LiDAR (288 LiDAR returns). Flagged 55.0 min before TCA."*
- **C5 Learned Triage (`intel/triage.py`):**
  - Event-level 70/30 split (`0` event overlap, `36` unmatched rows excluded without inventing labels); compares `LogisticRegression` & `GradientBoosting` vs `PROB_RULE` & `BASELINE_5KM`.
  - **Honest decision:** Both ML models added `1` false alert on the 3-event TEST split vs `0` for `PROB_RULE` -> **`PROB_RULE` stays the default**.
- **Visual:** Embed `docs/plots/02_false_alerts_comparison.png`
- **Speaker:** Muskan (`2:30 – 3:40`)

---

## Slide 7 — Manoeuvre Anomaly Detection & Cost-Aware LiDAR Scheduling (Role C — Muskan)
- **Title:** Catching Unannounced Manoeuvres & Scheduling Scarce LiDAR
- **C2 Manoeuvre Anomaly Detection (`intel/anomaly.py` -> `anomalies.csv`):**
  - Monitors the 3D gap between fused track and catalogue prediction divided by combined uncertainty (`sqrt(sigma_fused^2 + sigma_cat^2)`).
  - Causal `RULE_3SIGMA`: triggers after `z >= 3.0` with positive rolling growth for `5` consecutive steps (optional `IsolationForest` available via `--include-iforest`).
  - Sample dev result: **`3/3` manoeuvres detected (`100%`)**, avg delay **`19.0 min` (`1140 s`)**, **`0` false positives** — and prior anomalies automatically surface inside C4 alert explanations (e.g., Object `7` in Encounter #10).
- **C3 Cost-Aware LiDAR Scheduling (`intel/scheduler.py` -> `schedule.csv`):**
  - Single beam, **1 object per 10-second slot** (`720` slots); greedy priority = `max(p_within_1km) × current_sigma_km` using pre-LiDAR modes only (prevents circular leakage) + causal post-hit revisit balance.
  - Sample dev result: `GREEDY_PRIORITY` delivers **`530` high-risk returns (`80.7%` share)** vs `391` (`61.3%`) `RANDOM` and `356` (`55.6%`) `ROUND_ROBIN`, and **`314` HERO pre-TCA hits** vs `205` / `165`.
- **Visuals:** Side-by-side `docs/plots/03_anomaly_detection_performance.png` and `docs/plots/04_scheduler_comparison.png`
- **Speaker:** Muskan (`3:40 – 4:25`)

---

## Slide 8 — Evaluation & Results *(TEMPORARY SAMPLE DATA — DEV ONLY)*
- **Title:** Unified Evaluation Dashboard (`data/out/metrics.json`)
- **Single Source of Truth:** `intel/evaluate.py` produces `data/out/metrics.json` (documented in `docs/metrics_keys.md`), `docs/plots/01–05_*.png`, and feeds `docs/predictive_intelligence_report.md` (Top 10 pre-TCA close approaches + findings).
- **Summary Table *(from `data/out/metrics.json` — `TEMPORARY_SAMPLE_DATA_DEV_ONLY`)*:**

| Capability | Baseline | RedVoltage SDA (Role C) | Verified Dev Status |
|---|---|---|---|
| Tracking 3D RMS (LiDAR objs) | `1.088 km` (`CAT_ONLY`) | `0.060 km` (`FUSED_LIDAR`) | Sample fixture |
| False Alerts (`FUSED_LIDAR`) | `8` (`BASELINE_5KM`) | `0` (`PROB_RULE`, `0` missed) | Verified (`42/42` tests) |
| Manoeuvre Detection (`RULE_3SIGMA`) | Catalogue blind (`0/3`) | `3/3` (`19.0 min` delay, `0` FP) | Verified |
| High-Risk LiDAR Share | `61.3%` Random / `55.6%` RR | `80.7%` (`GREEDY_PRIORITY`) | Verified |
| HERO Event Warning Lead Time | `55.0 min` (`8` false alerts) | `55.0 min` (`0` false alerts, `314` hits) | Verified |
| ML Triage Default Decision | `BASELINE_5KM` (`6` TEST FP) | Keep `PROB_RULE` (`0` TEST FP vs `1` ML FP) | Honest fallback |

- **Visual:** Embed `docs/plots/05_hero_lead_time_comparison.png`
- **Speaker:** Muskan (`4:25 – 4:45`) -> handoff to Bhuvan

---

## Slide 9 — Limitations, Integration Dependencies & Roadmap
- **Title:** Honest Limitations, Current Dependencies & Post-Sprint Roadmap
- **Honest Limitations:**
  - Current evaluation numbers use **temporary sample data** (`20` synthetic objects, `2 h`, `12` matched / `3` TEST events) — **not** real CelesTrak orbits or operational performance.
  - All sensor data is **simulated** (no physical radar/optical/LiDAR feeds).
  - `tracking.association_accuracy` is currently `null`, and C3 baseline RMS uses a 2-body inverse-variance proxy until Role B runs `FUSED_LIDAR`.
  - Screening uses a `1.0 km` isotropic sphere (`p_within_1km` = high probability inside `1 km`, **not** a guaranteed collision) rather than full 3×3 covariance hard-body $P_c$.
- **Immediate Integration Dependencies (Before Final Submission):**
  1. Role A merges `sim/` (CelesTrak OMM + SGP4, `300–800` objects, 24 h Bengaluru visibility).
  2. Role B merges `fusion/` (association, `FUSED_NO_LIDAR` -> Role C `schedule.csv` -> `FUSED_LIDAR`).
  3. Role D merges `api/`, offline CesiumJS `dashboard/`, `run_all.py`, and `docker-compose.yml`.
  4. Re-run `A -> B -> C1..C6` to freeze final `data/out/metrics.json` and refresh Slides 5–8 & C7 report.
- **Post-Sprint Roadmap:**
  - Full anisotropic covariance hard-body collision probability ($P_c$) & avoidance manoeuvre planning.
  - Space-weather drag coupling (`space_env.csv`: F10.7 / Kp) & multi-station Indian sensor federation.
  - Optional stretch Task C9: local offline Ollama query assistant over `metrics.json` & `conjunctions.csv`.
- **Speaker:** Bhuvan (`4:45 – 5:35`)

---

## Slide 10 — Conclusion & Q&A
- **Title:** Conclusion — Actionable, Explainable & Indigenous SDA
- **What RedVoltage SDA Delivers:**
  - **Sharper tracking picture:** Multi-sensor fusion + cost-aware LiDAR scheduling focus accuracy where collision risk is highest.
  - **Less alert fatigue:** Uncertainty-aware `PROB_RULE` suppresses decoy alerts while preserving early warning lead time and keeping a safe deterministic fallback over ML.
  - **Early manoeuvre awareness & operator trust:** Causal 3-sigma anomaly detection feeds directly into plain-English alert explanations.
  - **Engineering rigor:** Exact shared Data Contract, strict ground-truth separation, `SEED = 42` reproducibility, `42/42` passing Role C tests, and an offline on-premises platform design.
- **Closing Line:** *"Thank you! We are ready for your questions."*
- **Speaker:** Bhuvan (`5:35 – 6:00`)
