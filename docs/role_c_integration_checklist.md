# Role C — Final Integration & Handoff Checklist

**Role Owner:** Muskan — Role C (Intelligence, Scheduling & Evaluation)  
**Repository:** `/home/antigravity/redvoltage-sda`  
**Current Overall Status:** **`PENDING TEAM INTEGRATION`**  
*(All Role C code, tests, outputs, plots, and documentation are implemented and verified on `TEMPORARY_SAMPLE_DATA_DEV_ONLY`; real-data integration awaits Role A `sim/`, Role B `fusion/`, and Role D `api/`/`dashboard/` delivery.)*

---

## 1. Role C Modules Verification (`intel/`)

All 7 Role C modules are implemented, import cleanly, follow the Section 9 Data Contract, and pass **42/42** automated tests (`intel/test_*.py`):

| Module | Task | Purpose | Status | Test Suite |
|---|---|---|---|---|
| `intel/sample_data.py` | Dev Fixture | Generates clearly labelled temporary mock data (`20` objects, `2 h`, `SEED = 42`, `TEMP_SAMPLE_DEV_ONLY`) in `data/sample/`. | Verified | `intel/test_alerts.py` |
| `intel/alerts.py` | C1 | `BASELINE_5KM` and `PROB_RULE` collision alerts (`ESCALATE`, `WATCH`, `DOWNGRADED`, `CLEAR`), encounter lead time, truth scoring vs `events.csv`. | Verified | `intel/test_alerts.py` (`9` tests) |
| `intel/anomaly.py` | C2 | Causal 3-sigma + 5-consecutive-step growing-gap manoeuvre detector (`RULE_3SIGMA`) + optional `--include-iforest`. | Verified | `intel/test_anomaly.py` (`9` tests) |
| `intel/scheduler.py` | C3 | Cost-aware greedy LiDAR scheduler (`max_p × sigma_km`, 1 target / 10 s slot, pre-LiDAR mode guard) vs `RANDOM` & `ROUND_ROBIN`. | Verified | `intel/test_scheduler.py` (`8` tests) |
| `intel/explain.py` | C4 | Factual plain-English explanations (`{alert_id: {"text", "facts"}}`) for all `ESCALATE`/`WATCH`/`DOWNGRADED` alerts; never invents missing values. | Verified | `intel/test_explain.py` (`5` tests) |
| `intel/triage.py` | C5 | Observable-only features, 70/30 event-level split (`0` overlap), `LogisticRegression` vs `GradientBoosting` vs rules, idempotent `LEARNED` merge. | Verified | `intel/test_triage.py` (`7` tests) |
| `intel/evaluate.py` | C6 | Aggregates all C1–C5 & tracking metrics into strict `data/out/metrics.json` and generates 5 dark-theme PNG plots in `docs/plots/`. | Verified | `intel/test_evaluate.py` (`4` tests) |

---

## 2. Role C Outputs & Documentation Verification

### Section 9 Contract Outputs (`data/out/`) — *Currently Verified on `TEMPORARY_SAMPLE_DATA_DEV_ONLY`*

| Output File | Exact Schema / Format | Current Verified State | Ground-Truth Leakage Check |
|---|---|---|---|
| `data/out/alerts.csv` | `alert_id, conj_id, method, status, risk_score, first_flag_sec, lead_time_min` | `756` rows (`252` `BASELINE_5KM` + `252` `PROB_RULE` + `252` `LEARNED`), unique `alert_id` | PASS — generated strictly from `conjunctions.csv` (+ `tracks.parquet` for C5) |
| `data/out/anomalies.csv` | `anomaly_id, object_id, t_detect_sec, score, kind, method` | `3` rows (`RULE_3SIGMA`, objects `4, 6, 7`) | PASS — generated strictly from `tracks.parquet` & `catalogue_pred.parquet` |
| `data/out/schedule.csv` | `slot_id, t_sec, object_id, priority_score, reason` | `720` unique 10-second slots (`1` object/slot) | PASS — uses pre-LiDAR modes only (`FUSED_LIDAR` disallowed) |
| `data/out/explanations.json` | `{alert_id: {"text": "...", "facts": {...}}}` | `645` explained alerts (`330 ESCALATE`, `17 WATCH`, `298 DOWNGRADED`), strict JSON | PASS — `0` references to `true_miss_km`, `events.csv`, or `truth.parquet` |
| `data/out/metrics.json` | 11 top-level keys documented in `docs/metrics_keys.md` | Strict JSON (`allow_nan=False`), `is_temp_sample_data: true`, `unavailable_sections: []` | PASS — ground truth used exclusively for post-hoc evaluation |

### Additional Role C Artifacts & Documentation

- C5 artifacts: `data/out/triage_model.joblib`, `data/out/triage_evaluation.json` (verified `event_overlap_count == 0`).
- C6 dark-theme plots (`docs/plots/`):
  - `docs/plots/01_rms_error_comparison.png`
  - `docs/plots/02_false_alerts_comparison.png`
  - `docs/plots/03_anomaly_detection_performance.png`
  - `docs/plots/04_scheduler_comparison.png`
  - `docs/plots/05_hero_lead_time_comparison.png`
- Role C documentation (all intact and verified):
  - `docs/data_contract.md`
  - `docs/metrics_keys.md`
  - `docs/predictive_intelligence_report.md` (C7, audited)
  - `docs/demo_script.md` (C8, 6-minute 4-speaker script + Q&A)
  - `docs/slides_outline.md` (C8, 10-slide deck outline + roadmap)
  - `docs/notes_muskan.md` (session progress log)

---

## 3. Exact Upstream Input Dependencies (Role A & Role B -> `data/out/`)

Role C modules automatically read from `data/out/` once Role A and Role B files are placed there (and only fall back to `data/sample/` with a loud warning when `data/out/` inputs are absent).

**Current status in `data/out/`:** **`0 / 11`** Role A/B files present (`11 / 11` pending Role A & Role B delivery).

### Required from Role A (`sim/` -> `data/out/`)

| File | Required Columns / Format | Consumed By | Used For |
|---|---|---|---|
| `catalogue_pred.parquet` | `t_sec, object_id, x_km, y_km, z_km, vx_kms, vy_kms, vz_kms` | C2 (`anomaly.py`) | Fused-vs-catalogue gap calculation |
| `lidar_candidates.parquet` | `slot_id, t_sec, object_id, x_km, y_km, z_km, sigma_km, detected` (`0`/`1`) | C3 (`scheduler.py`), C4 (`explain.py`), C6 (`evaluate.py`) | Visible 10-second LiDAR candidates & causal detected return counts |
| `events.csv` | `event_id` (int or str), `type` (`CONJUNCTION\|DECOY\|MANOEUVRE`), `obj_a`, `obj_b` (`-1` for manoeuvre), `t_sec`, `true_miss_km`, `delta_v_ms` | C1, C2, C3, C5, C6 (**scoring & C5 labels ONLY**) | Ground-truth scoring & event-level supervised labels |
| `truth.parquet` | `t_sec, object_id, x_km, y_km, z_km, vx_kms, vy_kms, vz_kms` | C3, C6 (**scoring ONLY**) | Counterfactual scheduler RMS evaluation & fallback tracking RMS |
| `objects.csv` *(optional for C4)* | `object_id, name, norad_id, group, constellation, is_synthetic, source, object_type, rcs_size, owner` | C4 (`explain.py`), C7 report | Human-readable object names alongside `object_id` |

*(Role A also produces `observations.parquet`, `globe_feed.json`, and `space_env.csv` for Roles B & D.)*

### Required from Role B (`fusion/` -> `data/out/`)

| File | Required Columns / Format | Consumed By | Used For |
|---|---|---|---|
| `tracks.parquet` | `mode` (`CAT_ONLY\|FUSED_NO_LIDAR\|FUSED_LIDAR`), `t_sec, object_id, x_km, y_km, z_km, vx_kms, vy_kms, vz_kms, sigma_km, n_obs, sensors` | C2, C3, C4, C5, C6 | Anomaly gap, pre-LiDAR uncertainty, sensor explanations, ML `n_obs`/sensors, fallback RMS |
| `conjunctions.csv` | `conj_id` (int or str), `mode`, `decision_t_sec`, `obj_a`, `obj_b`, `tca_sec`, `miss_km_est`, `rel_speed_kms`, `sigma_km`, `p_within_1km` | C1, C3, C4, C5, C6 | Alerting, scheduling risk priority, explanations, ML triage, evaluation |
| `metrics_tracking.json` *(optional — C6 falls back to `tracks + truth` if absent)* | `rms_position_error_km_overall`, `rms_position_error_km_lidar_objects`, `association_accuracy`, `counts` | C6 (`evaluate.py`) | Official Role B tracking RMS & association accuracy in `metrics.json` |

### Integration Contract Checks for Role A & Role B
- `object_id` must be consistent integer `0..N-1` across all files; reference frame `TEME` (`km`, `km/s`); `t_sec` seconds since `config.START_UTC` (`2026-12-12T00:00:00Z`).
- `conj_id` and `event_id` may be either integers or non-empty unique strings (Role C preserves original IDs without forcing integer conversion).
- `mode` must never be blank or `NaN`; `sigma_km` must be strictly `> 0`; `p_within_1km` must be in `[0.0, 1.0]`.
- For Task C5 (`triage.py`), `events.csv` must include at least `2` REAL (`true_miss_km < 1.0 km`) and `2` non-REAL (`>= 1.0 km`) pairwise events matching `conjunctions.csv` within `300 s` (and all real `< 1.0 km` close approaches should be listed in `events.csv`).

---

## 4. Step-by-Step Integration Sequence (When Real Role A & Role B Files Arrive)

Because LiDAR scheduling (`C3`) feeds into Role B's `FUSED_LIDAR` pass, run the integrated pipeline in this exact two-stage order:

1. **Stage 1 — Role A Simulation (`sim/`):**
   - Generate real catalogue-driven `objects.csv`, `truth.parquet`, `catalogue_pred.parquet`, `observations.parquet`, `lidar_candidates.parquet`, `events.csv`, `globe_feed.json`, and `space_env.csv` into `data/out/`.
2. **Stage 2 — Role B Pre-LiDAR Pass (`fusion/`):**
   - Run `associate.py`, `fuse.py`, and `conjunctions.py` to generate initial `CAT_ONLY` and `FUSED_NO_LIDAR` tracks and conjunctions in `data/out/`.
3. **Stage 3 — Role C LiDAR Scheduling (`C3`):**
   - Run `python -m intel.scheduler --input-dir data/out --output-dir data/out` to produce `data/out/schedule.csv` (using pre-LiDAR modes only — zero circular leakage).
4. **Stage 4 — Role B Final `FUSED_LIDAR` Pass (`fusion/`):**
   - Re-run Role B ingesting `data/out/schedule.csv` so `data/out/tracks.parquet`, `data/out/conjunctions.csv`, and `data/out/metrics_tracking.json` include all 3 modes (`CAT_ONLY`, `FUSED_NO_LIDAR`, `FUSED_LIDAR`).
5. **Stage 5 — Role C Full Intelligence & Evaluation Pass (`C1 -> C2 -> C5 -> C4 -> C6`):**
   - Run `C1` (`intel.alerts`), `C2` (`intel.anomaly`), `C5` (`intel.triage`), `C4` (`intel.explain`), and `C6` (`intel.evaluate`) explicitly against `--input-dir data/out --output-dir data/out`.
   - Confirm in `data/out/metrics.json` that:
     - `metadata.is_temp_sample_data` is **`false`**
     - `metadata.data_provenance` is **`"PIPELINE_SIMULATED_SENSORS_CATALOGUE_DRIVEN"`**
     - `metadata.unavailable_sections` is **`[]`**
     - All 5 plots in `docs/plots/` regenerated cleanly WITHOUT the amber temporary-sample footer.
6. **Stage 6 — Refresh C7 Report & C8 Slides + Role D Dashboard Verification:**
   - Update Table 1 and Section 3 in `docs/predictive_intelligence_report.md` and Slides 5–8 in `docs/slides_outline.md` strictly from the frozen final `data/out/metrics.json` and `data/out/conjunctions.csv` (keeping the explicit `decision_t_sec < tca_sec` pre-TCA filter).
   - Hand off `data/out/` and `docs/metrics_keys.md` to Role D (`api/main.py` & `dashboard/`).

---

## 5. Exact Commands to Run Role C Modules & Tests

From `/home/antigravity/redvoltage-sda` (on Windows, replace `./venv/bin/python` with `venv\Scripts\python`):

### A. Run Role C on Temporary Sample Data (Current Dev Mode)
```bash
# Regenerate clearly labelled temporary sample data (optional)
./venv/bin/python -m intel.sample_data

# Full Role C pipeline (auto-falls back to data/sample/ with banner when data/out/ lacks A/B inputs)
./venv/bin/python -m intel.alerts --show-sweep
./venv/bin/python -m intel.anomaly
./venv/bin/python -m intel.scheduler
./venv/bin/python -m intel.triage
./venv/bin/python -m intel.explain
./venv/bin/python -m intel.evaluate
```

### B. Run Role C on Real Team Data (Once Role A & B Populate `data/out/`)
```bash
# After Role B pre-LiDAR pass (CAT_ONLY + FUSED_NO_LIDAR in data/out/)
./venv/bin/python -m intel.scheduler --input-dir data/out --output-dir data/out

# After Role B FUSED_LIDAR pass completes using data/out/schedule.csv
./venv/bin/python -m intel.alerts --input-dir data/out --output-dir data/out --show-sweep
./venv/bin/python -m intel.anomaly --input-dir data/out --output-dir data/out
./venv/bin/python -m intel.triage --input-dir data/out --output-dir data/out
./venv/bin/python -m intel.explain --input-dir data/out --output-dir data/out
./venv/bin/python -m intel.evaluate --input-dir data/out --output-dir data/out --plots-dir docs/plots
```

### C. Run Complete Role C Verification Test Suite (42 Tests)
```bash
./venv/bin/python -m unittest \
  intel/test_alerts.py \
  intel/test_anomaly.py \
  intel/test_scheduler.py \
  intel/test_explain.py \
  intel/test_triage.py \
  intel/test_evaluate.py -v
```
*(Note: `test_alerts.py` overwrites `data/out/alerts.csv` with C1-only rows during its end-to-end test; after running the full `unittest` suite, re-run `intel.triage`, `intel.explain`, and `intel.evaluate` if you want `data/out/` to retain all 3 alert methods.)*

---

## 6. Final Audit Sign-Off

- [x] **All 7 Role C modules verified** (`alerts.py`, `anomaly.py`, `scheduler.py`, `triage.py`, `explain.py`, `evaluate.py`, `sample_data.py`).
- [x] **All 5 Data Contract Role C outputs verified** (`alerts.csv`, `anomalies.csv`, `schedule.csv`, `explanations.json`, `metrics.json`) + `triage_model.joblib`, `triage_evaluation.json`, and `5/5` PNG plots.
- [x] **Zero ground-truth leakage during prediction** (`events.csv` and `truth.parquet` used solely for evaluation & C5 event-split training labels; `event_overlap_count == 0`; `0` truth fields in `explanations.json` or ML features).
- [x] **Temporary sample data clearly labelled** across `data/sample/README_TEMP_SAMPLE.md`, `objects.csv`, `metrics_tracking.json`, `explanations.json`, `triage_evaluation.json`, `metrics.json`, all 5 plots, C7 report, and C8 demo/slides.
- [x] **Non-destructive end-to-end regeneration verified** (all outputs, `metrics.json`, and 5 PNG plots regenerate cleanly from scratch).
- [x] **Existing C1–C8 outputs and Role A/B/D files untouched**.
- [ ] **Real Role A/B/D team integration** — **PENDING** delivery of `sim/`, `fusion/`, `api/`, `dashboard/`, and real `data/out/` files.
