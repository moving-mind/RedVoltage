"""Role C (Muskan) - Unit & integration tests for sample_data.py and Task C1 (alerts.py).

Run with:
    ./venv/bin/python -m unittest intel/test_alerts.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from intel import alerts, sample_data  # noqa: E402


class TestSampleDataContract(unittest.TestCase):
    """Verify temporary sample datasets match the exact Section 9 DATA CONTRACT."""

    def test_generate_sample_dataset_exact_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            written = sample_data.generate_temp_sample_dataset(tmp_dir)

            expected_files = {
                "objects.csv",
                "truth.parquet",
                "catalogue_pred.parquet",
                "observations.parquet",
                "lidar_candidates.parquet",
                "events.csv",
                "globe_feed.json",
                "space_env.csv",
                "tracks.parquet",
                "conjunctions.csv",
                "metrics_tracking.json",
                "README_TEMP_SAMPLE.md",
            }
            self.assertEqual(set(written.keys()), expected_files)
            for path in written.values():
                self.assertTrue(path.exists(), f"Missing generated file: {path}")

            # Verify exact Section 9 columns
            objects_df = pd.read_csv(tmp_dir / "objects.csv")
            self.assertEqual(
                list(objects_df.columns),
                [
                    "object_id",
                    "name",
                    "norad_id",
                    "group",
                    "constellation",
                    "is_synthetic",
                    "source",
                    "object_type",
                    "rcs_size",
                    "owner",
                ],
            )
            self.assertTrue((objects_df["source"] == sample_data.TEMP_SOURCE_LABEL).all())

            truth_cols = [
                "t_sec",
                "object_id",
                "x_km",
                "y_km",
                "z_km",
                "vx_kms",
                "vy_kms",
                "vz_kms",
            ]
            self.assertEqual(list(pd.read_parquet(tmp_dir / "truth.parquet").columns), truth_cols)
            self.assertEqual(
                list(pd.read_parquet(tmp_dir / "catalogue_pred.parquet").columns), truth_cols
            )
            self.assertEqual(
                list(pd.read_parquet(tmp_dir / "observations.parquet").columns),
                [
                    "obs_id",
                    "t_sec",
                    "sensor",
                    "x_km",
                    "y_km",
                    "z_km",
                    "sigma_km",
                    "is_clutter",
                    "true_object_id",
                ],
            )
            self.assertEqual(
                list(pd.read_parquet(tmp_dir / "lidar_candidates.parquet").columns),
                [
                    "slot_id",
                    "t_sec",
                    "object_id",
                    "x_km",
                    "y_km",
                    "z_km",
                    "sigma_km",
                    "detected",
                ],
            )
            self.assertEqual(
                list(pd.read_csv(tmp_dir / "events.csv").columns),
                alerts.EVENTS_REQUIRED_COLS,
            )
            self.assertEqual(
                list(pd.read_parquet(tmp_dir / "tracks.parquet").columns),
                [
                    "mode",
                    "t_sec",
                    "object_id",
                    "x_km",
                    "y_km",
                    "z_km",
                    "vx_kms",
                    "vy_kms",
                    "vz_kms",
                    "sigma_km",
                    "n_obs",
                    "sensors",
                ],
            )
            self.assertEqual(
                list(pd.read_csv(tmp_dir / "conjunctions.csv").columns),
                alerts.CONJUNCTIONS_REQUIRED_COLS,
            )

            # Verify temporary sample warning flag in metrics_tracking.json
            mt = json.loads((tmp_dir / "metrics_tracking.json").read_text(encoding="utf-8"))
            self.assertTrue(mt["is_temp_sample"])


class TestC1AlertsLogicAndErrors(unittest.TestCase):
    """Unit tests for Task C1 alert rules, lead time, scoring, and error handling."""

    def _tiny_conjunctions(self) -> pd.DataFrame:
        # Four synthetic rows covering ESCALATE, WATCH, DOWNGRADED, CLEAR + multi-epoch lead time
        return pd.DataFrame(
            [
                # Encounter A (pair 0-1, tca=3600): epoch 1 -> WATCH, epoch 2 -> ESCALATE, epoch 3 -> ESCALATE
                {
                    "conj_id": 10,
                    "mode": "FUSED_LIDAR",
                    "decision_t_sec": 1200.0,
                    "obj_a": 0,
                    "obj_b": 1,
                    "tca_sec": 3600.0,
                    "miss_km_est": 0.90,
                    "rel_speed_kms": 10.0,
                    "sigma_km": 0.35,
                    "p_within_1km": 0.35,  # WATCH
                    "probability_status": "AVAILABLE",
                },
                {
                    "conj_id": 11,
                    "mode": "FUSED_LIDAR",
                    "decision_t_sec": 1800.0,
                    "obj_a": 0,
                    "obj_b": 1,
                    "tca_sec": 3600.0,
                    "miss_km_est": 0.45,
                    "rel_speed_kms": 10.0,
                    "sigma_km": 0.15,
                    "p_within_1km": 0.92,  # ESCALATE -> first flag at 1800 -> lead_time=30 min
                    "probability_status": "AVAILABLE",
                },
                {
                    "conj_id": 12,
                    "mode": "FUSED_LIDAR",
                    "decision_t_sec": 3000.0,
                    "obj_a": 0,
                    "obj_b": 1,
                    "tca_sec": 3600.0,
                    "miss_km_est": 0.43,
                    "rel_speed_kms": 10.0,
                    "sigma_km": 0.08,
                    "p_within_1km": 0.99,  # ESCALATE -> shares first_flag_sec=1800
                    "probability_status": "AVAILABLE",
                },
                # Encounter B (decoy): miss < 5 km, low probability -> DOWNGRADED
                {
                    "conj_id": 13,
                    "mode": "FUSED_LIDAR",
                    "decision_t_sec": 2400.0,
                    "obj_a": 2,
                    "obj_b": 3,
                    "tca_sec": 4000.0,
                    "miss_km_est": 3.10,
                    "rel_speed_kms": 11.5,
                    "sigma_km": 0.15,
                    "p_within_1km": 0.01,
                    "probability_status": "AVAILABLE",
                },
                # Encounter C (safe): miss >= 5 km, low probability -> CLEAR
                {
                    "conj_id": 14,
                    "mode": "FUSED_LIDAR",
                    "decision_t_sec": 2400.0,
                    "obj_a": 4,
                    "obj_b": 5,
                    "tca_sec": 4500.0,
                    "miss_km_est": 6.50,
                    "rel_speed_kms": 9.2,
                    "sigma_km": 0.20,
                    "p_within_1km": 0.00,
                    "probability_status": "AVAILABLE",
                },
            ]
        )

    def test_status_assignment_and_lead_time(self) -> None:
        conj = self._tiny_conjunctions()
        out = alerts.generate_alerts(
            conj,
            baseline_rule_km=5.0,
            prob_escalate_threshold=0.50,
            prob_watch_threshold=0.20,
        )

        # Exact Data Contract columns
        self.assertEqual(list(out.columns), alerts.ALERTS_OUTPUT_COLS)
        alerts.run_sanity_checks(out, conj)

        prob = out[out["method"] == "PROB_RULE"].set_index("conj_id")
        base = out[out["method"] == "BASELINE_5KM"].set_index("conj_id")

        # PROB_RULE statuses
        self.assertEqual(prob.loc[10, "status"], "WATCH")
        self.assertTrue(pd.isna(prob.loc[10, "first_flag_sec"]))
        self.assertEqual(prob.loc[11, "status"], "ESCALATE")
        self.assertEqual(prob.loc[11, "first_flag_sec"], 1800.0)
        self.assertEqual(prob.loc[11, "lead_time_min"], 30.0)
        self.assertEqual(prob.loc[12, "status"], "ESCALATE")
        self.assertEqual(prob.loc[12, "first_flag_sec"], 1800.0)
        self.assertEqual(prob.loc[12, "lead_time_min"], 30.0)
        self.assertEqual(prob.loc[13, "status"], "DOWNGRADED")
        self.assertEqual(prob.loc[14, "status"], "CLEAR")

        # BASELINE_5KM statuses & earliest flag (at t=1200 -> 40 min lead)
        self.assertEqual(base.loc[10, "status"], "ESCALATE")
        self.assertEqual(base.loc[10, "first_flag_sec"], 1200.0)
        self.assertEqual(base.loc[10, "lead_time_min"], 40.0)
        self.assertEqual(base.loc[13, "status"], "ESCALATE")  # False alert on decoy
        self.assertEqual(base.loc[14, "status"], "CLEAR")

    def test_truth_scoring_with_reversed_object_order(self) -> None:
        conj = self._tiny_conjunctions()
        out = alerts.generate_alerts(conj)

        # Deliberately reverse (obj_a, obj_b) = (1, 0) in events.csv to test unordered matching
        events = pd.DataFrame(
            [
                {
                    "event_id": 0,
                    "type": "CONJUNCTION",
                    "obj_a": 1,
                    "obj_b": 0,
                    "t_sec": 3605.0,
                    "true_miss_km": 0.42,
                    "delta_v_ms": 0.0,
                },
                {
                    "event_id": 1,
                    "type": "DECOY",
                    "obj_a": 3,
                    "obj_b": 2,
                    "t_sec": 4000.0,
                    "true_miss_km": 3.10,
                    "delta_v_ms": 0.0,
                },
            ]
        )

        summary = alerts.evaluate_alerts(out, conj, events)
        stats_base = summary["by_mode"]["FUSED_LIDAR"]["BASELINE_5KM"]
        stats_prob = summary["by_mode"]["FUSED_LIDAR"]["PROB_RULE"]

        self.assertEqual(summary["hero_event_id"], 0)
        self.assertEqual(stats_base["false_alerts"], 1)
        self.assertEqual(stats_prob["false_alerts"], 0)
        self.assertEqual(stats_prob["true_alerts"], 1)
        self.assertEqual(stats_prob["missed_real_events"], 0)
        self.assertEqual(stats_prob["downgraded_encounters"], 1)
        # True t_sec is 3605.0 and earliest ESCALATE flag is 1800.0 -> (3605 - 1800) / 60 = 30.08
        self.assertEqual(stats_prob["hero_lead_time_min"], 30.08)

    def test_string_and_integer_ids_preserved(self) -> None:
        # 1. Integer IDs stay integers in alerts output and evaluation summary
        conj_int = self._tiny_conjunctions()
        out_int = alerts.generate_alerts(conj_int)
        self.assertTrue(pd.api.types.is_integer_dtype(out_int["conj_id"]))
        self.assertEqual(set(out_int["conj_id"].tolist()), {10, 11, 12, 13, 14})

        events_int = pd.DataFrame(
            [
                {
                    "event_id": 100,
                    "type": "CONJUNCTION",
                    "obj_a": 0,
                    "obj_b": 1,
                    "t_sec": 3600.0,
                    "true_miss_km": 0.42,
                    "delta_v_ms": 0.0,
                }
            ]
        )
        summary_int = alerts.evaluate_alerts(out_int, conj_int, events_int)
        self.assertEqual(summary_int["hero_event_id"], 100)
        self.assertIsInstance(summary_int["hero_event_id"], int)

        # 2. String IDs are accepted and preserved exactly without forcing to int
        conj_str = self._tiny_conjunctions().copy()
        str_conj_ids = ["CONJ_0010", "CONJ_0011", "CONJ_0012", "CONJ_0013", "CONJ_0014"]
        conj_str["conj_id"] = str_conj_ids
        out_str = alerts.generate_alerts(conj_str)
        alerts.run_sanity_checks(out_str, conj_str)
        self.assertEqual(set(out_str["conj_id"].tolist()), set(str_conj_ids))
        for cid in out_str["conj_id"].tolist():
            self.assertIsInstance(cid, str)

        events_str = pd.DataFrame(
            [
                {
                    "event_id": "EV_HERO_01",
                    "type": "CONJUNCTION",
                    "obj_a": 0,
                    "obj_b": 1,
                    "t_sec": 3600.0,
                    "true_miss_km": 0.42,
                    "delta_v_ms": 0.0,
                },
                {
                    "event_id": "EV_DECOY_02",
                    "type": "DECOY",
                    "obj_a": 2,
                    "obj_b": 3,
                    "t_sec": 4000.0,
                    "true_miss_km": 3.10,
                    "delta_v_ms": 0.0,
                },
            ]
        )
        summary_str = alerts.evaluate_alerts(out_str, conj_str, events_str)
        self.assertEqual(summary_str["hero_event_id"], "EV_HERO_01")
        self.assertIsInstance(summary_str["hero_event_id"], str)
        stats_prob = summary_str["by_mode"]["FUSED_LIDAR"]["PROB_RULE"]
        self.assertEqual(stats_prob["true_alerts"], 1)
        self.assertEqual(stats_prob["false_alerts"], 0)
        self.assertEqual(stats_prob["missed_real_events"], 0)
        self.assertEqual(stats_prob["hero_lead_time_min"], 30.0)

    def test_hero_lead_time_uses_true_t_sec_not_estimated_tca(self) -> None:
        conj = self._tiny_conjunctions().copy()
        # Estimated tca_sec for encounter A is 3600.0; PROB_RULE first escalates at 1800.0
        # BASELINE_5KM first escalates at 1200.0.
        out = alerts.generate_alerts(conj)

        # Alerts output MUST use estimated tca_sec (no ground-truth leakage)
        prob_out = out[out["method"] == "PROB_RULE"].set_index("conj_id")
        base_out = out[out["method"] == "BASELINE_5KM"].set_index("conj_id")
        self.assertEqual(prob_out.loc[11, "lead_time_min"], 30.0)  # (3600 - 1800) / 60
        self.assertEqual(base_out.loc[10, "lead_time_min"], 40.0)  # (3600 - 1200) / 60

        # Ground-truth events.csv has true t_sec = 3750.0 (150 s = 2.5 min later than estimated tca_sec)
        events = pd.DataFrame(
            [
                {
                    "event_id": "HERO_SHIFTED",
                    "type": "CONJUNCTION",
                    "obj_a": 0,
                    "obj_b": 1,
                    "t_sec": 3750.0,
                    "true_miss_km": 0.40,
                    "delta_v_ms": 0.0,
                }
            ]
        )

        summary = alerts.evaluate_alerts(out, conj, events)
        self.assertEqual(summary["hero_true_t_sec"], 3750.0)
        # Evaluated HERO lead time MUST use (true_event_t_sec - first_flag_sec) / 60.0
        self.assertEqual(
            summary["by_mode"]["FUSED_LIDAR"]["PROB_RULE"]["hero_lead_time_min"],
            32.5,  # (3750 - 1800) / 60
        )
        self.assertEqual(
            summary["by_mode"]["FUSED_LIDAR"]["BASELINE_5KM"]["hero_lead_time_min"],
            42.5,  # (3750 - 1200) / 60
        )

    def test_mode_validation_rejects_missing_and_blank(self) -> None:
        conj = self._tiny_conjunctions()

        # Missing NaN mode
        bad_nan_mode = conj.copy()
        bad_nan_mode.loc[0, "mode"] = np.nan
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_nan_mode)

        # None mode
        bad_none_mode = conj.copy()
        bad_none_mode.loc[1, "mode"] = None
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_none_mode)

        # Empty string mode
        bad_empty_mode = conj.copy()
        bad_empty_mode.loc[2, "mode"] = ""
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_empty_mode)

        # Whitespace-only mode
        bad_ws_mode = conj.copy()
        bad_ws_mode.loc[2, "mode"] = "   \t  "
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_ws_mode)

    def test_error_handling(self) -> None:
        conj = self._tiny_conjunctions()

        # Empty DataFrame
        with self.assertRaises(ValueError):
            alerts.generate_alerts(pd.DataFrame())

        # Missing required column
        with self.assertRaises(ValueError):
            alerts.generate_alerts(conj.drop(columns=["p_within_1km"]))

        # Invalid conj_id values (blank string, NaN, duplicate)
        bad_blank_id = conj.copy()
        bad_blank_id["conj_id"] = ["C1", "   ", "C3", "C4", "C5"]
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_blank_id)

        bad_nan_id = conj.copy()
        bad_nan_id["conj_id"] = ["C1", None, "C3", "C4", "C5"]
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_nan_id)

        bad_dup_id = conj.copy()
        bad_dup_id["conj_id"] = ["C1", "C1", "C3", "C4", "C5"]
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_dup_id)

        # Out-of-range probability
        bad_p = conj.copy()
        bad_p.loc[0, "p_within_1km"] = 1.2
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_p)

        # Non-positive sigma_km
        bad_s = conj.copy()
        bad_s.loc[0, "sigma_km"] = 0.0
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_s)

        # NaN in miss_km_est
        bad_nan = conj.copy()
        bad_nan.loc[0, "miss_km_est"] = np.nan
        with self.assertRaises(ValueError):
            alerts.generate_alerts(bad_nan)

        # Invalid thresholds (watch > escalate)
        with self.assertRaises(ValueError):
            alerts.generate_alerts(conj, prob_escalate_threshold=0.4, prob_watch_threshold=0.6)

        # Missing input file
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                alerts.run_c1_pipeline(input_dir=Path(tmp), output_dir=Path(tmp))


    def test_unavailable_probability_keeps_baseline_working(self) -> None:
        conj = self._tiny_conjunctions()
        conj["p_within_1km"] = np.nan
        conj["probability_status"] = "UNAVAILABLE"

        out = alerts.generate_alerts(conj)
        alerts.run_sanity_checks(out, conj)

        prob = out[out["method"] == "PROB_RULE"]
        baseline = out[out["method"] == "BASELINE_5KM"]

        self.assertTrue(prob["status"].eq("UNAVAILABLE").all())
        self.assertTrue(prob["risk_score"].isna().all())
        self.assertTrue(baseline["risk_score"].notna().all())
        self.assertEqual(baseline.loc[baseline["conj_id"] == 10, "status"].iloc[0], "ESCALATE")


class TestEndToEndOnTempSample(unittest.TestCase):
    """End-to-end verification using data/sample/ and writing data/out/alerts.csv."""

    def test_c1_pipeline_on_repo_temp_sample(self) -> None:
        self.assertTrue(
            (config.SAMPLE_DIR / "conjunctions.csv").exists(),
            "Run `python -m intel.sample_data` before running end-to-end test.",
        )
        alerts_df, eval_summary, out_path, is_temp = alerts.run_c1_pipeline(
            input_dir=config.SAMPLE_DIR,
            output_dir=config.OUT_DIR,
        )
        self.assertTrue(is_temp)
        self.assertTrue(out_path.exists())
        self.assertEqual(out_path.resolve(), (config.OUT_DIR / "alerts.csv").resolve())

        # Verify written CSV round-trip
        reloaded = pd.read_csv(out_path)
        self.assertEqual(list(reloaded.columns), alerts.ALERTS_OUTPUT_COLS)
        self.assertEqual(len(reloaded), len(alerts_df))

        # On FUSED_LIDAR temp sample data, PROB_RULE must beat BASELINE_5KM on false alerts
        self.assertIsNotNone(eval_summary)
        fl_base = eval_summary["by_mode"]["FUSED_LIDAR"]["BASELINE_5KM"]
        fl_prob = eval_summary["by_mode"]["FUSED_LIDAR"]["PROB_RULE"]
        self.assertGreater(fl_base["false_alerts"], fl_prob["false_alerts"])
        self.assertEqual(fl_prob["missed_real_events"], 0)
        self.assertIsNotNone(fl_prob["hero_lead_time_min"])
        self.assertGreater(fl_prob["hero_lead_time_min"], 0.0)

    def test_reproducibility_seed_42(self) -> None:
        self.assertEqual(config.SEED, 42)
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            p1, p2 = Path(d1), Path(d2)
            sample_data.generate_temp_sample_dataset(p1)
            sample_data.generate_temp_sample_dataset(p2)
            alerts.run_c1_pipeline(input_dir=p1, output_dir=p1 / "out")
            alerts.run_c1_pipeline(input_dir=p2, output_dir=p2 / "out")

            for rel in [
                "objects.csv",
                "events.csv",
                "conjunctions.csv",
                "metrics_tracking.json",
                "out/alerts.csv",
            ]:
                self.assertEqual(
                    (p1 / rel).read_bytes(),
                    (p2 / rel).read_bytes(),
                    f"Non-deterministic output detected in {rel}",
                )


if __name__ == "__main__":
    unittest.main()
