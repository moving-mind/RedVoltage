"""Role C (Muskan) - Unit & integration tests for Task C6 (intel/evaluate.py).

Run with:
    ./venv/bin/python -m unittest intel/test_evaluate.py -v
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from intel import alerts, anomaly, evaluate, explain, scheduler, triage  # noqa: E402

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class TestC6Evaluation(unittest.TestCase):
    """Unit & integration tests for metrics.json generation, missing data, plots, and reproducibility."""

    def _run_full_role_c_in_temp(self, work_dir: Path) -> Path:
        """Populate a clean temporary out_dir with C1-C5 outputs from data/sample/."""
        alerts.run_c1_pipeline(input_dir=config.SAMPLE_DIR, output_dir=work_dir)
        anomaly.run_c2_pipeline(input_dir=config.SAMPLE_DIR, output_dir=work_dir)
        scheduler.run_c3_pipeline(input_dir=config.SAMPLE_DIR, output_dir=work_dir)
        triage.run_c5_pipeline(input_dir=config.SAMPLE_DIR, output_dir=work_dir)
        explain.run_c4_pipeline(input_dir=config.SAMPLE_DIR, output_dir=work_dir)
        return work_dir

    def test_missing_inputs_report_unavailable_never_fabricated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "empty_in"
            out_dir = tmp_path / "empty_out"
            plots_dir = tmp_path / "plots"
            in_dir.mkdir()
            out_dir.mkdir()

            metrics, metrics_path, is_temp = evaluate.run_c6_pipeline(
                input_dir=in_dir,
                output_dir=out_dir,
                plots_dir=plots_dir,
            )
            self.assertFalse(is_temp)
            self.assertTrue(metrics_path.exists())

            # Every section must honestly report unavailable with null fields (never fabricated!)
            for sec in ("tracking", "alerts", "anomalies", "scheduler", "explanations", "triage", "hero_event"):
                self.assertFalse(metrics[sec]["available"], f"Section '{sec}' should be unavailable.")
                self.assertIsNotNone(metrics[sec]["unavailable_reason"])
                self.assertIn(sec, metrics["metadata"]["unavailable_sections"])

            # No plots should be fabricated when inputs are missing
            for p_val in metrics["plots"].values():
                self.assertIsNone(p_val)

            # Strict JSON validity check
            reloaded = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(reloaded["schema_version"], evaluate.SCHEMA_VERSION)

    def test_tracking_rms_fallback_from_tracks_and_truth(self) -> None:
        # Copy tracks.parquet and truth.parquet WITHOUT metrics_tracking.json -> computes RMS directly
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src"
            out = tmp_path / "out"
            src.mkdir()
            out.mkdir()
            shutil.copy(config.SAMPLE_DIR / "tracks.parquet", src / "tracks.parquet")
            shutil.copy(config.SAMPLE_DIR / "truth.parquet", src / "truth.parquet")

            metrics = evaluate.build_metrics_report(
                input_dir=src, output_dir=out, plots_dir=None, is_temp_sample=True
            )
            self.assertTrue(metrics["tracking"]["available"])
            self.assertEqual(metrics["tracking"]["rms_source"], "computed_from_tracks_and_truth")
            overall = metrics["tracking"]["rms_position_error_km_overall"]
            self.assertGreater(overall["CAT_ONLY"], overall["FUSED_NO_LIDAR"])
            self.assertGreater(overall["FUSED_NO_LIDAR"], overall["FUSED_LIDAR"])
            # association_accuracy was not provided -> must stay null (never invented)
            self.assertIsNone(metrics["tracking"]["association_accuracy"])

    def test_ground_truth_separation_and_metric_calculations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = self._run_full_role_c_in_temp(tmp_path / "out")
            plots_dir = tmp_path / "plots"

            alerts_before = (out_dir / "alerts.csv").read_bytes()
            anomalies_before = (out_dir / "anomalies.csv").read_bytes()
            schedule_before = (out_dir / "schedule.csv").read_bytes()

            metrics, metrics_path, is_temp = evaluate.run_c6_pipeline(
                input_dir=config.SAMPLE_DIR,
                output_dir=out_dir,
                plots_dir=plots_dir,
            )
            self.assertTrue(is_temp)
            self.assertTrue(metrics["metadata"]["is_temp_sample_data"])
            self.assertEqual(
                metrics["metadata"]["data_provenance"], "TEMPORARY_SAMPLE_DATA_DEV_ONLY"
            )

            # Evaluation MUST NOT alter prediction artifacts (ground truth only used for scoring)
            self.assertEqual((out_dir / "alerts.csv").read_bytes(), alerts_before)
            self.assertEqual((out_dir / "anomalies.csv").read_bytes(), anomalies_before)
            self.assertEqual((out_dir / "schedule.csv").read_bytes(), schedule_before)

            # Verify exact C1 precision/recall arithmetic on FUSED_LIDAR
            fl_prob = metrics["alerts"]["by_mode"]["FUSED_LIDAR"]["PROB_RULE"]
            fl_base = metrics["alerts"]["by_mode"]["FUSED_LIDAR"]["BASELINE_5KM"]
            expected_base_prec = round(
                fl_base["true_alerts"] / (fl_base["true_alerts"] + fl_base["false_alerts"]), 4
            )
            self.assertEqual(fl_base["precision"], expected_base_prec)
            self.assertEqual(fl_prob["precision"], 1.0)
            self.assertEqual(fl_prob["recall"], 1.0)
            self.assertEqual(fl_prob["false_alerts"], 0)
            self.assertEqual(fl_prob["missed_real_events"], 0)

            # Verify C2 anomaly metrics
            an_rule = metrics["anomalies"]["by_method"]["RULE_3SIGMA"]
            self.assertEqual(an_rule["n_true_manoeuvres"], 3)
            self.assertEqual(an_rule["detection_rate"], 1.0)
            self.assertEqual(an_rule["false_positives"], 0)

            # Verify C3 scheduler gain calculation
            g_ret = metrics["scheduler"]["strategies"]["GREEDY_PRIORITY"]["high_risk_lidar_returns"]
            r_ret = metrics["scheduler"]["strategies"]["RANDOM"]["high_risk_lidar_returns"]
            rr_ret = metrics["scheduler"]["strategies"]["ROUND_ROBIN"]["high_risk_lidar_returns"]
            self.assertEqual(metrics["scheduler"]["greedy_vs_random_return_gain"], g_ret - r_ret)
            self.assertEqual(metrics["scheduler"]["greedy_vs_round_robin_return_gain"], g_ret - rr_ret)

            # Verify C5 triage metrics included all 4 required methods
            self.assertEqual(
                set(metrics["triage"]["test_comparison_row_level"].keys()),
                {"LogisticRegression", "GradientBoosting", "PROB_RULE", "BASELINE_5KM"},
            )
            self.assertEqual(metrics["triage"]["recommended_default_method"], "PROB_RULE")

            # Verify all 5 plots were generated as valid PNGs
            expected_plot_keys = {
                "rms_error_comparison",
                "false_alerts_comparison",
                "anomaly_detection_performance",
                "scheduler_comparison",
                "hero_lead_time_comparison",
            }
            self.assertEqual(set(metrics["plots"].keys()), expected_plot_keys)
            for key, p_str in metrics["plots"].items():
                self.assertIsNotNone(p_str, f"Plot '{key}' was not generated.")
                p = Path(p_str)
                self.assertTrue(p.exists(), f"Missing plot file: {p}")
                self.assertTrue(p.read_bytes().startswith(PNG_SIGNATURE), f"Invalid PNG header: {p}")

            # Strict JSON serialization check
            raw_text = metrics_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            json.dumps(parsed, allow_nan=False)

    def test_c6_reproducibility_seed_42(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            p1, p2 = Path(d1), Path(d2)
            out1 = self._run_full_role_c_in_temp(p1 / "out")
            out2 = self._run_full_role_c_in_temp(p2 / "out")

            m1, _, _ = evaluate.run_c6_pipeline(
                input_dir=config.SAMPLE_DIR, output_dir=out1, plots_dir=None, seed=config.SEED
            )
            m2, _, _ = evaluate.run_c6_pipeline(
                input_dir=config.SAMPLE_DIR, output_dir=out2, plots_dir=None, seed=config.SEED
            )
            # Strip temp directory paths from source_files_used before exact equality comparison
            m1["metadata"]["source_files_used"] = {}
            m2["metadata"]["source_files_used"] = {}
            self.assertEqual(m1, m2)


if __name__ == "__main__":
    unittest.main()
