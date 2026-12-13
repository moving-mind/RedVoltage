"""Role C (Muskan) - Unit & integration tests for Task C4 (intel/explain.py).

Run with:
    ./venv/bin/python -m unittest intel/test_explain.py -v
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
from intel import explain  # noqa: E402


def _make_sample_c4_tables() -> dict:
    """Create minimal synthetic contract-compliant inputs for C4 unit tests."""
    conj_df = pd.DataFrame(
        [
            {
                "conj_id": "CONJ_HERO",
                "mode": "FUSED_LIDAR",
                "decision_t_sec": 3000.0,
                "obj_a": 0,
                "obj_b": 14,
                "tca_sec": 5400.0,
                "miss_km_est": 0.52,
                "rel_speed_kms": 11.4,
                "sigma_km": 0.18,
                "p_within_1km": 0.91,
                "probability_status": "AVAILABLE",
            },
            {
                "conj_id": "CONJ_WATCH",
                "mode": "FUSED_NO_LIDAR",
                "decision_t_sec": 2400.0,
                "obj_a": 1,
                "obj_b": 15,
                "tca_sec": 4500.0,
                "miss_km_est": 0.95,
                "rel_speed_kms": 9.8,
                "sigma_km": 0.42,
                "p_within_1km": 0.34,
                "probability_status": "AVAILABLE",
            },
            {
                "conj_id": "CONJ_DECOY",
                "mode": "FUSED_LIDAR",
                "decision_t_sec": 2100.0,
                "obj_a": 2,
                "obj_b": 16,
                "tca_sec": 3900.0,
                "miss_km_est": 3.10,
                "rel_speed_kms": 12.1,
                "sigma_km": 0.15,
                "p_within_1km": 0.02,
                "probability_status": "AVAILABLE",
            },
            {
                "conj_id": "CONJ_CLEAR",
                "mode": "CAT_ONLY",
                "decision_t_sec": 2000.0,
                "obj_a": 5,
                "obj_b": 9,
                "tca_sec": 5000.0,
                "miss_km_est": 6.40,
                "rel_speed_kms": 8.9,
                "sigma_km": 1.20,
                "p_within_1km": 0.00,
                "probability_status": "AVAILABLE",
            },
        ]
    )

    alerts_df = pd.DataFrame(
        [
            {
                "alert_id": 0,
                "conj_id": "CONJ_HERO",
                "method": "PROB_RULE",
                "status": "ESCALATE",
                "risk_score": 0.91,
                "first_flag_sec": 2940.0,
                "lead_time_min": 41.0,
            },
            {
                "alert_id": 1,
                "conj_id": "CONJ_WATCH",
                "method": "PROB_RULE",
                "status": "WATCH",
                "risk_score": 0.34,
                "first_flag_sec": np.nan,
                "lead_time_min": np.nan,
            },
            {
                "alert_id": 2,
                "conj_id": "CONJ_DECOY",
                "method": "PROB_RULE",
                "status": "DOWNGRADED",
                "risk_score": 0.02,
                "first_flag_sec": np.nan,
                "lead_time_min": np.nan,
            },
            {
                "alert_id": 3,
                "conj_id": "CONJ_CLEAR",
                "method": "PROB_RULE",
                "status": "CLEAR",
                "risk_score": 0.0,
                "first_flag_sec": np.nan,
                "lead_time_min": np.nan,
            },
        ]
    )

    tracks_df = pd.DataFrame(
        [
            # FUSED_LIDAR for hero pair (obj 0 & 14) at t=3000
            ("FUSED_LIDAR", 3000.0, 0, 6800.0, 0.0, 0.0, 0.0, 7.5, 0.0, 0.06, 10, "ROL"),
            ("FUSED_LIDAR", 3000.0, 14, 6800.5, 0.0, 0.0, 0.0, 7.5, 0.0, 0.07, 9, "RL"),
            # FUSED_NO_LIDAR for watch pair (obj 1 & 15) at t=2400
            ("FUSED_NO_LIDAR", 2400.0, 1, 6810.0, 0.0, 0.0, 0.0, 7.5, 0.0, 0.18, 6, "RO"),
            ("FUSED_NO_LIDAR", 2400.0, 15, 6810.9, 0.0, 0.0, 0.0, 7.5, 0.0, 0.19, 5, "R"),
            # FUSED_LIDAR for decoy pair (obj 2 & 16) at t=2100
            ("FUSED_LIDAR", 2100.0, 2, 6820.0, 0.0, 0.0, 0.0, 7.5, 0.0, 0.06, 8, "ROL"),
            ("FUSED_LIDAR", 2100.0, 16, 6823.1, 0.0, 0.0, 0.0, 7.5, 0.0, 0.08, 7, "RO"),
            # CAT_ONLY for clear pair
            ("CAT_ONLY", 2000.0, 5, 6830.0, 0.0, 0.0, 0.0, 7.5, 0.0, 1.1, 0, ""),
            ("CAT_ONLY", 2000.0, 9, 6836.4, 0.0, 0.0, 0.0, 7.5, 0.0, 1.1, 0, ""),
        ],
        columns=[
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

    anomalies_df = pd.DataFrame(
        [
            # Causal prior anomaly on obj 14 (t_detect=2500 <= decision_t=3000)
            (0, 14, 2500.0, 3.6, "MANOEUVRE", "RULE_3SIGMA"),
            # Future anomaly on obj 1 (t_detect=3500 > decision_t=2400) -> MUST NOT appear in alert 1!
            (1, 1, 3500.0, 4.1, "MANOEUVRE", "RULE_3SIGMA"),
        ],
        columns=["anomaly_id", "object_id", "t_detect_sec", "score", "kind", "method"],
    )

    schedule_df = pd.DataFrame(
        [
            # 2 detected hits on obj 0 & 14 before t=3000, 1 missed return, 1 future hit at t=3500
            (10, 2800.0, 0, 0.15, "CONJUNCTION_RISK"),
            (11, 2850.0, 14, 0.15, "CONJUNCTION_RISK"),
            (12, 2900.0, 0, 0.15, "CONJUNCTION_RISK"),
            (13, 3500.0, 14, 0.15, "CONJUNCTION_RISK"),
            # Scheduled slot on obj 1 (FUSED_NO_LIDAR alert MUST NOT report LiDAR returns!)
            (14, 2000.0, 1, 0.10, "CONJUNCTION_RISK"),
        ],
        columns=["slot_id", "t_sec", "object_id", "priority_score", "reason"],
    )

    lidar_cand_df = pd.DataFrame(
        [
            (10, 2800.0, 0, 6800.0, 0.0, 0.0, 0.001, 1),  # detected
            (11, 2850.0, 14, 6800.5, 0.0, 0.0, 0.001, 1),  # detected
            (12, 2900.0, 0, 6800.0, 0.0, 0.0, 0.001, 0),  # missed!
            (13, 3500.0, 14, 6800.5, 0.0, 0.0, 0.001, 1),  # future (> 3000)
            (14, 2000.0, 1, 6810.0, 0.0, 0.0, 0.001, 1),
        ],
        columns=["slot_id", "t_sec", "object_id", "x_km", "y_km", "z_km", "sigma_km", "detected"],
    )

    return {
        "conj": conj_df,
        "alerts": alerts_df,
        "tracks": tracks_df,
        "anomalies": anomalies_df,
        "schedule": schedule_df,
        "lidar": lidar_cand_df,
    }


class TestC4Explanations(unittest.TestCase):
    """Unit tests for plain-English alert explanations, causality, honesty, and validation."""

    def test_escalate_watch_downgraded_and_causality(self) -> None:
        d = _make_sample_c4_tables()
        expl = explain.generate_explanations(
            alerts_df=d["alerts"],
            conjunctions_df=d["conj"],
            tracks_df=d["tracks"],
            anomalies_df=d["anomalies"],
            schedule_df=d["schedule"],
            lidar_candidates_df=d["lidar"],
        )
        explain.run_sanity_checks(expl, d["alerts"], d["conj"])

        # CLEAR alert (alert_id=3) excluded by default; 0, 1, 2 included
        self.assertEqual(set(expl.keys()), {"0", "1", "2"})

        # Alert 0: ESCALATE, FUSED_LIDAR, 2 causal detected LiDAR returns (not 3 or 4), 1 prior anomaly
        e0 = expl["0"]
        f0 = e0["facts"]
        self.assertEqual(f0["conj_id"], "CONJ_HERO")
        self.assertEqual(f0["status"], "ESCALATE")
        self.assertEqual(f0["sensors_contributing"], ["radar", "optical", "LiDAR"])
        self.assertEqual(f0["n_obs_total"], 19)
        self.assertEqual(f0["lidar_scheduled_slots_pre_decision"], 3)
        self.assertEqual(f0["lidar_returns_pre_decision"], 2)
        self.assertEqual(len(f0["prior_anomalies"]), 1)
        self.assertEqual(f0["prior_anomalies"][0]["object_id"], 14)
        self.assertIn("0.52 km", e0["text"])
        self.assertIn("+/-0.18 km", e0["text"])
        self.assertIn("0.91", e0["text"])
        self.assertIn("2 detected LiDAR return(s)", e0["text"])
        self.assertIn("41.0 minutes", e0["text"])
        self.assertIn("object 14 (MANOEUVRE", e0["text"])

        # Alert 1: WATCH, FUSED_NO_LIDAR -> LiDAR counts MUST be None; future anomaly on obj 1 MUST NOT leak!
        e1 = expl["1"]
        f1 = e1["facts"]
        self.assertEqual(f1["status"], "WATCH")
        self.assertEqual(f1["sensors_contributing"], ["radar", "optical"])
        self.assertIsNone(f1["lidar_returns_pre_decision"])
        self.assertIsNone(f1["lidar_scheduled_slots_pre_decision"])
        self.assertEqual(f1["prior_anomalies"], [])
        self.assertIsNone(f1["lead_time_min"])
        self.assertIn("not applicable", e1["text"])

        # Alert 2: DOWNGRADED -> explains why legacy 5 km rule would alert vs low probability
        e2 = expl["2"]
        self.assertIn("Baseline 5.0 km rule would alert", e2["text"])
        self.assertIn("3.10 km", e2["text"])
        self.assertIn("0.02", e2["text"])

    def test_missing_optional_context_marked_unavailable_never_invented(self) -> None:
        d = _make_sample_c4_tables()
        # Pass ONLY required alerts + conjunctions (no tracks, anomalies, schedule, lidar, objects)
        expl = explain.generate_explanations(
            alerts_df=d["alerts"],
            conjunctions_df=d["conj"],
            tracks_df=None,
            anomalies_df=None,
            schedule_df=None,
            lidar_candidates_df=None,
            objects_df=None,
        )
        explain.run_sanity_checks(expl, d["alerts"], d["conj"])

        f0 = expl["0"]["facts"]
        self.assertFalse(f0["sensors_available"])
        self.assertIsNone(f0["sensors_contributing"])
        self.assertIsNone(f0["n_obs_total"])
        self.assertIsNone(f0["lidar_returns_pre_decision"])
        self.assertIsNone(f0["lidar_scheduled_slots_pre_decision"])
        self.assertFalse(f0["anomalies_checked"])
        self.assertIsNone(f0["prior_anomalies"])
        self.assertIn("track sensor data unavailable", expl["0"]["text"])
        self.assertIn("anomaly data unavailable", expl["0"]["text"])

        # If schedule.csv is given without lidar_candidates.parquet, return count stays None
        expl_sched_only = explain.generate_explanations(
            alerts_df=d["alerts"],
            conjunctions_df=d["conj"],
            tracks_df=d["tracks"],
            schedule_df=d["schedule"],
            lidar_candidates_df=None,
        )
        f0_s = expl_sched_only["0"]["facts"]
        self.assertEqual(f0_s["lidar_scheduled_slots_pre_decision"], 3)
        self.assertIsNone(f0_s["lidar_returns_pre_decision"])
        self.assertIn("detected return count unavailable", expl_sched_only["0"]["text"])

    def test_validation_and_error_handling(self) -> None:
        d = _make_sample_c4_tables()

        # Empty alerts
        with self.assertRaises(ValueError):
            explain.generate_explanations(pd.DataFrame(), d["conj"])

        # Missing required column in alerts
        with self.assertRaises(ValueError):
            explain.generate_explanations(d["alerts"].drop(columns=["risk_score"]), d["conj"])

        # Broken conj_id reference
        bad_ref = d["alerts"].copy()
        bad_ref.loc[0, "conj_id"] = "NON_EXISTENT_CONJ"
        with self.assertRaises(ValueError):
            explain.generate_explanations(bad_ref, d["conj"])

        # Blank / NaN mode in conjunctions
        bad_mode = d["conj"].copy()
        bad_mode.loc[0, "mode"] = np.nan
        with self.assertRaises(ValueError):
            explain.generate_explanations(d["alerts"], bad_mode)

        # Missing files
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                explain.run_c4_pipeline(input_dir=Path(tmp), output_dir=Path(tmp))


class TestC4EndToEndOnTempSample(unittest.TestCase):
    """End-to-end verification reading data/out/alerts.csv + data/sample/ -> data/out/explanations.json."""

    def test_c4_pipeline_on_repo_temp_sample(self) -> None:
        self.assertTrue(
            (config.SAMPLE_DIR / "alerts.csv").exists(),
            "Sample alerts.csv is required for the C4 sample end-to-end test.",
        )
        explanations, out_path, is_temp = explain.run_c4_pipeline(
            input_dir=config.SAMPLE_DIR,
            output_dir=config.OUT_DIR,
            alerts_path=config.SAMPLE_DIR / "alerts.csv",
        )
        self.assertTrue(is_temp)
        self.assertTrue(out_path.exists())
        self.assertEqual(
            out_path.resolve(), (config.OUT_DIR / "explanations.json").resolve()
        )

        # Strict JSON round-trip check
        reloaded = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(len(reloaded), len(explanations))
        self.assertGreater(len(reloaded), 0)

        # Verify all 3 explained statuses appear and are tagged as temporary sample data
        statuses_seen = {entry["facts"]["status"] for entry in reloaded.values()}
        self.assertEqual(statuses_seen, {"ESCALATE", "WATCH", "DOWNGRADED"})
        self.assertTrue(
            all(entry["facts"]["is_temp_sample_data"] is True for entry in reloaded.values())
        )

    def test_c4_deterministic_output(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            p1, p2 = Path(d1), Path(d2)
            explain.run_c4_pipeline(
                input_dir=config.SAMPLE_DIR,
                output_dir=p1,
                alerts_path=config.SAMPLE_DIR / "alerts.csv",
            )
            explain.run_c4_pipeline(
                input_dir=config.SAMPLE_DIR,
                output_dir=p2,
                alerts_path=config.SAMPLE_DIR / "alerts.csv",
            )
            self.assertEqual(
                (p1 / "explanations.json").read_bytes(),
                (p2 / "explanations.json").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
