"""Role C (Muskan) - Unit & integration tests for Task C2 (intel/anomaly.py).

Run with:
    ./venv/bin/python -m unittest intel/test_anomaly.py -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from intel import anomaly  # noqa: E402


def _make_synthetic_pair(
    object_gaps: Dict[int, List[float]],
    step_s: float = 30.0,
    fused_sigma_km: float = 0.10,
    cat_sigma_km: float = 1.00,
    include_cat_only: bool = True,
    fused_mode: str = "FUSED_LIDAR",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Helper to build minimal contract-compliant tracks & catalogue DataFrames."""
    track_rows = []
    cat_rows = []

    for oid, gaps in object_gaps.items():
        for i, gap_km in enumerate(gaps):
            t_sec = float(i * step_s)
            base_x = 6800.0 + 0.1 * i
            # Catalogue sits at (base_x, 0, 0)
            cat_rows.append((t_sec, oid, base_x, 0.0, 0.0, 0.0, 7.5, 0.0))
            if include_cat_only:
                track_rows.append(
                    (
                        "CAT_ONLY",
                        t_sec,
                        oid,
                        base_x,
                        0.0,
                        0.0,
                        0.0,
                        7.5,
                        0.0,
                        cat_sigma_km,
                        0,
                        "",
                    )
                )
            # Fused track displaced along x by `gap_km`
            track_rows.append(
                (
                    fused_mode,
                    t_sec,
                    oid,
                    base_x + float(gap_km),
                    0.0,
                    0.0,
                    0.0,
                    7.5,
                    0.0,
                    fused_sigma_km,
                    8,
                    "ROL" if fused_mode == "FUSED_LIDAR" else "RO",
                )
            )

    tracks_df = pd.DataFrame(track_rows, columns=anomaly.TRACKS_REQUIRED_COLS)
    cat_df = pd.DataFrame(cat_rows, columns=anomaly.CATALOGUE_REQUIRED_COLS)
    return tracks_df, cat_df


class TestC2AnomalyDetection(unittest.TestCase):
    """Unit tests covering normal motion, manoeuvres, edge cases, and validation."""

    def test_normal_movement_produces_zero_anomalies(self) -> None:
        # Normal objects stay near ~1.0-1.2 sigma (well below 3 sigma)
        tracks, cat = _make_synthetic_pair(
            {
                0: [1.0, 1.05, 1.02, 1.08, 1.10, 1.12, 1.15, 1.14, 1.18, 1.20],
                1: [0.9, 0.92, 0.95, 0.97, 0.96, 1.00, 1.03, 1.05, 1.08, 1.10],
            }
        )
        out = anomaly.detect_anomalies_rule(
            tracks, cat, sigma_threshold=3.0, consecutive_steps=4
        )
        self.assertEqual(list(out.columns), anomaly.ANOMALIES_OUTPUT_COLS)
        self.assertTrue(out.empty)
        anomaly.run_sanity_checks(out, tracks)

    def test_anomalous_growing_manoeuvre_detected_causally(self) -> None:
        # sigma_ref = sqrt(0.1^2 + 1.0^2) = 1.004988 km -> 3 sigma = 3.01496 km
        # Indices 0..3 normal; indices 4..9 grow steadily above 3.015 km:
        # With consecutive_steps=4, trigger MUST occur at index 7 (t_sec = 7 * 30 = 210.0)
        gaps_manoeuvre = [1.0, 1.1, 1.2, 1.5, 3.2, 3.8, 4.5, 5.2, 6.0, 6.8]
        gaps_normal = [1.0, 1.02, 1.05, 1.08, 1.10, 1.12, 1.14, 1.16, 1.18, 1.20]
        tracks, cat = _make_synthetic_pair({0: gaps_normal, 1: gaps_manoeuvre})

        out = anomaly.detect_anomalies_rule(
            tracks, cat, sigma_threshold=3.0, consecutive_steps=4
        )
        anomaly.run_sanity_checks(out, tracks, sigma_threshold=3.0)

        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertEqual(int(row["object_id"]), 1)
        self.assertEqual(float(row["t_detect_sec"]), 210.0)
        self.assertGreaterEqual(float(row["score"]), 3.0)
        self.assertEqual(row["kind"], "MANOEUVRE")
        self.assertEqual(row["method"], "RULE_3SIGMA")

    def test_edge_case_transient_spike_not_flagged(self) -> None:
        # Only 3 consecutive steps above 3 sigma when consecutive_steps=5 -> MUST NOT trigger
        gaps_spike = [1.0, 1.1, 3.5, 4.2, 4.8, 1.1, 1.0, 1.05, 1.1, 1.12]
        tracks, cat = _make_synthetic_pair({0: gaps_spike})
        out = anomaly.detect_anomalies_rule(
            tracks, cat, sigma_threshold=3.0, consecutive_steps=5
        )
        self.assertTrue(out.empty)

    def test_edge_case_constant_static_offset_not_flagged(self) -> None:
        # Constant 4.5 km bias (> 3 sigma) with zero growth -> not a manoeuvre
        gaps_static = [4.5] * 12
        tracks, cat = _make_synthetic_pair({0: gaps_static})
        out = anomaly.detect_anomalies_rule(
            tracks, cat, sigma_threshold=3.0, consecutive_steps=4
        )
        self.assertTrue(out.empty)

    def test_edge_case_unsorted_rows_and_fused_no_lidar_fallback(self) -> None:
        gaps_man = [1.0, 1.2, 3.4, 4.0, 4.6, 5.3, 6.1]
        tracks, cat = _make_synthetic_pair(
            {3: gaps_man},
            include_cat_only=False,
            fused_mode="FUSED_NO_LIDAR",
        )
        # Shuffle row order to verify chronological sorting before streak check
        tracks_shuffled = tracks.sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)
        cat_shuffled = cat.sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)

        out = anomaly.detect_anomalies_rule(
            tracks_shuffled,
            cat_shuffled,
            track_mode="auto",
            sigma_threshold=3.0,
            consecutive_steps=4,
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out.iloc[0]["object_id"]), 3)
        # Over 3-sigma starting at index 2 (t=60) -> 4th consecutive step is index 5 (t=150)
        self.assertEqual(float(out.iloc[0]["t_detect_sec"]), 150.0)

    def test_evaluation_detection_rate_delay_and_false_positives(self) -> None:
        # 2 true manoeuvres (string event IDs): obj 1 at t=120, obj 2 at t=200
        # Anomalies:
        #   - obj 1 detected at t=210 -> TP, delay = 90 s (1.5 min)
        #   - obj 2 detected prematurely at t=100 (< 200) -> FP (premature) AND obj 2 missed!
        #   - obj 9 (normal object) detected at t=300 -> FP (normal object)
        anomalies_df = pd.DataFrame(
            [
                {
                    "anomaly_id": 0,
                    "object_id": 1,
                    "t_detect_sec": 210.0,
                    "score": 4.2,
                    "kind": "MANOEUVRE",
                    "method": "RULE_3SIGMA",
                },
                {
                    "anomaly_id": 1,
                    "object_id": 2,
                    "t_detect_sec": 100.0,
                    "score": 3.5,
                    "kind": "MANOEUVRE",
                    "method": "RULE_3SIGMA",
                },
                {
                    "anomaly_id": 2,
                    "object_id": 9,
                    "t_detect_sec": 300.0,
                    "score": 3.8,
                    "kind": "MANOEUVRE",
                    "method": "RULE_3SIGMA",
                },
            ]
        )
        events_df = pd.DataFrame(
            [
                {
                    "event_id": "MAN_01",
                    "type": "MANOEUVRE",
                    "obj_a": 1,
                    "obj_b": -1,
                    "t_sec": 120.0,
                    "true_miss_km": np.nan,
                    "delta_v_ms": 2.0,
                },
                {
                    "event_id": "MAN_02",
                    "type": "MANOEUVRE",
                    "obj_a": 2,
                    "obj_b": -1,
                    "t_sec": 200.0,
                    "true_miss_km": np.nan,
                    "delta_v_ms": 2.5,
                },
            ]
        )

        stats = anomaly.evaluate_anomalies(anomalies_df, events_df, method_filter="RULE_3SIGMA")
        self.assertEqual(stats["n_true_manoeuvres"], 2)
        self.assertEqual(stats["n_detected"], 1)
        self.assertEqual(stats["n_missed"], 1)
        self.assertEqual(stats["detection_rate"], 0.5)
        self.assertEqual(stats["avg_detection_delay_sec"], 90.0)
        self.assertEqual(stats["avg_detection_delay_min"], 1.5)
        self.assertEqual(stats["false_positives"], 2)
        self.assertEqual(stats["false_positives_normal_objects"], 1)
        self.assertEqual(stats["false_positives_premature"], 1)
        self.assertEqual(stats["missed_event_ids"], ["MAN_02"])

    def test_missing_data_and_validation_errors(self) -> None:
        tracks, cat = _make_synthetic_pair({0: [1.0, 1.1, 1.2]})

        # Empty DataFrames
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(pd.DataFrame(), cat)
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(tracks, pd.DataFrame())

        # Missing required column
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(tracks.drop(columns=["sigma_km"]), cat)
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(tracks, cat.drop(columns=["z_km"]))

        # Missing / blank mode
        bad_mode_nan = tracks.copy()
        bad_mode_nan.loc[0, "mode"] = np.nan
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(bad_mode_nan, cat)

        bad_mode_ws = tracks.copy()
        bad_mode_ws.loc[0, "mode"] = "   "
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(bad_mode_ws, cat)

        # Only CAT_ONLY mode available (no fused tracks)
        cat_only_tracks = tracks[tracks["mode"] == "CAT_ONLY"].copy()
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(cat_only_tracks, cat)

        # Non-positive sigma_km
        bad_sigma = tracks.copy()
        bad_sigma.loc[0, "sigma_km"] = 0.0
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(bad_sigma, cat)

        # NaN coordinate in catalogue_pred
        bad_cat = cat.copy()
        bad_cat.loc[0, "x_km"] = np.nan
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(tracks, bad_cat)

        # No overlapping timestamps between tracks and catalogue
        shifted_cat = cat.copy()
        shifted_cat["t_sec"] = shifted_cat["t_sec"] + 99999.0
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(tracks, shifted_cat)

        # Invalid parameters
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(tracks, cat, sigma_threshold=0.0)
        with self.assertRaises(ValueError):
            anomaly.detect_anomalies_rule(tracks, cat, consecutive_steps=0)

        # Missing input files
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                anomaly.run_c2_pipeline(input_dir=Path(tmp), output_dir=Path(tmp))


class TestC2EndToEndOnTempSample(unittest.TestCase):
    """End-to-end verification on data/sample/ and writing data/out/anomalies.csv."""

    def test_c2_pipeline_on_repo_temp_sample(self) -> None:
        self.assertTrue(
            (config.SAMPLE_DIR / "tracks.parquet").exists(),
            "Run `python -m intel.sample_data` before running C2 end-to-end test.",
        )
        anomalies_df, eval_summary, out_path, is_temp = anomaly.run_c2_pipeline(
            input_dir=config.SAMPLE_DIR,
            output_dir=config.OUT_DIR,
        )
        self.assertTrue(is_temp)
        self.assertTrue(out_path.exists())
        self.assertEqual(out_path.resolve(), (config.OUT_DIR / "anomalies.csv").resolve())

        # Verify exact Section 9 DATA CONTRACT schema round-trip
        reloaded = pd.read_csv(out_path)
        self.assertEqual(list(reloaded.columns), anomaly.ANOMALIES_OUTPUT_COLS)
        self.assertEqual(len(reloaded), len(anomalies_df))

        # On temporary sample data, all 3 planted manoeuvres should be caught with 0 FP
        self.assertIsNotNone(eval_summary)
        rule_stats = eval_summary["RULE_3SIGMA"]
        self.assertEqual(rule_stats["n_true_manoeuvres"], 3)
        self.assertEqual(rule_stats["n_detected"], 3)
        self.assertEqual(rule_stats["detection_rate"], 1.0)
        self.assertEqual(rule_stats["false_positives"], 0)
        self.assertGreater(rule_stats["avg_detection_delay_sec"], 0.0)

    def test_c2_reproducibility_seed_42(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            p1, p2 = Path(d1), Path(d2)
            anomaly.run_c2_pipeline(
                input_dir=config.SAMPLE_DIR, output_dir=p1, include_iforest=True
            )
            anomaly.run_c2_pipeline(
                input_dir=config.SAMPLE_DIR, output_dir=p2, include_iforest=True
            )
            self.assertEqual(
                (p1 / "anomalies.csv").read_bytes(),
                (p2 / "anomalies.csv").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
