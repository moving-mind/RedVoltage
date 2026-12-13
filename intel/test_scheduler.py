"""Role C (Muskan) - Unit & integration tests for Task C3 (intel/scheduler.py).

Run with:
    ./venv/bin/python -m unittest intel/test_scheduler.py -v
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
from intel import scheduler  # noqa: E402


def _make_mini_inputs(
    slot_candidates: Dict[int, List[int]],
    obj_sigmas: Dict[int, float],
    conj_rows: List[Dict[str, object]],
    slot_s: float = 10.0,
    mode: str = "FUSED_NO_LIDAR",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build minimal Section 9 contract DataFrames for scheduler unit tests."""
    lc_rows = []
    for slot_id, objs in sorted(slot_candidates.items()):
        t_sec = float(slot_id * slot_s)
        for oid in objs:
            lc_rows.append((slot_id, t_sec, oid, 6800.0, 0.0, 0.0, 0.001, 1))
    lc_df = pd.DataFrame(lc_rows, columns=scheduler.LIDAR_CANDIDATES_REQUIRED_COLS)

    track_rows = []
    max_t = max(slot_candidates.keys()) * slot_s if slot_candidates else 0.0
    for oid, sig in obj_sigmas.items():
        for t_sec in [0.0, max_t]:
            track_rows.append(
                (mode, float(t_sec), oid, 6800.0, 0.0, 0.0, 0.0, 7.5, 0.0, sig, 5, "RO")
            )
    tracks_df = pd.DataFrame(track_rows, columns=scheduler.TRACKS_REQUIRED_COLS)
    conj_df = pd.DataFrame(conj_rows, columns=scheduler.CONJUNCTIONS_REQUIRED_COLS)
    return lc_df, conj_df, tracks_df


class TestC3SchedulerLogic(unittest.TestCase):
    """Unit tests for greedy priority math, causality, baselines, and validation."""

    def test_greedy_priority_formula_and_sigma_fallback(self) -> None:
        # 3 objects visible in 3 slots (t=0, 10, 20):
        #   obj 0: in conjunction (dec=0, tca=100, p=0.8), sigma=0.2 -> priority = 0.16
        #   obj 1: in conjunction (dec=0, tca=100, p=0.5), sigma=0.5 -> priority = 0.25 (HIGHEST!)
        #   obj 2: NOT in conjunction, sigma=2.0 -> priority = 1e-3 * 2.0 = 0.002
        lc, conj, tracks = _make_mini_inputs(
            slot_candidates={0: [0, 1, 2], 1: [0, 2], 2: [2, 3]},
            obj_sigmas={0: 0.2, 1: 0.5, 2: 2.0, 3: 0.5},
            conj_rows=[
                {
                    "conj_id": "C_0",
                    "mode": "FUSED_NO_LIDAR",
                    "decision_t_sec": 0.0,
                    "obj_a": 0,
                    "obj_b": 99,
                    "tca_sec": 100.0,
                    "miss_km_est": 0.6,
                    "rel_speed_kms": 10.0,
                    "sigma_km": 0.2,
                    "p_within_1km": 0.8,
                    "probability_status": "AVAILABLE",
                },
                {
                    "conj_id": "C_1",
                    "mode": "FUSED_NO_LIDAR",
                    "decision_t_sec": 0.0,
                    "obj_a": 1,
                    "obj_b": 98,
                    "tca_sec": 100.0,
                    "miss_km_est": 0.7,
                    "rel_speed_kms": 10.0,
                    "sigma_km": 0.5,
                    "p_within_1km": 0.5,
                    "probability_status": "AVAILABLE",
                },
            ],
        )

        # Disable revisit decay to verify exact raw formula max_p * sigma
        sched = scheduler.schedule_greedy(
            lc, conj, tracks, small_sigma_weight=1e-3, revisit_recovery_s=0.0
        )
        scheduler.run_sanity_checks(sched, lc)

        self.assertEqual(list(sched.columns), scheduler.SCHEDULE_OUTPUT_COLS)
        # Slot 0: obj 1 wins (0.5 * 0.5 = 0.25 > 0.8 * 0.2 = 0.16 > 0.002)
        self.assertEqual(int(sched.loc[0, "object_id"]), 1)
        self.assertAlmostEqual(float(sched.loc[0, "priority_score"]), 0.25, places=5)
        # Slot 1: obj 0 wins over non-conjunction obj 2 (0.16 > 0.002)
        self.assertEqual(int(sched.loc[1, "object_id"]), 0)
        self.assertAlmostEqual(float(sched.loc[1, "priority_score"]), 0.16, places=5)
        # Slot 2: neither obj 2 nor obj 3 is in a conjunction -> higher sigma (obj 2) wins
        self.assertEqual(int(sched.loc[2, "object_id"]), 2)
        self.assertAlmostEqual(float(sched.loc[2, "priority_score"]), 0.002, places=5)
        self.assertIn("SIGMA_ONLY", str(sched.loc[2, "reason"]))

    def test_unavailable_probability_uses_sigma_fallback(self) -> None:
        lc, conj, tracks = _make_mini_inputs(
            slot_candidates={0: [0]},
            obj_sigmas={0: 0.7},
            conj_rows=[
                {
                    "conj_id": "C_UNAVAILABLE",
                    "mode": "FUSED_NO_LIDAR",
                    "decision_t_sec": 0.0,
                    "obj_a": 0,
                    "obj_b": 99,
                    "tca_sec": 100.0,
                    "miss_km_est": 0.6,
                    "rel_speed_kms": 10.0,
                    "sigma_km": 0.7,
                    "p_within_1km": None,
                    "probability_status": "UNAVAILABLE",
                },
            ],
        )

        sched = scheduler.schedule_greedy(
            lc, conj, tracks,
            small_sigma_weight=1e-3,
            revisit_recovery_s=0.0,
        )

        self.assertEqual(int(sched.loc[0, "object_id"]), 0)
        self.assertAlmostEqual(float(sched.loc[0, "priority_score"]), 0.0007, places=6)
        self.assertIn("SIGMA_ONLY", str(sched.loc[0, "reason"]))

    def test_causality_ignores_future_decisions_and_past_tcas(self) -> None:
        # Conjunction for obj 0 is only active for decision_t=20 <= t <= tca=30
        lc, conj, tracks = _make_mini_inputs(
            slot_candidates={0: [0, 1], 2: [0, 1], 4: [0, 1]},  # t=0, 20, 40
            obj_sigmas={0: 0.2, 1: 1.0},  # obj 1 has larger baseline sigma
            conj_rows=[
                {
                    "conj_id": 0,
                    "mode": "FUSED_NO_LIDAR",
                    "decision_t_sec": 20.0,
                    "obj_a": 0,
                    "obj_b": 5,
                    "tca_sec": 30.0,
                    "miss_km_est": 0.4,
                    "rel_speed_kms": 10.0,
                    "sigma_km": 0.2,
                    "p_within_1km": 0.95,
                    "probability_status": "AVAILABLE",
                }
            ],
        )
        sched = scheduler.schedule_greedy(lc, conj, tracks, revisit_recovery_s=0.0)
        # Slot 0 (t=0 < decision_t=20): future conjunction NOT known yet -> obj 1 wins on sigma
        self.assertEqual(int(sched.loc[0, "object_id"]), 1)
        # Slot 2 (t=20 in [20, 30]): active conjunction -> obj 0 wins
        self.assertEqual(int(sched.loc[1, "object_id"]), 0)
        # Slot 4 (t=40 > tca=30): TCA already passed -> obj 1 wins on sigma
        self.assertEqual(int(sched.loc[2, "object_id"]), 1)

    def test_revisit_balance_serves_both_partners_in_conjunction(self) -> None:
        # Objects 0 and 1 share the exact same conjunction and same sigma; over 4 slots,
        # dynamic post-hit sigma decay ensures BOTH objects receive LiDAR returns.
        lc, conj, tracks = _make_mini_inputs(
            slot_candidates={0: [0, 1], 1: [0, 1], 2: [0, 1], 3: [0, 1]},
            obj_sigmas={0: 0.2, 1: 0.2},
            conj_rows=[
                {
                    "conj_id": 1,
                    "mode": "FUSED_NO_LIDAR",
                    "decision_t_sec": 0.0,
                    "obj_a": 0,
                    "obj_b": 1,
                    "tca_sec": 100.0,
                    "miss_km_est": 0.4,
                    "rel_speed_kms": 10.0,
                    "sigma_km": 0.2,
                    "p_within_1km": 0.95,
                    "probability_status": "AVAILABLE",
                }
            ],
        )
        sched = scheduler.schedule_greedy(lc, conj, tracks, revisit_recovery_s=300.0)
        picked = sched["object_id"].tolist()
        self.assertEqual(picked, [0, 1, 0, 1])

    def test_round_robin_fairness_and_random_reproducibility(self) -> None:
        lc, _, _ = _make_mini_inputs(
            slot_candidates={s: [0, 1, 2] for s in range(9)},
            obj_sigmas={0: 0.2, 1: 0.2, 2: 0.2},
            conj_rows=[],
        )
        rr = scheduler.schedule_round_robin(lc)
        scheduler.run_sanity_checks(rr, lc)
        self.assertEqual(rr["object_id"].tolist(), [0, 1, 2, 0, 1, 2, 0, 1, 2])

        rnd1 = scheduler.schedule_random(lc, seed=config.SEED)
        rnd2 = scheduler.schedule_random(lc, seed=config.SEED)
        scheduler.run_sanity_checks(rnd1, lc)
        pd.testing.assert_frame_equal(rnd1, rnd2)

    def test_empty_conjunctions_falls_back_cleanly(self) -> None:
        lc, conj, tracks = _make_mini_inputs(
            slot_candidates={0: [0, 1], 1: [0, 1]},
            obj_sigmas={0: 0.1, 1: 0.9},
            conj_rows=[],
        )
        sched = scheduler.schedule_greedy(lc, conj, tracks, revisit_recovery_s=0.0)
        scheduler.run_sanity_checks(sched, lc)
        self.assertEqual(sched["object_id"].tolist(), [1, 1])

    def test_validation_and_error_handling(self) -> None:
        lc, conj, tracks = _make_mini_inputs(
            slot_candidates={0: [0, 1]},
            obj_sigmas={0: 0.2, 1: 0.3},
            conj_rows=[],
        )

        # Disallow circular FUSED_LIDAR risk_mode
        with self.assertRaises(ValueError):
            scheduler.schedule_greedy(lc, conj, tracks, risk_mode="FUSED_LIDAR")

        # Empty lidar_candidates
        with self.assertRaises(ValueError):
            scheduler.schedule_greedy(pd.DataFrame(), conj, tracks)

        # Missing required column
        with self.assertRaises(ValueError):
            scheduler.schedule_greedy(lc.drop(columns=["detected"]), conj, tracks)

        # Invalid detected value (must be 0/1)
        bad_det = lc.copy()
        bad_det.loc[0, "detected"] = 2
        with self.assertRaises(ValueError):
            scheduler.schedule_greedy(bad_det, conj, tracks)

        # Duplicate (slot_id, object_id)
        dup_lc = pd.concat([lc, lc.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            scheduler.schedule_greedy(dup_lc, conj, tracks)

        # Inconsistent t_sec within same slot_id
        bad_t = lc.copy()
        bad_t.loc[1, "t_sec"] = 99.0
        with self.assertRaises(ValueError):
            scheduler.schedule_greedy(bad_t, conj, tracks)

        # Missing / blank mode in tracks
        bad_mode = tracks.copy()
        bad_mode.loc[0, "mode"] = np.nan
        with self.assertRaises(ValueError):
            scheduler.schedule_greedy(lc, conj, bad_mode)

        # Missing files
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                scheduler.run_c3_pipeline(input_dir=Path(tmp), output_dir=Path(tmp))


class TestC3EndToEndOnTempSample(unittest.TestCase):
    """End-to-end verification on data/sample/ and writing data/out/schedule.csv."""

    def test_c3_pipeline_and_baseline_comparison(self) -> None:
        self.assertTrue(
            (config.SAMPLE_DIR / "lidar_candidates.parquet").exists(),
            "Run `python -m intel.sample_data` before running C3 end-to-end test.",
        )
        sched_df, comparison, out_path, is_temp = scheduler.run_c3_pipeline(
            input_dir=config.SAMPLE_DIR,
            output_dir=config.OUT_DIR,
        )
        self.assertTrue(is_temp)
        self.assertTrue(out_path.exists())
        self.assertEqual(out_path.resolve(), (config.OUT_DIR / "schedule.csv").resolve())

        # Verify exact Section 9 DATA CONTRACT schema round-trip
        reloaded = pd.read_csv(out_path)
        self.assertEqual(list(reloaded.columns), scheduler.SCHEDULE_OUTPUT_COLS)
        self.assertEqual(len(reloaded), len(sched_df))
        self.assertTrue(reloaded["slot_id"].is_unique)

        # Greedy scheduler MUST outperform RANDOM and ROUND_ROBIN on high-risk LiDAR returns
        g = comparison["GREEDY_PRIORITY"]
        r = comparison["RANDOM"]
        rr = comparison["ROUND_ROBIN"]

        self.assertGreater(g["high_risk_lidar_returns"], r["high_risk_lidar_returns"])
        self.assertGreater(g["high_risk_lidar_returns"], rr["high_risk_lidar_returns"])
        self.assertGreater(g["high_risk_return_share"], r["high_risk_return_share"])
        self.assertGreater(g["high_risk_return_share"], rr["high_risk_return_share"])

        # Greedy RMS error on high-risk objects must beat no-LiDAR baseline and random/round-robin
        self.assertLess(g["high_risk_rms_error_km"], g["baseline_no_lidar_rms_error_km"])
        self.assertLess(g["high_risk_rms_error_km"], r["high_risk_rms_error_km"])
        self.assertLess(g["high_risk_rms_error_km"], rr["high_risk_rms_error_km"])

    def test_c3_reproducibility_seed_42(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            p1, p2 = Path(d1), Path(d2)
            _, c1, _, _ = scheduler.run_c3_pipeline(
                input_dir=config.SAMPLE_DIR, output_dir=p1, seed=config.SEED
            )
            _, c2, _, _ = scheduler.run_c3_pipeline(
                input_dir=config.SAMPLE_DIR, output_dir=p2, seed=config.SEED
            )
            self.assertEqual(
                (p1 / "schedule.csv").read_bytes(),
                (p2 / "schedule.csv").read_bytes(),
            )
            self.assertEqual(c1, c2)


if __name__ == "__main__":
    unittest.main()
