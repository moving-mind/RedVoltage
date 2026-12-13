"""Role C (Muskan) - Unit & integration tests for Task C5 (intel/triage.py).

Run with:
    ./venv/bin/python -m unittest intel/test_triage.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from intel import alerts, triage  # noqa: E402


def _make_synthetic_triage_dataset(
    n_real: int = 4,
    n_decoy: int = 6,
    include_unmatched: bool = True,
    string_ids: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build synthetic multi-mode conjunctions, tracks, and events for C5 unit tests."""
    rng = np.random.default_rng(config.SEED)
    event_rows = []
    conj_rows = []
    track_rows = []
    conj_idx = 0

    all_events = []
    for i in range(n_real):
        ev_id = f"REAL_{i}" if string_ids else i
        obj_a, obj_b = 2 * i, 2 * i + 1
        tca = 3600.0 + i * 300.0
        true_miss = 0.35 + 0.10 * i
        event_rows.append((ev_id, "CONJUNCTION", obj_a, obj_b, tca, true_miss, 0.0))
        all_events.append((obj_a, obj_b, tca, true_miss))

    for j in range(n_decoy):
        idx = n_real + j
        ev_id = f"DECOY_{j}" if string_ids else idx
        obj_a, obj_b = 2 * idx, 2 * idx + 1
        tca = 3800.0 + j * 250.0
        true_miss = 2.0 + 0.35 * j
        event_rows.append((ev_id, "DECOY", obj_a, obj_b, tca, true_miss, 0.0))
        all_events.append((obj_a, obj_b, tca, true_miss))

    if include_unmatched:
        # Unmatched pair not present in events.csv
        all_events.append((90, 91, 5000.0, 6.2))

    mode_cfg = {
        "CAT_ONLY": (1.20, 0, ""),
        "FUSED_NO_LIDAR": (0.30, 6, "RO"),
        "FUSED_LIDAR": (0.12, 10, "ROL"),
    }

    for mode, (sig_base, n_obs, sens) in mode_cfg.items():
        for obj_a, obj_b, tca, true_miss in all_events:
            for dec_offset in (1800.0, 900.0):
                dec_t = tca - dec_offset
                miss_est = max(0.05, true_miss + float(rng.normal(0.0, 0.25 * sig_base)))
                # Simple monotonic risk probability proxy
                p_est = float(np.clip(1.0 / (1.0 + np.exp((miss_est - 1.0) / max(sig_base, 0.05))), 0.0, 1.0))
                cid = f"C_{conj_idx}" if string_ids else conj_idx
                conj_rows.append(
                    (
                        cid,
                        mode,
                        dec_t,
                        obj_a,
                        obj_b,
                        tca,
                        round(miss_est, 4),
                        10.5,
                        sig_base,
                        round(p_est, 6),
                    )
                )
                conj_idx += 1
                for oid in (obj_a, obj_b):
                    track_rows.append(
                        (mode, dec_t, oid, 6800.0, 0.0, 0.0, 0.0, 7.5, 0.0, sig_base, n_obs, sens)
                    )

    conj_df = pd.DataFrame(conj_rows, columns=triage.CONJUNCTIONS_REQUIRED_COLS)
    conj_df["probability_status"] = "AVAILABLE"
    events_df = pd.DataFrame(event_rows, columns=triage.EVENTS_REQUIRED_COLS)
    tracks_df = pd.DataFrame(
        track_rows,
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
    ).drop_duplicates(subset=["mode", "t_sec", "object_id"])
    return conj_df, events_df, tracks_df


class TestC5TriageUnit(unittest.TestCase):
    """Unit tests covering all Task C5 requirements and edge cases."""

    def test_feature_preparation_and_causal_sensors(self) -> None:
        conj_df, _, tracks_df = _make_synthetic_triage_dataset(n_real=2, n_decoy=2, include_unmatched=False)
        X = triage.build_feature_matrix(conj_df, tracks_df=tracks_df)

        self.assertEqual(list(X.columns), triage.FEATURE_COLUMNS)
        self.assertEqual(len(X), len(conj_df))
        self.assertTrue(set(X.columns).isdisjoint(triage.FORBIDDEN_FEATURE_NAMES))

        # Verify CAT_ONLY vs FUSED_NO_LIDAR vs FUSED_LIDAR sensor encoding
        cat_idx = conj_df[conj_df["mode"] == "CAT_ONLY"].index[0]
        ro_idx = conj_df[conj_df["mode"] == "FUSED_NO_LIDAR"].index[0]
        rol_idx = conj_df[conj_df["mode"] == "FUSED_LIDAR"].index[0]

        self.assertEqual(X.loc[cat_idx, "n_obs"], 0.0)
        self.assertEqual(X.loc[cat_idx, "n_sensor_types"], 0.0)
        self.assertEqual(X.loc[ro_idx, "n_obs"], 12.0)  # 6 + 6
        self.assertEqual(X.loc[ro_idx, "has_radar"], 1.0)
        self.assertEqual(X.loc[ro_idx, "has_optical"], 1.0)
        self.assertEqual(X.loc[ro_idx, "has_lidar"], 0.0)
        self.assertEqual(X.loc[rol_idx, "n_obs"], 20.0)  # 10 + 10
        self.assertEqual(X.loc[rol_idx, "has_lidar"], 1.0)
        self.assertEqual(X.loc[rol_idx, "n_sensor_types"], 3.0)

    def test_missing_values_handled_cleanly_by_pipeline(self) -> None:
        conj_df, events_df, tracks_df = _make_synthetic_triage_dataset(n_real=4, n_decoy=6)
        # Introduce NaNs in numeric conjunction features AND drop tracks for half the objects
        conj_missing = conj_df.copy()
        conj_missing.loc[0, "rel_speed_kms"] = np.nan
        conj_missing.loc[3, "sigma_km"] = np.nan
        partial_tracks = tracks_df[tracks_df["object_id"] % 2 == 0].copy()

        X = triage.build_feature_matrix(conj_missing, tracks_df=partial_tracks)
        self.assertTrue(X["rel_speed_kms"].isna().any())
        self.assertTrue(X["sigma_km"].isna().any())

        # Training + inference must succeed via training-fold SimpleImputer without error
        bundle, report = triage.train_and_evaluate_triage(
            conj_missing, events_df, tracks_df=partial_tracks, seed=config.SEED
        )
        learned_df = triage.generate_learned_alerts(
            conj_missing, bundle["selected_pipeline"], tracks_df=partial_tracks
        )
        self.assertEqual(len(learned_df), len(conj_missing))
        self.assertTrue(learned_df["risk_score"].notna().all())
        self.assertEqual(report["split_summary"]["event_overlap_count"], 0)

    def test_event_level_split_separation_and_unmatched_handling(self) -> None:
        conj_df, events_df, _ = _make_synthetic_triage_dataset(
            n_real=4, n_decoy=6, include_unmatched=True, string_ids=True
        )
        matched, match_summary = triage.match_conjunctions_to_events(conj_df, events_df)

        # Unmatched pair (90, 91) across 3 modes x 2 epochs = 6 rows -> NO invented event_id/label
        self.assertEqual(match_summary["n_unmatched_rows"], 6)
        unmatched_mask = matched["matched_event_id"].isna()
        self.assertEqual(int(unmatched_mask.sum()), 6)
        self.assertTrue(matched.loc[unmatched_mask, "y_real"].isna().all())

        # Event-level split keeps all modes & epochs of an event strictly in train OR test
        train_idx, test_idx, split_summary = triage.split_events_train_test(
            matched, test_fraction=0.30, seed=config.SEED
        )
        train_events = set(matched.loc[train_idx, "matched_event_id"].tolist())
        test_events = set(matched.loc[test_idx, "matched_event_id"].tolist())
        self.assertTrue(train_events.isdisjoint(test_events))
        self.assertEqual(split_summary["event_overlap_count"], 0)
        # No unmatched rows in either train or test
        self.assertTrue(matched.loc[train_idx, "matched_event_id"].notna().all())
        self.assertTrue(matched.loc[test_idx, "matched_event_id"].notna().all())
        # Both classes represented in both splits
        self.assertGreaterEqual(split_summary["n_train_real_events"], 1)
        self.assertGreaterEqual(split_summary["n_test_real_events"], 1)
        self.assertGreaterEqual(split_summary["n_train_non_real_events"], 1)
        self.assertGreaterEqual(split_summary["n_test_non_real_events"], 1)

    def test_ground_truth_leakage_prevention(self) -> None:
        # Modifying TEST event labels MUST NOT change trained model predictions!
        conj_df, events_df, tracks_df = _make_synthetic_triage_dataset(n_real=4, n_decoy=6)
        bundle_orig, report_orig = triage.train_and_evaluate_triage(
            conj_df, events_df, tracks_df=tracks_df, seed=config.SEED
        )
        test_event_ids = set(report_orig["split_summary"]["test_event_ids"])

        # Perturb true_miss_km ONLY for non-borderline TEST events (keeping same split class balance
        # by tweaking magnitude within the same REAL/DECOY side) and verify identical model predictions
        events_mod = events_df.copy()
        for idx, row in events_mod.iterrows():
            if row["event_id"] in test_event_ids:
                events_mod.loc[idx, "true_miss_km"] = (
                    0.10 if row["true_miss_km"] < 1.0 else 4.90
                )

        bundle_mod, _ = triage.train_and_evaluate_triage(
            conj_df, events_mod, tracks_df=tracks_df, seed=config.SEED
        )

        X_all = triage.build_feature_matrix(conj_df, tracks_df=tracks_df)
        p1 = bundle_orig["selected_pipeline"].predict_proba(X_all)[:, 1]
        p2 = bundle_mod["selected_pipeline"].predict_proba(X_all)[:, 1]
        np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-12)

    def test_model_training_comparison_and_learned_alert_merge(self) -> None:
        conj_df, events_df, tracks_df = _make_synthetic_triage_dataset(n_real=4, n_decoy=6)
        existing_c1 = alerts.generate_alerts(conj_df)

        bundle, report = triage.train_and_evaluate_triage(
            conj_df, events_df, tracks_df=tracks_df, seed=config.SEED
        )
        # All 4 comparison methods must be present on TEST split
        expected_methods = {
            "LogisticRegression",
            "GradientBoosting",
            "PROB_RULE",
            "BASELINE_5KM",
        }
        self.assertEqual(set(report["test_comparison_row_level"].keys()), expected_methods)
        self.assertEqual(set(report["test_comparison_encounter_level"].keys()), expected_methods)
        self.assertIn(report["selected_learned_model"], {"LogisticRegression", "GradientBoosting"})
        self.assertIn(report["recommended_default_method"], {"PROB_RULE", "LEARNED"})

        # Generate LEARNED alerts and merge while preserving all C1 rows & alert_ids
        learned_df = triage.generate_learned_alerts(
            conj_df, bundle["selected_pipeline"], tracks_df=tracks_df
        )
        combined = triage.merge_learned_into_alerts(existing_c1, learned_df)
        triage.run_sanity_checks(combined, existing_c1, conj_df, report)

        # Existing C1 rows must be bit-for-bit identical (including alert_ids!)
        pd.testing.assert_frame_equal(
            combined[combined["method"] != "LEARNED"].reset_index(drop=True),
            existing_c1.reset_index(drop=True),
        )
        # Re-merging must be idempotent (no duplicate LEARNED rows)
        combined_twice = triage.merge_learned_into_alerts(combined, learned_df)
        pd.testing.assert_frame_equal(combined, combined_twice)

    def test_insufficient_data_handling(self) -> None:
        # Only 1 REAL event -> cannot stratify into both train and test -> InsufficientDataError
        conj_df, events_df, tracks_df = _make_synthetic_triage_dataset(
            n_real=1, n_decoy=4, include_unmatched=False
        )
        with self.assertRaises(triage.InsufficientDataError):
            triage.train_and_evaluate_triage(conj_df, events_df, tracks_df=tracks_df)

        # Only 0 matching events -> InsufficientDataError
        shifted_events = events_df.copy()
        shifted_events["t_sec"] = shifted_events["t_sec"] + 99999.0
        with self.assertRaises(triage.InsufficientDataError):
            triage.train_and_evaluate_triage(conj_df, shifted_events, tracks_df=tracks_df)

        # Missing required input files -> FileNotFoundError
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                triage.run_c5_pipeline(input_dir=Path(tmp), output_dir=Path(tmp))


class TestC5EndToEndAndReproducibility(unittest.TestCase):
    """End-to-end verification on data/sample/ with joblib persistence & SEED=42 determinism."""

    def test_c5_reproducibility_and_joblib_roundtrip(self) -> None:
        self.assertTrue(
            (config.SAMPLE_DIR / "conjunctions.csv").exists(),
            "Run `python -m intel.sample_data` before running C5 end-to-end test.",
        )
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            p1, p2 = Path(d1), Path(d2)
            # First run C1 into each temp dir so C5 merges cleanly without altering repo state
            alerts.run_c1_pipeline(input_dir=config.SAMPLE_DIR, output_dir=p1)
            alerts.run_c1_pipeline(input_dir=config.SAMPLE_DIR, output_dir=p2)

            comb1, rep1, paths1, is_temp1 = triage.run_c5_pipeline(
                input_dir=config.SAMPLE_DIR, output_dir=p1, seed=config.SEED
            )
            comb2, rep2, paths2, is_temp2 = triage.run_c5_pipeline(
                input_dir=config.SAMPLE_DIR, output_dir=p2, seed=config.SEED
            )

            self.assertTrue(is_temp1 and is_temp2)
            self.assertEqual(
                paths1["alerts_csv"].read_bytes(),
                paths2["alerts_csv"].read_bytes(),
            )
            self.assertEqual(
                paths1["evaluation_json"].read_bytes(),
                paths2["evaluation_json"].read_bytes(),
            )

            # Verify joblib bundle loads cleanly and matches predictions
            loaded_bundle = joblib.load(paths1["model_joblib"])
            conj_df = pd.read_csv(config.SAMPLE_DIR / "conjunctions.csv")
            tracks_df = pd.read_parquet(config.SAMPLE_DIR / "tracks.parquet")
            re_learned = triage.generate_learned_alerts(
                conj_df, loaded_bundle["selected_pipeline"], tracks_df=tracks_df
            )
            orig_learned = comb1[comb1["method"] == "LEARNED"].reset_index(drop=True)
            np.testing.assert_allclose(
                re_learned["risk_score"].to_numpy(),
                orig_learned["risk_score"].to_numpy(),
                rtol=0,
                atol=1e-12,
            )

            # Verify strict JSON round-trip of evaluation report
            loaded_eval = json.loads(paths1["evaluation_json"].read_text(encoding="utf-8"))
            self.assertTrue(loaded_eval["is_temp_sample_data"])
            self.assertEqual(loaded_eval["split_summary"]["event_overlap_count"], 0)
            self.assertEqual(len(comb1), 3 * len(conj_df))


if __name__ == "__main__":
    unittest.main()
