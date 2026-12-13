"""Role C (Muskan) - Task C6: End-to-end performance evaluation, metrics.json, and plots.

Reads all available pipeline outputs from Roles A, B, and C:
    - Role A/B tables (from data/out/ if present, else temporary data/sample/ with warning):
      conjunctions.csv, events.csv, tracks.parquet, truth.parquet,
      lidar_candidates.parquet, metrics_tracking.json
    - Role C outputs (from data/out/):
      alerts.csv, anomalies.csv, schedule.csv, explanations.json, triage_evaluation.json

Writes:
    - data/out/metrics.json (single source of truth for dashboard, report, and slides;
      documented key-by-key in docs/metrics_keys.md)
    - 5 presentation-ready dark-background plots in docs/plots/:
        1. 01_rms_error_comparison.png
        2. 02_false_alerts_comparison.png
        3. 03_anomaly_detection_performance.png
        4. 04_scheduler_comparison.png
        5. 05_hero_lead_time_comparison.png

Honesty & non-fabrication rules:
    - Ground truth (events.csv / truth.parquet) is used ONLY for scoring, never for
      generating predictions.
    - Missing inputs are handled gracefully: uncomputable sections report
      `available: false`, `unavailable_reason`, and `null` metrics (never invented).
    - Clearly labels temporary sample-data runs (`is_temp_sample_data: true`) and
      preserves the distinction between simulated sensors and public orbital catalogues.

Usage:
    python -m intel.evaluate
    python -m intel.evaluate --input-dir data/sample --output-dir data/out --plots-dir docs/plots
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

# Non-interactive headless backend for Linux VM / CI execution
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Ensure repository root is importable when run as a script or module.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402
from intel import alerts as c1_alerts  # noqa: E402
from intel import anomaly as c2_anomaly  # noqa: E402
from intel import scheduler as c3_scheduler  # noqa: E402
from intel import triage as c5_triage  # noqa: E402

SCHEMA_VERSION = "1.0.0"

REQUIRED_TOP_LEVEL_KEYS = [
    "schema_version",
    "metadata",
    "tracking",
    "alerts",
    "anomalies",
    "scheduler",
    "explanations",
    "triage",
    "hero_event",
    "assumptions_and_limitations",
    "plots",
]

# Presentation-friendly dark-theme plot palette
DARK_BG = "#0E1117"
PANEL_BG = "#161B22"
TEXT_COLOR = "#E6EDF3"
MUTED_TEXT = "#9BA3B4"
GRID_COLOR = "#30363D"
PALETTE = {
    "blue": "#58A6FF",
    "teal": "#3FB950",
    "amber": "#D29922",
    "red": "#F85149",
    "purple": "#BC8CFF",
    "cyan": "#39C5CF",
}


def _safe_div(num: float, den: float) -> Optional[float]:
    """Return rounded num / den or None if denominator is zero (never fabricate)."""
    if den <= 0:
        return None
    return round(float(num) / float(den), 4)


def _safe_f1(precision: Optional[float], recall: Optional[float]) -> Optional[float]:
    """Compute F1 from precision & recall; returns None if either is None."""
    if precision is None or recall is None:
        return None
    if precision + recall <= 0.0:
        return 0.0
    return round(2.0 * precision * recall / (precision + recall), 4)


def _compute_tracking_metrics(
    src_dir: Path,
) -> Tuple[Dict[str, object], Dict[str, Optional[str]]]:
    """Load Role B's metrics_tracking.json or compute RMS directly from tracks + truth."""
    sources: Dict[str, Optional[str]] = {"metrics_tracking": None}
    mt_path = src_dir / "metrics_tracking.json"
    tracks_path = src_dir / "tracks.parquet"
    truth_path = src_dir / "truth.parquet"

    if mt_path.exists():
        raw = json.loads(mt_path.read_text(encoding="utf-8"))
        sources["metrics_tracking"] = str(mt_path)
        return (
            {
                "available": True,
                "unavailable_reason": None,
                "rms_source": "metrics_tracking.json",
                "rms_position_error_km_overall": raw.get("rms_position_error_km_overall"),
                "rms_position_error_km_lidar_objects": raw.get(
                    "rms_position_error_km_lidar_objects"
                ),
                "association_accuracy": raw.get("association_accuracy"),
                "counts": raw.get("counts"),
            },
            sources,
        )

    if tracks_path.exists() and truth_path.exists():
        tracks_df = pd.read_parquet(tracks_path)
        truth_df = pd.read_parquet(truth_path)
        merged = tracks_df.merge(
            truth_df[["t_sec", "object_id", "x_km", "y_km", "z_km"]],
            on=["t_sec", "object_id"],
            how="inner",
            suffixes=("", "_true"),
        )
        if not merged.empty:
            dx = merged["x_km"] - merged["x_km_true"]
            dy = merged["y_km"] - merged["y_km_true"]
            dz = merged["z_km"] - merged["z_km_true"]
            merged["err_km"] = np.sqrt(dx * dx + dy * dy + dz * dz)

            lidar_objs = set(
                tracks_df.loc[
                    (tracks_df["mode"] == "FUSED_LIDAR")
                    & tracks_df["sensors"].astype(str).str.contains("L"),
                    "object_id",
                ].unique()
            )
            rms_overall: Dict[str, Optional[float]] = {}
            rms_lidar: Dict[str, Optional[float]] = {}
            for mode in sorted(merged["mode"].astype(str).unique().tolist()):
                sub = merged[merged["mode"] == mode]
                rms_overall[mode] = round(float(np.sqrt(np.mean(sub["err_km"] ** 2))), 4)
                sub_l = sub[sub["object_id"].isin(lidar_objs)]
                rms_lidar[mode] = (
                    round(float(np.sqrt(np.mean(sub_l["err_km"] ** 2))), 4)
                    if not sub_l.empty
                    else None
                )
            sources["metrics_tracking"] = f"{tracks_path} + {truth_path}"
            return (
                {
                    "available": True,
                    "unavailable_reason": None,
                    "rms_source": "computed_from_tracks_and_truth",
                    "rms_position_error_km_overall": rms_overall,
                    "rms_position_error_km_lidar_objects": rms_lidar,
                    "association_accuracy": None,
                    "counts": {
                        "n_objects": int(tracks_df["object_id"].nunique()),
                        "n_truth_rows": int(len(truth_df)),
                    },
                },
                sources,
            )

    return (
        {
            "available": False,
            "unavailable_reason": "Neither metrics_tracking.json nor tracks.parquet + truth.parquet found.",
            "rms_source": None,
            "rms_position_error_km_overall": None,
            "rms_position_error_km_lidar_objects": None,
            "association_accuracy": None,
            "counts": None,
        },
        sources,
    )


def _compute_alerts_metrics(
    src_dir: Path, out_dir: Path
) -> Tuple[Dict[str, object], Dict[str, Optional[str]]]:
    """Score C1/C5 alerts.csv against events.csv ground truth (adding precision, recall, F1)."""
    alerts_path = out_dir / "alerts.csv"
    conj_path = src_dir / "conjunctions.csv"
    events_path = src_dir / "events.csv"
    sources: Dict[str, Optional[str]] = {
        "alerts_csv": str(alerts_path) if alerts_path.exists() else None,
        "conjunctions_csv": str(conj_path) if conj_path.exists() else None,
        "events_csv": str(events_path) if events_path.exists() else None,
    }

    missing = [
        name
        for name, p in [
            ("alerts.csv", alerts_path),
            ("conjunctions.csv", conj_path),
            ("events.csv", events_path),
        ]
        if not p.exists()
    ]
    if missing:
        return (
            {
                "available": False,
                "unavailable_reason": f"Missing required file(s): {', '.join(missing)}.",
                "screen_radius_km": float(config.SCREEN_RADIUS_KM),
                "n_real_events": None,
                "hero_event_id": None,
                "hero_true_miss_km": None,
                "hero_true_t_sec": None,
                "primary_mode": None,
                "by_mode": {},
            },
            sources,
        )

    alerts_df = pd.read_csv(alerts_path)
    conj_df = pd.read_csv(conj_path)
    events_df = pd.read_csv(events_path)

    raw_eval = c1_alerts.evaluate_alerts(alerts_df, conj_df, events_df)

    enriched_by_mode: Dict[str, Dict[str, Dict[str, object]]] = {}
    for mode, methods in raw_eval["by_mode"].items():
        enriched_by_mode[mode] = {}
        for method_name, stats in methods.items():
            tp = int(stats["true_alerts"])
            fp = int(stats["false_alerts"])
            real_n = int(stats["real_events"])
            prec = _safe_div(tp, tp + fp)
            rec = _safe_div(tp, real_n)
            f1 = _safe_f1(prec, rec)

            entry = dict(stats)
            entry["precision"] = prec
            entry["recall"] = rec
            entry["f1"] = f1
            enriched_by_mode[mode][method_name] = entry

    primary_mode = (
        "FUSED_LIDAR"
        if "FUSED_LIDAR" in enriched_by_mode
        else (
            "FUSED_NO_LIDAR"
            if "FUSED_NO_LIDAR" in enriched_by_mode
            else (next(iter(enriched_by_mode.keys())) if enriched_by_mode else None)
        )
    )

    return (
        {
            "available": True,
            "unavailable_reason": None,
            "screen_radius_km": raw_eval["screen_radius_km"],
            "n_real_events": raw_eval["n_real_events"],
            "hero_event_id": raw_eval["hero_event_id"],
            "hero_true_miss_km": raw_eval["hero_true_miss_km"],
            "hero_true_t_sec": raw_eval["hero_true_t_sec"],
            "primary_mode": primary_mode,
            "by_mode": enriched_by_mode,
        },
        sources,
    )


def _compute_anomalies_metrics(
    src_dir: Path, out_dir: Path
) -> Tuple[Dict[str, object], Dict[str, Optional[str]]]:
    """Score C2 anomalies.csv against MANOEUVRE events in events.csv."""
    anom_path = out_dir / "anomalies.csv"
    events_path = src_dir / "events.csv"
    sources: Dict[str, Optional[str]] = {
        "anomalies_csv": str(anom_path) if anom_path.exists() else None,
    }

    missing = [
        name
        for name, p in [("anomalies.csv", anom_path), ("events.csv", events_path)]
        if not p.exists()
    ]
    if missing:
        return (
            {
                "available": False,
                "unavailable_reason": f"Missing required file(s): {', '.join(missing)}.",
                "primary_method": None,
                "by_method": {},
            },
            sources,
        )

    anom_df = pd.read_csv(anom_path)
    events_df = pd.read_csv(events_path)

    methods = (
        sorted(anom_df["method"].dropna().astype(str).unique().tolist())
        if not anom_df.empty and "method" in anom_df.columns
        else ["RULE_3SIGMA"]
    )
    by_method: Dict[str, Dict[str, object]] = {}
    for m in methods:
        by_method[m] = c2_anomaly.evaluate_anomalies(anom_df, events_df, method_filter=m)

    primary = "RULE_3SIGMA" if "RULE_3SIGMA" in by_method else methods[0]
    return (
        {
            "available": True,
            "unavailable_reason": None,
            "primary_method": primary,
            "by_method": by_method,
        },
        sources,
    )


def _compute_scheduler_metrics(
    src_dir: Path, out_dir: Path, seed: int = config.SEED
) -> Tuple[Dict[str, object], Dict[str, Optional[str]]]:
    """Evaluate C3 schedule.csv (Greedy) vs Random and Round-Robin baselines."""
    sched_path = out_dir / "schedule.csv"
    lc_path = src_dir / "lidar_candidates.parquet"
    conj_path = src_dir / "conjunctions.csv"
    tracks_path = src_dir / "tracks.parquet"
    events_path = src_dir / "events.csv"
    truth_path = src_dir / "truth.parquet"

    sources: Dict[str, Optional[str]] = {
        "schedule_csv": str(sched_path) if sched_path.exists() else None,
        "lidar_candidates_parquet": str(lc_path) if lc_path.exists() else None,
    }

    missing = [
        name
        for name, p in [
            ("lidar_candidates.parquet", lc_path),
            ("conjunctions.csv", conj_path),
            ("tracks.parquet", tracks_path),
        ]
        if not p.exists()
    ]
    if missing:
        return (
            {
                "available": False,
                "unavailable_reason": f"Missing required file(s): {', '.join(missing)}.",
                "strategies": {},
                "greedy_vs_random_return_gain": None,
                "greedy_vs_round_robin_return_gain": None,
            },
            sources,
        )

    lc_df = pd.read_parquet(lc_path)
    conj_df = pd.read_csv(conj_path)
    tracks_df = pd.read_parquet(tracks_path)
    events_df = pd.read_csv(events_path) if events_path.exists() else None
    truth_df = pd.read_parquet(truth_path) if truth_path.exists() else None

    # Use persisted schedule.csv for GREEDY_PRIORITY when present; else run scheduler
    if sched_path.exists():
        greedy_sched = pd.read_csv(sched_path)
    else:
        greedy_sched = c3_scheduler.schedule_greedy(lc_df, conj_df, tracks_df)

    random_sched = c3_scheduler.schedule_random(lc_df, seed=seed)
    rr_sched = c3_scheduler.schedule_round_robin(lc_df)

    strategies = {
        "GREEDY_PRIORITY": c3_scheduler.evaluate_schedule(
            greedy_sched,
            lc_df,
            conj_df,
            tracks_df,
            events_df=events_df,
            truth_df=truth_df,
            strategy_name="GREEDY_PRIORITY",
        ),
        "RANDOM": c3_scheduler.evaluate_schedule(
            random_sched,
            lc_df,
            conj_df,
            tracks_df,
            events_df=events_df,
            truth_df=truth_df,
            strategy_name="RANDOM",
        ),
        "ROUND_ROBIN": c3_scheduler.evaluate_schedule(
            rr_sched,
            lc_df,
            conj_df,
            tracks_df,
            events_df=events_df,
            truth_df=truth_df,
            strategy_name="ROUND_ROBIN",
        ),
    }

    g_ret = int(strategies["GREEDY_PRIORITY"]["high_risk_lidar_returns"])
    r_ret = int(strategies["RANDOM"]["high_risk_lidar_returns"])
    rr_ret = int(strategies["ROUND_ROBIN"]["high_risk_lidar_returns"])

    return (
        {
            "available": True,
            "unavailable_reason": None,
            "strategies": strategies,
            "greedy_vs_random_return_gain": int(g_ret - r_ret),
            "greedy_vs_round_robin_return_gain": int(g_ret - rr_ret),
        },
        sources,
    )


def _compute_explanations_metrics(
    out_dir: Path,
) -> Tuple[Dict[str, object], Dict[str, Optional[str]]]:
    """Summarize C4 explanations.json coverage."""
    expl_path = out_dir / "explanations.json"
    sources: Dict[str, Optional[str]] = {
        "explanations_json": str(expl_path) if expl_path.exists() else None,
    }
    if not expl_path.exists():
        return (
            {
                "available": False,
                "unavailable_reason": "Missing data/out/explanations.json.",
                "n_explained_alerts": None,
                "status_counts": {},
            },
            sources,
        )

    raw = json.loads(expl_path.read_text(encoding="utf-8"))
    status_counts: Dict[str, int] = {}
    for entry in raw.values():
        st = str(entry.get("facts", {}).get("status", "UNKNOWN"))
        status_counts[st] = status_counts.get(st, 0) + 1

    return (
        {
            "available": True,
            "unavailable_reason": None,
            "n_explained_alerts": int(len(raw)),
            "status_counts": dict(sorted(status_counts.items())),
        },
        sources,
    )


def _compute_triage_metrics(
    src_dir: Path, out_dir: Path, seed: int = config.SEED, is_temp_sample: bool = False
) -> Tuple[Dict[str, object], Dict[str, Optional[str]]]:
    """Load C5 triage_evaluation.json or evaluate live if inputs exist."""
    triage_path = out_dir / "triage_evaluation.json"
    sources: Dict[str, Optional[str]] = {
        "triage_evaluation_json": str(triage_path) if triage_path.exists() else None,
    }

    if triage_path.exists():
        raw = json.loads(triage_path.read_text(encoding="utf-8"))
        return (
            {
                "available": True,
                "unavailable_reason": None,
                "source": "triage_evaluation.json",
                "selected_learned_model": raw.get("selected_learned_model"),
                "learned_beats_prob_rule": raw.get("learned_beats_prob_rule"),
                "recommended_default_method": raw.get("recommended_default_method"),
                "selection_rationale": raw.get("selection_rationale"),
                "event_matching_summary": raw.get("event_matching_summary"),
                "split_summary": raw.get("split_summary"),
                "train_cv_selection": raw.get("train_cv_selection"),
                "test_comparison_row_level": raw.get("test_comparison_row_level"),
                "test_comparison_encounter_level": raw.get("test_comparison_encounter_level"),
            },
            sources,
        )

    conj_path = src_dir / "conjunctions.csv"
    events_path = src_dir / "events.csv"
    tracks_path = src_dir / "tracks.parquet"
    if conj_path.exists() and events_path.exists():
        try:
            conj_df = pd.read_csv(conj_path)
            events_df = pd.read_csv(events_path)
            tracks_df = pd.read_parquet(tracks_path) if tracks_path.exists() else None
            _, raw = c5_triage.train_and_evaluate_triage(
                conj_df,
                events_df,
                tracks_df=tracks_df,
                seed=seed,
                is_temp_sample_data=is_temp_sample,
            )
            sources["triage_evaluation_json"] = "computed_live"
            return (
                {
                    "available": True,
                    "unavailable_reason": None,
                    "source": "computed_live",
                    "selected_learned_model": raw.get("selected_learned_model"),
                    "learned_beats_prob_rule": raw.get("learned_beats_prob_rule"),
                    "recommended_default_method": raw.get("recommended_default_method"),
                    "selection_rationale": raw.get("selection_rationale"),
                    "event_matching_summary": raw.get("event_matching_summary"),
                    "split_summary": raw.get("split_summary"),
                    "train_cv_selection": raw.get("train_cv_selection"),
                    "test_comparison_row_level": raw.get("test_comparison_row_level"),
                    "test_comparison_encounter_level": raw.get("test_comparison_encounter_level"),
                },
                sources,
            )
        except c5_triage.InsufficientDataError as exc:
            return (
                {
                    "available": False,
                    "unavailable_reason": str(exc),
                    "source": None,
                    "selected_learned_model": None,
                    "learned_beats_prob_rule": None,
                    "recommended_default_method": "PROB_RULE",
                    "selection_rationale": str(exc),
                    "event_matching_summary": None,
                    "split_summary": None,
                    "train_cv_selection": None,
                    "test_comparison_row_level": None,
                    "test_comparison_encounter_level": None,
                },
                sources,
            )

    return (
        {
            "available": False,
            "unavailable_reason": "Missing triage_evaluation.json and required conjunctions.csv / events.csv.",
            "source": None,
            "selected_learned_model": None,
            "learned_beats_prob_rule": None,
            "recommended_default_method": "PROB_RULE",
            "selection_rationale": None,
            "event_matching_summary": None,
            "split_summary": None,
            "train_cv_selection": None,
            "test_comparison_row_level": None,
            "test_comparison_encounter_level": None,
        },
        sources,
    )


def _assemble_hero_section(
    alerts_sec: Dict[str, object], scheduler_sec: Dict[str, object]
) -> Dict[str, object]:
    """Consolidate HERO conjunction lead time and pre-TCA LiDAR metrics."""
    if not alerts_sec["available"] and not scheduler_sec["available"]:
        return {
            "available": False,
            "unavailable_reason": "Neither alerts nor scheduler evaluation data available.",
            "hero_event_id": None,
            "hero_true_miss_km": None,
            "hero_true_t_sec": None,
            "alert_lead_time_min_by_mode_and_method": {},
            "scheduler_pre_tca_hits": {},
            "scheduler_first_lidar_lead_time_min": {},
            "scheduler_alert_lead_time_min": {},
        }

    lead_by_mode: Dict[str, Dict[str, Optional[float]]] = {}
    if alerts_sec["available"]:
        for mode, methods in alerts_sec["by_mode"].items():
            lead_by_mode[mode] = {
                m_name: stats.get("hero_lead_time_min") for m_name, stats in methods.items()
            }

    pre_hits: Dict[str, Optional[int]] = {}
    first_lidar_lead: Dict[str, Optional[float]] = {}
    sched_alert_lead: Dict[str, Optional[float]] = {}
    if scheduler_sec["available"]:
        for strat, stats in scheduler_sec["strategies"].items():
            pre_hits[strat] = stats.get("hero_lidar_returns_pre_tca")
            first_lidar_lead[strat] = stats.get("hero_first_lidar_lead_time_min")
            sched_alert_lead[strat] = stats.get("hero_alert_lead_time_min")

    return {
        "available": True,
        "unavailable_reason": None,
        "hero_event_id": alerts_sec.get("hero_event_id"),
        "hero_true_miss_km": alerts_sec.get("hero_true_miss_km"),
        "hero_true_t_sec": alerts_sec.get("hero_true_t_sec"),
        "alert_lead_time_min_by_mode_and_method": lead_by_mode,
        "scheduler_pre_tca_hits": pre_hits,
        "scheduler_first_lidar_lead_time_min": first_lidar_lead,
        "scheduler_alert_lead_time_min": sched_alert_lead,
    }


def _build_assumptions_list(is_temp_sample: bool) -> List[str]:
    """Build explicit, judge-ready list of key assumptions and honest limitations."""
    items: List[str] = []
    if is_temp_sample:
        items.append(
            "TEMPORARY SAMPLE DATA WARNING: Current numbers come from data/sample/ "
            "(20 synthetic circular-orbit objects over 2 hours, SEED=42) for pipeline "
            "verification only — NOT real operational performance or final evaluation results."
        )
    items.extend(
        [
            "Simulated sensors only: Radar, Optical, and LiDAR measurements are simulated "
            "from Bengaluru ground station (12.9716 N, 77.5946 E, 0.9 km). RedVoltage SDA "
            "provides a catalogue-driven, near-real-time tracking picture — NOT live sensor tracking.",
            "Public orbital catalogue separation: In the full pipeline, base orbits come from "
            "public CelesTrak OMM JSON catalogues propagated with SGP4, while sensor observations "
            "and planted debris/manoeuvres/decoys are simulated.",
            "Strict ground-truth separation: Ground-truth files (events.csv and truth.parquet) "
            "are used exclusively for post-hoc evaluation and supervised label creation in C5 — "
            "never as inputs to alerting (C1), anomaly detection (C2), scheduling (C3), "
            "explanations (C4), or ML inference features (C5).",
            "Reproducibility: Fixed random seed SEED=42 and fixed UTC epoch "
            f"START_UTC={config.START_UTC} ensure repeatable runs.",
            "LiDAR scheduling constraint: Single steerable laser beam limited to at most one "
            f"target per {config.LIDAR_SLOT_S}-second slot with ~10% missed returns. "
            "Counterfactual RMS comparisons for RANDOM and ROUND_ROBIN baselines use an "
            "inverse-variance 2-body propagation proxy (official FUSED_LIDAR tracking RMS comes "
            "from Role B's metrics_tracking.json).",
            "Learned triage conservatism: Event-level 70/30 split prevents leakage across modes "
            "and epochs; PROB_RULE remains the deterministic safety default whenever ML models "
            "do not strictly outperform PROB_RULE on held-out TEST events.",
        ]
    )
    return items


# ---------------------------------------------------------------------------
# Dark-background presentation plot generation (docs/plots/)
# ---------------------------------------------------------------------------
def _apply_dark_style(fig: plt.Figure, axes: List[plt.Axes], is_temp_sample: bool) -> None:
    """Apply consistent dark background, crisp grids, and large readable fonts."""
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_COLOR, labelsize=12)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color(TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.grid(axis="y", color=GRID_COLOR, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

    if is_temp_sample:
        fig.text(
            0.5,
            0.01,
            "TEMPORARY DEVELOPMENT SAMPLE DATA (data/sample/) — CODE VERIFICATION ONLY, NOT FINAL EVALUATION RESULTS",
            ha="center",
            va="bottom",
            fontsize=10,
            color=PALETTE["amber"],
            style="italic",
        )


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.2f}") -> None:
    """Place clean value labels above bars."""
    for bar in bars:
        h = bar.get_height()
        if np.isfinite(h):
            ax.annotate(
                fmt.format(h),
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11,
                color=TEXT_COLOR,
                fontweight="bold",
            )


def _plot_rms_error(
    tracking_sec: Dict[str, object], out_path: Path, is_temp_sample: bool
) -> Optional[Path]:
    """Plot 1: RMS position error CAT_ONLY vs FUSED_NO_LIDAR vs FUSED_LIDAR."""
    if not tracking_sec["available"]:
        return None
    overall = tracking_sec.get("rms_position_error_km_overall") or {}
    lidar_only = tracking_sec.get("rms_position_error_km_lidar_objects") or {}
    modes = [m for m in ("CAT_ONLY", "FUSED_NO_LIDAR", "FUSED_LIDAR") if m in overall]
    if not modes:
        return None

    x = np.arange(len(modes))
    width = 0.35
    overall_vals = [float(overall[m]) if overall.get(m) is not None else np.nan for m in modes]
    lidar_vals = [float(lidar_only[m]) if lidar_only.get(m) is not None else np.nan for m in modes]

    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - width / 2, overall_vals, width, label="All Objects", color=PALETTE["blue"])
    b2 = ax.bar(
        x + width / 2, lidar_vals, width, label="LiDAR-Tracked Objects", color=PALETTE["teal"]
    )
    _annotate_bars(ax, b1, fmt="{:.3f}")
    _annotate_bars(ax, b2, fmt="{:.3f}")

    ax.set_title("Tracking RMS Position Error by Fusion Mode", fontsize=16, fontweight="bold", pad=14)
    ax.set_ylabel("3D RMS Position Error (km)", fontsize=13)
    ax.set_xlabel("Tracking Mode", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=12)
    ymax = float(np.nanmax(overall_vals + lidar_vals))
    ax.set_ylim(0, ymax * 1.22 if ymax > 0 else 1.0)
    leg = ax.legend(fontsize=12, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    leg.get_frame().set_alpha(0.95)

    _apply_dark_style(fig, [ax], is_temp_sample)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return out_path


def _plot_false_alerts(
    alerts_sec: Dict[str, object],
    triage_sec: Dict[str, object],
    out_path: Path,
    is_temp_sample: bool,
) -> Optional[Path]:
    """Plot 2: False alerts & missed real events by method (all-encounter + C5 TEST split)."""
    if not alerts_sec["available"]:
        return None
    pmode = alerts_sec.get("primary_mode")
    if pmode is None or pmode not in alerts_sec["by_mode"]:
        return None

    mode_stats = alerts_sec["by_mode"][pmode]
    methods = [m for m in ("BASELINE_5KM", "PROB_RULE", "LEARNED") if m in mode_stats]
    if not methods:
        return None

    has_triage_test = bool(
        triage_sec.get("available") and triage_sec.get("test_comparison_encounter_level")
    )
    ncols = 2 if has_triage_test else 1
    fig, axes = plt.subplots(1, ncols, figsize=(13 if has_triage_test else 9, 6))
    ax_list = list(axes) if isinstance(axes, np.ndarray) else [axes]

    # Panel A: Full-run encounter-level alerts in primary mode
    ax0 = ax_list[0]
    x = np.arange(len(methods))
    w = 0.35
    fp_vals = [int(mode_stats[m]["false_alerts"]) for m in methods]
    fn_vals = [int(mode_stats[m]["missed_real_events"]) for m in methods]
    b1 = ax0.bar(x - w / 2, fp_vals, w, label="False Alerts", color=PALETTE["red"])
    b2 = ax0.bar(x + w / 2, fn_vals, w, label="Missed Real Events", color=PALETTE["amber"])
    _annotate_bars(ax0, b1, fmt="{:.0f}")
    _annotate_bars(ax0, b2, fmt="{:.0f}")
    ax0.set_title(f"Alerts vs Truth ({pmode} Mode)", fontsize=14, fontweight="bold", pad=12)
    ax0.set_ylabel("Encounter Count", fontsize=13)
    ax0.set_xticks(x)
    ax0.set_xticklabels(methods, fontsize=11)
    ymax0 = max(fp_vals + fn_vals + [1])
    ax0.set_ylim(0, ymax0 * 1.28)
    ax0.legend(fontsize=11, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # Panel B: C5 Held-out TEST split comparison (all 4 methods)
    if has_triage_test:
        ax1 = ax_list[1]
        t_comp = triage_sec["test_comparison_encounter_level"]
        t_methods = [
            m
            for m in ("BASELINE_5KM", "PROB_RULE", "LogisticRegression", "GradientBoosting")
            if m in t_comp
        ]
        x1 = np.arange(len(t_methods))
        t_fp = [int(t_comp[m]["false_alerts"]) for m in t_methods]
        t_fn = [int(t_comp[m]["missed_real"]) for m in t_methods]
        b3 = ax1.bar(x1 - w / 2, t_fp, w, label="TEST False Alerts", color=PALETTE["red"])
        b4 = ax1.bar(x1 + w / 2, t_fn, w, label="TEST Missed Real", color=PALETTE["amber"])
        _annotate_bars(ax1, b3, fmt="{:.0f}")
        _annotate_bars(ax1, b4, fmt="{:.0f}")
        ax1.set_title("Held-Out TEST Split Comparison (All Modes)", fontsize=14, fontweight="bold", pad=12)
        ax1.set_ylabel("TEST Encounter Count", fontsize=13)
        ax1.set_xticks(x1)
        ax1.set_xticklabels(
            [m.replace("LogisticRegression", "LogReg").replace("GradientBoosting", "GradBoost") for m in t_methods],
            fontsize=11,
        )
        ymax1 = max(t_fp + t_fn + [1])
        ax1.set_ylim(0, ymax1 * 1.28)
        ax1.legend(fontsize=11, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    fig.suptitle("False Alerts & Missed Real Events by Method", fontsize=16, fontweight="bold", color=TEXT_COLOR)
    _apply_dark_style(fig, ax_list, is_temp_sample)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return out_path


def _plot_anomaly_performance(
    anomalies_sec: Dict[str, object], out_path: Path, is_temp_sample: bool
) -> Optional[Path]:
    """Plot 3: Anomaly detection counts/rate and per-manoeuvre detection delay."""
    if not anomalies_sec["available"]:
        return None
    pm = anomalies_sec.get("primary_method")
    if pm is None or pm not in anomalies_sec["by_method"]:
        return None
    stats = anomalies_sec["by_method"][pm]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.8))

    # Panel A: Detected vs Missed vs False Positives
    cats = ["Detected\nManoeuvres", "Missed\nManoeuvres", "False\nPositives"]
    vals = [
        int(stats["n_detected"]),
        int(stats["n_missed"]),
        int(stats["false_positives"]),
    ]
    colors = [PALETTE["teal"], PALETTE["amber"], PALETTE["red"]]
    bars0 = ax0.bar(cats, vals, color=colors, width=0.55)
    _annotate_bars(ax0, bars0, fmt="{:.0f}")
    rate_str = (
        f"{stats['detection_rate'] * 100:.1f}%"
        if stats["detection_rate"] is not None
        else "N/A"
    )
    ax0.set_title(f"Detection Outcomes ({pm}, Rate = {rate_str})", fontsize=14, fontweight="bold", pad=12)
    ax0.set_ylabel("Event Count", fontsize=13)
    ax0.set_ylim(0, max(vals + [1]) * 1.32)

    # Panel B: Detection delay per detected manoeuvre (minutes)
    det_events = stats.get("detected_events") or []
    if det_events:
        labels = [f"Obj {e['object_id']}\n(Ev {e['event_id']})" for e in det_events]
        delays = [float(e["delay_min"]) for e in det_events]
        bars1 = ax1.bar(labels, delays, color=PALETTE["blue"], width=0.5)
        _annotate_bars(ax1, bars1, fmt="{:.1f}m")
        avg_d = stats.get("avg_detection_delay_min")
        if avg_d is not None:
            ax1.axhline(
                float(avg_d),
                color=PALETTE["cyan"],
                linestyle="--",
                linewidth=2,
                label=f"Avg Delay: {float(avg_d):.1f} min",
            )
            ax1.legend(fontsize=11, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
        ax1.set_ylim(0, max(delays + [1.0]) * 1.30)
    else:
        ax1.text(
            0.5,
            0.5,
            "No detected manoeuvres",
            ha="center",
            va="center",
            fontsize=13,
            color=MUTED_TEXT,
            transform=ax1.transAxes,
        )
    ax1.set_title("Detection Delay per Manoeuvre", fontsize=14, fontweight="bold", pad=12)
    ax1.set_ylabel("Delay After Manoeuvre (min)", fontsize=13)

    fig.suptitle("Manoeuvre Anomaly Detection Performance", fontsize=16, fontweight="bold", color=TEXT_COLOR)
    _apply_dark_style(fig, [ax0, ax1], is_temp_sample)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return out_path


def _plot_scheduler_comparison(
    scheduler_sec: Dict[str, object], out_path: Path, is_temp_sample: bool
) -> Optional[Path]:
    """Plot 4: Cost-aware Greedy LiDAR scheduler vs Random vs Round-Robin."""
    if not scheduler_sec["available"]:
        return None
    strats = scheduler_sec.get("strategies") or {}
    names = [s for s in ("GREEDY_PRIORITY", "RANDOM", "ROUND_ROBIN") if s in strats]
    if not names:
        return None

    short_labels = ["Greedy\nPriority", "Random\nBaseline", "Round-Robin\nBaseline"][: len(names)]
    hr_returns = [int(strats[s]["high_risk_lidar_returns"]) for s in names]
    hr_shares = [float(strats[s]["high_risk_return_share"]) * 100.0 for s in names]
    hr_rms = [
        float(strats[s]["high_risk_rms_error_km"])
        if strats[s].get("high_risk_rms_error_km") is not None
        else np.nan
        for s in names
    ]
    no_lidar_rms = strats[names[0]].get("baseline_no_lidar_rms_error_km")

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.8))
    bar_colors = [PALETTE["teal"], PALETTE["blue"], PALETTE["purple"]][: len(names)]

    # Panel A: High-risk LiDAR returns
    b0 = ax0.bar(short_labels, hr_returns, color=bar_colors, width=0.52)
    for bar, ret, share in zip(b0, hr_returns, hr_shares):
        ax0.annotate(
            f"{ret}\n({share:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            color=TEXT_COLOR,
            fontweight="bold",
        )
    ax0.set_title("High-Risk LiDAR Returns (Count & Share)", fontsize=14, fontweight="bold", pad=12)
    ax0.set_ylabel("Detected LiDAR Returns on High-Risk Objects", fontsize=12)
    ax0.set_ylim(0, max(hr_returns + [1]) * 1.32)

    # Panel B: High-risk RMS error comparison
    if np.isfinite(hr_rms).any():
        b1 = ax1.bar(short_labels, hr_rms, color=bar_colors, width=0.52)
        _annotate_bars(ax1, b1, fmt="{:.4f}")
        if no_lidar_rms is not None:
            ax1.axhline(
                float(no_lidar_rms),
                color=PALETTE["red"],
                linestyle="--",
                linewidth=2,
                label=f"No-LiDAR Baseline ({float(no_lidar_rms):.4f} km)",
            )
            ax1.legend(fontsize=11, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
        ymin = max(0.0, float(np.nanmin(hr_rms)) * 0.90)
        ymax = max(
            float(np.nanmax(hr_rms)),
            float(no_lidar_rms) if no_lidar_rms is not None else 0.0,
        ) * 1.08
        ax1.set_ylim(ymin, ymax if ymax > ymin else ymin + 0.1)
    else:
        ax1.text(
            0.5,
            0.5,
            "Truth RMS data unavailable",
            ha="center",
            va="center",
            fontsize=13,
            color=MUTED_TEXT,
            transform=ax1.transAxes,
        )
    ax1.set_title("High-Risk Object RMS Error (Proxy Fusion)", fontsize=14, fontweight="bold", pad=12)
    ax1.set_ylabel("3D RMS Position Error (km)", fontsize=12)

    fig.suptitle("LiDAR Scheduler Comparison: Greedy vs Random vs Round-Robin", fontsize=16, fontweight="bold", color=TEXT_COLOR)
    _apply_dark_style(fig, [ax0, ax1], is_temp_sample)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return out_path


def _plot_hero_lead_time(
    hero_sec: Dict[str, object], out_path: Path, is_temp_sample: bool
) -> Optional[Path]:
    """Plot 5: HERO conjunction alert lead time across modes/methods & pre-TCA LiDAR hits."""
    if not hero_sec["available"]:
        return None
    lead_map = hero_sec.get("alert_lead_time_min_by_mode_and_method") or {}
    pre_hits = hero_sec.get("scheduler_pre_tca_hits") or {}
    if not lead_map and not pre_hits:
        return None

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.8))

    # Panel A: Alert lead time across modes and methods
    modes = [m for m in ("CAT_ONLY", "FUSED_NO_LIDAR", "FUSED_LIDAR") if m in lead_map]
    methods = ["BASELINE_5KM", "PROB_RULE", "LEARNED"]
    methods = [m for m in methods if any(m in lead_map[md] for md in modes)]
    if modes and methods:
        x = np.arange(len(modes))
        w = 0.25
        m_colors = {
            "BASELINE_5KM": PALETTE["red"],
            "PROB_RULE": PALETTE["teal"],
            "LEARNED": PALETTE["blue"],
        }
        all_vals: List[float] = []
        for idx, meth in enumerate(methods):
            offset = (idx - (len(methods) - 1) / 2.0) * w
            vals = [
                float(lead_map[md].get(meth))
                if lead_map[md].get(meth) is not None
                else 0.0
                for md in modes
            ]
            all_vals.extend(vals)
            bars = ax0.bar(x + offset, vals, w, label=meth, color=m_colors.get(meth, PALETTE["purple"]))
            for bar, md in zip(bars, modes):
                raw_v = lead_map[md].get(meth)
                lbl = f"{float(raw_v):.0f}m" if raw_v is not None else "Miss"
                ax0.annotate(
                    lbl,
                    xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    color=TEXT_COLOR if raw_v is not None else PALETTE["amber"],
                    fontweight="bold",
                )
        ax0.set_xticks(x)
        ax0.set_xticklabels(modes, fontsize=11)
        ax0.set_ylim(0, max(all_vals + [10.0]) * 1.40)
        ax0.legend(
            fontsize=10,
            ncol=len(methods),
            loc="upper center",
            facecolor=PANEL_BG,
            edgecolor=GRID_COLOR,
            labelcolor=TEXT_COLOR,
        )
    else:
        ax0.text(0.5, 0.5, "Alert lead-time data unavailable", ha="center", va="center", color=MUTED_TEXT, transform=ax0.transAxes)
    ax0.set_title("HERO Alert Lead Time (Before True TCA)", fontsize=14, fontweight="bold", pad=12)
    ax0.set_ylabel("Warning Lead Time (minutes)", fontsize=12)

    # Panel B: Pre-TCA HERO LiDAR returns by scheduling strategy
    s_names = [s for s in ("GREEDY_PRIORITY", "RANDOM", "ROUND_ROBIN") if s in pre_hits and pre_hits[s] is not None]
    if s_names:
        s_labels = ["Greedy\nPriority", "Random\nBaseline", "Round-Robin\nBaseline"][: len(s_names)]
        hits = [int(pre_hits[s]) for s in s_names]
        b1 = ax1.bar(
            s_labels,
            hits,
            color=[PALETTE["teal"], PALETTE["blue"], PALETTE["purple"]][: len(s_names)],
            width=0.52,
        )
        _annotate_bars(ax1, b1, fmt="{:.0f}")
        ax1.set_ylim(0, max(hits + [1]) * 1.28)
    else:
        ax1.text(0.5, 0.5, "Scheduler HERO data unavailable", ha="center", va="center", color=MUTED_TEXT, transform=ax1.transAxes)
    ax1.set_title("HERO Pre-TCA Detected LiDAR Returns", fontsize=14, fontweight="bold", pad=12)
    ax1.set_ylabel("Detected LiDAR Returns Before TCA", fontsize=12)

    hero_id = hero_sec.get("hero_event_id")
    hero_miss = hero_sec.get("hero_true_miss_km")
    miss_note = f" (True Miss: {hero_miss:.2f} km)" if hero_miss is not None else ""
    fig.suptitle(
        f"HERO Conjunction (Event {hero_id}){miss_note} — Lead Time & LiDAR Coverage",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    _apply_dark_style(fig, [ax0, ax1], is_temp_sample)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)
    return out_path


def generate_all_plots(
    metrics: Dict[str, object], plots_dir: Path = config.PLOTS_DIR
) -> Dict[str, Optional[str]]:
    """Generate the 5 evaluation plots in `plots_dir` and return relative/string paths."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    is_temp = bool(metrics["metadata"]["is_temp_sample_data"])

    specs = [
        (
            "rms_error_comparison",
            plots_dir / "01_rms_error_comparison.png",
            lambda p: _plot_rms_error(metrics["tracking"], p, is_temp),
        ),
        (
            "false_alerts_comparison",
            plots_dir / "02_false_alerts_comparison.png",
            lambda p: _plot_false_alerts(metrics["alerts"], metrics["triage"], p, is_temp),
        ),
        (
            "anomaly_detection_performance",
            plots_dir / "03_anomaly_detection_performance.png",
            lambda p: _plot_anomaly_performance(metrics["anomalies"], p, is_temp),
        ),
        (
            "scheduler_comparison",
            plots_dir / "04_scheduler_comparison.png",
            lambda p: _plot_scheduler_comparison(metrics["scheduler"], p, is_temp),
        ),
        (
            "hero_lead_time_comparison",
            plots_dir / "05_hero_lead_time_comparison.png",
            lambda p: _plot_hero_lead_time(metrics["hero_event"], p, is_temp),
        ),
    ]

    result: Dict[str, Optional[str]] = {}
    for key, path, fn in specs:
        written = fn(path)
        if written is not None:
            try:
                rel = written.resolve().relative_to(REPO_ROOT.resolve())
                result[key] = str(rel)
            except ValueError:
                result[key] = str(written)
        else:
            result[key] = None
    return result


def build_metrics_report(
    input_dir: Path,
    output_dir: Path,
    plots_dir: Optional[Path] = config.PLOTS_DIR,
    is_temp_sample: bool = False,
    seed: int = config.SEED,
) -> Dict[str, object]:
    """Aggregate all available C1–C5 and tracking metrics into the canonical metrics.json dict."""
    src_dir = Path(input_dir)
    out_dir = Path(output_dir)

    tracking_sec, src_t = _compute_tracking_metrics(src_dir)
    alerts_sec, src_a = _compute_alerts_metrics(src_dir, out_dir)
    anomalies_sec, src_an = _compute_anomalies_metrics(src_dir, out_dir)
    scheduler_sec, src_s = _compute_scheduler_metrics(src_dir, out_dir, seed=seed)
    explanations_sec, src_e = _compute_explanations_metrics(out_dir)
    triage_sec, src_tr = _compute_triage_metrics(
        src_dir, out_dir, seed=seed, is_temp_sample=is_temp_sample
    )
    hero_sec = _assemble_hero_section(alerts_sec, scheduler_sec)

    all_sources = {}
    for d in (src_t, src_a, src_an, src_s, src_e, src_tr):
        all_sources.update(d)

    section_map = {
        "tracking": tracking_sec,
        "alerts": alerts_sec,
        "anomalies": anomalies_sec,
        "scheduler": scheduler_sec,
        "explanations": explanations_sec,
        "triage": triage_sec,
        "hero_event": hero_sec,
    }
    unavailable_sections = [k for k, v in section_map.items() if not v["available"]]

    provenance = (
        "TEMPORARY_SAMPLE_DATA_DEV_ONLY"
        if is_temp_sample
        else "PIPELINE_SIMULATED_SENSORS_CATALOGUE_DRIVEN"
    )
    provenance_warning = (
        "TEMPORARY SAMPLE DATA (data/sample/): Metrics are for pipeline verification only "
        "and MUST NOT be reported as real operational performance or final evaluation results."
        if is_temp_sample
        else "Simulated sensor observations fused with public orbital catalogue data "
        "(catalogue-driven, near-real-time tracking picture — not live sensor tracking)."
    )

    metrics: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "seed": int(seed),
            "start_utc": config.START_UTC,
            "screen_radius_km": float(config.SCREEN_RADIUS_KM),
            "baseline_rule_km": float(config.BASELINE_RULE_KM),
            "lidar_slot_s": int(config.LIDAR_SLOT_S),
            "is_temp_sample_data": bool(is_temp_sample),
            "data_provenance": provenance,
            "provenance_warning": provenance_warning,
            "source_files_used": all_sources,
            "unavailable_sections": unavailable_sections,
        },
        "tracking": tracking_sec,
        "alerts": alerts_sec,
        "anomalies": anomalies_sec,
        "scheduler": scheduler_sec,
        "explanations": explanations_sec,
        "triage": triage_sec,
        "hero_event": hero_sec,
        "assumptions_and_limitations": _build_assumptions_list(is_temp_sample),
        "plots": {},
    }

    if plots_dir is not None:
        metrics["plots"] = generate_all_plots(metrics, plots_dir=plots_dir)
    else:
        metrics["plots"] = {
            "rms_error_comparison": None,
            "false_alerts_comparison": None,
            "anomaly_detection_performance": None,
            "scheduler_comparison": None,
            "hero_lead_time_comparison": None,
        }

    return metrics


def run_sanity_checks(
    metrics: Dict[str, object], plots_base_dir: Optional[Path] = REPO_ROOT
) -> List[str]:
    """Run 3+ core sanity checks on generated metrics.json and plots."""
    checks: List[str] = []

    # Check 1: Strict JSON validity (no NaN/Inf) and exact top-level schema keys
    json.dumps(metrics, allow_nan=False)
    missing_keys = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in metrics]
    assert not missing_keys, f"metrics.json missing required top-level keys: {missing_keys}"
    checks.append(
        f"[PASS] Schema & strict JSON check: all {len(REQUIRED_TOP_LEVEL_KEYS)} top-level keys present with zero NaN/Inf."
    )

    # Check 2: Metric bounds & zero event overlap in C5 triage
    if metrics["alerts"]["available"]:
        for mode, methods in metrics["alerts"]["by_mode"].items():
            for meth, st in methods.items():
                assert st["false_alerts"] >= 0 and st["missed_real_events"] >= 0
                for rate_key in ("precision", "recall", "f1"):
                    val = st[rate_key]
                    if val is not None:
                        assert 0.0 <= val <= 1.0, f"{mode}/{meth} {rate_key} out of [0,1]: {val}"
    if metrics["anomalies"]["available"]:
        for meth, st in metrics["anomalies"]["by_method"].items():
            if st["detection_rate"] is not None:
                assert 0.0 <= st["detection_rate"] <= 1.0
            assert st["false_positives"] >= 0
    if metrics["scheduler"]["available"]:
        for strat, st in metrics["scheduler"]["strategies"].items():
            assert 0.0 <= st["high_risk_return_share"] <= 1.0
            assert st["high_risk_lidar_returns"] >= 0
    if metrics["triage"]["available"]:
        assert metrics["triage"]["split_summary"]["event_overlap_count"] == 0, (
            "Event leakage detected in triage metrics!"
        )
    checks.append(
        "[PASS] Metric bounds & integrity check: all rates in [0, 1], counts >= 0, and 0 train/test event overlap."
    )

    # Check 3: Generated plot files exist and are non-empty PNGs; assumptions list non-empty
    assert len(metrics["assumptions_and_limitations"]) >= 5, (
        "assumptions_and_limitations must document key assumptions and honest limitations."
    )
    n_plots = 0
    for plot_key, plot_path_str in metrics["plots"].items():
        if plot_path_str is not None:
            p = Path(plot_path_str)
            if not p.is_absolute() and plots_base_dir is not None:
                p = plots_base_dir / p
            assert p.exists() and p.stat().st_size > 1000, (
                f"Plot '{plot_key}' missing or empty at {p}."
            )
            n_plots += 1
    checks.append(
        f"[PASS] Plots & provenance check: {n_plots} PNG plot(s) verified on disk and "
        f"{len(metrics['assumptions_and_limitations'])} assumptions documented."
    )

    return checks


def resolve_source_dir(requested_dir: Optional[Path]) -> Tuple[Path, bool]:
    """Resolve directory containing Role A/B tables (`conjunctions.csv` / `events.csv`)."""
    if requested_dir is not None:
        in_dir = Path(requested_dir)
        is_sample = in_dir.resolve() == config.SAMPLE_DIR.resolve()
        return in_dir, is_sample

    if (config.OUT_DIR / "conjunctions.csv").exists() or (config.OUT_DIR / "events.csv").exists():
        return config.OUT_DIR, False

    if (config.SAMPLE_DIR / "conjunctions.csv").exists():
        return config.SAMPLE_DIR, True

    return config.OUT_DIR, False


def run_c6_pipeline(
    input_dir: Optional[Path] = None,
    output_dir: Path = config.OUT_DIR,
    plots_dir: Optional[Path] = config.PLOTS_DIR,
    seed: int = config.SEED,
) -> Tuple[Dict[str, object], Path, bool]:
    """Run Task C6 end-to-end: build metrics.json, render plots, verify sanity checks."""
    src_dir, is_temp_sample = resolve_source_dir(input_dir)
    out_dir = Path(output_dir)

    metrics = build_metrics_report(
        input_dir=src_dir,
        output_dir=out_dir,
        plots_dir=plots_dir,
        is_temp_sample=is_temp_sample,
        seed=seed,
    )
    run_sanity_checks(metrics)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metrics, metrics_path, is_temp_sample


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task C6: Generate canonical data/out/metrics.json and docs/plots/*.png."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory with Role A/B inputs (defaults to data/out/ else data/sample/ with warning).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUT_DIR,
        help=f"Directory containing Role C outputs and destination for metrics.json (default: {config.OUT_DIR}).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=config.PLOTS_DIR,
        help=f"Destination directory for dark-background PNG plots (default: {config.PLOTS_DIR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help=f"Random seed for deterministic baseline evaluation (default: {config.SEED}).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    metrics, metrics_path, is_temp_sample = run_c6_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        plots_dir=args.plots_dir,
        seed=args.seed,
    )

    if is_temp_sample:
        print("=" * 78)
        print("NOTICE: Running on TEMPORARY SAMPLE DATA (data/sample/) for development.")
        print("All metrics & plots are for verification ONLY — NOT real evaluation results.")
        print("=" * 78)

    print(f"Wrote metrics.json -> {metrics_path}")
    print(f"Data provenance    : {metrics['metadata']['data_provenance']}")
    print(f"Unavailable sections: {metrics['metadata']['unavailable_sections']}")

    print("\nGenerated plots:")
    for k, p in metrics["plots"].items():
        print(f"  - {k:<30}: {p}")

    print("\nSanity checks:")
    for msg in run_sanity_checks(metrics):
        print(" ", msg)


if __name__ == "__main__":
    main()
