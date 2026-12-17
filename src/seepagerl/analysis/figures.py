"""Generate validated publication figures exclusively from an immutable run bundle (`Phase G2`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def generate_run_figures(run_dir: Path) -> Dict[str, Path]:
    """Read immutable ``artifacts/runs/<run_id>/`` CSVs/JSONs and export verified plots."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Refusing to plot without verified manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id = manifest["run_id"]

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, Path] = {}

    # 1. Held-out SUMO Sublane calibration parity
    cal_csv = run_dir / "sumo_calibration_trials.csv"
    if cal_csv.exists():
        df_cal = pd.read_csv(cal_csv)
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        for split, col, mk in (("train", "#0072B2", "o"), ("val", "#E69F00", "s"), ("test", "#009E73", "^")):
            sub = df_cal[df_cal["split"] == split]
            if not sub.empty:
                ax.errorbar(
                    sub["sumo_clear_sec"],
                    sub["pred_p50_sec"],
                    yerr=[
                        (sub["pred_p50_sec"] - sub["pred_p10_sec"]).clip(lower=0.0),
                        (sub["pred_p90_sec"] - sub["pred_p50_sec"]).clip(lower=0.0),
                    ],
                    fmt=mk,
                    color=col,
                    label=f"{split} (n={len(sub)})",
                    alpha=0.85,
                    capsize=3,
                )
        mx = max(5.0, float(max(df_cal["sumo_clear_sec"].max(), df_cal["pred_p90_sec"].max())) + 1.0)
        ax.plot([0, mx], [0, mx], "k--", lw=1.1, label="y = x (identity)")
        ax.set_xlabel("SUMO Sublane Observed Queue Clearance (s)")
        ax.set_ylabel("Calibrated Seepage Predictor Median + [p10, p90] (s)")
        ax.set_title(f"Run {run_id}: SUMO Sublane vs Predictor Fit")
        ax.legend(framealpha=0.9)
        ax.grid(alpha=0.25)
        out_cal = fig_dir / "fig_c3_sumo_calibration.png"
        fig.savefig(out_cal, dpi=220, bbox_inches="tight")
        plt.close(fig)
        outputs["fig_c3_sumo_calibration"] = out_cal

    # 2. Python Sim Held-Out Test Comparison across Controllers & Encoders
    bench_csv = run_dir / "test_benchmark_results.csv"
    if bench_csv.exists():
        df_b = pd.read_csv(bench_csv)
        order = [m for m in ("FIXED", "WEBSTER", "QUEUE_PRESSURE_PROXY", "TABULAR_E0", "DQN_E2", "PAIRWISE_FRAP_UNMASKED", "PAIRWISE_FRAP_MORL") if m in set(df_b["model_id"])]
        sub_s = df_b[df_b["scenario"].isin(["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"])]
        grp = sub_s.groupby(["scenario", "model_id"])["mean_delay_uncensored_sec"].agg(["mean", "std"]).reset_index()

        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        scens = sorted(sub_s["scenario"].unique())
        n_m = max(1, len(order))
        w = 0.8 / n_m
        colors = plt.cm.tab10.colors
        for idx, m_id in enumerate(order):
            m_df = grp[grp["model_id"] == m_id].set_index("scenario")
            vals = [float(m_df.loc[s, "mean"]) if s in m_df.index else 0.0 for s in scens]
            errs = [float(m_df.loc[s, "std"]) if s in m_df.index else 0.0 for s in scens]
            xs = [i + (idx - 0.5 * (n_m - 1)) * w for i in range(len(scens))]
            ax.bar(xs, vals, width=w, yerr=errs, capsize=2, label=m_id, color=colors[idx % len(colors)], alpha=0.9)
        ax.set_xticks(range(len(scens)))
        ax.set_xticklabels(scens)
        ax.set_ylabel("Mean Uncensored Delay (s/veh)")
        ax.set_title(f"Run {run_id}: Held-Out S1-S4 Delay Across Baselines, E0, DQN-E2 & Pairwise-FRAP")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)
        out_b = fig_dir / "fig_e_test_ablation.png"
        fig.savefig(out_b, dpi=220, bbox_inches="tight")
        plt.close(fig)
        outputs["fig_e_test_ablation"] = out_b

    # 3. SUMO Sublane Closed-Loop Cross-Validation
    sumo_csv = run_dir / "sumo_closed_loop_eval.csv"
    if sumo_csv.exists():
        df_su = pd.read_csv(sumo_csv)
        summary = df_su.groupby("controller_id")[["mean_delay_uncensored_sec", "cvar_like_w95" if "cvar_like_w95" in df_su else "w_95_sec"]].mean().reset_index()
        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        ax.bar(summary["controller_id"], summary["mean_delay_uncensored_sec"], color="#0072B2", alpha=0.88)
        ax.set_ylabel("SUMO Sublane Mean Uncensored Delay (s/veh)")
        ax.set_title(f"Run {run_id}: Independent Eclipse SUMO Sublane Closed-Loop Validation")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
        out_su = fig_dir / "fig_h6_sumo_cross_val.png"
        fig.savefig(out_su, dpi=220, bbox_inches="tight")
        plt.close(fig)
        outputs["fig_h6_sumo_cross_val"] = out_su

    return outputs
