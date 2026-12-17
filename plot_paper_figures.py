"""
Publication Vector & High-DPI Figure Generator for SeepageRL Research Paper.

Generates both 300-DPI PNG and vector PDF figures in `images/paper_figures/`:
  - Fig 1: Physics-informed Seepage Discharge & HV Pore-Blockage Curves
  - Fig 2: Multi-Model Ablation & Baseline Delay Comparison across S1-S4 (30 Test Seeds)
  - Fig 3: Unclipped Empirical CDF of Maximum Waiting Times (W_target = 60s Envelope)
  - Fig 4: Dynamic Regime Shift Time-Series under S4_REGIME_SHIFT (S1 -> S3)
  - Fig 5: Training Convergence (TD-Error Norm & States Visited over 2,500 Episodes)
  - Fig 6: Simplex Zero-Retraining Pareto Trade-off & Parameter Sensitivity Heatmap
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import SCENARIO_CONFIGS, STARVATION_WAIT_THRESHOLD
from rl_state import SeepageParams, compute_seepage_clear_time

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "lines.linewidth": 1.9,
})

OUTPUT_DIR = "images/paper_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save_both(fig: plt.Figure, stem: str) -> None:
    png_path = os.path.join(OUTPUT_DIR, f"{stem}.png")
    pdf_path = os.path.join(OUTPUT_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Generated {png_path} & {pdf_path}")


def plot_fig1_seepage_physics() -> None:
    """Figure 1: Three-stage seepage clearance time vs red duration & HV fraction."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    params = SeepageParams()

    red_times = np.linspace(0.0, 40.0, 100)
    colors = ["#0072B2", "#E69F00", "#009E73"]
    for (n_bikes, col) in zip((10, 20, 30), colors):
        t_clears = []
        for r_t in red_times:
            counts = {"bike": n_bikes, "rickshaw": int(n_bikes * 0.25), "car": 2, "bus": 0, "truck": 0}
            t_c, _ = compute_seepage_clear_time(counts, red_elapsed_sec=float(r_t), params=params)
            t_clears.append(t_c)
        ax1.plot(red_times, t_clears, color=col, label=f"{n_bikes} Bikes + {int(n_bikes * 0.25)} Autos")

    ax1.set_xlabel("Elapsed Red Signal Duration (s)")
    ax1.set_ylabel("Clearance Time $T_{\\mathrm{clear}}$ (s)")
    ax1.set_title("(a) Seepage Burst Acceleration vs. Red Time")
    ax1.legend(loc="upper right", framealpha=0.92)
    ax1.set_ylim(0, 20)

    hv_counts = np.arange(0, 11)
    t_clear_suppressed = []
    alpha_seeps = []
    for nhv in hv_counts:
        n_bus = int(nhv // 2)
        n_truck = int(nhv - n_bus)
        counts = {"bike": 20, "rickshaw": 4, "car": 2, "bus": n_bus, "truck": n_truck}
        t_c, bd = compute_seepage_clear_time(counts, red_elapsed_sec=25.0, params=params)
        t_clear_suppressed.append(t_c)
        alpha_seeps.append(bd["alpha_seep"] * 100.0)

    ax2.plot(hv_counts, t_clear_suppressed, color="#0072B2", marker="o", label="$T_{\\mathrm{clear}}$ (s)")
    ax2.set_xlabel("Heavy Vehicles (Buses + Trucks)")
    ax2.set_ylabel("Clearance Time $T_{\\mathrm{clear}}$ (s)", color="#0072B2")
    ax2.tick_params(axis="y", labelcolor="#0072B2")
    ax2.set_title("(b) HV Startup Lag & Seepage Blockage")

    ax2_twin = ax2.twinx()
    ax2_twin.plot(hv_counts, alpha_seeps, color="#D55E00", marker="s", linestyle="--", label="$\\alpha_{\\mathrm{seep}}$ (%)")
    ax2_twin.set_ylabel("Effective Seepage Fraction $\\alpha_{\\mathrm{seep}}$ (%)", color="#D55E00")
    ax2_twin.tick_params(axis="y", labelcolor="#D55E00")
    ax2_twin.set_ylim(0, 80)
    ax2_twin.grid(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, framealpha=0.95)
    fig.subplots_adjust(wspace=0.34)

    _save_both(fig, "fig1_seepage_discharge_physics")


def plot_fig2_ablation_delay(csv_path: str = "experiments/benchmark_results.csv") -> None:
    """Figure 2: Multi-model ablation & baseline mean uncensored delay across S1-S4."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}; run `python reproduce.py eval` first.")
    df = pd.read_csv(csv_path)
    scenarios = [s for s in ("S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT") if s in df["scenario"].unique()]
    models = [
        ("FIXED", "Fixed Timer", "#999999"),
        ("WEBSTER", "Webster", "#56B4E9"),
        ("QUEUE_ACTUATED", "Queue Actuated", "#7F7F7F"),
        ("M0_COUNT", "M0: Count Q", "#E69F00"),
        ("M1_STATIC_PCU", "M1: Static PCU", "#F0E442"),
        ("M2_SEEPAGE_SCALAR", "M2: Seepage Scalar", "#CC79A7"),
        ("M2_FRAP_SCALAR", "M2+: FRAP Scalar", "#8C564B"),
        ("M3_VECTOR_UNMASKED", "M3: Vector Unmasked", "#D55E00"),
        ("DQN_BASELINE", "DQN-EDF Baseline", "#0072B2"),
        ("M4_FULL_PROPOSED", "M4: Pairwise-FRAP-EDF", "#009E73"),
    ]
    models = [(m, lbl, c) for (m, lbl, c) in models if m in df["model_id"].unique()]

    fig, ax = plt.subplots(figsize=(11.8, 5.1))
    x = np.arange(len(scenarios))
    width = 0.82 / max(1, len(models))

    for i, (m_id, lbl, col) in enumerate(models):
        sub = df[df["model_id"] == m_id]
        means = [sub[sub["scenario"] == s]["mean_delay_uncensored"].mean() for s in scenarios]
        ci95 = [
            1.96 * sub[sub["scenario"] == s]["mean_delay_uncensored"].std(ddof=1) / np.sqrt(max(1, len(sub[sub["scenario"] == s])))
            for s in scenarios
        ]
        offset = (i - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, means, width, yerr=ci95, label=lbl, color=col, capsize=2, edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Mean Uncensored Vehicle Delay (s)")
    ax.set_title("Paired CRN Benchmark Across Operational Scenarios S1-S4 (Mean ± 95% CI, 30 Disjoint Test Seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ") for s in scenarios])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5, framealpha=0.95)

    _save_both(fig, "fig2_ablation_mean_delay")


def plot_fig3_fairness_cdf(csv_path: str = "experiments/benchmark_results.csv") -> None:
    """Figure 3: Unclipped Empirical CDF of Maximum Waiting Time against W_target Envelope."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}; run `python reproduce.py eval` first.")
    df = pd.read_csv(csv_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))

    s2_vc = SCENARIO_CONFIGS["S2_BALANCED"]["target_vc"]
    s3_vc = SCENARIO_CONFIGS["S3_FREIGHT"]["target_vc"]
    for ax, scen, title in zip(
        (ax1, ax2),
        ("S2_BALANCED", "S3_FREIGHT"),
        (f"(a) S2: Balanced Mixed (V/C ~ {s2_vc:.2f})", f"(b) S3: Freight Corridor (V/C ~ {s3_vc:.2f})"),
    ):
        sub = df[df["scenario"] == scen]
        all_vals = []
        for m_id, col, lbl in [
            ("FIXED", "#999999", "Fixed Timer"),
            ("M0_COUNT", "#E69F00", "M0: Count Q"),
            ("M3_VECTOR_UNMASKED", "#D55E00", "M3: Unmasked Vector"),
            ("M4_FULL_PROPOSED", "#009E73", "M4: Pairwise-FRAP-EDF"),
        ]:
            if m_id not in sub["model_id"].unique():
                continue
            data = np.sort(sub[sub["model_id"] == m_id]["w_max"].to_numpy())
            all_vals.extend(data.tolist())
            cdf = np.arange(1, len(data) + 1) / float(len(data))
            ax.plot(data, cdf, label=lbl, color=col, marker="o" if "M4" in m_id else None, markersize=3.5)

        ax.axvline(
            STARVATION_WAIT_THRESHOLD,
            color="black",
            linestyle=":",
            linewidth=1.6,
            label=f"$W_{{\\mathrm{{target}}}}={STARVATION_WAIT_THRESHOLD:.0f}$ s Envelope",
        )
        x_lo = max(10.0, min(all_vals + [STARVATION_WAIT_THRESHOLD]) * 0.90) if all_vals else 10.0
        x_hi = max(all_vals + [STARVATION_WAIT_THRESHOLD + 5.0]) * 1.05 if all_vals else 120.0
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Maximum Observed Waiting Time $W_{\\max}$ (s)")
        ax.set_ylabel("Empirical CDF")
        ax.set_title(title)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, framealpha=0.95)
    fig.subplots_adjust(wspace=0.24)

    _save_both(fig, "fig3_fairness_cdf_starvation")


def plot_fig4_regime_shift_timeseries(output_dir: str = "experiments") -> None:
    """Figure 4: Queue & bounded approach waits during S4_REGIME_SHIFT (S1 -> S3)."""
    p_m4 = os.path.join(output_dir, "s4_timeseries_M4_FULL_PROPOSED.csv")
    p_fx = os.path.join(output_dir, "s4_timeseries_FIXED.csv")
    if not os.path.exists(p_m4):
        raise FileNotFoundError(f"Missing {p_m4}; run `python reproduce.py eval` first.")

    df_m4 = pd.read_csv(p_m4)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 5.8), sharex=True)

    win = 45
    has_switch = "active_profile" in df_m4.columns and df_m4["active_profile"].nunique() > 1
    m4_lbl = "M4: SeepageRL (Zero-Retrain Switch)" if has_switch else "M4: Pairwise-FRAP-EDF (Balanced)"
    ax1.plot(df_m4["t"], df_m4["queue_total"].rolling(win, min_periods=1).mean(), color="#009E73", label=m4_lbl)
    if os.path.exists(p_fx):
        df_fx = pd.read_csv(p_fx)
        ax1.plot(df_fx["t"], df_fx["queue_total"].rolling(win, min_periods=1).mean(), color="#999999", linestyle="--", label="Fixed Timer")

    if has_switch:
        first_prof = df_m4["active_profile"].iloc[0]
        shift_t = float(df_m4[df_m4["active_profile"] != first_prof]["t"].min())
        shift_lbl = "Regime Shift S1 $\\to$ S3 + Profile Switch"
    else:
        shift_t = 1050.0 if df_m4["t"].max() > 1200 else float(df_m4["t"].max()) * 0.5
        shift_lbl = "Regime Shift: S1 (2W) $\\to$ S3 (Freight)"

    ax1.axvline(shift_t, color="#D55E00", linestyle=":", linewidth=1.6, label=shift_lbl)
    ax1.set_ylabel("Rolling Mean Queue (veh)")
    ax1.set_title("(a) Queue Length Trajectory Across Regime Shift")
    ax1.legend(loc="upper left", framealpha=0.92)

    if all(col in df_m4.columns for col in ("wait_N", "wait_E", "wait_S", "wait_W")):
        for col_name, lbl, hex_c in (
            ("wait_N", "North Wait", "#0072B2"),
            ("wait_E", "East Wait", "#E69F00"),
            ("wait_S", "South Wait", "#009E73"),
            ("wait_W", "West Wait", "#CC79A7"),
        ):
            ax2.plot(df_m4["t"], df_m4[col_name].rolling(win, min_periods=1).mean(), color=hex_c, label=lbl)
    else:
        ax2.plot(df_m4["t"], df_m4["wait_ns"].rolling(win, min_periods=1).mean(), color="#0072B2", label="M4 NS Max Wait (Rolling)")
        ax2.plot(df_m4["t"], df_m4["wait_ew"].rolling(win, min_periods=1).mean(), color="#E69F00", label="M4 EW Max Wait (Rolling)")
    ax2.axhline(
        STARVATION_WAIT_THRESHOLD,
        color="black",
        linestyle=":",
        linewidth=1.4,
        label=f"$W_{{\\mathrm{{target}}}}={STARVATION_WAIT_THRESHOLD:.0f}$ s",
    )
    ax2.axvline(shift_t, color="#D55E00", linestyle=":", linewidth=1.6)
    ax2.set_xlabel("Simulation Time (s)")
    ax2.set_ylabel("Max Approach Wait (s)")
    ax2.set_title("(b) Bounded Approach Waiting Time Across Regime Transition")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5, framealpha=0.95)
    fig.subplots_adjust(hspace=0.28)

    _save_both(fig, "fig4_regime_shift_timeseries")


def plot_fig5_training_convergence(csv_path: str = "experiments/training_convergence.csv") -> None:
    """Figure 5: Training convergence across full episode schedule."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}; run `python reproduce.py eval` first.")
    df = pd.read_csv(csv_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))

    roll_td = df["mean_td_norm"].rolling(25, min_periods=1).mean()
    ax1.plot(df["episode"], roll_td, color="#0072B2", label="Rolling 25-Ep TD Norm")
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Rolling Mean TD-Error Norm")
    ax1.set_title(f"(a) Pairwise-FRAP Bellman TD Convergence ({len(df):,} Episodes)")
    ax1.legend(loc="upper right", framealpha=0.92)

    ax2.plot(df["episode"], df["states_visited"], color="#009E73", label="Per-Leg Self States ($S_{\\mathrm{leg}}$)")
    ax2.set_xlabel("Training Episode")
    ax2.set_ylabel("Reachable Leg States Visited")
    ax2.set_title("(b) State-Space Exploration Coverage")
    ax2.legend(loc="lower right", framealpha=0.92)
    fig.subplots_adjust(wspace=0.28)

    _save_both(fig, "fig5_training_convergence")


def plot_fig6_simplex_and_sensitivity(
    simplex_csv: str = "experiments/simplex_sweep.csv",
    sens_csv: str = "experiments/sensitivity_results.csv",
) -> None:
    """Figure 6: Simplex Pareto trade-off & physical parameter sensitivity."""
    if not os.path.exists(simplex_csv) or not os.path.exists(sens_csv):
        raise FileNotFoundError(f"Missing {simplex_csv} or {sens_csv}; run `python reproduce.py eval` first.")

    df_sim = pd.read_csv(simplex_csv)
    df_sen = pd.read_csv(sens_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6))

    rand_pts = df_sim[df_sim["policy"].str.startswith("simplex_")]
    canon_pts = df_sim[df_sim["policy"].str.startswith("canonical_")]
    spec_pts = df_sim[df_sim["policy"].str.startswith("SPECIALIST_")]

    ax1.scatter(rand_pts["mean_delay_bike"], rand_pts["mean_delay_hv"], color="#56B4E9", alpha=0.75, label=f"Random Simplex Weights ({len(rand_pts)})")
    ax1.scatter(canon_pts["mean_delay_bike"], canon_pts["mean_delay_hv"], color="#009E73", s=70, marker="D", edgecolor="black", label=f"Canonical Profiles ({len(canon_pts)})")
    ax1.scatter(spec_pts["mean_delay_bike"], spec_pts["mean_delay_hv"], color="#D55E00", s=85, marker="*", edgecolor="black", label=f"Retrained Specialists ({len(spec_pts)})")
    ax1.set_xlabel("Mean Two-Wheeler Delay (s)")
    ax1.set_ylabel("Mean Heavy-Vehicle Delay (s)")
    ax1.set_title("(a) Zero-Retraining Simplex Trade-Off vs. Specialists")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, framealpha=0.95)

    piv = df_sen.pivot(index="alpha_max", columns="beta_block", values="mean_delay_uncensored")
    im = ax2.imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
    ax2.set_xticks(range(len(piv.columns)))
    ax2.set_xticklabels([f"{c:.2f}" for c in piv.columns])
    ax2.set_yticks(range(len(piv.index)))
    ax2.set_yticklabels([f"{r:.2f}" for r in piv.index])
    ax2.set_xlabel("HV Pore-Blockage Multiplier $\\beta_{\\mathrm{block}}$")
    ax2.set_ylabel("Max Seepage Fraction $\\alpha_{\\max}$")
    ax2.set_title("(b) Blind Seepage Physics Sensitivity (s)")
    mid_val = float(piv.to_numpy().mean())
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            val = float(piv.iloc[i, j])
            txt_col = "black" if val > mid_val + 0.4 else "white"
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.subplots_adjust(wspace=0.28)

    _save_both(fig, "fig6_simplex_and_sensitivity")


if __name__ == "__main__":
    print("Generating High-Resolution PNG + Vector PDF Publication Figures...")
    plot_fig1_seepage_physics()
    plot_fig2_ablation_delay()
    plot_fig3_fairness_cdf()
    plot_fig4_regime_shift_timeseries()
    plot_fig5_training_convergence()
    plot_fig6_simplex_and_sensitivity()
    print("All paper figures generated successfully!")
