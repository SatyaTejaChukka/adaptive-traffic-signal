"""
Unified CLI entry point (`reproduce.py` / `seepagerl`) for reproducible execution (ADV-08, ADV-12).

Subcommands:
  verify   : Run ruff lint + pytest suite + 3-seed CRN smoke check
  train    : Train 4-profile DecomposedVectorQLearner + export edge JSON
  eval     : Run full 30-seed paired CRN benchmark, stats, simplex, sensitivity & fidelity
  figures  : Generate 300-DPI PNG + vector PDF figures
  demo     : Launch interactive Pygame console (or --headless)
  scientific: Run Phase C3 SUMO calibration + D-G immutable run under artifacts/runs/
  all      : Run verify -> eval -> figures end-to-end
"""

import argparse
from pathlib import Path
import subprocess
import sys

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(prog="seepagerl", description="SeepageRL Unified CLI")
    parser.add_argument(
        "command",
        choices=["verify", "train", "eval", "figures", "demo", "scientific", "all"],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--headless", action="store_true", help="Run demo in headless CLI mode")
    parser.add_argument("--scenario", default="S2_BALANCED", help="Scenario ID for demo (e.g. S1_2W_SURGE..S5_OVERLOAD_STRESS)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for demo")
    parser.add_argument("--duration", type=int, default=300, help="Demo simulation duration in seconds")
    parser.add_argument("--run-id", default=None, help="Run ID for scientific Phase C3-G2 pipeline")
    args = parser.parse_args()

    if args.command in ("verify", "all"):
        rc = subprocess.call([sys.executable, "-m", "ruff", "check", "."])
        if rc != 0:
            return rc
        rc = subprocess.call([sys.executable, "-m", "pytest", "-v"])
        if rc != 0:
            return rc
        from run_experiments import run_smoke_verification
        run_smoke_verification()

    if args.command == "train":
        from config import MODEL_DIR, MODEL_PATH
        from headless_runner import train_seepage_vector_agent
        import os

        agent = train_seepage_vector_agent(
            num_episodes=2500,
            sim_duration_sec=900.0,
            save_path=MODEL_PATH,
            convergence_log_path="experiments/training_convergence.csv",
            verbose=True,
        )
        agent.export_edge_policy_json(os.path.join(MODEL_DIR, "seepage_edge_policy.json"))

    if args.command in ("eval", "all"):
        from run_experiments import run_benchmark_suite
        run_benchmark_suite(retrain_all=True)

    if args.command in ("figures", "all"):
        from plot_paper_figures import (
            plot_fig1_seepage_physics,
            plot_fig2_ablation_delay,
            plot_fig3_fairness_cdf,
            plot_fig4_regime_shift_timeseries,
            plot_fig5_training_convergence,
            plot_fig6_simplex_and_sensitivity,
        )
        plot_fig1_seepage_physics()
        plot_fig2_ablation_delay()
        plot_fig3_fairness_cdf()
        plot_fig4_regime_shift_timeseries()
        plot_fig5_training_convergence()
        plot_fig6_simplex_and_sensitivity()

    if args.command == "demo":
        from simulation import SimSession, SimulationApp
        sess = SimSession(
            scenario_id=args.scenario,
            seed=args.seed,
            sim_duration_sec=float(args.duration),
        )
        if args.headless:
            m = sess.run_headless(max_seconds=int(args.duration))
            print(
                f"[HEADLESS] Scenario={args.scenario} Seed={args.seed} "
                f"Throughput={m.throughput_veh_per_sec:.3f} "
                f"MeanDelay={m.mean_delay_uncensored_sec:.2f}s "
                f"W95={m.w_95_sec:.1f}s Wmax={m.w_max_sec:.1f}s"
            )
        else:
            SimulationApp(session=sess).run_loop()

    if args.command == "scientific":
        from seepagerl.experiments.run import run_complete_pipeline
        run_complete_pipeline(run_id=args.run_id)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
