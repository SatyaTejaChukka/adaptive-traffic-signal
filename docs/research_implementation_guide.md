# Research Reproduction & Development Guide

This guide documents how to run tests, train agents, execute paired statistical benchmarks, generate publication figures, and launch the unified simulator for `SatyaTejaChukka/adaptive-traffic-signal`.

---

## 1. Environment Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Linting & Automated Verification Suite
```bash
ruff check .
pytest -v
# Or via unified CLI:
python reproduce.py verify
```
Runs ruff lint checks and the `21`-test verification suite (`tests/test_three_pillar_core.py`) covering conservation laws, same-phase continuation flow, warm-up cohort isolation, EDF safety parity in `EdgeLookupController`, SMDP rewards, simplex KKT distances, and UI parity.

## 3. Training & Full Paired Statistical Benchmark (`1,500` Runs)
```bash
python run_experiments.py
# Or:
python reproduce.py eval
```
Trains all learned baselines with matched **`2,500`-episode** budgets on disjoint `TRAIN_SEEDS` (`100001..101000`):
`M0_COUNT`, `M1_STATIC_PCU`, `M2_SEEPAGE_SCALAR`, `M2_FRAP_SCALAR`, `M3_VECTOR_UNMASKED`, `M4_FULL_PROPOSED`, `DQN_BASELINE` (18-feature Adam + Polyak DQN), `SPECIALIST_COMMUTER`, and `SPECIALIST_FREIGHT`.

Evaluates all `10` controllers (`FIXED`, `WEBSTER`, `QUEUE_ACTUATED`, plus the `7` trained agents) across `30` disjoint `TEST_SEEDS` (`1..30`) with action-independent CRN arrival schedules, executes `20`-seed disjoint validation (`VAL_SEEDS 50001..50020`), robustness stress perturbations (including `stochastic_jitter_15pct` / `stochastic_jitter_25pct`), counterfactual fidelity (`200` states), and writes:
- `experiments/benchmark_results.csv`
- `experiments/stats_summary.csv`
- `experiments/validation_check.json`
- `experiments/training_convergence.csv`
- `experiments/simplex_sweep.csv`
- `experiments/training_seed_variance.csv`
- `experiments/robustness_perturbed.csv`
- `experiments/sensitivity_results.csv`
- `experiments/counterfactual_fidelity.json`
- `experiments/decisions_audit.jsonl`
- `experiments/latency_memory.json`
- `experiments/run_manifest.json`

## 4. Generating Publication Figures (PNG + Vector PDF)
```bash
python plot_paper_figures.py
# Or:
python reproduce.py figures
```

## 5. Launching the Interactive Console or Headless CLI
```bash
python reproduce.py demo
python reproduce.py demo --headless
```
