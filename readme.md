# SeepageRL: Physics-Informed Zero-Retraining Multi-Objective Traffic Signal Control with Exact Counterfactual Auditability

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Verification Suite](https://img.shields.io/badge/pytest-21%20passed-brightgreen.svg)](tests/test_three_pillar_core.py)

**Target Publication:** IEEE ITSC / IEEE Transactions on Intelligent Transportation Systems (T-ITS) / Transportation Research Part C  
**Architecture:** Unified 1-Second SimCore + MUTCD/IRC:93 4-Phase Split Phasing with Adaptive Early Gap-Out + 3-Pillar Heterogeneous Traffic Control (`Seepage-FRAP-EDF` + Constrained Vector Q-Learning with C-GPI + Exact Counterfactual Introspection)

---

## 1. Overview & Research Highlights

Standard reinforcement learning (RL) traffic controllers make two structural mistakes in heterogeneous, non-lane-disciplined urban traffic:
1. **The Linear Discharge Fallacy:** Two-wheelers (`bike`, `rickshaw`) filter laterally to the stop-line during red phases (**seepage**) and discharge in a high-density burst ($S_{\text{burst}} = 3.60\text{ veh/s}$), whereas heavy vehicles (`bus`, `truck`) block lateral channels ($\rho_{\text{HV}}$) and induce startup inertia lag ($\tau_{\text{lag}}$). Meanwhile, real-world safety against permissive turning conflicts requires single-approach protected green phasing (`North` $\to$ `East` $\to$ `South` $\to$ `West` selectable dynamically on demand) with `3s` Yellow + `2s` All-Red intergreen transitions.
2. **Retraining Lock-In & Opaque Decisions:** Scalar RL models require retraining when operational priorities shift and cannot provide exact, verifiable decision boundaries or physical tipping points.

**SeepageRL addresses both via a unified 3-Pillar `Seepage-FRAP-EDF` Architecture on a single 1-second simulation core:**
- **Pillar 1 (`rl_state.py`):** Per-approach 3-stage seepage clearance time $T_{\text{clear}}$ strictly conserving two-wheelers across all seepage rates, encoded via a **FRAP-style phase-invariant per-leg representation** `(is_curr, b_t, b_w, dom, rel_p)` (`360` theoretical states per approach; `236` reachable leg keys stored across all `4` approaches) and `12` adaptive single-approach macro-actions (`3-6s`, `4-11s`, `5-16s` with real-time Early Gap-Out).
- **Pillar 2 (`rl_agent.py`):** 4-profile reward-decomposed Vector Q-Bank over orthogonal heads (`Commuter Clearance`, `Fairness/Delay`, `Heavy Freight`), Constrained Generalized Policy Improvement (C-GPI) for **zero-retraining profile switching in `0.00038 ms`**, and a **Predictive Multi-Leg Earliest-Deadline-First (EDF) Starvation Mask** $\mathcal{M}(s,a)$ anchored to target starvation envelope $W_{\max} = 60.0\text{ s}$ (`10.0s` look-ahead margin).
- **Pillar 3 (`counterfactual_explainer.py`):** Exact signed component contributions ($\sum_i w_i \Delta Q_i = \Delta Q$), Simplex-constrained KKT minimum L2 weight shifts, 1D leg-state lattice walk, and monotone-searched integer vehicle tipping points (`0.467 ms` per decision, `100.0%` bucket-transition fidelity across `200` audited states).

---

## 2. Empirical Results (30 Disjoint Test Seeds, Paired CRN)

Evaluated across `1,500` paired CRN runs (`10` controllers $\times$ `5` scenarios $\times$ `30` disjoint test seeds `1..30`, `1,800s` episodes with `300s` warm-up excluded and non-eval warmup cohort isolation), with all learned baselines (`M0`, `M1`, `M2_SEEPAGE_SCALAR`, `M2_FRAP_SCALAR`, `M3_VECTOR_UNMASKED`, `M4_FULL_PROPOSED`, `DQN_BASELINE`, and Specialists) trained for matched **`2,500` episodes** strictly on disjoint `TRAIN_SEEDS 100001..101000`:

| Scenario (Target $V/C$) | `FIXED` Delay | `WEBSTER` Delay | `QUEUE_ACT` Delay | `M2_FRAP` Delay | `M3_UNMASK` Delay ($W_{\max}$) | `DQN_EDF` Delay | **`M4_PROPOSED` Delay ($W_{\max}$)** | `M4` Starved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1_2W_SURGE`** (~0.62) | 31.07s | 29.92s | 19.62s | 20.35s | 19.74s (86.8s) | 18.76s | **19.31s** (61.0s) | **0.0005** |
| **`S2_BALANCED`** (~0.74) | 52.93s | 37.53s | 23.13s | 23.64s | 23.14s (97.0s) | 21.62s | **22.77s** (66.5s) | **0.0052** |
| **`S3_FREIGHT`** (~0.80) | 134.48s | 48.00s | 26.65s | 26.28s | 29.71s (134.3s) | 24.26s | **26.36s** (78.4s) | **0.0289** |
| **`S4_REGIME_SHIFT`** (~0.71) | 46.50s | 38.95s | 22.15s | 22.54s | 23.70s (121.0s) | 20.70s | **21.99s** (71.4s) | **0.0123** |
| **`S5_OVERLOAD`** (~1.24) | 501.44s | 261.01s | 329.78s | 401.88s | 337.52s (804.7s) | 335.46s | **336.76s** (655.0s) | 0.9602 |

- **Statistical Significance & Trade-off:** `M4_FULL_PROPOSED` cuts mean delay by `37.9%–80.4%` vs `FIXED` and `35.5%–45.1%` vs `WEBSTER` across `S1..S4` ($p_{\text{Holm}} = 0.0$), outperforms `M0_COUNT` (`21.60s–33.31s`), `M1_STATIC_PCU` (`20.92s–34.35s`), and `M2_SEEPAGE_SCALAR` (`23.58s–42.72s`) ($p_{\text{Holm}} \le 3.3\times 10^{-5}$), and significantly lowers $W_{\max}$ and starved share vs both `M3_VECTOR_UNMASKED` ($p_{\text{Holm}} = 0.0$) and `QUEUE_ACTUATED` ($p_{\text{Holm}} \le 0.0073$). Against a continuous `18`-feature Adam `DQN_BASELINE` equipped with the same EDF mask, neural `DQN_BASELINE` attains `0.55s–2.10s` lower undersaturated delay, whereas `M4_FULL_PROPOSED` retains zero-retraining C-GPI weight switching, deterministic auditability, and pure-Python JSON deployment (`models/seepage_edge_policy.json`, `39.1 KB`).
- **Disjoint Validation, Jitter Robustness & Counterfactual Fidelity:** Validated across `20` disjoint `VAL_SEEDS` (`50001..50020`, `experiments/validation_check.json`: `S1=20.03s`, `S2=23.59s`, `S3=26.89s`, `S4=21.86s`), resilient to unobserved per-cycle stochastic discharge jitter (`+15%` jitter: `22.92s`, `+25%` jitter: `23.18s` vs `22.81s` nominal), and verified at `100.0%` bucket-transition fidelity across `200` audited states (`experiments/counterfactual_fidelity.json`).

---

## 3. Interactive Console & Unified CLI (`reproduce.py` / `simulation.py`)

The Pygame console (`simulation.py`) wraps `HeadlessTrafficEnv` directly via `SimSession` in a single-threaded `1480 × 800` layout (`1060 × 606` viewport + `194px` bottom ribbon + `420px` telemetry cockpit):

```bash
pip install -r requirements.txt
python reproduce.py demo
# Or headless CLI / full pipeline stages:
python reproduce.py demo --headless
python reproduce.py verify
python reproduce.py eval
python reproduce.py figures
```

### Visual Enhancements & Hotkeys
- **Stop-Line Bike Boxes & Visual Seepage:** Displays front-filtered motorcycles (`alpha_seep`) and auto-rickshaws (`0.5 * alpha_seep`) inside stop-line seepage reservoirs.
- **Approach Wait Auroras:** Color-coded warning borders scaled to `STARVATION_WAIT_THRESHOLD = 60.0s` (`<20s` green, `20–40s` amber, `>=40s` pulsing red).
- **Live Signal Countdowns, Gap-Out Progress & Attribution:** Real-time countdown badges, smooth green progress bar (`MAX_GREEN_DURATION = 16.0s`), class badges, signed EQPI attribution bar, and live throughput sparkline.

| Key | Function | Description |
| :---: | :--- | :--- |
| **`1` – `4`** | **Switch Profile** | Instant zero-retraining switch (`balanced`, `commuter_priority`, `freight_priority`, `emergency_corridor`) |
| **`M`** | **Toggle Controller** | Toggle between **RL (C-GPI)** and **Fixed-Timer Baseline** |
| **`S`** | **Toggle Starvation Mask** | Enable/disable Predictive EDF Starvation Mask $\mathcal{M}(s,a)$ |
| **`N`** | **Cycle Scenario** | Switch live between `S1_2W_SURGE` $\to$ `S4_REGIME_SHIFT` |
| **`Space`** | **Pause / Resume** | Halt simulation to inspect Q-values, margins, and tipping points |
| **`+` / `-`** | **Playback Speed** | Adjust visual playback rate ($0.5\times$, $1\times$, $2\times$, $4\times$) |
| **`B` / `T`** | **Inject Surges** | Spawn 5 heavy trucks/buses on EW (`B`) or 12 motorcycles on NS (`T`) |
| **`P`** | **Screenshot** | Save dashboard snapshot to `images/dashboard_screenshot.png` |

---

## 4. Reproducing Verification, Benchmarks & Figures

```bash
# 1. Lint & run full 21-test invariant, physics, EDF mask & UI parity suite
ruff check .
pytest -v

# 2. Train all agents on disjoint TRAIN_SEEDS & run 1,500-run paired CRN benchmark + stats + validation + robustness
python run_experiments.py

# 3. Generate 300-DPI PNG + vector PDF figures in images/paper_figures/
python plot_paper_figures.py
```

---

## 5. Repository Structure

```
├── config.py                     # Single source of truth: physics, cutoffs, 4-phase action specs, V/C scenarios, disjoint seeds
├── reproduce.py                  # Unified CLI entry point (verify | train | eval | figures | demo | all)
├── rl_state.py                   # Pillar 1: Per-approach T_clear, 360-state FRAP encoder, exact tipping search
├── rl_agent.py                   # Pillar 2: Orthogonal vector reward, EDF look-ahead mask, C-GPI, EdgeLookupController, safe .npz I/O
├── counterfactual_explainer.py   # Pillar 3: Signed attribution, simplex KKT distance, leg lattice tipping points
├── reward.py                     # SMDP vector reward & scalarization wrapper
├── headless_runner.py            # Unified 1-second SimCore (CRN arrival schedule, Early Gap-Out, cohort isolation) & trainer
├── simulation.py                 # Single-threaded 1480x800 Pygame console + headless CLI wrapping SimCore
├── run_experiments.py            # 10-model benchmark, Holm-Bonferroni stats, validation, simplex, sensitivity & latency suite
├── plot_paper_figures.py         # Generates PNG + vector PDF figures (fig1–fig6)
├── tests/
│   └── test_three_pillar_core.py # 21 pytest invariant, CRN, continuation-flow, EDF safety, counterfactual & UI parity tests
├── experiments/                  # Paired CSVs, Holm-Bonferroni stats, validation JSON, convergence, robustness & sensitivity outputs
├── models/                       # Trained .npz + _meta.json Q-banks and edge JSON policy
└── docs/                         # PRD, architecture specs, ADRs, function contracts, manuscript & reproduction guide
```
