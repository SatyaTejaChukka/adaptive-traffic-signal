# SeepageRL: Parametric Seepage-Aware Multi-Objective Traffic Signal Control with Counterfactual Boundary Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Verification Suite](https://img.shields.io/badge/pytest-23%20passed-brightgreen.svg)](tests/test_three_pillar_core.py)

**Study Scope:** Empirical Synthetic-Benchmark Study (`Seepage-Pairwise-FRAP-EDF`, `schema_version = "5.0.0"`)  
**Architecture:** Unified 1-Second SimCore + Protected 4-Phase Single-Approach Split Phasing with Adaptive Early Gap-Out + Parametric Seepage Estimator + FRAP-Inspired Pairwise Vector Q-Learning (GPI) + Model-Relative Counterfactual Boundary Introspection

---

## 1. Overview & Research Scope

Traffic signal controllers built for lane-disciplined homogeneous traffic miss two mechanisms common in mixed urban intersections:
1. **Heterogeneous Discharge & Phase Safety:** Two-wheelers (`bike`, `rickshaw`) filter laterally to stop-line reservoirs during red intervals (**parametric seepage**) and burst out at green onset ($S_{\text{burst}} = 3.60\text{ veh/s}$), whereas heavy vehicles (`bus`, `truck`) hinder lateral filtering ($\rho_{\text{HV}}$) and induce startup inertia lag ($\tau_{\text{lag}}$). Meanwhile, protecting opposing turning traffic motivates single-approach protected green phasing (`North`, `East`, `South`, `West` dynamically scheduled) with `3s` Yellow + `2s` All-Red intergreen transitions.
2. **Preference Adaptation & Decision Auditability:** Single-objective scalar RL requires retraining when operator weights change and offers opaque action choices.

**SeepageRL implements a 3-layer tabular architecture evaluated on our unified 1-second synthetic simulator (`docs/research_decisions.md`, `artifacts/exploratory/README.md`):**
- **Pillar 1 — Parametric Seepage Estimator & FRAP-Inspired Competition State (`rl_state.py`):** Per-approach 3-stage parametric clearance estimator $T_{\text{clear}}$ strictly conserving two-wheelers across seepage fractions, encoded via **phase-invariant per-leg tuples** `(is_curr, b_t, b_w, dom, rel_p)` (`360` theoretical states; `193` visited) paired with **FRAP-inspired pairwise competition tuples** `(is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q)` (`480` theoretical states; `270` visited) over `12` adaptive single-approach macro-actions (`3-6s`, `4-11s`, `5-16s` Early Gap-Out).
- **Pillar 2 — Constrained Pairwise Vector Q-Learning (GPI) & Heuristic EDF Mask (`rl_agent.py`):** Linearly additive 4-profile Vector Q-Bank ($Q_m = Q_m^{\text{self}} + \frac{1}{3}\sum_{q \neq d} C_m^{\text{pair}}$) over orthogonal heads (`Commuter Clearance`, `Fairness/Delay`, `Heavy Freight`) trained with Normalized LMS and continuous-time SMDP integral discounting (`dt_smdp`), empirical **Generalized Policy Improvement (C-GPI)** for zero-retraining weight switching (`0.00043 ms`), and a **Predictive Heuristic EDF Deadline Mask** $\mathcal{M}(s,a)$ targeting starvation-mitigation envelope $W_{\text{target}} = 60.0\text{ s}$ (`10.0s` margin, relaxing to max-wait leg when multi-leg deadlines saturate).
- **Pillar 3 — Model-Relative Counterfactual Introspection (`counterfactual_explainer.py`):** Computes exact algebraic component contributions ($\sum_i w_i \Delta Q_i = \Delta Q$), exact 2D Simplex$^3$ convex polygon clipping weight-shift distances across rival Q-heads, and joint 4-leg model-predicted vehicle tipping searches (`2.08 ms` latency, **`100.0%` model decision-flip consistency across `200` audited states, `40/40` verified**). Note: counterfactual attributions reflect exact stored Q-values and parametric $T_{\text{clear}}$ estimates, not empirical field causality.

![SeepageRL Unified Console](images/dashboard_screenshot.png)

---

## 2. Empirical Results (30 Disjoint Test Seeds, Paired CRN)

Evaluated across `1,500` paired CRN runs (`10` controllers $\times$ `5` scenarios $\times$ `30` disjoint test seeds `1..30`, `1,800s` episodes with `300s` warm-up excluded and non-eval warmup cohort isolation), with all learned models (`M0_COUNT`, `M1_STATIC_PCU`, `M2_SEEPAGE_SCALAR` all sharing the same Pairwise-FRAP-EDF backbone, `M3_VECTOR_UNMASKED`, `M4_FULL_PROPOSED`, `DQN_BASELINE`, and Specialists) trained for matched **`2,500` episodes** strictly on disjoint `TRAIN_SEEDS 100001..101000`:

| Scenario (Target $V/C$) | `FIXED` Delay | `WEBSTER` Delay | `QUEUE_ACT` Delay | `M1_PCU` Delay | `M2_SEEPAGE` Delay | `M3_UNMASK` Delay ($W_{\max}$) | `DQN_EDF` Delay | **`M4_PROPOSED` Delay ($W_{\max}$)** | `M4` Starved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1_2W_SURGE`** (~0.57) | 29.86s | 28.40s | 19.52s | 18.82s | 18.47s | 18.40s (57.9s) | 18.59s | **18.49s** (57.7s) | **0.0004** |
| **`S2_BALANCED`** (~0.73) | 70.01s | 40.99s | 28.53s | 26.78s | 25.24s | 25.05s (81.9s) | 24.86s | **25.64s** (75.7s) | **0.0202** |
| **`S3_FREIGHT`** (~0.78) | 133.12s | 51.20s | 31.99s | 30.93s | 28.16s | 26.77s (90.4s) | 27.39s | **28.18s** (77.6s) | **0.0378** |
| **`S4_REGIME_SHIFT`** (~0.68) | 47.27s | 38.18s | 24.14s | 23.72s | 22.49s | 21.80s (82.8s) | 22.35s | **22.09s** (72.1s) | **0.0151** |
| **`S5_OVERLOAD`** (~1.24) | 413.57s | 260.01s | 242.95s | 241.26s | 236.42s | 90.61s (256.1s) | 235.39s | **234.58s** (441.8s) | 0.9472 |

- **Statistical Significance & Trade-off:** `M4_FULL_PROPOSED` cuts mean delay by `38.1%–78.8%` vs `FIXED` and `34.9%–45.0%` vs `WEBSTER` (capped at `MAX_GREEN_DURATION = 16s`) across `S1..S4` ($p_{\text{Holm}} < 10^{-5}$), significantly beats `QUEUE_ACTUATED`, `M0_COUNT` (`19.14s–31.24s`), and `M1_STATIC_PCU` (`18.82s–30.93s`) across `S1..S4` ($p_{\text{Holm}} \le 0.0005$), achieves statistical parity with single-objective `M2_SEEPAGE_SCALAR` ($p_{\text{Holm}} \ge 0.17$), and reduces tail $W_{\max}$ by up to `12.9s` vs unmasked `M3_VECTOR_UNMASKED` (`S3`, `S4`). Under impossible oversaturation (`S5`, $V/C \approx 1.24$), EDF-masked controllers enforce round-robin fairness (`234.58s–242.95s`), whereas unmasked `M3` prioritizes short light legs for higher throughput (`0.520 veh/s`, `90.61s`) by allowing heavy opposing legs to build longer tails. Against continuous 18-feature `DQN_BASELINE`, `M4_FULL_PROPOSED` achieves statistical parity in `S1`, `S4` (`22.09s vs 22.35s`), and `S5` (`234.58s vs 235.39s`) while compiling to a `168 KB` pure-Python JSON edge policy (`models/seepage_edge_policy.json`, `0.233 ms` lookup) with zero-retraining C-GPI switching and analytical counterfactuals.
- **Disjoint Validation, Blind Jitter & Fidelity:** Validated across `20` disjoint `VAL_SEEDS` (`50001..50020`: `S1=18.90s`, `S2=26.49s`, `S3=29.31s`, `S4=22.10s`), tight across `5` independent `2,500`-ep training seeds (`25.84s–27.01s`, mean `26.48s ± 0.48s`), resilient under truly blind physics perturbations (`+15%` jitter: `27.32s`, `+25%` jitter: `27.76s`, low-seepage `27.92s` vs `27.01s` nominal), and verified at **`100.0%` joint decision-flip fidelity** (`40/40` flips verified across `200` audited states, `experiments/counterfactual_fidelity.json`).

---

## 3. Interactive Console & Unified CLI (`reproduce.py` / `simulation.py`)

The Pygame console (`simulation.py`) wraps `HeadlessTrafficEnv` directly via `SimSession` in a single-threaded `1480 × 892` layout (`1060 × 698` viewport preserving the full `1400 × 922` road network + `194px` bottom ribbon + `420px` telemetry cockpit):

```bash
pip install -r requirements.txt
pip install -e . --no-deps
python reproduce.py demo
# Or headless CLI / full pipeline stages:
python reproduce.py demo --headless --scenario S2_BALANCED --seed 42 --duration 300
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
# 1. Lint & run full 23-test invariant, physics, EDF mask, AABB visual & UI parity suite
ruff check .
pytest -v

# Or full verification pipeline (ruff + pytest + 3-seed CRN smoke):
python reproduce.py verify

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
├── rl_state.py                   # Pillar 1: Per-approach T_clear, 360-leg / 480-pair FRAP encoders, exact tipping search
├── rl_agent.py                   # Pillar 2: Orthogonal SMDP integral vector reward, Pairwise-FRAP Q-bank, EDF mask, C-GPI, Edge JSON
├── counterfactual_explainer.py   # Pillar 3: Signed attribution, 2D Simplex^3 convex polygon clipping, joint vehicle tipping points
├── reward.py                     # SMDP vector reward & validated profile scalarization wrapper
├── headless_runner.py            # Unified 1-second SimCore (CRN arrival schedule, Early Gap-Out, cohort isolation) & trainer
├── simulation.py                 # Single-threaded 1480x892 Pygame console (1400x922 road view) + headless CLI wrapping SimCore
├── run_experiments.py            # 10-controller benchmark, Holm-Bonferroni & Wilcoxon stats, validation, blind sensitivity & latency
├── plot_paper_figures.py         # Generates PNG + vector PDF figures (fig1–fig6)
├── tests/
│   └── test_three_pillar_core.py # 23 pytest invariant, CRN, continuation-flow, EDF safety, counterfactual & visual AABB overlap tests
├── experiments/                  # Paired CSVs, Holm-Bonferroni stats, validation JSON, convergence, robustness & sensitivity outputs
├── models/                       # Trained .npz + _meta.json (schema 5.0.0) Q-banks and edge JSON policy
└── docs/                         # PRD, architecture specs, ADRs, function contracts, manuscript & reproduction guide
```
