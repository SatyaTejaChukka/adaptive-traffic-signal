# SeepageRL (`Seepage-Pairwise-FRAP-EDF`): Parametric Seepage-Aware Multi-Objective Traffic Signal Control with Model-Relative Counterfactual Analysis

**Study Scope:** Empirical Synthetic-Benchmark Study (`docs/research_decisions.md`, `artifacts/exploratory/README.md`)  
**Code & Reproducibility:** `SatyaTejaChukka/adaptive-traffic-signal` (`experiments/run_manifest.json`)

---

## Abstract

Reinforcement learning (RL) traffic signal controllers built for lane-disciplined homogeneous traffic degrade significantly under heterogeneous, non-lane-disciplined urban conditions with high two-wheeler shares, heavy freight vehicles, and turning conflict constraints. We present **SeepageRL** (`Seepage-Pairwise-FRAP-EDF`), a lightweight, CPU-executable three-layer tabular control benchmark operating on a protected 4-phase single-approach controller with adaptive Early Gap-Out (`3-6s`, `4-11s`, `5-16s`). SeepageRL integrates: (1) a parametric per-approach three-stage clearance estimator $T_{\text{clear}}$ embedded in a FRAP-inspired linearly additive pairwise-competition state factorization (`193` visited self-leg states + `270` visited pair-competition states); (2) a 4-profile reward-decomposed Vector Q-Bank trained with Normalized LMS Expected-SARSA and continuous-time SMDP integral discounting (`dt_smdp`) over orthogonal objectives (`Commuter`, `Fairness`, `Freight`), enabling instantaneous (`0.00043 ms`) zero-retraining Generalized Policy Improvement (GPI) weight switching under a predictive heuristic Earliest-Deadline-First (EDF) starvation mask targeting $W_{\text{target}} = 60\text{ s}$; and (3) model-relative counterfactual boundary introspection providing exact algebraic component attributions, exact 2D Simplex$^3$ convex polygon clipping weight-shift distances, and joint 4-leg model-predicted vehicle tipping searches in `2.08 ms` with **`100.0%` stored-policy decision-flip consistency across `200` audited states (`40/40` verified)**. Evaluated in our synthetic 1-second discrete simulator across `1,500` paired Common Random Number (CRN) runs (`10` controllers $\times$ `5` scenarios $\times$ `30` disjoint test seeds) under matched `2,500`-episode training budgets, SeepageRL reduces mean uncensored delay by `38.1%–78.8%` vs. fixed-time control (`28.18s` vs. `133.12s` in heavy freight `S3`, $p_{\text{Holm}} < 10^{-5}$) and `34.9%–45.0%` vs. lag-adjusted Webster splits (`p_Holm < 10^-5`), significantly beats queue-actuated, raw-count, and static-PCU Pairwise-FRAP baselines across `S1–S4`, matches single-objective `M2_SEEPAGE_SCALAR` (`p_Holm >= 0.17`), cuts tail $W_{\max}$ up to `12.9s` vs. unmasked `M3`, and compiles to a `168 KB` (`172,015 B`) pure-Python JSON edge controller (`0.233 ms` lookup).

---

## 1. Introduction

Urban intersections across South and Southeast Asia exhibit non-lane-disciplined heterogeneous flow: motorcycles (`bike`) and auto-rickshaws (`rickshaw`) seep laterally during red intervals to gather at the stop-line box and burst out at green onset ($S_{\text{burst}} = 3.60\text{ veh/s}$), whereas heavy buses and trucks block lateral channels ($\rho_{\text{HV}}$) and induce startup inertia lag ($\tau_{\text{lag}}$). Simultaneously, avoiding permissive right/left-turn collisions on four-arm intersections without dedicated protected left-turn sub-phases motivates protected 4-phase split control (`North`, `East`, `South`, `West` dynamically scheduled on demand) combined with Early Gap-Out to limit fixed intergreen waste (`3s` Yellow + `2s` All-Red).

Building on prior FRAP phase-competition factorization (Zheng et al., 2019), multi-objective GPI (Barreto et al., 2017), and action-masked traffic safety control, SeepageRL integrates three engineering components in `120.1 KB` compressed `.npz` (`168.0 KB` pure-JSON edge export):
1. **Pillar 1 — Conservation-Preserving Parametric Seepage Estimator & Pairwise-FRAP State (`rl_state.py`):** Per-leg three-stage parametric $T_{\text{clear}}$ estimator strictly conserving two-wheelers across $\alpha_{\text{seep}} \in [0, \alpha_{\max}]$, compressed into phase-invariant self states `(is_curr, b_t, b_w, dom, rel_p)` and ordered pairwise opponent states `(is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q)` with `LEG_CLEAR_TIME_CUTOFFS = (0.0, 2.5, 6.0, 11.0)`, `LEG_WAIT_TIME_CUTOFFS = (12.0, 26.0, 40.0)`, and `PAIR_OPP_CLEAR_CUTOFFS = (0.0, 6.0)`. Note that discretized leg/pair states act as an aggregated partial observation of the richer simulator queue state.
2. **Pillar 2 — Additive Pairwise Vector Q-Learning, GPI & Heuristic EDF Mask (`rl_agent.py`):** Linear additive $Q_m = Q_m^{\text{self}} + \frac{1}{3}\sum_{q \neq d} C_m^{\text{pair}}$ updated via Normalized LMS (`0.75 * alpha` / `0.25 * alpha`) across $M=4$ canonical preference vectors (`balanced`, `commuter_priority`, `freight_priority`, `emergency_corridor`—where the fourth acts as a `[0.05, 0.10, 0.85]` high-freight weight prior without separate emergency-vehicle arrivals) with per-profile visit counts, continuous-time SMDP integral discounting `dt_smdp` (`GAMMA = 0.90`), and a unified pure-Python heuristic EDF deadline mask targeting bounded envelope $W_{\text{target}} = 60.0\text{ s}$.
3. **Pillar 3 — Model-Relative Counterfactual Boundary Introspection (`counterfactual_explainer.py`):** Exact 2D Simplex$^3$ polygon clipping across stored rival heads (`_min_cgpi_simplex_distance`), exact signed component contributions summing to $\Delta Q$, and true joint 4-leg model-predicted vehicle tipping search (`_find_joint_vehicle_flip`) conditioned on the parametric $T_{\text{clear}}$ estimator and stored Q-bank.

---

## 2. Methodology

### 2.1 Pillar 1: Per-Leg Seepage Clearance ($T_{\text{clear}}$) & Pairwise-FRAP Encoding
For each approach leg $d \in \{\text{North}, \text{East}, \text{South}, \text{West}\}$:
$$\rho_{\text{HV},d} = \min\left(1.0, \, \frac{N_{\text{bus},d} + N_{\text{truck},d}}{\max(1, N_{\text{total},d})} \cdot \beta_{\text{block}}\right), \qquad \alpha_{\text{seep},d} = \alpha_{\max} \left(1 - e^{-t_{\text{red},d}/\tau_{\text{seep}}}\right)\left(1 - \rho_{\text{HV},d}\right)$$
$$N_{\text{seep},d} = \alpha_{\text{seep},d}(N_{\text{bike},d} + 0.5 N_{\text{rickshaw},d}), \qquad T_{\text{clear}}(d) = \frac{N_{\text{seep},d}}{S_{\text{burst}}} + \tau_{\max}\left(1 - e^{-\lambda_{\text{HV}}(N_{\text{bus},d}+N_{\text{truck},d})}\right) + \frac{\text{PCU}_{\text{platoon},d}}{S_{\text{sat}}}$$
Each leg $d$ maps to `5`-bucket clearance $b_{T,d}$, `4`-bucket wait $b_{W,d}$, class dominance $\text{dom}_d \in \{0,1,2\}$, current-phase flag $\text{is\_curr}_d \in \{0,1\}$, and relative PCU rank $\text{rel\_p}_d \in \{0,1,2\}$ ($360$ self states), coupled with $3$ ordered opponent competition pairs `(is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q)` ($480$ pair states).

### 2.2 Pillar 2: Orthogonal Pairwise Vector Q-Learning, C-GPI, and Predictive Multi-Leg EDF Masking
The SMDP integral reward vector $\mathbf{r}_t = [r_{\text{commuter}}, r_{\text{fairness}}, r_{\text{freight}}]^\top \in \mathbb{R}^3$ applies continuous-time integral scaling $dt_{\text{smdp}} = \frac{1 - \gamma^{\Delta t/5}}{1 - \gamma}$ ($\gamma = 0.90$, baselines `(2.5, 5.5, 2.5)`) so value estimates remain unbiased across `6s`/`11s`/`16s` action durations and intergreen transitions. Under any preference vector $\mathbf{w} \in \Delta^2$:
$$a^* = \arg\max_{a=(d,k) \in \{0..11\}} \left( \max_{m \in \{1..4\}} \mathbf{w}^\top \left[\mathbf{Q}_m^{\text{self}}(s_{t,d}, k) + \frac{1}{3}\sum_{q \neq d} \mathbf{C}_m^{\text{pair}}(p_{t,d,q}, k)\right] + \mathcal{M}_{\text{EDF}}(s, a) \right)$$
where $\mathcal{M}_{\text{EDF}}(s,a)$ prunes empty legs and simulates serving occupied competing legs sorted by earliest waiting-time deadline (`W_target - 2.0s`, critical window at `W_target - 10.0s`), with deadlock-free fallback to the most starved occupied leg.

---

## 3. Experimental Setup

- **Unified 1-Second Core & Strict Splits:** `HeadlessTrafficEnv` uses pre-generated action-independent CRN arrivals (`arrival_rng(seed)`), non-eval warm-up cohort flagging (`warmup_sec = 300s`, episode `1,800s`), same-phase green continuation flow continuity, and strictly disjoint `TRAIN_SEEDS` (`100001..101000`), `VAL_SEEDS` (`50001..50020`), and `TEST_SEEDS` (`1..30`).
- **Matched Training & Baselines (`10` Controllers):** All trained models (`M0_COUNT`, `M1_STATIC_PCU`, `M2_SEEPAGE_SCALAR` on identical Pairwise-FRAP-EDF tabular architecture, `M3_VECTOR_UNMASKED`, `M4_FULL_PROPOSED`, `DQN_BASELINE`, `SPECIALIST_COMMUTER`, `SPECIALIST_FREIGHT`) receive equal **`2,500` training episodes** (`900s` duration) without oracle profile hints in `benchmark_results.csv`. Classical baselines are `FIXED` (`11s` round-robin), lag-adjusted `WEBSTER` cycle splits capped cleanly at `MAX_GREEN_DURATION = 16s`, and hysteresis `QUEUE_ACTUATED`. `DQN_BASELINE` uses an 18-feature continuous state vector, `ReLU` 48-unit MLP, Adam optimizer, Polyak target network ($\tau=0.02$), terminal `done` gating, and the identical EDF starvation mask.

---

## 4. Results & Discussion

### 4.1 Main Benchmark & Ablation (`30` Paired Test Seeds, `1,500` Runs)

| Model | `S1_2W_SURGE` Delay | `S2_BALANCED` Delay | `S3_FREIGHT` Delay | `S4_REGIME_SHIFT` Delay | Mean $W_{\max}$ (`S1`/`S2`/`S3`/`S4`, s) | Starved Share (`S1`/`S2`/`S3`/`S4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FIXED` | 29.86s | 70.01s | 133.12s | 47.27s | 110.9 / 286.6 / 435.6 / 228.7 | 0.048 / 0.425 / 0.641 / 0.210 |
| `WEBSTER` (cap 16s) | 28.40s | 40.99s | 51.20s | 38.18s | 101.7 / 135.8 / 169.4 / 138.7 | 0.032 / 0.220 / 0.327 / 0.186 |
| `QUEUE_ACTUATED` | 19.52s | 28.53s | 31.99s | 24.14s | 66.3 / 80.0 / 86.5 / 79.3 | 0.004 / 0.046 / 0.086 / 0.035 |
| `M0_COUNT` | 19.14s | 26.62s | 31.24s | 24.08s | 58.3 / 79.1 / 86.1 / 81.5 | 0.0001 / 0.026 / 0.063 / 0.028 |
| `M1_STATIC_PCU` | 18.82s | 26.78s | 30.93s | 23.72s | 58.3 / 77.8 / 87.2 / 82.3 | 0.0003 / 0.023 / 0.058 / 0.027 |
| `M2_SEEPAGE_SCALAR` | 18.47s | 25.24s | 28.16s | 22.49s | 57.4 / 75.9 / 79.4 / 75.9 | 0.0001 / 0.018 / 0.040 / 0.019 |
| `M3_VECTOR_UNMASKED` | **18.40s** | 25.05s | **26.77s** | **21.80s** | 57.9 / 81.9 / 90.4 / 82.8 | 0.0003 / 0.019 / 0.035 / 0.015 |
| `DQN_BASELINE` (EDF) | 18.59s | **24.86s** | 27.39s | 22.35s | **54.8 / 71.4 / 76.9 / 72.9** | **0.0000 / 0.010 / 0.030 / 0.015** |
| `EDGE_JSON_M4` | 18.50s | 25.77s | 28.28s | 22.17s | 57.7 / 76.0 / 77.7 / 72.3 | 0.0004 / 0.021 / 0.039 / 0.015 |
| **`M4_FULL_PROPOSED`** | **18.49s** | **25.64s** | **28.18s** | **22.09s** | **57.7 / 75.7 / 77.6 / 72.1** | **0.0004 / 0.020 / 0.038 / 0.015** |

Across `S1..S4`, `M4_FULL_PROPOSED` significantly beats `FIXED`, `WEBSTER`, `QUEUE_ACTUATED`, `M0_COUNT`, and `M1_STATIC_PCU` ($p_{\text{Holm}} \le 0.0005$) and preserves exact statistical parity with `M2_SEEPAGE_SCALAR` ($p_{\text{Holm}} \ge 0.17$) and `EDGE_JSON_M4` ($p_{\text{Holm}} \ge 0.17$). Under sustained oversaturation (`S5_OVERLOAD_STRESS`, target $V/C \approx 1.24$), `M4_FULL_PROPOSED` achieves `234.58s` delay (`W_max=441.8s`, `0.411 veh/s`), outperforming `FIXED` (`413.57s`), `WEBSTER` (`260.01s`), `QUEUE_ACTUATED` (`242.95s`), `M0/M1` (`240.63s/241.26s`), and `DQN_BASELINE` (`235.39s`), while demonstrating the throughput-vs-fairness trade-off against unmasked `M3_VECTOR_UNMASKED` (`90.61s`, `0.520 veh/s`, `69.3%` starved share vs `94.7%`).

### 4.2 Disjoint Validation, Zero-Retraining Switch, Blind Robustness & Interpretability
- **Validation Seeds (`VAL_SEEDS 50001..50020`, `experiments/validation_check.json`):** `S1=18.895s`, `S2=26.493s`, `S3=29.309s`, `S4=22.103s` confirm zero overfitting to `TEST_SEEDS`. Five independent `2,500`-ep training seeds span `25.837s–27.011s` (`mean = 26.480s`, `SD = 0.478s`).
- **Zero-Retraining C-GPI vs. 2,500-Ep Specialists (`S2_BALANCED`, `VAL_SEEDS[:10]`):** Instantaneous profile switching shifts HV vs. two-wheeler delay smoothly (`canonical_balanced = 27.011s [bike 25.26s, HV 30.28s]`, `canonical_commuter = 26.791s [bike 24.97s, HV 30.29s]`, `canonical_freight = 25.773s [bike 24.89s, HV 26.96s]`, `canonical_emergency = 26.495s`), with `canonical_commuter` outperforming retrained `SPECIALIST_COMMUTER` (`27.591s`, `bike 25.13s`) and `canonical_freight` staying within `0.44s–0.61s` of `SPECIALIST_FREIGHT` (`25.334s`, `HV 26.35s`) with zero retraining.
- **True Blind Perturbation & Stochastic Jitter Robustness (`S2_BALANCED`):** While the controller observes nominal `SeepageParams()` only, environment shifts yield `27.011s` nominal, `27.924s` low-seepage (`alpha_max=0.45, beta_block=2.0`), `27.320s` under `+15%` unobserved discharge jitter, `27.757s` under `+25%` jitter, `20.819s` at `+20%` capacity flow, and `79.861s` when capacity drops `-20%`.
- **Counterfactual Fidelity, Latency & Footprint:** **`100.0%` joint decision-flip fidelity across `200` audited states (`40/40` flips verified)**, `0.00043 ms` profile switch, `0.170 ms` action selection, `0.233 ms` pure-Python edge JSON lookup, `2.077 ms` full counterfactual explanation, `120.1 KB` (`122,964 B`) compressed `.npz` (`193` self + `270` pair keys), and `168.0 KB` (`172,015 B`) pure-Python `seepage_edge_policy.json`.

### 4.3 Limitations & Honest Trade-offs
1. **Discrete Quantization vs. Continuous Neural Approximation:** Under matched `2,500`-episode training, continuous 18-feature `DQN_BASELINE` equipped with our EDF mask lowers undersaturated `S2`/`S3` mean delay by `0.78s–0.80s` relative to bucketed tabular `M4_FULL_PROPOSED` ($p_{\text{Holm}} \le 0.0086$), while `M4` matches or slightly betters `DQN` in `S1`, `S4`, and `S5`. Tabular `Seepage-Pairwise-FRAP-EDF` trades that `~0.8s` continuous approximation edge in `S2/S3` for sub-microsecond multi-objective C-GPI weight switching (`0.00043 ms`), exact 2D Simplex counterfactuals with `100%` flip fidelity, and `168 KB` pure-Python JSON deployment without neural inference dependencies.
2. **Bounded Starvation Target vs. Zero-Violation Invariant under 4-Phase Split Phasing:** Because 4-phase switching incurs `5s` intergreen per approach switch (`20s/cycle` clearance overhead), $W_{\text{target}} = 60.0\text{ s}$ operates as a high-compliance starvation-mitigation target envelope (`S1` mean `W_max = 57.7s`, `0.04%` starved; `S2` `2.02%`) rather than a strict `0%` hard invariant during correlated heavy-vehicle surges (`S3` `3.78%` starved).
3. **Simulation Fidelity:** All evaluations use our 1-second macroscopic-platoon/seepage simulator; micro-simulator cross-validation (e.g., SUMO sublane model) and field loop/camera calibration remain future work.
