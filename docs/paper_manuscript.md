# SeepageRL (`Seepage-FRAP-EDF`): Physics-Informed Zero-Retraining Multi-Objective Traffic Signal Control with Exact Counterfactual Auditability

**Target Venues:** IEEE ITSC / IEEE Transactions on Intelligent Transportation Systems (T-ITS) / Transportation Research Part C  
**Code & Reproducibility:** `SatyaTejaChukka/adaptive-traffic-signal` (`experiments/run_manifest.json`)

---

## Abstract

Reinforcement learning (RL) traffic signal controllers built for lane-disciplined homogeneous traffic degrade significantly under heterogeneous, non-lane-disciplined urban conditions with high two-wheeler shares, heavy freight vehicles, and turning conflict constraints. We present **SeepageRL** (`Seepage-FRAP-EDF`), a lightweight, CPU-executable three-pillar tabular control architecture operating on a protected 4-phase single-approach controller with adaptive Early Gap-Out (`3-6s`, `4-11s`, `5-16s`). SeepageRL integrates: (1) a per-approach three-stage physical clearance estimator $T_{\text{clear}}$ embedded in a compact 360-state phase-invariant FRAP leg representation (`236` visited leg states); (2) a 4-profile reward-decomposed Vector Q-Bank trained with C-GPI Expected-SARSA over orthogonal objectives (`Commuter`, `Fairness`, `Freight`), enabling instantaneous (`0.00038 ms`) zero-retraining preference adaptation under a predictive multi-leg Earliest-Deadline-First (EDF) starvation mask ($W_{\text{target}} = 60\text{ s}$); and (3) deterministic counterfactual boundary introspection providing exact signed component attributions, closed-form Simplex-constrained KKT weight-shift distances, and monotone-searched physical vehicle tipping points in `0.467 ms` with `100.0%` bucket-transition fidelity across `200` audited states. Evaluated across `1,500` paired Common Random Number (CRN) runs (`10` controllers $\times$ `5` scenarios $\times$ `30` disjoint test seeds) under matched `2,500`-episode training budgets, SeepageRL reduces mean uncensored delay by `37.9%–80.4%` vs. fixed-time control (`26.36s` vs. `134.48s` in heavy freight `S3`, $p_{\text{Holm}} < 10^{-5}$) and `35.5%–45.1%` vs. capacity-aware Webster splits (`p_Holm < 10^-5`), outperforms scalar count/PCU and unmasked vector ablations, stays within `0.17–0.25s` of dedicated retrained scalar specialists without retraining, and compiles to a `39.1 KB` pure-Python JSON edge controller enforcing identical EDF safety constraints.

---

## 1. Introduction

Urban intersections across South and Southeast Asia exhibit non-lane-disciplined heterogeneous flow: motorcycles (`bike`) and auto-rickshaws (`rickshaw`) seep laterally during red intervals to gather at the stop-line box and burst out at green onset ($S_{\text{burst}} = 3.60\text{ veh/s}$), whereas heavy buses and trucks block lateral channels ($\rho_{\text{HV}}$) and induce startup inertia lag ($\tau_{\text{lag}}$). Simultaneously, avoiding permissive right/left-turn collisions on four-arm intersections without dedicated protected left-turn sub-phases motivates protected 4-phase split control (`North`, `East`, `South`, `West` dynamically scheduled on demand) combined with Early Gap-Out to limit fixed intergreen waste (`3s` Yellow + `2s` All-Red).

To achieve high efficiency, operational agility, and mathematical auditability in `57.5 KB` (`39.1 KB` pure-JSON edge export), SeepageRL combines three integrated pillars:
1. **Pillar 1 — Conservation-Preserving Seepage Clearance & FRAP Leg State (`rl_state.py`):** Per-leg three-stage $T_{\text{clear}}$ model strictly conserving two-wheelers across $\alpha_{\text{seep}} \in [0, \alpha_{\max}]$, compressed into a phase-invariant 5-tuple `(is_curr, b_t, b_w, dom, rel_p)` with `LEG_CLEAR_TIME_CUTOFFS = (0.0, 2.5, 5.0, 10.0)` and `LEG_WAIT_TIME_CUTOFFS = (15.0, 30.0, 45.0)`.
2. **Pillar 2 — Constrained Vector Q-Learning with C-GPI & Predictive Multi-Leg EDF Mask (`rl_agent.py`):** Synchronous Expected-SARSA across $M=4$ canonical preference profiles (`balanced`, `commuter_priority`, `freight_priority`, `emergency_corridor`) with visit-count decayed learning rates, UCB-scaled exploration, SMDP continuous-time discounting ($\gamma^{\Delta t / 5.0}$), and a unified pure-Python EDF look-ahead mask targeting $W_{\max} = 60.0\text{ s}$.
3. **Pillar 3 — Exact Counterfactual Boundary Introspection (`counterfactual_explainer.py`):** Closed-form KKT projection onto $\Delta^2$, exact signed component contributions summing to $\Delta Q$, promoted leg-state walk in `q_bank`, and monotone binary search over $T_{\text{clear}}$ for integer vehicle tipping counts.

---

## 2. Methodology

### 2.1 Pillar 1: Per-Leg Seepage Clearance ($T_{\text{clear}}$) & FRAP Encoding
For each approach leg $d \in \{\text{North}, \text{East}, \text{South}, \text{West}\}$:
$$\rho_{\text{HV},d} = \min\left(1.0, \, \frac{N_{\text{bus},d} + N_{\text{truck},d}}{\max(1, N_{\text{total},d})} \cdot \beta_{\text{block}}\right), \qquad \alpha_{\text{seep},d} = \alpha_{\max} \left(1 - e^{-t_{\text{red},d}/\tau_{\text{seep}}}\right)\left(1 - \rho_{\text{HV},d}\right)$$
$$N_{\text{seep},d} = \alpha_{\text{seep},d}(N_{\text{bike},d} + 0.5 N_{\text{rickshaw},d}), \qquad T_{\text{clear}}(d) = \frac{N_{\text{seep},d}}{S_{\text{burst}}} + \tau_{\max}\left(1 - e^{-\lambda_{\text{HV}}(N_{\text{bus},d}+N_{\text{truck},d})}\right) + \frac{\text{PCU}_{\text{platoon},d}}{S_{\text{sat}}}$$
Each leg $d$ maps to `5`-bucket clearance $b_{T,d}$, `4`-bucket wait $b_{W,d}$, class dominance $\text{dom}_d \in \{0,1,2\}$, current-phase flag $\text{is\_curr}_d \in \{0,1\}$, and relative queue demand $\text{rel\_p}_d \in \{0,1,2\}$ ($360$ per-leg states total).

### 2.2 Pillar 2: Orthogonal Vector Q-Learning, C-GPI, and Predictive Multi-Leg EDF Masking
The SMDP reward vector $\mathbf{r}_t = [r_{\text{commuter}}, r_{\text{fairness}}, r_{\text{freight}}]^\top \in \mathbb{R}^3$ preserves strict positivity in steady-state fairness via `REWARD_FAIRNESS_BASELINE = 7.0`. Under any preference vector $\mathbf{w} \in \Delta^2$:
$$a^* = \arg\max_{a \in \{0..11\}} \left( \max_{m \in \{1..4\}} \mathbf{w}^\top \mathbf{Q}_m(s_{\text{leg}(a)}, \text{mode}(a)) + \mathcal{M}_{\text{EDF}}(s, a) \right)$$
where $\mathcal{M}_{\text{EDF}}(s,a)$ prunes empty legs and simulates serving occupied competing legs sorted by earliest waiting-time deadline (`W_max - 2.0s`, active critical window at `W_max - 10.0s`), with deadlock-free fallback to the most starved occupied leg.

---

## 3. Experimental Setup

- **Unified 1-Second Core & Strict Splits:** `HeadlessTrafficEnv` uses pre-generated action-independent CRN arrivals (`arrival_rng(seed)`), non-eval warm-up cohort flagging (`warmup_sec = 300s`, episode `1,800s`), same-phase green continuation flow continuity, and strictly disjoint `TRAIN_SEEDS` (`100001..101000`), `VAL_SEEDS` (`50001..50020`), and `TEST_SEEDS` (`1..30`).
- **Matched Training & Baselines (`10` Controllers):** All trained models (`M0_COUNT`, `M1_STATIC_PCU`, `M2_SEEPAGE_SCALAR`, `M2_FRAP_SCALAR`, `M3_VECTOR_UNMASKED`, `M4_FULL_PROPOSED`, `DQN_BASELINE`, `SPECIALIST_COMMUTER`, `SPECIALIST_FREIGHT`) receive equal **`2,500` training episodes** (`900s` duration). Classical baselines are `FIXED` (strict non-gapping `10s` round-robin), lag-adjusted `WEBSTER` cycle splits, and hysteresis `QUEUE_ACTUATED`. `DQN_BASELINE` uses an 18-feature continuous state vector, `ReLU` 64-unit MLP, Adam optimizer, Polyak target network ($\tau=0.02$), and the same EDF starvation mask.

---

## 4. Results & Discussion

### 4.1 Main Benchmark & Ablation (`30` Paired Test Seeds, `1,500` Runs)

| Model | `S1_2W_SURGE` Delay | `S2_BALANCED` Delay | `S3_FREIGHT` Delay | `S4_REGIME_SHIFT` Delay | Mean $W_{\max}$ (`S1`/`S2`/`S3`/`S4`, s) | Starved Share (`S1`/`S2`/`S3`/`S4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FIXED` | 31.07s | 52.93s | 134.48s | 46.50s | 125.6 / 220.2 / 496.3 / 234.0 | 0.071 / 0.270 / 0.558 / 0.203 |
| `WEBSTER` | 29.92s | 37.53s | 48.00s | 38.95s | 120.0 / 140.4 / 186.3 / 175.9 | 0.053 / 0.127 / 0.236 / 0.129 |
| `M0_COUNT` | 21.60s | 27.41s | 33.31s | 25.50s | 77.1 / 85.7 / 94.1 / 88.2 | 0.017 / 0.059 / 0.126 / 0.054 |
| `M1_STATIC_PCU` | 20.92s | 26.33s | 34.35s | 26.53s | 75.4 / 83.0 / 99.6 / 92.9 | 0.013 / 0.054 / 0.148 / 0.072 |
| `M2_SEEPAGE_SCALAR` | 23.58s | 32.74s | 42.72s | 31.17s | 78.7 / 90.7 / 104.0 / 100.8 | 0.022 / 0.107 / 0.252 / 0.114 |
| `M2_FRAP_SCALAR` | 20.35s | 23.64s | 26.28s | 22.54s | 61.9 / 69.2 / 76.9 / 72.8 | 0.001 / 0.008 / 0.029 / 0.012 |
| `M3_VECTOR_UNMASKED` | 19.74s | 23.14s | 29.71s | 23.70s | 86.8 / 97.0 / 134.3 / 121.0 | 0.013 / 0.029 / 0.094 / 0.047 |
| `QUEUE_ACTUATED` | 19.62s | 23.13s | 26.65s | 22.15s | 73.8 / 78.6 / 84.1 / 80.5 | 0.008 / 0.022 / 0.051 / 0.026 |
| `DQN_BASELINE` (EDF) | **18.76s** | **21.62s** | **24.26s** | **20.70s** | **57.3 / 61.8 / 67.0 / 64.4** | **0.0001 / 0.001 / 0.010 / 0.003** |
| **`M4_FULL_PROPOSED`** | **19.31s** | **22.77s** | **26.36s** | **21.99s** | **61.0 / 66.5 / 78.4 / 71.4** | **0.0005 / 0.005 / 0.029 / 0.012** |

Under sustained oversaturation (`S5_OVERLOAD_STRESS`, target $V/C \approx 1.24$), `M4_FULL_PROPOSED` achieves `336.76s` delay (`0.4449 veh/s` throughput), outperforming `FIXED` (`501.44s`), scalar count/PCU (`439.65s`/`441.65s`), and `M2_FRAP_SCALAR` (`401.88s`) while matching `DQN_BASELINE` (`335.46s`, $p_{\text{Holm}} = 0.925$), whereas static capacity-maximizing `WEBSTER` cycle splits achieve higher saturation capacity (`261.01s`, `0.5066 veh/s`) when queues never clear.

### 4.2 Disjoint Validation, Zero-Retraining Switch, Robustness & Interpretability
- **Validation Seeds (`VAL_SEEDS 50001..50020`, `experiments/validation_check.json`):** `S1=20.034s`, `S2=23.590s`, `S3=26.885s`, `S4=21.860s` confirm zero overfitting to `TEST_SEEDS`.
- **Zero-Retraining C-GPI vs. 2,500-Ep FRAP Specialists (`S2_BALANCED`):** Instantaneous switching produces `22.262s` (`balanced`), `22.861s` (`commuter_priority`), `23.062s` (`freight_priority`), and `23.557s` (`emergency_corridor`) compared against retrained scalar specialists `SPECIALIST_COMMUTER` (`22.687s`) and `SPECIALIST_FREIGHT` (`22.810s`).
- **Perturbation & Stochastic Jitter Robustness (`S2_BALANCED`):** Nominal `22.805s`, `-20%` capacity flow `38.493s`, `+20%` flow `19.196s`, low seepage `23.161s`, `15%` unobserved cycle execution jitter `22.918s` (starv `0.0046`), and `25%` jitter `23.176s` (starv `0.0062`).
- **Counterfactual Fidelity, Latency & Footprint:** `100.0%` bucket-transition fidelity across `200` audited states (`17` decision-flip crossings verified), `0.00038 ms` profile switch, `0.0895 ms` action selection, `0.467 ms` counterfactual explanation, `57.5 KB` compressed `.npz` (`236` stored leg keys), and `39.1 KB` pure-Python `seepage_edge_policy.json`.

### 4.3 Limitations & Honest Trade-offs
1. **Discrete Quantization vs. Continuous Neural Approximation:** Under matched `2,500`-episode training, continuous 18-feature `DQN_BASELINE` equipped with our EDF mask lowers undersaturated mean delay by `0.55s–2.10s` relative to bucketed tabular `M4_FULL_PROPOSED` ($p_{\text{Holm}} \le 1.5\times 10^{-5}$). Tabular `Seepage-FRAP-EDF` trades that `~1–2s` neural margin for sub-microsecond multi-objective C-GPI weight switching (`0.00038 ms`), deterministic simplex/tipping counterfactuals, and `39.1 KB` pure-Python deployment without neural inference dependencies.
2. **Soft Target Envelope vs. Hard Mathematical Bound under 4-Phase Split Phasing:** Because 4-phase switching incurs `5s` intergreen per approach switch (`20s/cycle` clearance overhead), `W_target = 60.0s` operates as a high-compliance target envelope (`S1` mean `W_max = 61.0s`, `0.05%` starved) rather than a strict `0%` hard invariant during correlated heavy-vehicle surges (`S3` `2.89%` starved).
3. **Simulation Fidelity:** All evaluations use our 1-second macroscopic-platoon/seepage simulator; micro-simulator cross-validation (e.g., SUMO sublane model) and field loop/camera calibration remain future work.
