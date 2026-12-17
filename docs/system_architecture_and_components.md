# System Architecture and Component Specification

**Project Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Architecture Pattern:** Unified 1-Second SimCore + 4-Phase `Seepage-FRAP-EDF` Vector RL with Exact Counterfactual Introspection  
**Version:** 3.0.0

---

## 1. End-to-End System Architecture Diagram

```
+---------------------------------------------------------------------------------------+
|                   PAIRED MULTI-SEED EXPERIMENT & STATS RUNNER                         |
|                       (run_experiments.py & plot_paper_figures.py)                    |
|     Scenarios: S1 (2W Surge, V/C~0.62), S2 (Balanced, V/C~0.74), S3 (Freight, ~0.80), |
|                S4 (Regime Shift, V/C~0.71), S5 (Overload Stress Test, V/C~1.24)       |
|     CRN: Pre-generated action-independent arrival schedule from arrival_rng(seed)     |
|     Disjoint Seeds: TRAIN [100001..101000] | VAL [50001..50020] | TEST [1..30]        |
+-------------------------------------------+-------------------------------------------+
                                            |
                                            v
+---------------------------------------------------------------------------------------+
|            UNIFIED 1-SECOND TICK SIMULATION CORE (`HeadlessTrafficEnv`)                |
|             (headless_runner.py — shared directly by Pygame `SimSession`)             |
|  - Protected 4-phase split phasing (N, E, S, W) + 3s Yellow + 2s All-Red intergreen   |
|  - Adaptive Early Gap-Out (3-6s, 4-11s, 5-16s) + same-phase flow continuity (no relag)|
|  - Warm-up cohort isolation (from_eval_cohort) + optional stochastic_jitter testing   |
+---------------------+-------------------------------------------+---------------------+
                      | (Queues per leg, t_red, wait_by_approach) ^ (Action 0..11)
                      v                                           |
+-------------------------------------------+                     |
| PILLAR 1: SEEPAGE DISCHARGE & FRAP STATE  |                     |
|              (rl_state.py)                |                     |
| - Per-leg T_clear (burst + HV lag + FIFO) |                     |
| - 360-state per-leg FRAP tuple (236 used) |                     |
+---------------------+---------------------+                     |
                      | (Leg states + Global 8-tuple + Telemetry) |
                      v                                           |
+-------------------------------------------+                     |
| PILLAR 2: CONSTRAINED VECTOR Q-LEARNER    |---------------------+
|        (rl_agent.py & reward.py)          |
| - 4-Profile Vector Q-Bank Q_m(ls, mode)   |
|   (Commuter, Fairness, Freight heads)     |
| - Predictive Multi-Leg EDF Mask (W_max=60)|
| - C-GPI + UCB + EdgeLookupController JSON |
+---------------------+---------------------+
                      | (Q_m, EDF mask, w_active, T_clear, q_bank)
                      v
+---------------------------------------------------------------------------------------+
| PILLAR 3: DETERMINISTIC COUNTERFACTUAL BOUNDARY INTROSPECTOR                          |
|                         (counterfactual_explainer.py)                                 |
|  - Exact signed contributions w_i * dQ_i (sum == scalar_margin >= 0 under C-GPI)      |
|  - Simplex-constrained minimum L2 weight shift across all rival actions & heads       |
|  - Leg-State Lattice Walk + Monotone Exact Search for truck/bus/car/bike tipping pts  |
|  - Separate `tipping_phase` tracking + explicit `decision_source` tag                 |
+---------------------------------------------------------------------------------------+
```

---

## 2. Module Responsibilities & File Mapping

| File Path | Pillar / Layer | Primary Responsibility |
| :--- | :---: | :--- |
| `config.py` | **Core Config** | Single source of truth for physics, `LEG_CLEAR_TIME_CUTOFFS`, `LEG_WAIT_TIME_CUTOFFS`, `APPROACH_ORDER`, `GREEN_MODE_SPECS`, `ACTION_SPACE`, `CANONICAL_PROFILES`, `REWARD_FAIRNESS_BASELINE`, and disjoint seeds. |
| `reproduce.py` | **CLI Driver** | Unified pipeline entry point (`verify`, `train`, `eval`, `figures`, `demo`, `all`). |
| `rl_state.py` | **Pillar 1** | Per-approach conservation-preserving `compute_seepage_clear_time()`, FRAP `encode_leg_state()` (`360` states/leg), `build_seepage_rl_state()`, and exact monotone search `find_min_vehicles_to_reach_clear_time()`. |
| `rl_agent.py` | **Pillar 2** | Orthogonal 3-head `compute_smdp_vector_reward()`, shared pure-Python `_compute_edf_mask_list()`, `compute_starvation_mask()`, `DecomposedVectorQLearner` with C-GPI, UCB exploration, `.npz` + `_meta.json` persistence, and zero-NumPy `EdgeLookupController`. |
| `reward.py` | **Reward Shim** | Clean wrapper routing SMDP vector reward computation and profile scalarization. |
| `counterfactual_explainer.py` | **Pillar 3** | `CounterfactualIntrospector`: signed component contributions, Simplex-constrained L2 boundary distance, profile-flip sensitivity, promoted leg-state walk + exact vehicle tipping points, and decision-source tagging. |
| `headless_runner.py` | **SimCore** | Unified 1-second tick `HeadlessTrafficEnv` with CRN arrival schedules, Early Gap-Out, same-phase continuation flow preservation, warmup cohort isolation, 4-approach logging, and Q-bank trainer. |
| `simulation.py` | **Frontend UI** | Single-threaded Pygame `SimulationApp` + `SimSession` wrapping `HeadlessTrafficEnv`, with bike + rickshaw seepage rendering, `STARVATION_WAIT_THRESHOLD`-scaled auroras, and `--headless` CLI support. |
| `run_experiments.py` | **Evaluation** | Matched `2,500`-episode training & 30-seed evaluation (`FIXED`, `WEBSTER`, `QUEUE_ACTUATED`, `M0_COUNT`, `M1_STATIC_PCU`, `M2_SEEPAGE_SCALAR`, `M2_FRAP_SCALAR`, `M3_VECTOR_UNMASKED`, `M4_FULL_PROPOSED`, `DQN_BASELINE`), `VAL_SEEDS` validation, specialists, simplex, jitter robustness, sensitivity, latency, and paired statistics. |
| `plot_paper_figures.py` | **Visualization** | Generates 300-DPI PNG + vector PDF publication figures (`fig1`–`fig6`). |
| `tests/test_three_pillar_core.py` | **Verification** | `21`-test `pytest` suite covering invariants, continuation flow, warmup cohort bounds, EDF safety in `EdgeLookupController`, counterfactual margins, persistence, and UI parity. |

---

## 3. State-Space, Action-Space, and Memory Footprint Specifications

### 3.1 Phase-Invariant Per-Leg FRAP State ($s_{t,d} \in \mathcal{S}_{\text{leg}}$)
Each leg $d \in \{\text{North}, \text{East}, \text{South}, \text{West}\}$ is queried identically via a 5-tuple:
$$s_{t,d} = \left( \text{is\_curr}_d, \, b_{T,d}, \, b_{W,d}, \, \text{dom}_d, \, \text{rel\_p}_d \right)$$
* $\text{is\_curr}_d \in \{0, 1\}$: Whether leg $d$ currently holds signal priority (switching incurs `3s` Yellow + `2s` All-Red intergreen).
* $b_{T,d} \in \{0, 1, 2, 3, 4\}$: Per-leg clearance time discretized at `LEG_CLEAR_TIME_CUTOFFS = (0.0, 2.5, 5.0, 10.0)`.
* $b_{W,d} \in \{0, 1, 2, 3\}$: Per-leg max wait discretized at `LEG_WAIT_TIME_CUTOFFS = (15.0, 30.0, 45.0)` aligned to `W_max = 60.0s`.
* $\text{dom}_d \in \{0, 1, 2\}$: Dominant class mix (`0`: mixed/car, `1`: $\ge 45\%$ bikes, `2`: HV share $\ge 25\%$ or $\ge 2$ HVs).
* $\text{rel\_p}_d \in \{0, 1, 2\}$: Relative PCU queue rank across the intersection (`0`: $<0.5 \times \max$, `1`: $\ge 0.5 \times \max$, `2`: $\approx \max$).
* **Cardinality:** $|\mathcal{S}_{\text{leg}}| = 2 \times 5 \times 4 \times 3 \times 3 = 360$ theoretical leg keys (`236` populated in `models/seepage_vector_qbank.npz`, `57.5 KB` total; edge JSON `models/seepage_edge_policy.json` occupies `39.1 KB`).

### 3.2 Action Space ($\mathcal{A}$)
* $|\mathcal{A}| = 12$ protected single-approach adaptive macro-actions (`4` approaches $\times$ `3` Early Gap-Out modes):
  * Modes per leg: `0`: Quick (`3-6s`), `1`: Standard (`4-11s`), `2`: Flush (`5-16s`)
  * `0..2`: `North`, `3..5`: `East`, `6..8`: `South`, `9..11`: `West`.
