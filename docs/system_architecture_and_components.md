# System Architecture and Component Specification

**Project Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Architecture Pattern:** Modular `src/seepagerl/` 1-Second SimCore + Independent `LegalPhaseShield` + Unbiased SMDP `Pairwise-FRAP-MORL` + Optional Eclipse SUMO Sublane Cross-Validation (`v6.0.0`, wrapping `v5.0.0` root compatibility scripts)  
**Canonical Run:** [`artifacts/runs/v6_sumo_clean/`](../artifacts/runs/v6_sumo_clean/manifest.json)

---

## 1. End-to-End System Architecture Diagram

```
+---------------------------------------------------------------------------------------+
|                   PAIRED MULTI-SEED EXPERIMENT & STATS RUNNER                         |
|                       (run_experiments.py & plot_paper_figures.py)                    |
|     Scenarios: S1 (2W Surge, V/C~0.57), S2 (Balanced, V/C~0.73), S3 (Freight, ~0.78), |
|                S4 (Regime Shift, V/C~0.68), S5 (Overload Stress Test, V/C~1.24)       |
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
|  - Warm-up cohort isolation (from_eval_cohort) + optional blind stochastic_jitter     |
+---------------------+-------------------------------------------+---------------------+
                      | (Queues per leg, t_red, wait_by_approach) ^ (Action 0..11)
                      v                                           |
+-------------------------------------------+                     |
| PILLAR 1: SEEPAGE & PAIRWISE-FRAP STATE   |                     |
|              (rl_state.py)                |                     |
| - Per-leg T_clear (burst + HV lag + FIFO) |                     |
| - 360-self (193 used) + 480-pair (270)    |                     |
+---------------------+---------------------+                     |
                      | (Leg + Pair states + Global 8-tuple)      |
                      v                                           |
+-------------------------------------------+                     |
| PILLAR 2: CONSTRAINED PAIRWISE Q-LEARNER  |---------------------+
|        (rl_agent.py & reward.py)          |
| - Q_m = Q_self + (1/3)*sum Q_pair         |
|   (SMDP dt_smdp, Commuter/Fairness/Freight)|
| - Predictive Multi-Leg EDF Mask (W_tgt=60)|
| - C-GPI + EdgeLookupController JSON (5.0) |
+---------------------+---------------------+
                      | (Q_m, EDF mask, w_active, T_clear, q_bank, pair_bank)
                      v
+---------------------------------------------------------------------------------------+
| PILLAR 3: DETERMINISTIC COUNTERFACTUAL BOUNDARY INTROSPECTOR                          |
|                         (counterfactual_explainer.py)                                 |
|  - Exact signed contributions w_i * dQ_i (sum == scalar_margin >= 0 under C-GPI)      |
|  - Exact 2D Simplex^3 multi-head convex polygon clipping distance                     |
|  - True joint 4-leg policy vehicle tipping search + EDF wait-to-flip                  |
|  - Separate `tipping_phase` tracking + explicit `decision_source` tag                 |
+---------------------------------------------------------------------------------------+
```

---

## 2. Module Responsibilities & File Mapping

| File Path | Pillar / Layer | Primary Responsibility |
| :--- | :---: | :--- |
| `config.py` | **Core Config** | Single source of truth for physics, `LEG_CLEAR_TIME_CUTOFFS`, `LEG_WAIT_TIME_CUTOFFS`, `APPROACH_ORDER`, `GREEN_MODE_SPECS`, `ACTION_SPACE`, `CANONICAL_PROFILES`, `REWARD_FAIRNESS_BASELINE`, and disjoint seeds. |
| `reproduce.py` | **CLI Driver** | Unified pipeline entry point (`verify`, `train`, `eval`, `figures`, `demo`, `scientific`, `all`). |
| `sumo_simulation.py` | **SUMO Frontend** | Interactive SUMO GUI / headless TraCI runner for `FIXED`, `WEBSTER`, `QUEUE_PRESSURE_PROXY`, and `V6EdgePolicyController` (`pip install -e .[sumo]`). |
| `rl_state.py` | **Pillar 1** | Per-approach conservation-preserving `compute_seepage_clear_time()`, FRAP `encode_leg_state()` (`360` states) & `encode_pair_states_for_leg()` (`480` states), `build_seepage_rl_state()`, and `find_min_vehicles_to_reach_clear_time()`. |
| `rl_agent.py` | **Pillar 2** | Orthogonal 3-head SMDP integral `compute_smdp_vector_reward()`, Pairwise-FRAP `DecomposedVectorQLearner`, shared pure-Python `_compute_edf_mask_list()`, `.npz` + `_meta.json` (`5.0.0`), and zero-NumPy `EdgeLookupController`. |
| `reward.py` | **Reward Shim** | Clean wrapper routing SMDP vector reward computation and validated profile scalarization. |
| `counterfactual_explainer.py` | **Pillar 3** | `CounterfactualIntrospector`: signed component contributions, 2D Simplex$^3$ polygon clipping distance, profile-flip sensitivity, joint 4-leg physical vehicle tipping search, and decision-source tagging. |
| `headless_runner.py` | **SimCore** | Unified 1-second tick `HeadlessTrafficEnv` with CRN arrival schedules, Early Gap-Out, same-phase continuation flow preservation, warmup cohort isolation, 4-approach logging, and trainer. |
| `simulation.py` | **Frontend UI** | Single-threaded `1480x892` Pygame `SimulationApp` + `SimSession` wrapping `HeadlessTrafficEnv` on full `1400x922` road network, bike/rickshaw seepage, wait auroras, and `--headless` CLI. |
| `run_experiments.py` | **Evaluation** | Matched `2,500`-ep training & 30-seed evaluation (`FIXED`, `WEBSTER` capped at `16s`, `QUEUE_ACTUATED`, `M0_COUNT`, `M1_STATIC_PCU`, `M2_SEEPAGE_SCALAR`, `M3_VECTOR_UNMASKED`, `M4_FULL_PROPOSED`, `EDGE_JSON_M4`, `DQN_BASELINE`), `VAL_SEEDS`, specialists, simplex, blind robustness/sensitivity, latency, and Holm-Bonferroni/Wilcoxon stats. |
| `plot_paper_figures.py` | **Visualization** | Generates 300-DPI PNG + vector PDF figures (`fig1`–`fig6`). |
| `src/seepagerl/config/schema.py` | **B2 Config Contract** | Fail-fast typed validation (`SeepagePhysicsConfig`, `SignalTimingConfig`, `ApproachConflictConfig`, `ScenarioConfig`, `SeedPartitionConfig`, `PreferenceWeightConfig`, `validate_runtime_config`). |
| `src/seepagerl/environment/types.py` | **B2 Env Contract** | Truth-hiding `Observation`, `SignalState`, `RequestedAction`, `ExecutedAction`, `StepOutcome`, `StepResult`, `DecisionRecord`, `EpisodeOutcomeSummary`. |
| `src/seepagerl/environment/signal.py` | **C2 Signal FSM** | Discrete 1s `SignalAutomaton` owning green/yellow/all-red transitions and `allow_gap_out` minimum green enforcement. |
| `src/seepagerl/environment/{arrivals,discharge,metrics,observation,simulator}.py` | **C1 Sim Engine** | Modular 1-second `TrafficIntersectionSimulator` separating exogenous arrivals, 3-stage seepage discharge, cohort metrics, and truth-hiding observation builder with isolated RNG streams. |
| `src/seepagerl/model/{seepage,calibration,validation}.py` | **C3 Calibration/SUMO** | `SeepageClearancePredictor` (`[p10, p50, p90]` uncertainty), `fit_seepage_parameters`, and optional Eclipse SUMO `SL2015` TraCI calibration & closed-loop evaluator. |
| `src/seepagerl/control/interfaces.py` | **B2 Control Adapter** | Uniform `SignalController` protocol & adapters (`VectorPolicyAdapter`, `HeadlessEnvContractAdapter`). |
| `src/seepagerl/control/shield.py` | **C2 Legal Shield** | Configuration-driven `LegalPhaseShield` & `ShieldDecision` enforcing conflict groups, clearance lockouts, and green bounds independently of EDF/queues. |
| `src/seepagerl/control/{features,objectives,fairness,baselines,morl}.py` | **D1-D4 Control** | Observation-only encoders (`E0`, `E1`, `E2`), non-positive `r <= 0` SMDP cost objectives (`heavy_freight_priority`), decoupled `HeuristicEDFScheduler`, baselines (`FIXED`, `WEBSTER`, `QUEUE_PRESSURE_PROXY`, `DQN_E2`), `TabularE0SMDPController`, `PairwiseFRAPSMDPController`, and SHA256-verified fail-closed `V6EdgePolicyController` (`schema 6.0.0`). |
| `src/seepagerl/analysis/{counterfactual,statistics,figures}.py` | **F1/E3/G2 Analysis** | Conditional counterfactual explanations (`[p10, p50, p90]`), Holm-Bonferroni & training-cluster statistics, and manifest-gated 300-DPI figures. |
| `src/seepagerl/experiments/{protocol,train,evaluate,manifest,run}.py` | **E1-E2 Harness** | Disjoint train/val/test runner writing immutable `artifacts/runs/<run_id>/` evidence bundles and SHA256 manifests (`python reproduce.py scientific`). |
| `configs/literature_parameters.json` | **C3 Provenance** | Literature priors (ASCE, IRC:106) and SUMO `SL2015` sublane `vType` specifications (`data/README.md` documents empirical data scope). |
| `tests/test_three_pillar_core.py` | **Core Verification** | `23`-test `pytest` suite covering invariants, continuation flow, warmup cohort bounds, EDF safety & parity in `EdgeLookupController`, counterfactual margins, persistence, visual AABB zero-overlap, and UI parity. |
| `tests/test_package_contracts.py` | **B2 Contract Tests** | `4`-test suite verifying fail-fast config validation, observation/truth separation, adapter step mechanics, and EDF parity between `EdgeLookupController` and `DecomposedVectorQLearner`. |
| `tests/test_signal_automaton.py` | **C2 Automaton Tests** | `15` parametrized tests covering `SignalAutomaton` transitions, macro/live trace parity across modes, gap-out, horizon truncation, zero intergreen, and `WEBSTER` compatibility across `S1..S5`. |
| `tests/test_legal_shield.py` | **C2 Shield Reachability** | `8` tests running exhaustive BFS reachability over `SignalAutomaton` + `LegalPhaseShield` invariants, fail-closed bounds checking, and EDF independence. |
| `tests/test_simulator_environment.py` | **C1 Sim Invariants** | `4`-test suite proving RNG stream separation, deterministic replay, idempotent metrics, zero stage double-counting, and horizon boundary safety. |
| `tests/test_phase_c3_to_f.py` | **C3-F Integration** | `4`-test suite covering seepage parameter fitting, observation isolation, `r <= 0` SMDP objectivity, EDF decoupling, counterfactual identity, manifest/plotting, `V6EdgePolicyController` fail-closed handling, and optional live SUMO Sublane execution. |

---

## 3. State-Space, Action-Space, and Memory Footprint Specifications

### 3.1 Phase-Invariant Per-Leg FRAP Self ($s_{t,d}$) & Pairwise Competition ($p_{t,d,q}$)
Each leg $d \in \{\text{North}, \text{East}, \text{South}, \text{West}\}$ is queried via:
$$s_{t,d} = \left( \text{is\_curr}_d, \, b_{T,d}, \, b_{W,d}, \, \text{dom}_d, \, \text{rel\_p}_d \right)$$
* $\text{is\_curr}_d \in \{0, 1\}$: Whether leg $d$ currently holds signal priority (switching incurs `3s` Yellow + `2s` All-Red intergreen).
* $b_{T,d} \in \{0, 1, 2, 3, 4\}$: Per-leg clearance time discretized at `LEG_CLEAR_TIME_CUTOFFS = (0.0, 2.5, 6.0, 11.0)`.
* $b_{W,d} \in \{0, 1, 2, 3\}$: Per-leg max wait discretized at `LEG_WAIT_TIME_CUTOFFS = (12.0, 26.0, 40.0)` giving a pre-EDF runway before $W_{\text{target}} - 10 = 50.0\text{ s}$.
* $\text{dom}_d \in \{0, 1, 2\}$: Dominant class mix (`0`: mixed/car, `1`: $\ge 45\%$ 2W/3W, `2`: HV share $\ge 25\%$ or $\ge 2$ HVs).
* $\text{rel\_p}_d \in \{0, 1, 2\}$: Relative PCU queue rank (`0`: $<0.5 \times \max$, `1`: $\ge 0.5 \times \max$, `2`: $\approx \max$).

Paired with 3 competing opponent tuples per leg $p_{t,d,q} = (\text{is\_curr}_d, b_{T,d}, b_{W,d}, \text{opp\_b}_{T,q}, \text{opp\_b}_{W,q})$ using `PAIR_OPP_CLEAR_CUTOFFS = (0.0, 6.0)` ($|\mathcal{S}_{\text{pair}}| = 480$):
* **Canonical `v6_sumo_clean` Footprint (`artifacts/runs/v6_sumo_clean/edge_policy_v6.json`, `schema_version = "6.0.0"`):** `194.9 KB` SHA256-verified pure-JSON policy (`balanced`: `153` self / `247` pair; `commuter_priority`: `151` / `250`; `freight_priority`: `151` / `256`; `heavy_freight_priority`: `155` / `242` visited keys plus explicit visited masks eliminating unvisited `0.0` optimism).
* **Legacy `v5.0.0` Footprint (`models/`):** Preserved frozen (`193` populated self-leg keys, `270` pair keys; `models/seepage_edge_policy.json` occupies `172,015 B` / `168.0 KB`).

### 3.2 Action Space ($\mathcal{A}$)
* $|\mathcal{A}| = 12$ protected single-approach adaptive macro-actions (`4` approaches $\times$ `3` Early Gap-Out modes):
  * Modes per leg: `0`: Quick (`3-6s`), `1`: Standard (`4-11s`), `2`: Flush (`5-16s`)
  * `0..2`: `North`, `3..5`: `East`, `6..8`: `South`, `9..11`: `West`.
