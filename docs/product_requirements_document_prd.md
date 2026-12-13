# Product Requirements Document (PRD): Zero-Retraining Multi-Objective Traffic Signal Control for Heterogeneous Seepage Traffic

**Project Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Document Version:** 3.0.0 (`Seepage-FRAP-EDF` 4-Phase Unified Architecture)  
**Proposed Paper Title:** *Zero-Retraining Multi-Objective Traffic Signal Control for Heterogeneous Seepage Traffic via Physics-Informed Per-Leg Q-Learning and Exact Counterfactual Introspection*  
**Target Venues:** IEEE Transactions on Intelligent Transportation Systems (T-ITS) / Transportation Research Part C  

---

## 1. Executive Summary & Scientific Motivation

Existing reinforcement learning (RL) traffic signal controllers suffer from three structural limitations when deployed in heterogeneous, non-lane-disciplined urban intersections:
1. **Linear Queue Discharge Fallacy & Permissive Turning Conflicts:** Standard count-based and static Passenger Car Unit (PCU) representations ignore red-phase two-wheeler lateral filtering (**seepage**) and heavy-vehicle startup inertia/blockage. Simultaneously, naive concurrent opposing NS/EW phases create left/right permissive turn conflicts unless protected single-approach phasing (`North`, `East`, `South`, `West`) is enforced with `3s` Yellow + `2s` All-Red intergreen clearances and adaptive Early Gap-Out to recover phase-overhead capacity.
2. **Retraining Lock-In & Unlearned Starvation Overrides:** Switching between operational traffic regimes (`balanced`, `commuter_priority`, `freight_priority`, `emergency_corridor`) in scalar Q-learning invalidates the learned Q-table, while unmodeled ad-hoc starvation overrides corrupt Bellman targets and fail to prevent multi-leg starvation under asymmetric surges.
3. **Opaque Black-Box Decisions:** Approximate explainable RL (SHAP/LIME) methods cannot provide verifiable decision margins, simplex weight-flip sensitivity, or exact integer vehicle tipping counts under latency constraints.

---

## 2. The Three Core Technical Contributions (`Seepage-FRAP-EDF`)

### 2.1 Pillar 1: Per-Approach Seepage Discharge ($T_{\text{clear}}$) & Phase-Invariant FRAP Encoding
For each approach leg $d \in \{\text{North}, \text{East}, \text{South}, \text{West}\}$ with queued class counts $N_{k,d}$ and elapsed red duration $t_{\text{red},d}$:

$$\rho_{\text{HV},d} = \min\left(1.0, \, \frac{N_{\text{bus},d} + N_{\text{truck},d}}{\max(1, N_{\text{total},d})} \cdot \beta_{\text{block}}\right), \qquad \alpha_{\text{seep},d} = \alpha_{\max} \left(1 - e^{-t_{\text{red},d} / \tau_{\text{seep}}}\right) \left(1 - \rho_{\text{HV},d}\right)$$

$$N_{\text{seep},d} = \alpha_{\text{seep},d} \left(N_{\text{bike},d} + 0.5 N_{\text{rickshaw},d}\right), \qquad \tau_{\text{lag}}(N_{\text{HV},d}) = \tau_{\max} \left(1 - e^{-\lambda_{\text{HV}}(N_{\text{bus},d} + N_{\text{truck},d})}\right)$$

$$T_{\text{clear}}(d) = \frac{N_{\text{seep},d}}{S_{\text{burst}}} + \tau_{\text{lag}}(N_{\text{HV},d}) + \frac{\text{PCU}_{\text{platoon},d}}{S_{\text{sat}}}$$

Rather than suffering exponential tabular curse-of-dimensionality over `4` simultaneous legs, Pillar 1 scores each leg through a **FRAP-style phase-invariant 5-tuple** $s_{t,d} = (\text{is\_curr}_d, b_{T,d}, b_{W,d}, \text{dom}_d, \text{rel\_p}_d) \in \mathcal{S}_{\text{leg}}$ ($|\mathcal{S}_{\text{leg}}| = 360$), preserving full cross-leg queue/wait visibility via `rel_p` and `build_seepage_rl_state()` telemetry. Each chosen action selects both the served approach $d \in \{0,1,2,3\}$ and an adaptive Early Gap-Out budget (`3-6s`, `4-11s`, or `5-16s`).

---

### 2.2 Pillar 2: Constrained Vector Q-Learning, C-GPI, and Predictive Multi-Leg EDF Masking
The controller optimizes a 3-dimensional duration-normalized SMDP reward vector $\mathbf{r}_t = [r_{\text{commuter}}, r_{\text{fairness}}, r_{\text{freight}}]^\top \in \mathbb{R}^3$ (anchored at `REWARD_FAIRNESS_BASELINE = 7.0` so steady-state $Q > 0$ avoids SMDP discounting distortion) across $M = 4$ canonical profiles (`CANONICAL_PROFILES`):

| Profile Name ($m$) | Commuter ($w_0$) | Fairness ($w_1$) | Freight ($w_2$) | Operational Objective |
| :--- | :---: | :---: | :---: | :--- |
| `balanced` | $0.30$ | $0.50$ | $0.20$ | Balanced mixed traffic delay and fairness |
| `commuter_priority` | $0.70$ | $0.25$ | $0.05$ | Peak motorcycle, rickshaw, and car rush |
| `freight_priority` | $0.05$ | $0.25$ | $0.70$ | Industrial corridor heavy-vehicle progression |
| `emergency_corridor` | $0.05$ | $0.10$ | $0.85$ | Maximum corridor priority for transit/freight |

At every decision step, C-GPI evaluates $\max_{m \in \{1..4\}} \mathbf{w}_{\text{runtime}}^\top \mathbf{Q}_m(s_{t,d}, \text{mode})$ subject to a **Predictive Multi-Leg EDF Starvation Mask** $\mathcal{M}(s,a)$ (`W_max = 60.0s`, `lookahead_margin = 10.0s`) that suppresses empty approaches and prunes moves whose `switch_cost + exp_g` sequence would cause occupied competing legs ordered by earliest deadline to breach `W_max - 2.0s`. All safety logic lives in one pure-Python routine `_compute_edf_mask_list`, guaranteeing identical safety guarantees across `DecomposedVectorQLearner` and the zero-NumPy `EdgeLookupController`.

---

### 2.3 Pillar 3: Deterministic Counterfactual Boundary Introspection (EQPI)
For every selected action $a_1^*$ and best feasible rival action $a_2^*$, `CounterfactualIntrospector` computes:
1. **Exact Component Attribution:** Signed $w_i (Q(a_1^*) - Q(a_2^*))_i$ contributions summing identically to `scalar_margin` (guaranteed $\ge 0$ under unconstrained `learned_cgpi`).
2. **Simplex-Constrained Boundary Distance:** Closed-form KKT active-set projection onto $\Delta^2$ yielding exact minimum $\|\Delta \mathbf{w}\|_2$ weight perturbation to flip decisions.
3. **Physical Tipping Points:** Walks promoted FRAP leg buckets `(b_t, dom, rel_p)` in `q_bank` for `tipping_phase` and executes monotone exact search over `compute_seepage_clear_time()` for truck, bus, car, and bike tipping counts alongside EDF wait-to-flip duration (`0.467 ms` mean latency).

---

## 4. Mandatory Simulation Rigor & Invariants

1. **Unified 1-Second Tick Core:** Both `headless_runner.py` and `simulation.py` execute identical per-approach discharge, Early Gap-Out, same-phase continuation flow preservation (no redundant startup lag when extending green on the active approach), and 1-second vehicle delay accounting.
2. **Action-Independent CRN & Warm-Up Cohort Isolation:** Pre-generated arrival schedules draw solely from `arrival_rng(seed)` over disjoint `TRAIN_SEEDS` (`100001..101000`), `VAL_SEEDS` (`50001..50020`), and `TEST_SEEDS` (`1..30`). Residual warm-up vehicles entering before `warmup_sec = 300s` carry `from_eval_cohort = False` so `starved_vehicle_share` strictly remains bounded in `[0, 1]` even under oversaturated `S5_OVERLOAD_STRESS`.
3. **Uncensored Evaluation:** Mean uncensored delay integrates both departed vehicles and residual queued vehicles at $t = T_{\max}$.
