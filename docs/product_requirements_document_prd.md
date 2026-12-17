# Product Requirements Document (PRD): Zero-Retraining Multi-Objective Traffic Signal Control for Heterogeneous Seepage Traffic

**Project Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Document Version:** 5.0.0 (`Seepage-Pairwise-FRAP-EDF` 4-Phase Unified Architecture)  
**Proposed Paper Title:** *Zero-Retraining Multi-Objective Traffic Signal Control for Heterogeneous Seepage Traffic via Physics-Informed Pairwise-FRAP Q-Learning and Exact Counterfactual Introspection*  
**Target Venues:** IEEE Transactions on Intelligent Transportation Systems (T-ITS) / Transportation Research Part C  

---

## 1. Executive Summary & Scientific Motivation

Existing reinforcement learning (RL) traffic signal controllers suffer from three structural limitations when deployed in heterogeneous, non-lane-disciplined urban intersections:
1. **Linear Queue Discharge Fallacy & Permissive Turning Conflicts:** Standard count-based and static Passenger Car Unit (PCU) representations ignore red-phase two-wheeler lateral filtering (**seepage**) and heavy-vehicle startup inertia/blockage. Simultaneously, naive concurrent opposing NS/EW phases create left/right permissive turn conflicts unless protected single-approach phasing (`North`, `East`, `South`, `West`) is enforced with `3s` Yellow + `2s` All-Red intergreen clearances and adaptive Early Gap-Out to recover phase-overhead capacity.
2. **Retraining Lock-In & Unlearned Starvation Overrides:** Switching between operational traffic regimes (`balanced`, `commuter_priority`, `freight_priority`, `emergency_corridor`) in scalar Q-learning invalidates the learned Q-table, while unmodeled ad-hoc starvation overrides corrupt Bellman targets and fail to prevent multi-leg starvation under asymmetric surges.
3. **Opaque Black-Box Decisions:** Approximate explainable RL (SHAP/LIME) methods cannot provide verifiable decision margins, simplex weight-flip sensitivity, or exact integer vehicle tipping counts under latency constraints.

---

## 2. The Three Core Technical Contributions (`Seepage-FRAP-EDF`)

### 2.1 Pillar 1: Per-Approach Seepage Discharge ($T_{\text{clear}}$) & Pairwise-FRAP Encoding
For each approach leg $d \in \{\text{North}, \text{East}, \text{South}, \text{West}\}$ with queued class counts $N_{k,d}$ and elapsed red duration $t_{\text{red},d}$:

$$\rho_{\text{HV},d} = \min\left(1.0, \, \frac{N_{\text{bus},d} + N_{\text{truck},d}}{\max(1, N_{\text{total},d})} \cdot \beta_{\text{block}}\right), \qquad \alpha_{\text{seep},d} = \alpha_{\max} \left(1 - e^{-t_{\text{red},d} / \tau_{\text{seep}}}\right) \left(1 - \rho_{\text{HV},d}\right)$$

$$N_{\text{seep},d} = \alpha_{\text{seep},d} \left(N_{\text{bike},d} + 0.5 N_{\text{rickshaw},d}\right), \qquad \tau_{\text{lag}}(N_{\text{HV},d}) = \tau_{\max} \left(1 - e^{-\lambda_{\text{HV}}(N_{\text{bus},d} + N_{\text{truck},d})}\right)$$

$$T_{\text{clear}}(d) = \frac{N_{\text{seep},d}}{S_{\text{burst}}} + \tau_{\text{lag}}(N_{\text{HV},d}) + \frac{\text{PCU}_{\text{platoon},d}}{S_{\text{sat}}}$$

To capture direct multi-approach competition without exponential 4-leg explosion, Pillar 1 combines a **phase-invariant per-leg self tuple** $s_{t,d} = (\text{is\_curr}_d, b_{T,d}, b_{W,d}, \text{dom}_d, \text{rel\_p}_d) \in \mathcal{S}_{\text{leg}}$ ($|\mathcal{S}_{\text{leg}}| = 360$, aligned cutoffs `(0.0, 2.5, 6.0, 11.0)` & `(12.0, 26.0, 40.0)`) with three ordered **pairwise competition tuples** $p_{t,d,q} = (\text{is\_curr}_d, b_{T,d}, b_{W,d}, \text{opp\_b}_{T,q}, \text{opp\_b}_{W,q}) \in \mathcal{S}_{\text{pair}}$ ($|\mathcal{S}_{\text{pair}}| = 480$, $q \neq d$). Each chosen action selects both the served approach $d \in \{0,1,2,3\}$ and an adaptive Early Gap-Out budget (`3-6s`, `4-11s`, or `5-16s`).

---

### 2.2 Pillar 2: Additive Pairwise-FRAP Vector Q-Learning, C-GPI, and Predictive Multi-Leg EDF Masking
The controller optimizes a 3-dimensional continuous-time SMDP integral reward vector $\mathbf{r}_t = [r_{\text{commuter}}, r_{\text{fairness}}, r_{\text{freight}}]^\top \in \mathbb{R}^3$ (`dt_smdp = (1 - gamma^(dt/5)) / (1 - gamma)`, `GAMMA = 0.90`, centered baselines `(2.5, 5.5, 2.5)`) across $M = 4$ canonical profiles (`CANONICAL_PROFILES`), decomposing action values linearly as $Q_m(s, (d, k)) = Q_m^{\text{self}}(s_{t,d}, k) + \frac{1}{3}\sum_{q \neq d} C_m^{\text{pair}}(p_{t,d,q}, k)$ via Normalized LMS updates (`0.75 * alpha_eff` / `0.25 * alpha_eff`):

| Profile Name ($m$) | Commuter ($w_0$) | Fairness ($w_1$) | Freight ($w_2$) | Operational Objective |
| :--- | :---: | :---: | :---: | :--- |
| `balanced` | $0.30$ | $0.50$ | $0.20$ | Balanced mixed traffic delay and fairness |
| `commuter_priority` | $0.70$ | $0.25$ | $0.05$ | Peak motorcycle, rickshaw, and car rush |
| `freight_priority` | $0.05$ | $0.25$ | $0.70$ | Industrial corridor heavy-vehicle progression |
| `emergency_corridor` | $0.05$ | $0.10$ | $0.85$ | Maximum corridor priority for transit/freight |

At every decision step, C-GPI evaluates $\max_{m \in \{1..4\}} \mathbf{w}_{\text{runtime}}^\top \mathbf{Q}_m(s, a)$ subject to a **Predictive Multi-Leg EDF Starvation Mask** $\mathcal{M}(s,a)$ targeting bounded starvation-mitigation envelope $W_{\text{target}} = 60.0\text{ s}$ (`lookahead_margin = 10.0s`) that suppresses empty approaches and prunes moves whose `switch_cost + exp_g` sequence would cause occupied competing legs ordered by earliest deadline to breach `W_target - 2.0s`. All safety logic lives in one pure-Python routine `_compute_edf_mask_list`, guaranteeing identical safety behavior across `DecomposedVectorQLearner` and the zero-NumPy `EdgeLookupController`.

---

### 2.3 Pillar 3: Deterministic Counterfactual Boundary Introspection (EQPI)
For every selected action $a_1^*$ and best feasible rival action $a_2^*$, `CounterfactualIntrospector` computes:
1. **Exact Component Attribution:** Signed $w_i (Q(a_1^*) - Q(a_2^*))_i$ contributions summing identically to `scalar_margin` (guaranteed $\ge 0$ under unconstrained `learned_cgpi`).
2. **2D Simplex$^3$ Multi-Head Boundary Distance:** Exact convex polygon clipping over $\Delta^2$ (`_min_cgpi_simplex_distance`) yielding the minimum $\|\Delta \mathbf{w}\|_2$ weight perturbation to flip decisions across all rival heads.
3. **True Joint Physical Tipping Points:** Evaluates full 4-leg Pairwise-FRAP re-encoding (`_find_joint_vehicle_flip`) returning exact integer truck, bus, car, and bike tipping counts (`-1` when invariant within `[1..40]`) alongside occupied-only EDF wait-to-flip duration (`2.08 ms` mean latency, `100.0%` joint flip fidelity across `200` audited states).

---

## 4. Mandatory Simulation Rigor & Invariants

1. **Unified 1-Second Tick Core:** Both `headless_runner.py` and `simulation.py` execute identical per-approach discharge, Early Gap-Out, same-phase continuation flow preservation (no redundant startup lag when extending green on the active approach), and 1-second vehicle delay accounting.
2. **Action-Independent CRN & Warm-Up Cohort Isolation:** Pre-generated arrival schedules draw solely from `arrival_rng(seed)` over disjoint `TRAIN_SEEDS` (`100001..101000`), `VAL_SEEDS` (`50001..50020`), and `TEST_SEEDS` (`1..30`). Residual warm-up vehicles entering before `warmup_sec = 300s` carry `from_eval_cohort = False` so `starved_vehicle_share` strictly remains bounded in `[0, 1]` even under oversaturated `S5_OVERLOAD_STRESS`.
3. **Uncensored Evaluation:** Mean uncensored delay integrates both departed vehicles and residual queued vehicles at $t = T_{\max}$.
