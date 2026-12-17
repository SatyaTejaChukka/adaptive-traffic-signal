# Architecture Decision Records (`decisions.md`)

**Project Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Version:** 3.0.0 (`Seepage-FRAP-EDF` 4-Phase Unified Architecture)

---

## ADR-001: Unify Repository into a Cohesive 3-Pillar Architecture on 1-Second SimCore
* **Status:** Accepted (Updated v3.0.0)
* **Decision:** Keep the 3-pillar architecture tabular, deterministic, and CPU-executable while unifying training, benchmarking, and the Pygame visualizer (`SimSession`) onto one 1-second-tick `HeadlessTrafficEnv` simulation core (`SimCore`) so zero physics drift exists between evaluation and demonstration.

---

## ADR-002: Protected 4-Phase Split Phasing with Adaptive Early Gap-Out
* **Status:** Accepted (v3.0.0)
* **Context:** Concurrent opposing-approach NS/EW green phases create permissive left/right-turn collision conflicts on undirected 4-arm intersections and waste fixed 5s/10s/15s green blocks after queues empty.
* **Decision:** Enforce strict protected single-approach phasing (`North`, `East`, `South`, `West` in `APPROACH_ORDER`) with `3s` Yellow + `2s` All-Red (`5s` intergreen) whenever switching approaches, paired with 12 macro-actions (`3` adaptive modes per leg: `3-6s`, `4-11s`, `5-16s`) implementing real-time Early Gap-Out once queued vehicles clear (preserving startup lag across same-approach continuations).

---

## ADR-003: Per-Approach Conservation-Preserving Seepage Discharge ($T_{\text{clear}}$) & FRAP Leg State
* **Status:** Accepted (Updated v3.0.0)
* **Decision:** Compute the 3-stage seepage clearance equation (`S_burst = 3.60 veh/s`, `S_sat = 1.20 PCU/s`, bounded `tau_lag`, `rho_hv` pore blockage) individually per leg while conserving two-wheelers across all $\alpha_{\text{seep}} \in [0, \alpha_{\max}]$. Encode each approach via a 5-tuple FRAP-style phase-invariant state `(is_curr, b_t, b_w, dom, rel_p)` using centralized cutoffs `LEG_CLEAR_TIME_CUTOFFS = (0.0, 2.5, 5.0, 10.0)` and `LEG_WAIT_TIME_CUTOFFS = (15.0, 30.0, 45.0)` (`360` theoretical states per leg; shared weight-decomposed evaluation across legs).

---

## ADR-004: Orthogonal Multi-Profile Vector Q-Bank with C-GPI & Predictive Multi-Leg EDF Masking
* **Status:** Accepted (Updated v3.0.0)
* **Decision:** Formulate 3 orthogonal SMDP reward-rate heads—`r_commuter`, `r_fairness` (anchored with `fairness_baseline = 7.0`), and `r_freight`—across $M=4$ canonical profiles (`balanced`, `commuter_priority`, `freight_priority`, `emergency_corridor`) updated synchronously via C-GPI Expected-SARSA with UCB-scaled exploration (`max(4.0, 0.5 * q_span)`). Protect against multi-leg starvation via a Predictive Multi-Leg EDF Action Mask $\mathcal{M}(s,a)$ targeting $W_{\max} = 60.0\text{ s}$ (`10.0s` look-ahead margin), sharing identical pure-Python masking logic (`_compute_edf_mask_list`) across both `DecomposedVectorQLearner` and zero-NumPy `EdgeLookupController`.

---

## ADR-005: Exact Simplex Boundary + Leg-Lattice Walk Counterfactuals
* **Status:** Accepted (Updated v3.0.0)
* **Decision:** Use closed-form KKT active-set projection onto $\Delta^2$ for exact minimum L2 weight shifts, compute exact signed component contributions `w_i * dQ_i` (summing strictly to `scalar_margin`), select feasible non-negative comparison actions (`tipping_phase` tracked explicitly when opposing queues are empty), walk promoted `(b_t, dom, rel_p)` leg states in `q_bank` to locate physical flipping buckets, and execute exact monotone binary search over `compute_seepage_clear_time()` for truck, bus, car, and bike tipping counts.
