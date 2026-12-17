# Architecture Decision Records (`decisions.md`)

**Project Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Version:** `v5.0.0` baseline ADRs (superseded for canonical `v6.0.0` research rebuild decisions by [`research_decisions.md`](research_decisions.md) & [`artifacts/runs/v6_sumo_clean/manifest.json`](../artifacts/runs/v6_sumo_clean/manifest.json))

---

## ADR-001: Unify Repository into a Cohesive 3-Pillar Architecture on 1-Second SimCore
* **Status:** Accepted (Updated v5.0.0)
* **Decision:** Keep the 3-pillar architecture tabular, deterministic, and CPU-executable while unifying training, benchmarking, and the Pygame visualizer (`SimSession`) onto one 1-second-tick `HeadlessTrafficEnv` simulation core (`SimCore`) with strictly isolated `TRAIN_SEEDS`, `VAL_SEEDS`, and `TEST_SEEDS` so zero physics drift exists between evaluation and demonstration.

---

## ADR-002: Protected 4-Phase Split Phasing with Adaptive Early Gap-Out
* **Status:** Accepted (v5.0.0)
* **Context:** Concurrent opposing-approach NS/EW green phases create permissive left/right-turn collision conflicts on undirected 4-arm intersections and waste fixed green blocks after queues empty.
* **Decision:** Enforce strict protected single-approach phasing (`North`, `East`, `South`, `West` in `APPROACH_ORDER`) with `3s` Yellow + `2s` All-Red (`5s` intergreen) whenever switching approaches, paired with 12 macro-actions (`3` adaptive modes per leg: `3-6s`, `4-11s`, `5-16s`) implementing real-time Early Gap-Out once queued vehicles clear (preserving startup lag across same-approach continuations).

---

## ADR-003: Per-Approach Conservation-Preserving Seepage Discharge ($T_{\text{clear}}$) & Pairwise-FRAP State
* **Status:** Accepted (Updated v5.0.0)
* **Decision:** Compute the 3-stage seepage clearance equation (`S_burst = 3.60 veh/s`, `S_sat = 1.20 PCU/s`, bounded `tau_lag`, `rho_hv` pore blockage) individually per leg while conserving two-wheelers across all $\alpha_{\text{seep}} \in [0, \alpha_{\max}]$. Encode each approach via a 5-tuple FRAP-style phase-invariant self state `(is_curr, b_t, b_w, dom, rel_p)` (`360` theoretical states) plus 3 pairwise-competition tuples `(is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q)` (`480` theoretical states) using aligned cutoffs `LEG_CLEAR_TIME_CUTOFFS = (0.0, 2.5, 6.0, 11.0)`, `LEG_WAIT_TIME_CUTOFFS = (12.0, 26.0, 40.0)`, and `PAIR_OPP_CLEAR_CUTOFFS = (0.0, 6.0)`.

---

## ADR-004: Additive Pairwise-FRAP Vector Q-Bank, Continuous SMDP Integral Discounting, and EDF Masking
* **Status:** Accepted (Updated v5.0.0)
* **Decision:** Decompose per-leg value additively as $Q_m(s, (d, k)) = Q_m^{\text{self}}(s_{t,d}, k) + \frac{1}{3}\sum_{q \neq d} C_m^{\text{pair}}(p_{d,q}, k)$ updated via Normalized LMS (`0.75 * alpha_eff` / `0.25 * alpha_eff`) across 3 orthogonal heads (`r_commuter`, `r_fairness`, `r_freight` centered at `(2.5, 5.5, 2.5)`) and $M=4$ canonical profiles (`GAMMA = 0.90`). Apply exact continuous-time SMDP integral discounting `dt_smdp = (1 - gamma^(dt/5)) / (1 - gamma)` to eliminate duration-bias distortion, track per-profile visit counts with under-visited mode coverage (`< 8` visits), and enforce predictive multi-leg EDF masking $\mathcal{M}(s,a)$ targeting bounded starvation-mitigation envelope $W_{\text{target}} = 60.0\text{ s}$ identically across `DecomposedVectorQLearner` and zero-NumPy `EdgeLookupController`.

---

## ADR-005: Exact 2D Simplex^3 Polygon Clipping + Joint Physical Vehicle Tipping Counterfactuals
* **Status:** Accepted (Updated v5.0.0)
* **Decision:** Clip the exact feasible 2D Simplex$^3$ polytope across all rival heads (`_min_cgpi_simplex_distance`), compute exact signed component contributions `w_i * dQ_i` (summing strictly to `scalar_margin`), record strict tie-consistent `profile_flips`, and evaluate full 4-leg joint policy re-encoding (`_find_joint_vehicle_flip`) returning integer truck/bus/car/bike additions (`-1` when invariant within `[1..40]`).
