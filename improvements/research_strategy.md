# Research Paper Strategy & Current Readiness Status

**Project:** SeepageRL (`Seepage-FRAP-EDF`) — Physics-Informed Zero-Retraining Multi-Objective Traffic Signal Control  
**Updated:** December 13, 2026 (`v3.0.0`)

---

## 1. Current State Assessment (`v3.0.0` `Seepage-FRAP-EDF`)

All 3 architectural pillars, protected 4-phase single-approach split phasing with Early Gap-Out (`3-6s`, `4-11s`, `5-16s`), the unified 1-second simulation core (`headless_runner.py`), the single-threaded Pygame console (`simulation.py` wrapping `SimSession`), matched `2,500`-episode baselines (`FIXED`, lag-adjusted `WEBSTER`, hysteresis `QUEUE_ACTUATED`, `M0_COUNT`, `M1_STATIC_PCU`, `M2_SEEPAGE_SCALAR`, `M2_FRAP_SCALAR`, `M3_VECTOR_UNMASKED`, 18-feature Adam `DQN_BASELINE`, FRAP Specialists), disjoint `VAL_SEEDS` validation, `stochastic_jitter` robustness perturbations, Holm-Bonferroni statistics, and 6 publication figures (`PNG + PDF`) are integrated and verified (`21 passed` in `pytest`).

### Key Architectural Fixes Applied (`v3.0.0`)
1. **True Common Random Numbers (CRN) & Disjoint Seeds:** Arrival schedules pre-generated from `arrival_rng(seed)` independent of controller actions; `TRAIN_SEEDS` (`100001–101000`), `VAL_SEEDS` (`50001–50020`), and `TEST_SEEDS` (`1–30`) strictly disjoint; warm-up cohort isolation guarantees `starved_vehicle_share <= 1.0`.
2. **Unified 1-Second Physics (`SimCore`) & Continuation Flow:** Protected 4-phase switching (`3s` Yellow + `2s` All-Red), per-leg `T_clear` with non-zero `red_elapsed`, same-phase green continuation flow continuity (no redundant startup lag), and adaptive Early Gap-Out.
3. **FRAP State + Multi-Leg EDF Mask & Edge Parity:** Phase-invariant 360-state per-leg tuple `(is_curr, b_t, b_w, dom, rel_p)` with UCB exploration, orthogonal SMDP heads (`fairness_baseline = 7.0`), and shared pure-Python `_compute_edf_mask_list` (`W_max = 60.0s`) enforced identically in `DecomposedVectorQLearner` and `EdgeLookupController`.
4. **Exact Counterfactual Auditability:** Non-negative margins under unconstrained `learned_cgpi` (`tipping_phase` tracked separately when opposing legs are empty), closed-form Simplex KKT distances, promoted leg-lattice probing, and `100.0%` bucket-transition fidelity across `200` audited states.

---

## 2. Target Venues & Remaining External-Validity Extensions

| Venue | Target Fit | Status / Notes |
| :--- | :--- | :--- |
| **IEEE ITSC / IV (Conference)** | Primary fast-feedback target | Manuscript draft (`docs/paper_manuscript.md`), `1,500`-run CSVs, stats, and `fig1`–`fig6` ready |
| **IEEE T-ITS / TR Part C (Journal)** | Full journal submission | Consider adding **SUMO** sublane cross-validation and real-world MoRTH/IIT traffic count calibration as external validity checks |
