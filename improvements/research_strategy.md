# Research Paper Strategy & Current Readiness Status

> **Superseded Notice (`v6.0.0`):** This historical `v5.0.0` status note has been superseded by the completed Phase C3–G rebuild documented in [`docs/paper_manuscript.md`](../docs/paper_manuscript.md), [`docs/research_decisions.md`](../docs/research_decisions.md), and [`artifacts/runs/v6_sumo_clean/manifest.json`](../artifacts/runs/v6_sumo_clean/manifest.json).

**Project:** SeepageRL (`Seepage-Pairwise-FRAP-EDF`) — Physics-Informed Zero-Retraining Multi-Objective Traffic Signal Control  
**Updated:** December 17, 2026 (`schema_version = "5.0.0"`)

---

## 1. Current State Assessment (`v5.0.0` `Seepage-Pairwise-FRAP-EDF`)

All 3 architectural pillars, protected 4-phase single-approach split phasing with Early Gap-Out (`3-6s`, `4-11s`, `5-16s`), the unified 1-second simulation core (`headless_runner.py`), the `1480x892` Pygame console (`simulation.py` framing full `1400x922` road network via `SimSession`), matched `2,500`-episode Pairwise-FRAP baselines (`FIXED`, 16s-capped `WEBSTER`, `QUEUE_ACTUATED`, `M0_COUNT`, `M1_STATIC_PCU`, `M2_SEEPAGE_SCALAR`, `M3_VECTOR_UNMASKED`, `EDGE_JSON_M4`, 18-feature Adam `DQN_BASELINE`, Specialists), disjoint `VAL_SEEDS` validation, blind `stochastic_jitter` robustness perturbations, Holm-Bonferroni & Wilcoxon statistics, and 6 publication figures (`PNG + PDF`) are integrated and verified (`23 passed` in `pytest`, `ruff check .` clean).

### Key Architectural Fixes Applied (`v5.0.0`)
1. **True Common Random Numbers (CRN) & Disjoint Seeds:** Arrival schedules pre-generated from `arrival_rng(seed)` independent of controller actions (`S1=0.57, S2=0.73, S3=0.78, S4=0.68, S5=1.24`); `TRAIN_SEEDS` (`100001–101000`), `VAL_SEEDS` (`50001–50020`), and `TEST_SEEDS` (`1–30`) strictly disjoint; full post-warmup cohort conservation (`discharged + residual == arrived`).
2. **Unified 1-Second Physics (`SimCore`) & Visual Synchronization:** Protected 4-phase switching (`3s` Yellow + `2s` All-Red), exact Stage 1->2/3 continuity in `_discharge_one_second`, same-phase flow continuity, and 2D AABB overlap-free Pygame tracking inside measured `mod_int.png` lane corridors.
3. **Additive Pairwise-FRAP, Continuous SMDP Integral Discounting & EDF Envelope:** Linearly decomposed $Q_m^{\text{self}}$ (`193/360`) + $\frac{1}{3}\sum C_m^{\text{pair}}$ (`270/480`), `dt_smdp` integral discounting (`GAMMA = 0.90`, baselines `(2.5, 5.5, 2.5)`), pre-EDF wait cutoffs `(12, 26, 40)`, per-profile visit exploration, and bounded $W_{\text{target}} = 60.0\text{ s}$ EDF masking shared identically in `DecomposedVectorQLearner` and `EdgeLookupController`.
4. **Exact Counterfactual Auditability:** 2D Simplex$^3$ multi-head polygon clipping distances (`_min_cgpi_simplex_distance`), true joint 4-leg physical tipping search (`_find_joint_vehicle_flip`), and `100.0%` joint decision-flip fidelity across `200` audited states (`40/40` verified, `2.08 ms`).

---

## 2. Target Venues & Remaining External-Validity Extensions

| Venue | Target Fit | Status / Notes |
| :--- | :--- | :--- |
| **IEEE ITSC / IV (Conference)** | Primary fast-feedback target | Manuscript draft (`docs/paper_manuscript.md`), `1,500`-run CSVs, stats, and `fig1`–`fig6` ready |
| **IEEE T-ITS / TR Part C (Journal)** | Full journal submission | Consider adding **SUMO** sublane cross-validation and real-world MoRTH/IIT traffic count calibration as external validity checks |
