# SeepageRL: Parametric Seepage-Aware Multi-Objective Signal Control Under Heterogeneous Flow and SUMO Sublane Cross-Validation

**Study Scope:** Synthetic Benchmark Study + Optional Eclipse SUMO (`SL2015`) Sublane Cross-Simulation ([`docs/research_decisions.md`](research_decisions.md))  
**Canonical Evidence Bundle:** [`artifacts/runs/v6_sumo_clean/manifest.json`](../artifacts/runs/v6_sumo_clean/manifest.json) (`schema_version = "6.0.0"`)  
**Exploratory Precursor (`v5.0.0`):** Preserved frozen under `models/` and `experiments/` ([`artifacts/exploratory/README.md`](../artifacts/exploratory/README.md))

---

## Abstract

Lane-disciplined traffic signal controllers overlook lateral filtering ("parametric seepage") by two-wheelers (`bike`, `rickshaw`) and startup inertia induced by heavy vehicles (`bus`, `truck`). This manuscript evaluates **SeepageRL** (`v6.0.0`), a modular signal-control research benchmark over a single-approach protected 4-phase intersection (`North`, `East`, `South`, `West`) with adaptive Early Gap-Out (`3–6s`, `4–11s`, `5–16s`) and strict `3s` Yellow + `2s` All-Red intergreens governed by an independent hardware `LegalPhaseShield`. Under our verified immutable pipeline (`artifacts/runs/v6_sumo_clean/`), we calibrate and evaluate an interpretable **Pairwise-FRAP Multi-Objective SMDP Controller** (`PAIRWISE_FRAP_MORL`, unbiased non-positive costs `r <= 0`, `heavy_freight_priority` schema, decoupled `HeuristicEDFScheduler`, conditional `[p10, p50, p90]` counterfactual diagnostics, and a `194.9 KB` SHA256-verified pure-JSON edge runtime) alongside tabular raw-count (`TABULAR_E0`), unmasked FRAP (`PAIRWISE_FRAP_UNMASKED`), `FIXED`, lag-adjusted `WEBSTER`, queue-pressure proxy (`QUEUE_PRESSURE_PROXY`), and continuous `44`-dim `DQN_E2` baselines across `1,200`-episode trainings (`3` seed offsets), `30` disjoint test seeds (`S1–S5`), `15`-point weight simplex evaluation, and `45` independent Eclipse SUMO `1.29.0` Sublane (`SL2015`) closed-loop TraCI runs (`240s`). Across undersaturated synthetic scenarios (`S1–S4`, `900s` horizon), `PAIRWISE_FRAP_MORL` (`26.18 ± 5.31s` uncensored delay) cuts delay substantially relative to `FIXED` (`48.83 ± 23.02s`), `WEBSTER` (`36.98 ± 8.00s`), unmasked `PAIRWISE_FRAP_UNMASKED` (`35.01 ± 12.40s`, cutting starved counts from `52.75` to `12.50`), and `TABULAR_E0` (`28.66 ± 4.78s`, all $p_{\text{Holm}} < 10^{-4}$), while continuous `DQN_E2` (`22.93 ± 4.04s`) and exact-queue `QUEUE_PRESSURE_PROXY` (`25.31 ± 5.39s`) retain lower mean delay, exposing an explicit **interpretability-and-footprint vs. coarse-discretization tradeoff**. In `24` SUMO Sublane discharge trials, parametric clearance fitting reaches test `RMSE = 0.921s, R² = 0.777` (`PI80 = 1.00`), while closed-loop SUMO transfer (`41.71s–44.81s` across controllers, `0` shield blocks) reveals a measurable sim-to-sim domain gap where zero-shot synthetic RL loses its undersaturated delay lead against `QUEUE_PRESSURE_PROXY` (`41.71s`) and `FIXED` (`42.71s`).

---

## 1. Scope & Research Governance

Per [`docs/research_decisions.md`](research_decisions.md):
1. **Synthetic + Independent Cross-Simulator Scope (No Field CCTV Claim):** Roadside trajectory data remain unavailable (`data/README.md`). Literature parameter priors (`configs/literature_parameters.json`; Anusha, Verma & Kavitha 2013; IRC:106) and Eclipse SUMO `1.29.0` Sublane (`SL2015`) calibration establish inter-model structural alignment rather than field validation.
2. **Intersection & Phasing Scope:** Single isolated four-arm intersection, single-approach protected phases (`North, East, South, West`), turning intent logged without turn-lane/pedestrian sub-models.
3. **Safety vs. Fairness Separation:** `LegalPhaseShield` (`src/seepagerl/control/shield.py`) strictly enforces intergreen and duration bounds using `SignalState` alone. `HeuristicEDFScheduler` (`src/seepagerl/control/fairness.py`) enforces `W_target = 60.0s` as an empirical wait-priority policy (`case_a_deadline_critical`, `case_b_lookahead`, `case_c_infeasible_relaxation`) without claiming a zero-starvation formal guarantee.
4. **Honest Terminology:** `QUEUE_PRESSURE_PROXY` denotes our sink-only queue-pressure score (deferring Varaiya 2013 network Max-Pressure until downstream queues exist). `heavy_freight_priority` replaces legacy `emergency_corridor` (preserving a backward-compatible read alias) because emergency preemption is not modeled.

---

## 2. Methodology (`src/seepagerl/`)

### 2.1 Conservation-Preserving Parametric Seepage Estimator & Encoders
For each incoming approach $d \in \{\text{North}, \text{East}, \text{South}, \text{West}\}$:
$$\rho_{\text{HV},d} = \min\left(1.0, \, \frac{N_{\text{bus},d} + N_{\text{truck},d}}{\max(1, N_{\text{total},d})} \cdot \beta_{\text{block}}\right), \qquad \alpha_{\text{seep},d} = \alpha_{\max}\left(1 - e^{-t_{\text{red},d}/\tau_{\text{seep}}}\right)\left(1 - \rho_{\text{HV},d}\right)$$
$$N_{\text{seep},d} = \alpha_{\text{seep},d}(N_{\text{bike},d} + 0.5 N_{\text{rickshaw},d}), \qquad T_{\text{clear}}(d) = \frac{N_{\text{seep},d}}{S_{\text{burst}}} + \tau_{\max}\left(1 - e^{-\lambda_{\text{HV}}(N_{\text{bus},d}+N_{\text{truck},d})}\right) + \frac{\text{PCU}_{\text{platoon},d}}{S_{\text{sat}}}$$
Three strictly observation-driven encoders (`src/seepagerl/control/features.py`) consume `Observation` only without seeing simulator truth (`arrival_schedule` / `jitter_schedule`):
- **`E0CountPCUEncoder`:** Non-pairwise aggregate counts/PCU baseline (`TABULAR_E0`).
- **`E1PairwiseFRAPEncoder`:** Per-leg tuple `(is_curr, b_t, b_w, dom, rel_p)` paired with three opponent competition tuples `(is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q)`.
- **`E2ContinuousEncoder`:** `44`-dimensional continuous vector (`queue_counts`, wait summaries, clear times, signal state) powering `DQN_E2`.

### 2.2 Unbiased SMDP Cost Objective, Negative-Cost Anchor & Decoupled Control
Legacy positive-offset reward formulations inflated idle phase extension. Canonical `v6` objectives (`src/seepagerl/control/objectives.py`) enforce strictly non-positive costs (`r_t <= 0.0` across `commuter`, `fairness`, `freight` heads) with exact elapsed-time discounting $\gamma_{\text{eff}} = \gamma^{\Delta t / 5.0}$ (`GAMMA = 0.90`, `done=True -> 0.0`). Because `0.0`-initialized unvisited tabular entries under non-positive costs act optimistically, `TabularE0SMDPController` and `PairwiseFRAPSMDPController` track per-profile visit bitmasks and update targets via an empirical `running_v_anchor` over visited states while gating evaluation strictly to visited feasible actions (failing closed to `QUEUE_PRESSURE_PROXY` if unseen).

---

## 3. Verification Results (`artifacts/runs/v6_sumo_clean/`)

### 3.1 SUMO Sublane (`SL2015`) Calibration (`fig_c3_sumo_calibration.png`)
![SUMO Sublane Calibration](../artifacts/runs/v6_sumo_clean/figures/fig_c3_sumo_calibration.png)

Across `24` controlled queued-release trials (`12` train, `6` val, `6` held-out test) using Eclipse SUMO `1.29.0` (`--lateral-resolution 0.2`, `lcPushy = 0.35/0.25`, `departSpeed="0"`):
- Fitted parameters: `s_burst = 1.200`, `s_sat = 1.391`, `alpha_max = 0.232`, `tau_lag_max = 2.060`, `beta_block = 3.000`.
- Held-out **test fit (`n=6`)**: `MAE = 0.722s`, `RMSE = 0.921s`, `R² = 0.777`, empirical `PI80` coverage `1.00` (train `RMSE = 0.782s, R² = 0.849`; val `RMSE = 0.741s, R² = 0.880`).
- **Caveat:** Parameter standard errors remain large (`s_burst ± 15.91`, `beta_block ± 16.05`) under `n=12` small-sample discharge collinearity, yielding conservative bootstrap intervals.

### 3.2 Held-Out Synthetic Test Benchmark (`fig_e_test_ablation.png`)
![Held-out Test Benchmark](../artifacts/runs/v6_sumo_clean/figures/fig_e_test_ablation.png)

All `4` learned architectures (`TABULAR_E0`, `PAIRWISE_FRAP_MORL`, `PAIRWISE_FRAP_UNMASKED`, `DQN_E2`) trained identically for `1,200` episodes across `3` seed offsets (`0, 1, 2`) and evaluated against `FIXED`, lag-adjusted `WEBSTER` (`MAX_GREEN = 16s`), and `QUEUE_PRESSURE_PROXY` over `30` paired CRN `TEST_SEEDS` (`900s` horizon, `120s` warmup):

| Controller | `S1_2W_SURGE` (s) | `S2_BALANCED` (s) | `S3_FREIGHT` (s) | `S4_REGIME_SHIFT` (s) | `S1–S4` Mean ± SD (s) | `S1–S4` $W_{\max}$ (s) | `S1–S4` Starved | `S5_OVERLOAD` (s) | Mean Ctrl (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FIXED` | 28.17 | 51.10 | 80.44 | 35.60 | 48.83 ± 23.02 | 164.19 | 82.44 | 210.40 | 0.006 |
| `WEBSTER` (cap 16s) | 27.89 | 38.03 | 47.04 | 34.97 | 36.98 ± 8.00 | 112.44 | 58.50 | 140.70 | 0.008 |
| `PAIRWISE_FRAP_UNMASKED` | 21.19 | 41.20 | 49.15 | 28.49 | 35.01 ± 12.40 | 122.42 | 52.75 | **109.24** | 0.534 |
| `TABULAR_E0` | 23.09 | 30.42 | 34.28 | 26.85 | 28.66 ± 4.78 | 76.02 | 15.01 | 129.46 | 0.154 |
| **`PAIRWISE_FRAP_MORL`** | **19.83** | **29.08** | **31.99** | **23.80** | **26.18 ± 5.31** | **73.70** | **12.50** | 128.46 | 0.693 |
| `QUEUE_PRESSURE_PROXY` | 19.10 | 27.80 | 31.55 | 22.79 | 25.31 ± 5.39 | 71.79 | 8.88 | 127.14 | 0.124 |
| **`DQN_E2`** (`44`-dim) | **18.30** | **25.03** | **27.27** | **21.12** | **22.93 ± 4.04** | **64.36** | **3.91** | 125.16 | 0.252 |

**Paired Hypothesis Outcomes (`paired_statistics.csv`):**
- **H1 / H2 (Classical Baselines & Pairwise-FRAP vs. `E0`):** Confirmed. `PAIRWISE_FRAP_MORL` reduces delay relative to `FIXED` (`-22.65s` across `S1–S4`, `-48.45s` in `S3_FREIGHT`), `WEBSTER` (`-10.81s`), and discrete `TABULAR_E0` across every undersaturated scenario (`-3.25s`, `-1.34s`, `-2.29s`, `-3.05s`; all $p_{\text{Holm}} < 10^{-4}$).
- **H3 (`HeuristicEDFScheduler` Impact):** Confirmed on `S1–S4`. Decoupled EDF reduces delay (`35.01s -> 26.18s`), cuts $W_{\max}$ (`122.42s -> 73.70s`), and lowers starved vehicles (`52.75 -> 12.50`), whereas under unsustainable `S5_OVERLOAD_STRESS`, unmasked FRAP prioritizes clearing short queues (`109.24s` mean, `Wmax = 306.06s`) over round-robin fairness (`128.46s`, `Wmax = 243.61s`).
- **H4 (Simplex Coverage vs. Specialists, `simplex_coverage.csv`):** Across `15` preference grid points on `VAL_SEEDS` (`S2_BALANCED`), zero-shot `PAIRWISE_FRAP_MORL` spans `29.43s–31.92s`, matching `SPECIALIST_BALANCED` (`31.67s`), `SPECIALIST_COMMUTER_PRIORITY` (`31.73s`), and `SPECIALIST_FREIGHT_PRIORITY` (`31.74s`), though trailing retrained `SPECIALIST_HEAVY_FREIGHT_PRIORITY` (`28.31s`).
- **Null/Negative Comparison Against `DQN_E2` & `QUEUE_PRESSURE_PROXY`:** Continuous `DQN_E2` (`22.93s`) and instantaneous exact-queue `QUEUE_PRESSURE_PROXY` (`25.31s`) outperform tabular `PAIRWISE_FRAP_MORL` (`26.18s`) in `S1`, `S2`, and `S4` ($p_{\text{Holm}} \le 0.0025$; statistically tied with `QUEUE_PRESSURE_PROXY` on `S3_FREIGHT`: `+0.45s`, $p_{\text{Holm}} = 0.588$). Discrete state bucketing (`151–155` populated self-keys per profile) discards continuous queue-ratio precision that helps `DQN_E2` and avoids higher EDF intervention frequency (`27.92` vs. `5.67` for `DQN_E2`).

### 3.3 Independent Eclipse SUMO Sublane Closed-Loop Validation (`fig_h6_sumo_cross_val.png`)
![SUMO Sublane Closed-Loop Validation](../artifacts/runs/v6_sumo_clean/figures/fig_h6_sumo_cross_val.png)

Evaluated zero-shot across `9` short `240s` SUMO `SL2015` episodes (`S1_2W_SURGE`, `S2_BALANCED`, `S3_FREIGHT` × `3` seeds) with `0` `shield_blocks` across all `45` runs:
- `QUEUE_PRESSURE_PROXY`: **`41.71 ± 2.93s`** (`W95 = 74.67s`, `Wmax = 88.00s`, `0.399 veh/s`)
- `FIXED`: `42.71 ± 2.26s` (`W95 = 74.36s`, `Wmax = 88.33s`, `0.395 veh/s`)
- `DQN_E2`: `43.80 ± 3.36s` (`W95 = 79.90s`, `Wmax = 91.00s`, `0.393 veh/s`)
- `PAIRWISE_FRAP_MORL`: `44.39 ± 2.90s` (`W95 = 82.44s`, `Wmax = 95.00s`, `0.395 veh/s`)
- `TABULAR_E0`: `44.81 ± 2.55s` (`W95 = 84.75s`, `Wmax = 99.44s`, `0.387 veh/s`)

**Honest H6 Outcome:** Closed-loop co-simulation confirms legal signal interoperability under microscopic Krauss + `SL2015` dynamics (`0` shield failures; `S2_BALANCED` `PAIRWISE_FRAP_MORL = 42.70s` matching `FIXED`), **but rejects unconditional sim-to-sim transfer superiority**: policies trained strictly on the synthetic 1-s mesoscopic simulator trail `QUEUE_PRESSURE_PROXY` and `FIXED` slightly under SUMO's continuous acceleration physics over short `240s` horizons.

### 3.4 Edge Deployment & Conditional Counterfactuals (`v6.0.0`)
- **`edge_policy_v6.json` (`194.9 KB`):** SHA256-verified fail-closed loader `V6EdgePolicyController` enforces `encoder_schema`, integrity hash fallback (`edge_fail_closed`), `heavy_freight_priority` (with alias parity verified against `'emergency_corridor'` at `25.95s` on `S2_BALANCED` seed `1`).
- **Conditional Counterfactuals (`counterfactual_sample.json`):** `explain_morl_decision()` pairs algebraic value margins (`value_margin = 51.396793`) with uncertainty-propagated clearance intervals (`[p10, p50, p90] = [0.151s, 0.393s, 1.300s]`), explicitly marked conditional on the SUMO-fitted predictor and stored tabular Q-estimates.

---

## 4. Key Limitations & Future Work
1. **No Real-World Empirical Calibration:** Without annotated roadside trajectory datasets, field validity remains untested.
2. **Sim-to-Sim Transfer Gap:** Training or fine-tuning directly inside SUMO `SL2015` / domain randomization is required to bridge the gap observed in Stage 4 (`H6`).
3. **Tabular Aliasing:** Expanding feature resolution or distilling interpretable rule trees from continuous `DQN_E2` may recover the `3.25s` synthetic delay gap without losing edge auditability.
