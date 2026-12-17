# SeepageRL — Full Project & Documentation Audit, Pending Work, and Improvement Roadmap

> **Superseded Notice (`v6.0.0`):** Superseded by [`improvements/agent_execution_work_plan.md`](agent_execution_work_plan.md) (Phases A–G completed) and [`docs/system_architecture_and_components.md`](../docs/system_architecture_and_components.md). Legacy `v5.0.0` text below is retained for project history.

**Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Audit Date:** December 9, 2026 (Updated December 17, 2026)  
**Status:** RESOLVED in `v5.0.0` (`Seepage-Pairwise-FRAP-EDF`) — All simulation core fixes, 4-phase split phasing + Early Gap-Out, Pairwise-FRAP decomposition (`Q_self + 1/3 sum Q_pair`) with SMDP integral discounting, fair Pairwise-FRAP baselines (`FIXED`, 16s-capped `WEBSTER`, `QUEUE_ACTUATED`, `M0`–`M4`, `EDGE_JSON_M4`, `DQN_BASELINE`), exact 2D Simplex & joint counterfactuals (`100.0%` fidelity), `VAL_SEEDS`, blind `stochastic_jitter` sweeps, `1400x922` uncropped AABB-safe Pygame console, publication figures (`fig1`–`fig6`), MIT `LICENSE`, CI, docs, and `23` pytest checks are completed and verified. Only external-validity SUMO sublane cross-validation and real-world traffic calibration remain as future research extensions.

---

## Executive Summary: Current State vs. Documentation

Git history (`ab675e5` through `204d24c`) confirms that the 3-pillar core (`rl_state.py`, `rl_agent.py`, `counterfactual_explainer.py`), headless simulator (`headless_runner.py`), benchmark runner (`run_experiments.py`), figure generator (`plot_paper_figures.py`), and `simulation.py` UI overhaul have already been committed.

However, **four major realities** block scientific validity, runtime correctness, and publication readiness:

1. **Current benchmark numbers in `experiments/benchmark_results.csv` are scientifically invalid** due to a seepage reset bug in `headless_runner.py` and completely untrained scalar baselines (`M0`, `M1`, `M2`) in `run_experiments.py`.
2. **The live Pygame simulator (`simulation.py`) still has critical timing, signal-sync, rendering, and multithreading bugs.**
3. **Several deliverables promised in the PRD, implementation plan, and research strategy are still pending** (statistical significance tests, Fig 4 regime-shift time-series, Webster/DQN baselines, visual two-wheeler seepage, Wait Auroras, expanded tests, and paper draft).
4. **Multiple documents are stale, contradictory, or contain exact duplicate Python files** (`improvements/research_strategy.md`, `PATENT_PROPOSALS.md`, `readme.md`, and `docs/*.py`).

---

## 1. Critical Bugs & Immediate Fixes Required

### 1.1 Headless Simulation Engine (`headless_runner.py`)
- [ ] **Fix premature `red_elapsed` reset disabling seepage discharge (`headless_runner.py:256-292`):**
  - `self.red_elapsed[active_dir_str] = 0.0` is executed at line 259 **before** `compute_seepage_clear_time(..., red_elapsed_sec=self.red_elapsed[active_dir_str])` is called at line 290.
  - Because `red_elapsed_sec` is always `0.0` at discharge time, `alpha_seep = 0.0`, `n_seep_front = 0.0`, and `t_burst = 0.0` in every step. **Physical seepage discharge currently never happens in `HeadlessTrafficEnv.step()`.**
  - *Fix:* Capture `red_before_green = self.red_elapsed[active_dir_str]` before resetting, pass `red_before_green` into `compute_seepage_clear_time()` during discharge, and then reset `self.red_elapsed[active_dir_str] = 0.0`.
- [ ] **Fix double-counted `wasted_green_total` (`headless_runner.py:240, 282-336`):**
  - `self.total_green_time` adds `green_duration` **once** per macro-step (line 240), while `self.wasted_green_total` loops over both active approaches (`North` & `South`, or `East` & `West`) and adds `green_budget_sec - t_clear_app` **twice** (line 335).
  - *Fix:* Compute wasted green for the corridor as `max(0.0, green_budget_sec - max(t_clear_app1, t_clear_app2))` once per step so `wasted_green_ratio <= 1.0`.
- [ ] **Fix starvation threshold overshoot under `M4_FULL_PROPOSED` (`headless_runner.py:239-275`, `experiments/benchmark_results.csv`):**
  - In `benchmark_results.csv`, `M4_FULL_PROPOSED` still exhibits `starvation_violations > 0` across all 4 scenarios (`w_max` up to `77.0s` in S1, `110.0s` in S2, `156.0s` in S3, `105.0s` in S4).
  - Why: `compute_starvation_mask` only triggers when `wait >= 45.0` at decision time. If `wait = 44.0s`, the mask is inactive, allowing a `15s` green + `3s` yellow (`18s`) on the opposing phase and pushing wait to `62.0s`.
  - *Fix:* Upgrade `compute_starvation_mask()` to include per-action duration lookahead (`wait_opp + green_sec + yellow_sec >= w_max`) or switch `HeadlessTrafficEnv.step()` to 1-second ticks with mid-step preemption/proactive masking.
- [ ] **Track `mask_activations` (`headless_runner.py:165, 389`):**
  - `self.mask_activations` is initialized and exported in `EpisodeMetrics` but never incremented anywhere.
- [ ] **Fix upfront macro-step arrival wait-time inflation (`headless_runner.py:261-265`):**
  - `_spawn_arrivals(green_duration)` spawns all vehicles at `current_time`, and `_accumulate_waiting_times(green_duration)` immediately adds the full `green_duration` to vehicles that theoretically arrived near the end of the green phase.
  - *Fix:* Advance arrivals and wait-time accumulation in 1-second increments (`for sec in range(int(dt_sec))`).
- [ ] **Fix two-wheeler burst discharge conservation & rickshaw factor (`headless_runner.py:303-315`):**
  - Currently discharges any `bike` or `rickshaw` in FIFO order up to `seep_discharged` without reflecting the `0.5` rickshaw permeability factor or separating seeped vs. non-seeped two-wheelers.
- [ ] **Fix variable episode end time breaking CRN arrival parity (`headless_runner.py:348`):**
  - `done = (self.current_time >= self.sim_duration_sec)` overshoots `300.0s` by up to `17s` depending on macro-step duration, causing `total_arrived` for the same seed to differ across models (e.g., Seed 1 S1: `459` for M0–M2 vs. `465` for M3–M4).
  - *Fix:* Clamp the final step or pre-generate the full 300s arrival schedule per `(scenario, seed)` upfront with `arrival_rng` so every model sees the exact same vehicle arrival stream.
- [ ] **Fix `get_episode_metrics()` state mutation (`headless_runner.py:353-361`):**
  - Appends residual queued vehicles into `self.class_delays` on every call; calling it twice double-counts residual vehicles. Compute residual summary on local copies instead.

### 1.2 Ablation Benchmark Runner (`run_experiments.py`)
- [ ] **Train `M0_COUNT`, `M1_STATIC_PCU`, and `M2_SEEPAGE_SCALAR` baselines (`run_experiments.py:38-76, 115-116`):**
  - `ScalarQLearnerBaseline` has no `update()`/`learn()` method and never loads a trained Q-table; `self.q_table` is always `{}`.
  - Every step hits the fallback `1 if telemetry["t_clear_ns"] >= telemetry["t_clear_ew"] else 4`. Consequently, in `experiments/benchmark_results.csv`, `M0_COUNT`, `M1_STATIC_PCU`, and `M2_SEEPAGE_SCALAR` have **bitwise identical results** across every seed and scenario, invalidating the ablation study.
  - *Fix:* Implement `ScalarQLearnerBaseline.update()`, train separate Q-tables for `M0`, `M1`, and `M2` under identical training budgets and CRN seeds, save/load them, and re-run the benchmark.
- [ ] **Include `BaselineFixedTimerController` in `run_benchmark_suite()` (`run_experiments.py:25-35`):**
  - Defined in `run_experiments.py` but never evaluated in the benchmark loop.
- [ ] **Align training episode count (`headless_runner.py:404-463`):**
  - `__main__` runs `200` episodes, function default is `500`, while `readme.md` and `improvements/implementation_and_frontend_plan.md` specify `1,000` episodes. Standardize to `1,000` episodes and include `S4_REGIME_SHIFT` or mixed curriculum coverage.

### 1.3 Interactive Simulator (`simulation.py`)
- [ ] **Fix uncoordinated multithreading race conditions (`simulation.py:664-670`):**
  - Spawns 3 daemon threads (`simulationTimer`, `initialize`/`repeat`, `generateVehicles`) alongside the Pygame loop, all mutating `vehicles`, `signals`, `stops`, `x_coords`, `y_coords`, `redElapsed`, and `lastDecisionReport` without locks.
  - *Fix:* Add a `threading.RLock` (`SimulationStateLock`) across all shared reads/writes or refactor into a single-threaded deterministic `dt`-accumulator loop inside `SimulationApp.run_loop()`.
- [ ] **Fix `repeat()` phase-timing desynchronization (`simulation.py:446-490`):**
  - `set_next_signal_timing()` writes `green_time` onto `signals[nextGreen].green`, and `repeat()` immediately counts down `signals[currentGreen].green` (which holds the previous phase's duration) before switching `currentGreen = nextGreen` and calling `repeat()` again—executing decisions out of sync with the state that produced them.
- [ ] **Fix frozen signal countdown badges (`simulation.py:158, 761`):**
  - `TrafficSignal.signalText` is initialized to `"30"` and never updated in `updateValues()`.
  - *Fix:* Update `signals[i].signalText` every tick (`green` countdown when active green, `yellow` countdown when yellow, or `red` / `"---"` when red).
- [ ] **Fix `"up"` direction `stops` sign bug (`simulation.py:220`):**
  - Line 219 increments `y_coords["up"][lane] += temp`, while line 220 decrements `stops["up"][lane] -= temp` instead of `+= temp`.
- [ ] **Fix `"down"` and `"up"` brake-light rendering (`simulation.py:795-800`):**
  - `rx, ry1, ry2 = rx1, ry, ry` places both brake lights at `(rx1, ry)` instead of `(rx1, ry)` and `(rx2, ry)`.
- [ ] **Fix signed attribution bar math in Card 4 (`simulation.py:973-986`):**
  - `render_sidebar()` clamps negative `tp_pct`/`wait_pct` to `0` and sets `w_pr = max(0, total_bar - w_tp - w_wt)`, distorting the bar whenever any attribution head is negative.
  - *Fix:* Render bar widths proportional to `abs(pct)` (since `sum(abs(pct)) == 100%`) with `+` / `-` sign indicators or split positive/negative bars.
- [ ] **Clean up dead/unused tracking variables (`simulation.py:79, 92, 102-103`):**
  - `simTime`, `waitingTimeByDirection`, and `delayHistory` are unused; `throughputHistory` is updated in `updateValues()` but never plotted.
- [ ] **Wire `RL_TRAINING_MODE` and `SAVE_MODEL_ON_EXIT` (`config.py:10-13`):**
  - Currently ignored by `simulation.py`.

### 1.4 Core Pillar Modules & Configuration Coupling
- [ ] **Deduplicate `config.py` vs. `rl_state.py` & `rl_agent.py`:**
  - `SeepageParams` (`rl_state.py:14-38`) hardcodes physics constants instead of reading from `config.py`.
  - `ACTION_SPACE` and `CANONICAL_PROFILES` (`rl_agent.py:14-30`) duplicate `config.py`.
  - *Fix:* Make `config.py` the single source of truth imported by `rl_state.py` and `rl_agent.py`.
- [ ] **Fix `CounterfactualIntrospector` crash on custom weights (`counterfactual_explainer.py:55`):**
  - `w = CANONICAL_PROFILES[active_profile]` raises `KeyError` when `DecomposedVectorQLearner.set_active_profile("custom", custom_weights=...)` is used.
  - *Fix:* Accept optional `active_weights: Optional[np.ndarray] = None` in `explain_decision()`.
- [ ] **Fix `CounterfactualIntrospector` runner-up phase contrast & tipping-point math (`counterfactual_explainer.py:70-73, 113-120`, `rl_state.py:220-236`):**
  - `a2` can be the same phase with a different green duration (e.g., `NS-10s` vs. `NS-15s`), making the opposing-approach tipping point readout misleading.
  - `invert_clear_time_to_vehicles()` ignores HV startup lag (`tau_lag`) and pore blockage (`rho_hv`), and `explain_decision()` only calculates trucks to reach `next_cutoff` rather than checking whether crossing that bucket in `q_bank` actually flips the optimal action.

### 1.5 Packaging & CI
- [ ] **Update `requirements.txt`:** Currently only contains `pygame==2.6.1`. Add `numpy`, `pandas`, `matplotlib`, `pytest`, and `scipy`.
- [ ] **Replace `.travis.yml`:** Currently targets Python `3.6`, references missing `test/requirements-testing.txt`, and runs `pip install -e .` without `setup.py`/`pyproject.toml`. Replace with a modern GitHub Actions workflow (`.github/workflows/ci.yml`) on Python 3.10+.
- [ ] **Clean `.gitignore`:** Remove obsolete darkflow/YOLO entries (`tfnet/yolo/*`, `darkflow/*`, `ckpt/*`, `built_graph/*`).

---

## 2. Pending Work (Planned in Docs, Not Yet Implemented)

### 2.1 Missing Baselines & Experimental Evaluation
- [ ] **Fixed-Timer Baseline in benchmark:** Wire `BaselineFixedTimerController` into `run_experiments.py`.
- [ ] **Webster's Optimal Fixed-Cycle Baseline:** Specified in `improvements/research_strategy.md` (§2 & §6); not yet implemented.
- [ ] **DQN / Double-DQN Baseline:** Specified in `improvements/research_strategy.md` (§2) for IEEE T-ITS comparison; not yet implemented.
- [ ] **Statistical Significance & Confidence Intervals (`improvements/implementation_and_frontend_plan.md` Task 4.3):** Implement paired t-tests, Wilcoxon signed-rank tests (`M4` vs. all baselines), and 95% confidence intervals across seeds.
- [ ] **Scenario S4 Per-Second Time-Series & Adaptation Latency Logging (`improvements/implementation_and_frontend_plan.md:254`, `improvements/research_strategy.md:98-102`):** Log per-second queues, delays, per-class delays, decision sources, and profile-switch latency at `t=150s`.
- [ ] **Compute & Memory Benchmarks (`improvements/research_strategy.md:162-163`):** Scripted timing/footprint verification confirming `<0.2 ms` C-GPI switch latency, `<0.5 ms` EQPI latency, and `331.8 KB` memory usage.

### 2.2 Missing Publication Figures (`plot_paper_figures.py`)
- [ ] **Fig 4 — S4 Dynamic Regime-Shift Time-Series:** Promised in `plot_paper_figures.py` docstring (line 8) and `improvements/implementation_and_frontend_plan.md:271`, not yet implemented.
- [ ] **Training Convergence Curves:** Recommended in `improvements/research_strategy.md:161` (Q-value / reward convergence vs. episodes).
- [ ] **Architecture Diagram & Annotated XAI Dashboard Figure:** Listed as Figs 1 & 6 in `improvements/implementation_and_frontend_plan.md:267-272` (`images/dashboard_screenshot.png` exists but is unannotated).
- [ ] **Regenerate `fig2_ablation_mean_delay.png` and `fig3_fairness_cdf_starvation.png`:** Must be regenerated once `headless_runner.py` and `run_experiments.py` are fixed.

### 2.3 Pending UI / Visual Features (`simulation.py`)
- [ ] **Approach Wait Auroras:** Promised in `readme.md:37` and `improvements/implementation_and_frontend_plan.md:80-84` (Green $<20\text{s}$, Amber $20\text{–}40\text{s}$, Pulsing Red $\ge 40\text{s}$ along roadway borders).
- [ ] **Visual Two-Wheeler Lateral Filtering into Bike Boxes:** Bikes currently queue rigidly in lane 0 rather than visually filtering past larger vehicles into the green "2W BOX" during red phases.
- [ ] **Vehicle Class Badges / Colored Under-Glow Dots:** Specified in `improvements/implementation_and_frontend_plan.md:85-91` (Cyan bike, Yellow rickshaw, White car, Blue bus, Orange-Red truck).
- [ ] **Live Throughput / Delay Mini-Chart:** Render `throughputHistory` and `delayHistory` in the bottom analytics panel.
- [ ] **CLI `--headless` Flag on `simulation.py`:** Listed in `improvements/research_strategy.md:96` (currently separate in `headless_runner.py`).

### 2.4 Pending Automated Test Coverage (`tests/test_three_pillar_core.py`)
Only 5 unit tests currently exist. Add tests for:
- [ ] `reward.py` (`compute_vector_reward`, `scalarize_vector_reward`, legacy `compute_reward`)
- [ ] `headless_runner.py` (CRN arrival determinism, vehicle conservation during discharge, non-zero `alpha_seep` during discharge, `wasted_green_ratio <= 1.0`, `get_episode_metrics()` idempotency)
- [ ] `run_experiments.py` (distinct trained `M0`/`M1`/`M2` policies, fixed-timer alternation, end-to-end smoke benchmark)
- [ ] `simulation.py` (`get_control_decision()` sanity, thread-lock safety)
- [ ] `counterfactual_explainer.py` edge cases (custom weights, zero Q-table, dual starvation tie-breaking, same-phase vs. opposing-phase runner-up)

### 2.5 Pending Research Paper & Patent Work
- [ ] **IEEE Manuscript Draft:** Write all paper sections (Abstract, Introduction, Related Work, Methodology, Experimental Setup, Results, Discussion, Conclusion).
- [ ] **Patent Confidentiality & Scope Resolution:** `PATENT_PROPOSALS.md` has a *"CONFIDENTIAL — DO NOT PUBLISH"* banner while committed to `origin/main` and still documents v1 instead of v2.

---

## 3. Detailed Documentation Audit & Synchronization List

| File | Observed Discrepancies & Stale Content | Required Documentation Action |
| :--- | :--- | :--- |
| `readme.md` | • Claims **1800 × 800** window (`simulation.py` is **1480 × 800**).<br>• Claims **Approach Wait Auroras** are implemented (not in `simulation.py`).<br>• Instructs `num_episodes=1000` (`headless_runner.py` defaults to `500`, `__main__` runs `200`).<br>• Omits `models/` and `docs/` from repository tree and lacks full dependency setup. | Update window size, align episode counts, sync aurora status (implement or remove claim), and add complete setup instructions. |
| `improvements/research_strategy.md` | • **Severely stale:** Lines 5–21 and 79–93 state the `docs/` 3-pillar code is *"NOT YET INTEGRATED"* and `simulation.py` *"still uses the old scalar Q-learner"*, despite commits `ab675e5`–`204d24c` integrating them.<br>• Still cites old v1 throughput (`~1.02` vs `~0.99 veh/s`). | Rewrite §1 and §5 to reflect current integrated status and track the real remaining blockers (benchmark bugs, baselines, stats, paper). |
| `improvements/implementation_and_frontend_plan.md` | • References old path `c:\Users\satya\Desktop\traffic_rl\` and **1720 × 860** window (actual is `1480 × 800`).<br>• Cites `S_burst = 2.4 veh/s` (code uses `3.60`).<br>• Cites `5x` speed and `15` bikes on `T` (code uses `4x` and `12` bikes).<br>• Lists `SimulationStateLock`, Wait Auroras, Class Badges, and `*_v1_backup.py` rollbacks that are not present in the repo. | Reconcile paths, dimensions, constants, and explicitly mark which tasks are complete vs. pending. |
| `PATENT_PROPOSALS.md` | • Links to `c:/Users/satya/Desktop/traffic_rl/...` and v1 functions (`get_vehicle_weight`, `choose_most_starved_phase`).<br>• Describes v1 CSFS & "missing Q-value display" in EQPI instead of v2 $T_{\text{clear}}$ seepage physics, C-GPI, internal mask $\mathcal{M}(s,a)$, and analytic counterfactuals.<br>• Marked `CONFIDENTIAL — DO NOT PUBLISH` while tracked in git. | Remove from public git repo if filing a patent, or rewrite claims around the v2 3-pillar architecture with accurate links. |
| `docs/architecture_decision_records_adrs.md` | • ADR-002 cites `S_burst = 2.4 veh/s` (actual code uses `3.60`).<br>• ADR-005 claims 1D discrete state-bucket stepping in `counterfactual_explainer.py`, which is not yet implemented beyond `next_cutoff`. | Sync `S_burst` to `3.60` and align ADR-005 with the lattice-walk implementation. |
| `docs/function_contracts_and_pseudocode.md` | • Line 16 specifies `s_burst = 2.4` (code uses `3.60`).<br>• Line 112 lists `params` as a parameter of `explain_decision(...)`, whereas `CounterfactualIntrospector` stores `self.params` in `__init__`. | Update `s_burst` and `explain_decision` signature. |
| `docs/product_requirements_document_prd.md` | • §2.3 (line 80) states `counterfactual_explainer.py` walks the 1D state lattice along clearance and waiting buckets; current code only uses `next_cutoff` and `w_max - opp_wait`.<br>• §4 (line 95) mentions `simulation.py` seepage discharge dynamics, whereas `simulation.py` still uses legacy fixed pixel speeds. | Implement the full lattice walk and visual seepage, or clarify simulator scope in PRD. |
| `docs/system_architecture_and_components.md` | • §2 file mapping table only lists 4 files and omits `config.py`, `reward.py`, `simulation.py`, `headless_runner.py`, `run_experiments.py`, `plot_paper_figures.py`. | Expand §2 mapping table to cover all active repository modules. |
| `docs/research_implementation_guide.md` | • Written as pre-integration instructions (*"Copy the Python files into your repository root..."*). | Rewrite as a current reproduction & development guide. |
| `docs/pillar_1_*.py`, `docs/pillar_2_*.py`, `docs/pillar_3_*.py`, `docs/automated_verification_suite_*.py` | • Exact byte-for-byte duplicates of `rl_state.py`, `rl_agent.py`, `counterfactual_explainer.py`, and `tests/test_three_pillar_core.py`. | Remove duplicate `.py` files from `docs/` so edits to root modules do not drift. |

---

## 4. Advancements & High-Impact Improvements

### 4.1 Physics & Simulation Fidelity
1. **Second-by-Second Micro-Stepping in `HeadlessTrafficEnv`:**
   - Replace upfront batch spawning/wait accumulation with a 1-second loop inside `step()`. This eliminates arrival-time delay bias, guarantees exact `300.0s` termination for strict CRN parity, and allows accurate mid-step starvation prevention.
2. **True Visual Seepage in `simulation.py`:**
   - Allow `bike` and `rickshaw` agents to laterally filter past queued heavy vehicles into the Bike Box during red phases (proportional to `alpha_seep`), and visually animate front-burst discharge (`S_burst`) and heavy-vehicle startup lag (`tau_lag`).

### 4.2 Algorithmic & XAI Enhancements
1. **Predictive Lookahead Starvation Masking:**
   - Incorporate `action_duration` (`green + yellow`) into `compute_starvation_mask()` so actions that would push `opposing_wait` past `W_max` are masked *proactively* before a violation occurs, plus a tie-breaker/cap to prevent indefinite starvation during dual-approach gridlock.
2. **True 1D State-Lattice Counterfactual Search:**
   - In `CounterfactualIntrospector`, walk `b_T_opp` (`0..3`) and `b_W_opp` (`0..2`) against `q_bank` to find the **actual** state bucket where `argmax_a w^T Q(s', a)` flips to the opposing phase, and include HV lag (`tau_lag`) + pore blockage (`rho_hv`) in the inverse vehicle calculation.
   - Track and surface which canonical profile head $m^*(a)$ produced each action's vector under C-GPI when contrasting `a1` and `a2`.
3. **Training Curriculum & Convergence Diagnostics:**
   - Train `DecomposedVectorQLearner` with a curriculum covering `S1`–`S4`, log per-episode TD error norms and state-space visitation coverage (`len(q_bank) / 576`), and export convergence plots.

### 4.3 Journal-Grade Validation (IEEE T-ITS / TR Part C)
1. **Sensitivity Analysis:** Sweep $\alpha_{\max} \in [0.25, 0.90]$, $\tau_{\text{seep}}$, $\beta_{\text{block}}$, and $W_{\max} \in \{30, 45, 60\}\text{ s}$ to prove robustness across varying intersection geometries and driver compliance levels.
2. **Real-World Calibration & SUMO Cross-Validation:** Calibrate vehicle mix and headways against published Indian urban highway counts (MoRTH / IIT studies) and validate one scenario in **SUMO** using the sublane model (`--lateral-resolution`) to confirm gains are not simulator artifacts.
3. **Multi-Intersection Extension (Follow-Up / Stretch Goal):** Extend the 6-tuple state to incorporate upstream platoon arrival offsets across a 2–3 intersection arterial corridor.

---

## 5. Recommended Execution Order

1. **Fix `headless_runner.py` & `run_experiments.py`:** Repair `red_elapsed` reset timing, wasted-green double counting, 1-second inner stepping, and `mask_activations`; implement training for `M0`–`M2`; wire `Fixed` and `Webster` baselines; retrain `seepage_vector_qbank.pkl` (`1,000` episodes).
2. **Upgrade Masking & Counterfactual Lattice Walk:** Add predictive `W_max` lookahead to `compute_starvation_mask`, fix custom-weight support and true lattice-walk tipping points in `CounterfactualIntrospector`, and re-run the 200+ run benchmark + statistical significance tests.
3. **Stabilize `simulation.py`:** Add thread safety (`RLock` or single-loop `dt`), fix `repeat()` phase sync, dynamic signal countdown timers, `"up"` `stops` sign, `"down"`/`"up"` brake lights, signed attribution bars, Wait Auroras, and visual seepage.
4. **Harden Engineering, Plots, & Docs:** Expand `pytest` coverage, add Fig 4 + convergence plots in `plot_paper_figures.py`, update `requirements.txt` and CI, deduplicate `docs/*.py`, and synchronize all documentation before drafting the IEEE manuscript.
