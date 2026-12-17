# Current Implementation Map (`Phase A2 / Gate 0`)

**Purpose:** Maps the runtime data flow, state/action schemas, RNG stream isolation, safety/fairness boundaries, and abstraction limits in the v5.0.0 working tree based on HEAD `1b72451` plus uncommitted changes. This is a source walkthrough, not an independent test or scientific validation report. See `artifacts/exploratory/worktree_snapshot.json` for the current file-hash/status snapshot.

---

## 1. End-to-End Decision Loop Trace

Every simulation second and macro-decision flows cleanly through one shared engine (`headless_runner.HeadlessTrafficEnv` delegating directly to modular `src/seepagerl/environment/simulator.py:TrafficIntersectionSimulator`):

1. **Observation Extraction (`TrafficIntersectionSimulator.get_state_and_telemetry` / `ObservationBuilder` -> `rl_state.build_seepage_rl_state`):**
   - Reads visible queue counts per class `counts_by_app`, current waiting times `extract_max_wait`, and elapsed red timer `self.red_elapsed` using `self.telemetry_params` (allowing blind perturbation tests where simulator truth `self.params != self.telemetry_params`).
   - Computes per-approach clearance estimates `t_clear_by_app` (`compute_seepage_clear_time(..., in_motion=active_platoon_in_motion and app == curr_app)`).
   - Outputs:
     - Global 8-tuple `StateTuple`: `(b_t_self, b_t_cw1, b_t_opp, b_t_ccw3, current_phase, hv_regime, b_w_max_opp, argmax_w_rel)`.
     - Per-leg 5-tuple (`360` theoretical states): `LegStateTuple = (is_curr, b_t, b_w, dom, rel_p)` stored in `telemetry["leg_states"]`.
     - Pairwise-competition 5-tuple (`480` theoretical states): `PairStateTuple = (is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q)` for each opponent `q != d` stored in `telemetry["pair_states"]`.
   - **Observation scope:** the runtime controller receives exact queue counts and waits derived from the synthetic simulator, plus a parametric clearance estimate. The additive `HeadlessEnvContractAdapter` copies these into `Observation` and sets confidence to `1.0`; no detector noise, missed classes, count error, or confidence calibration is implemented there. This is a perfect-information synthetic observation interface, not field sensor data.
2. **Heuristic Fairness & Empty-Leg Mask (`rl_agent.compute_starvation_mask` -> `_compute_edf_mask_list`):**
   - Runs pure-Python `_compute_edf_mask_list(...)` using observable counts, waits, and `t_clear_by_approach`.
   - Suppresses empty approaches when other approaches are occupied; holds current approach `Quick (6s)` if all legs are empty.
   - **Case A:** If `max_wait >= w_max - margin` (`50.0s`), locks candidate actions onto the most-waiting occupied approach with `green_sec >= min_green_for_clear_time(t_starved)`.
   - **Case B:** Simulates sequential serving of occupied opposing legs ordered by `(wait, count)` against deadline `w_max - 2.0s` (`58.0s`).
   - **Case C:** Relaxes to the single most-waiting occupied approach if Case B yields zero finite actions (demonstrating empirically why EDF is a **bounded starvation-mitigation heuristic** rather than an unconditional hard mathematical invariant under correlated surges).
   - *Identical mask execution* occurs inside both `DecomposedVectorQLearner` + external call sites (`headless_runner.py`, `run_experiments.py`) and zero-NumPy `EdgeLookupController.select_action`.
3. **Action Selection (`DecomposedVectorQLearner.select_action` / `EdgeLookupController.select_action`):**
   - Assembles `Q_m(s, (d, k)) = Q_self_m(ls_d, k) + (1/3) * sum_{q != d} C_pair_m(p_{d,q}, k)` across `M=4` profiles.
   - Computes empirical GPI max across profiles: `max_m (w_active^T Q_m)`.
   - Breaks ties deterministically (`best_actions[0]`) when `training=False` so `M4_FULL_PROPOSED` and exported `EdgeLookupController` agree identically aside from 5-decimal JSON rounding.
   - **Unseen State Fallback:** If no leg has been visited (`M4` at eval) or missing from `self_tables` (`EdgeLookupController`), selects an EDF-valid demand-matched fallback and increments `watchdog_fallbacks` cleanly.
4. **Signal Execution (`TrafficIntersectionSimulator.step` or `begin_macro_action` + `tick_one_second`) & Legal Shield (`LegalPhaseShield`):**
   - Both execution paths use `SignalAutomaton` (`src/seepagerl/environment/signal.py`) as the single transition authority (with `allow_gap_out` enforced directly by the automaton); legacy timer/color fields are read-only synchronized views for existing callers and the Pygame renderer (`simulation.py` performs zero signal transitions).
   - `LegalPhaseShield` (`src/seepagerl/control/shield.py`) provides an independent fail-closed hardware/conflict legality check wired into `HeadlessEnvContractAdapter.step_contract` without touching queues, waits, or EDF thresholds.
   - Enforces single-approach mutual exclusion: at most 1 of `("North", "East", "South", "West")` discharges per tick.
   - Phase switches insert configured Yellow + All-Red intervals (`3s` + `2s` by default, `0` discharge during intergreen). A pre-episode override is synchronized into the automaton; timing changes after the episode starts raise an error.
   - Same-phase continuations set `continuation = True`, skipping re-application of Stage 2 HV startup lag (`_active_platoon_in_motion = True`).
   - Adaptive Early Gap-Out (`GREEN_MODE_SPECS`: `(3,6,True), (4,11,True), (5,16,True)`) stops green early once `actual_green >= min_g` and queue empties.
   - Both `step()` and Pygame `SimSession.step_one_second()` execute the identical `HeadlessTrafficEnv` methods; `SimulationApp` / `VisualTrafficTracker` read telemetry solely to render 2D AABB-safe smoothed sprites without mutating physics.
5. **SMDP Integral Reward & Normalized LMS Update (`compute_smdp_vector_reward` & `DecomposedVectorQLearner.update`):**
   - Rate/baseline terms scale by continuous SMDP integral `dt_smdp = (1 - gamma^(dt/5)) / (1 - gamma)` (`gamma = 0.90`, `baselines = (2.5, 5.5, 2.5)`).
   - Terminal horizon transitions pass `done=True` -> sets `effective_gamma = 0.0` (no post-horizon bootstrapping).
   - Updates `Q_self` by `0.75 * alpha_eff` and each of 3 `Q_pair` tables by `0.25 * alpha_eff`, tracking per-profile visit counts (`_prof_visit_counts`).
6. **XAI Introspection (`CounterfactualIntrospector.explain_decision`):**
   - Computes algebraic 3-head contributions `w_i * (Q_m*(a1) - Q_m*(a2))_i == scalar_margin`.
   - Clips the exact 2D Simplex^3 polytope across all distinct rival/winner head pairs (`_min_cgpi_simplex_distance`).
   - Evaluates true joint 4-leg Pairwise-FRAP re-encoding (`_find_joint_vehicle_flip`) over `+1..+40` additional `truck`, `bus`, `car`, `bike` (`-1` when invariant).

---

## 2. RNG Stream Isolation & State Abstraction Boundary

### Independent RNG Streams
| Stream | Owner | Purpose | Action-Independent? |
| :--- | :--- | :--- | :---: |
| `self.arrival_rng` | `TrafficIntersectionSimulator` (`arrivals.py`) | Pre-generates entire episode `(app, class, turn)` arrival schedule at `reset()` | Yes (exact CRN across controllers & jitter) |
| `self.dynamics_rng` | `TrafficIntersectionSimulator` (`arrivals.py`) | Pre-generates stochastic discharge jitter multipliers (`stochastic_jitter > 0`) | Yes (isolated from `arrival_rng`) |
| `self.observation_rng` | `ObservationBuilder` (`observation.py`) | Reserved isolated stream for noisy detector simulation (`noise=0` default) | Yes |
| `self.agent_rng` | `TrafficIntersectionSimulator` | Random turn assignment on manual `inject_vehicles()` (`seed + 10000`) | N/A |
| `self.rng` | `DecomposedVectorQLearner`, `ScalarQLearnerBaseline`, `NumpyDQNBaseline` | Exploration (`epsilon`, UCB tiebreaks) and replay sampling | Yes |
| `self.rng` (fixed) | `VisualTrafficTracker` / `simulation.py` | Aesthetic sprite/lane tiebreaks when `turn == "straight"` | Render-only |

### Truth-Only Variables Hidden From Policy Selection
The following simulator internals do not enter the legacy state tuples or `NumpyDQNBaseline.encode_features`:
- Future arrival schedule (`self.arrival_schedule`) and future jitter multipliers (`self.jitter_schedule`)
- Individual queued vehicle ages / `from_eval_cohort` warmup membership / exact FIFO queue ordering
- Exact fractional discharge credits (`burst_credit`, `platoon_credit`, `lag_rem`, `next_seep_is_rick`)

This hidden-variable list does not mean the legacy policy has realistic detector inputs: it receives exact current queue counts, directional maximum waits, and other telemetry derived directly from simulator queues. Distinguish hidden future state from perfect current-state measurement when interpreting these results.

### Abstraction Gaps Tracked Explicitly
1. Discretized (`360` self / `480` pair) state tuples aggregate continuous vehicle ages, turn mix, and remaining lag credits, creating state aliasing relative to continuous `DQN_BASELINE` (quantified directly in `benchmark_results.csv`: DQN achieves `~0.78s–0.80s` lower delay in `S2/S3`, while Pairwise-FRAP matches or leads in `S1`, `S4`, and `S5`).
2. `LegalPhaseShield` cleanly enforces hardware/conflict legality separately from `_compute_edf_mask_list`, which remains an empirical/heuristic wait scheduler in `rl_agent.py` (scheduled for `D4` separation into `HeuristicEDFScheduler`).
3. Counterfactual attribution & tipping counts are mathematically exact *with respect to the stored Q-bank and parametric `T_clear` predictor*, rather than claiming field causal certainty.
