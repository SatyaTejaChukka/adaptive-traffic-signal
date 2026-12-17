# Adaptive Traffic Signal — Audit and Execution Plan

Dec 9, 2026 · @Satya teja Chukka

> **Resolution Update (Dec 13, 2026 — `v3.0.0`):** All core implementation, baseline, statistical validation, CI/packaging, counterfactual, license, and UI parity findings documented below against commit `204d24c` were resolved during the Dec 10–13 `Seepage-FRAP-EDF` engineering sprint (`21 passed` pytest checks, `1,500`-run paired benchmark + `VAL_SEEDS` + `stochastic_jitter` verified). This document is retained as the historical pre-refactor audit record.

## 1. Executive summary

The repository (commit `204d24c`, about 5,400 lines) is a working tabular multi-objective RL traffic-signal prototype: its core maths runs and its 5 tests pass, but its headline research claims are not supported by its own data, and the Pygame demo does not simulate the system the agent was trained on.

Every finding below was either reproduced by running the code (Python 3.13, numpy 2.5, pandas 3.0) or read from the cited file and line. Items marked 'by inspection' were read but not executed.

### What the project is

SeepageRL controls one four-way intersection with a tabular Q-learner. It has three parts, plus tooling.

1. Pillar 1, `rl_state.py`: a physics model of queue clearance time `T_clear` (seepage burst of two-wheelers, heavy-vehicle startup lag, platoon saturation flow) that is bucketed into a 6-tuple state.
2. Pillar 2, `rl_agent.py`: four vector Q-tables (one per preference profile), Constrained Generalized Policy Improvement (C-GPI) action selection, and a starvation action mask.
3. Pillar 3, `counterfactual_explainer.py`: a closed-form explanation of each decision (attribution, profile flips, tipping points).
4. Tooling: `headless_runner.py` (fast simulator and trainer), `run_experiments.py` (benchmark), `plot_paper_figures.py`, `simulation.py` (Pygame dashboard), `docs/` and `improvements/` (specs, plans), `PATENT_PROPOSALS.md`.

### Headline findings

| # | Finding | Evidence | Severity |
| --- | --- | --- | --- |
| 1 | The ablation models M0, M1 and M2 are one and the same controller | 40 of 40 paired runs are identical on all 8 metrics; the scalar Q-table is never trained | Critical |
| 2 | The claimed hard 45 s waiting bound is not met | M4 (the full system): 0% of runs have `w_max` <= 45 s, worst case 156 s; panel (b) of Fig. 3 is empty | Critical |
| 3 | Common Random Numbers are not implemented | Same seed, two controllers: 498 vs 489 arrivals; 38 of 40 (scenario, seed) pairs differ across models | Critical |
| 4 | Test seeds leak into training | 10 of 30 S1-S3 evaluation pairs are identical to training episodes | Critical |
| 5 | The Pygame demo is a different system from the trained one | Four single-approach phases vs a two-group model; decisions use stale state; seepage is only drawn | Critical |
| 6 | Delay and violation accounting overstates waits | A lone car served in the first second of a 15 s green records a 15 s delay | High |
| 7 | Scenario S3 is oversaturated by construction | Demand 2.36 PCU/s vs a 2.00 PCU/s ceiling | High |
| 8 | Explainer claims of exactness are false | Tipping point overstated in 21.8% of cases; signed attribution sums to 20.8% in a mixed-sign case; crash on custom weights | High |
| 9 | The public repo holds a document marked confidential patent material, and an MIT badge with no LICENSE file | `PATENT_PROPOSALS.md`, `readme.md` line 4 | Critical (legal) |
| 10 | Packaging and CI are broken | `requirements.txt` lists only pygame; `.travis.yml` belongs to a different project; bare `pytest` fails | Medium |

### What the shipped benchmark actually shows

Mean vehicle delay in seconds over 10 paired seeds. M0 is not a learner (finding 1): it gives green to the axis with the larger `T_clear`, with a starvation override. The paired t statistic compares M4 with M0 (9 degrees of freedom, so |t| > 2.26 is needed for p < 0.05).

| Scenario | M0 | M3 (no mask) | M4 (full) | M4 minus M0 | Paired t |
| --- | --- | --- | --- | --- | --- |
| S1 two-wheeler surge | 19.28 | 24.83 | 20.33 | +1.05 | 1.84 |
| S2 balanced | 36.05 | 48.81 | 34.63 | -1.42 | -0.96 |
| S3 freight | 76.26 | 90.42 | 68.04 | -8.21 | -11.79 |
| S4 regime shift | 32.94 | 33.66 | 32.69 | -0.25 | -0.45 |

Only S3 shows a significant gain, and S3 is the oversaturated scenario. The unmasked agent M3 is worse than the simple heuristic in S1-S3, which is the real evidence that the mask helps. Any claim of general delay reduction must wait for the fixes in section 7.

### What works and can be kept

- Determinism: re-running `run_experiments.py` reproduces the checked-in CSV exactly, 200 rows in 0.8 s (about 248 runs/s).
- Latency: `set_active_profile` 0.21 microseconds, `select_action` 12 microseconds, `explain_decision` 47.5 microseconds. The documented bounds (0.2 ms, 0.5 ms) hold, but no test asserts them.
- Headless speed: 331 episodes/s with a fixed policy.
- The starvation mask never masks all 6 actions (tested).
- Tabular coverage is adequate for the shipped scenarios: 0 of 359 decisions on unseen seeds hit a state missing from the Q-bank.
- The bundled `seepage_vector_qbank.pkl` references only numpy globals (checked by opcode scan, nothing executed).

### How to use this document

Findings carry stable IDs: `BUG-nn` (section 3), `GAP-nn` (section 4), `ADV-nn` (section 5), `OPS-nn` (section 6). Section 7 gives the order of work with acceptance gates. Section 8 gives rules the implementing AI must follow. Do the work in section 7 order, because later phases depend on the simulator fixes in Phase 1.

## 2. Architecture as built

The code is two disconnected simulators that share one agent and one state encoder: the headless environment is the one that was trained and benchmarked, and the Pygame app is a separate re-implementation with different physics.

### Module map

| File | Lines | Role | Status |
| --- | --- | --- | --- |
| `config.py` | 115 | Constants, 4 profiles, action space, paths | Partly dead. `ACTION_SPACE` and `CANONICAL_PROFILES` are duplicated in `rl_agent.py`; `SeepageParams` defaults are not read from it; `RL_TRAINING_MODE`, `EPSILON_*`, `ALPHA`, `SAVE_MODEL_ON_EXIT`, `LEGACY_MODEL_PATH` are unused |
| `rl_state.py` | 235 | Pillar 1: `T_clear`, bucketing, 6-tuple state, tipping-point inversion | Works. Yellow dimension is dead (BUG-14); axis `T_clear` merges two approaches (BUG-06) |
| `rl_agent.py` | 266 | Pillar 2: reward vector, starvation mask, `DecomposedVectorQLearner` | Works. Reward constants hard-coded (lines 59-71); pickle load (BUG-19) |
| `counterfactual_explainer.py` | 158 | Pillar 3: attribution, profile flips, tipping points | Defects (BUG-12) |
| `reward.py` | 50 | Wrapper around the reward function plus a legacy scalar reward | Dead code: nothing imports it |
| `headless_runner.py` | 464 | Environment, scenarios, metrics, trainer | Benchmarked path; accounting and CRN defects (BUG-02, 04, 05, 06) |
| `run_experiments.py` | 188 | 5 models x 4 scenarios x 10 seeds to CSV | Baselines broken (BUG-01); no statistics |
| `plot_paper_figures.py` | 173 | Figures 1-3 | Fig. 3 axis clips all data (BUG-03); Fig. 4 named in docstring, not written |
| `simulation.py` | 1,241 | Pygame dashboard and demo | Many defects (BUG-08 to BUG-11) |
| `tests/test_three_pillar_core.py` | 163 | 5 pytest tests, pillars only | Weak (BUG-17) |
| `docs/` | 5 md, 4 py | PRD, architecture, ADRs, contracts, guide, plus 4 `.py` files | The 4 `.py` files are byte-identical copies of root modules and tests |
| `improvements/` | 2 md | Master plan, research strategy | `research_strategy.md` is stale (says pillars are not integrated) |
| `models/` | 2 pkl | `seepage_vector_qbank.pkl` (153 KB, 209 states), `traffic_qtable.pkl` (legacy, 7.9 KB) | Legacy file unused |
| `experiments/benchmark_results.csv` | 201 | 200 benchmark rows | Reproducible, but reflects BUG-01 to BUG-07 |
| `PATENT_PROPOSALS.md` | 345 | Invention disclosure marked confidential | Public in this repo (OPS-01) |

### Control loop of the benchmarked path

1. `env.get_state_and_telemetry()` calls `build_seepage_rl_state`. It counts waiting vehicles per class on two axes (North+South, East+West), computes `T_clear` from counts and red time, and buckets `T_clear` and the maximum wait into the 6-tuple.
2. `compute_starvation_mask` returns a vector in {0, -inf}^6 that is non-zero only when the longer wait on either axis is at least 45 s.
3. `agent.select_action(state, mask)` scores each action with `max over 4 heads of (Q_m(s,a) . w)`, adds the mask, and takes the argmax.
4. `env.step(action)` runs one macro action (axis, green of 5, 10 or 15 s, plus 3 s yellow if the axis changes). It spawns Bernoulli arrivals per second, ages every queued vehicle by the whole macro duration, discharges both approaches of the green axis with the 3-stage model, and returns the reward vector.
5. During training, `agent.update` backs up all 4 heads at once with discount `gamma^(dt/5)`.
6. Only the Pygame app calls `explain_decision`; the headless path and the benchmark never do.

### State, action and training facts

- State tuple: (bucket `T_clear` NS, bucket `T_clear` EW, phase, yellow, bucket wait NS, bucket wait EW). The documented size is 4 x 4 x 2 x 2 x 3 x 3 = 576, but yellow is always 0, so at most 288 states are reachable and the bundled Q-bank stores 209.
- Actions: 6 = axis (NS or EW) x green (5, 10, 15 s).
- Training: `train_seepage_vector_agent` cycles scenario by `episode % 3` and profile by `episode % 4`, uses `seed = episode`, epsilon 0.15 decaying by 0.995 per episode to 0.02, alpha 0.15, gamma 0.95. Its `__main__` trains 200 episodes; the README says 1,000. The episode count behind the bundled pickle is not recorded anywhere.
- Reward heads: throughput, waiting penalty, class priority, all duration-normalised. Weights per profile are in `rl_agent.py` lines 25-30.

### The two simulators compared

| Aspect | `headless_runner.py` (trained and benchmarked) | `simulation.py` (Pygame demo) |
| --- | --- | --- |
| Phases | 2 axis phases; North and South are served together | 4 single-approach phases; the agent picks an axis, then the approach with the larger queue count (lines 409-413) |
| Discharge physics | 3-stage seepage model in `step()` | Pixel kinematics and car following; no seepage, bike boxes are only drawn |
| Decision timing | After a phase, on the post-discharge state, applied at once | At the start of the running phase, for the next phase (line 457), on a stale state |
| Time base | Macro steps of 5, 10 or 15 s plus 3 s yellow | 1 s sleeps in daemon threads; vehicles move per frame |
| Arrivals | Seeded, per-scenario class mix | Unseeded; 5 classes at 20% each; directions 40/40/10/10 (lines 541-546) |
| Waiting time | Aged by the full macro step | +1 s for any vehicle not yet past the stop line, including off-screen ones |
| Playback speed | Not applicable | Scales clocks, not vehicle speed (lines 462, 548, 557) |
| Vehicle lifecycle | Discharged vehicles leave the queue | Sprites are never removed |
| Explainer | Not called | Called every decision, shown in the sidebar |

### Import graph and testability

`rl_state` is imported by `rl_agent`, `counterfactual_explainer`, `headless_runner`, `simulation` and `plot_paper_figures`. `rl_agent` is imported by `reward` (dead), `counterfactual_explainer`, `headless_runner`, `run_experiments` and `simulation`. `simulation.py` cannot be imported in a test: at import time it calls `pygame.init()`, loads the pickle and builds global state, and its `SimulationApp` constructor ends in a blocking loop (line 671).

## 3. Verified bugs and defects

Twenty-one defects were reproduced or read directly from the code; BUG-01 to BUG-08 invalidate research claims or the demo and must be fixed before any new experiment is trusted. Each entry gives where it lives, the evidence, the fix, and a done-when test. Line numbers refer to commit `204d24c`.

### BUG-01 (Critical): scalar baselines never learn, so M0, M1 and M2 are identical

- **Where:** `run_experiments.py` lines 38-76 (`ScalarQLearnerBaseline`), 115-116, 127-128.
- **Evidence:** `self.q_table = {}` (line 43) is never written; the class has no update or training method. `select_action` therefore always takes the fallback at lines 71-74 (green to the axis with the larger `T_clear`, 10 s) after the starvation override at lines 67-69. In the CSV, M0, M1 and M2 match on all 8 metrics for all 40 (scenario, seed) pairs. `BaselineFixedTimerController` (lines 25-35) is defined and never used. The docs describe M3's fairness as a 'soft reward penalty', but the code only removes the mask; no soft penalty exists.
- **Fix:** Write a trained scalar Q-learner with three state encoders (raw count, static PCU, seepage `T_clear`), the same reward scalarised with the `balanced` weights, the same SMDP update, and the same episode and seed budget as the vector agent. Persist each trained table. Add the fixed-time controller as a model, plus the baselines in GAP-01. Either implement a soft fairness penalty for M3 or rename M3.
- **Done when:** a test shows the three scalar variants choose different actions on one seed; each has more than 0 trained entries; fewer than 5% of evaluation decisions use the fallback; CSV rows for M0, M1, M2 differ.

### BUG-02 (Critical): Common Random Numbers are not implemented

- **Where:** `headless_runner.py` lines 138-139, 174-197, 348; `run_experiments.py`.
- **Evidence:** Arrivals are drawn inside `step()` for `ceil(dt)` seconds per macro step, so the number of random draws depends on the controller's actions. The episode also ends when `current_time >= 300`, which lands between 306 s and 312 s depending on how often the axis switches. Seed 7 in S2: 498 arrivals and end at 312 s under one fixed policy, 489 arrivals and 306 s under another. In the CSV, 38 of 40 (scenario, seed) pairs have more than one distinct `total_arrived` across models. `agent_rng` (line 139) is created and never used. PRD section 4 promises identical arrival streams.
- **Fix:** Build the whole arrival schedule before the episode from a dedicated `Random(seed)`: for each second and approach, store whether a vehicle arrives and its class. The environment releases schedule entries by time. End the episode at exactly T (clip the last macro action or use 1 s ticks). Use `agent_rng` for exploration and tie-breaks. Compute all metrics over \[0, T\] only.
- **Done when:** a test runs two different controllers on one (scenario, seed) and asserts identical schedules and identical `total_arrived`; on the regenerated CSV, `df.groupby(['scenario','seed']).total_arrived.nunique().max() == 1`.

### BUG-03 (Critical): the 45 s waiting bound is not met

- **Where:** README line 77, PRD RQ3 and section 2.2, `rl_agent.py` lines 76-111, `plot_paper_figures.py` lines 133-164.
- **Evidence:** from the shipped CSV, 40 runs per model:

| Model | Runs with `w_max` <= 45 s | Runs with `w_95` <= 45 s | Worst `w_max` (s) |
| --- | --- | --- | --- |
| M0 heuristic | 5.0% | 25.0% | 186 |
| M3 vector, no mask | 0.0% | 12.5% | 291 |
| M4 full system | 0.0% | 22.5% | 156 |

Fig. 3 sets `xlim(20, 120)` (line 158), so all S3 data lie off the axis: panel (b) of the shipped PNG is empty, and the 45 s line sits left of every plotted point.

- **Causes:** (a) The mask fires when a wait is already at least 45 s at a decision epoch; the next phase then takes up to 15 s green plus 3 s yellow, so even a perfect response reaches about 63 s. (b) The mask forces an axis and a minimum green sized for `T_clear`, but a long starved queue can need several phases. (c) S3 is oversaturated (BUG-07). (d) `w_max` includes residual queue at T and in-green ageing (BUG-05). (e) The trigger equals the claimed bound, so there is no look-ahead margin. (f) Waits are merged per axis, not per approach.
- **Fix:** Define the bound formally. Trigger the mask when the predicted wait at the earliest possible service start would exceed `W_max` (trigger = `W_max` - largest green - yellow - margin). Keep the starved axis green until the longest-waiting vehicle is discharged. Track waits per approach (4), not per axis. Report the measured probability of a vehicle waiting more than `W_max` and the analytical worst case; use the word 'hard' only after a proof or exhaustive test. Fix Fig. 3 (autoscaled axis, per-vehicle waiting-time CDF). Reword the README and PRD until the evidence exists.
- **Done when:** on scenarios with volume-to-capacity at most 0.9, M4 keeps the share of vehicles waiting more than 45 s at or below a stated target over at least 30 seeds, or the docs state the measured bound; Fig. 3 shows all data inside its axes.

### BUG-04 (Critical): test seeds leak into training

- **Where:** `headless_runner.py` line 414 (`seed=ep`), `run_experiments.py` line 79 (seeds 1-10).
- **Evidence:** training picks `scenarios[ep % 3]`, so episodes 1-10 are (S2,1), (S3,2), (S1,3), (S2,4), (S3,5), (S1,6), (S2,7), (S3,8), (S1,9), (S2,10). All 10 coincide with evaluation pairs, out of 30 evaluation pairs for S1-S3 (verified by set intersection).
- **Fix:** Add `TRAIN_SEEDS`, `VAL_SEEDS`, `TEST_SEEDS` to config with disjoint ranges (for example 100000+, 50000+, 1-30), assert disjointness at start-up, and store the seed ranges in the model metadata.
- **Done when:** a test asserts the three sets are pairwise disjoint; the benchmark is re-run on `TEST_SEEDS` only.

### BUG-05 (High): delay and violation accounting overstates waits

- **Where:** `headless_runner.py` lines 199-218, 261-275, 305-326, 332-335.
- **Evidence (reproduced):** every queued vehicle is aged by the whole green duration (line 263) before the discharge loop, so a lone car served in the first second of a 15 s green records a 15 s delay. The starvation check (lines 267-275) runs before discharge, so a car at 44 s that is served in that same green still counts as a violation. The metric counts decisions, not vehicles. Vehicles arriving inside a macro step all get `arrival_time` equal to the step start and can be discharged within the same step.
- **Fix:** Replace macro-step ageing with a 1 s tick engine: spawn, discharge at the modelled rate, then age. Delay is discharge time minus arrival time. Count a violation per vehicle that waits more than `W_max` before service or is still queued at T. Report mean delay of served vehicles, residual queue at T and the violation share separately.
- **Done when:** hand-computed single-vehicle tests pass (a car arriving at the start of a green waits about 1 s, not the full green).

### BUG-06 (High): the state encoder and the environment use different physics

- **Where:** `rl_state.py` lines 178-179 and 187-188; `headless_runner.py` lines 282-330.
- **Evidence (reproduced):** the encoder pools North and South into one stream, so 10 cars on each gives `T_clear` of 16.67 s (20 PCU / 1.2). The environment gives each approach its own 1.2 PCU/s budget, so the real clearance is 8.33 s. For symmetric queues the encoder overestimates demand about two-fold, which shifts every bucket and the mask's `t_req`.
- **Fix:** Pick one physical model. Option A: per-approach `T_clear`, combined with `max`. Option B: one shared stop bar at 1.2 PCU/s. Use one function in both the encoder and the environment, recalibrate the bucket cutoffs, and retrain.
- **Done when:** for random queues, the encoder's axis `T_clear` equals the simulated time to clear that axis within 1 s.

### BUG-07 (High): scenarios are miscalibrated, and S3 is oversaturated

- **Where:** `headless_runner.py` lines 47-89.
- **Evidence (computed from the scenario tables and model constants):**

| Scenario | Mean PCU per vehicle | Total demand (PCU/s) | Vehicles per second |
| --- | --- | --- | --- |
| S1 | 0.775 | 1.24 | 1.60 |
| S2 | 1.040 | 1.58 | 1.52 |
| S3 | 1.575 | 2.36 | 1.50 |

With alternating phases and 3 s yellow, the sustainable ceiling is 1.50 PCU/s for 5 s phases, 1.85 for 10 s and 2.00 for 15 s (2.4 PCU/s while green times green / (green + 3)), before burst gain and lag. S3 exceeds even the 15 s ceiling, and M4 serves 0.99 veh/s against 1.50 arriving. There is also no warm-up: episodes start empty and last only 300 s.

- **Fix:** Define scenarios by a target volume-to-capacity ratio (for example 0.5, 0.7, 0.85) computed from the model, plus one labelled overload stress test. Use 1,800 to 3,600 s episodes and exclude the first 300 s.
- **Done when:** the docs list each scenario's ratio; the fixed-time baseline holds a stable queue at ratios up to 0.85.

### BUG-08 (Critical): the Pygame demo is a different system from the one that was trained

- **Where:** `simulation.py` lines 373-440, 446-490, 536-548, 462, 548, 557.
- **Evidence (by inspection, plus the README screenshot):**
  1. Four single-approach phases (right, down, left, up) versus the trained two-group model; after the agent picks NS or EW, the code serves whichever approach has the larger queue count (lines 409-413). The mask protects a group's longest wait, not each approach, so one approach can starve inside a group.
  2. The decision for the next phase is taken at the start of the current phase (line 457 runs before the countdown loop), so the state is stale and `current_phase` refers to a phase that is still running. Training applied each action to the state it was chosen on.
  3. No seepage is simulated: two-wheelers queue behind each other in lane 0; the bike boxes are only drawn overlays.
  4. Playback speed scales the sleeps but not vehicle speed, so discharge per second changes with the speed setting.
  5. Arrivals are unseeded with uniform classes (20% each, 40% heavy) and directions 40/40/10/10, matching no scenario.
  6. Waiting time counts from spawn, including vehicles still off-screen. `docs/system_architecture_and_components.md` and PRD section 4.1 state that `simulation.py` executes the seepage discharge; that is false, only `headless_runner.py` does.
- **Fix (recommended):** make Pygame a renderer of the headless core. The core steps in 1 s ticks and owns queues, signals and metrics; Pygame draws sprites from core state and sends no physics of its own. The agent then decides through the same code path in both. The alternative, rebuilding the Pygame physics to implement seepage, is larger and harder to verify.
- **Done when:** with the same seed, the Pygame app in no-display mode and the benchmark produce identical decision sequences and metrics (automated test).

### BUG-09 (High): the Pygame app crashes silently over time and slows down

- **Where:** `simulation.py` lines 454-490, 185-187, 851-858, 903-908, 1223.
- **Evidence (by inspection):** `repeat()` calls itself at lines 468 and 490. Python's default recursion limit is 1,000 frames, so after about 1,000 phase cycles (roughly 3.5 to 5 hours at 1x, less at 4x) the signal thread dies with a RecursionError, silently because it is a daemon thread, and the signals freeze. Vehicles are never removed (the only `.pop` is on `throughputHistory`, line 524), so the sprite group and lane lists grow without bound; each spawn loads its PNG twice from disk; the spawn coordinates drift further back with every vehicle. Every frame at 60 FPS the app rebuilds the full state and mask over all vehicles and runs `smoothscale`.
- **Fix:** Use a loop instead of recursion. Delete vehicles once off-screen and reset spawn offsets. Cache images by (direction, class). Compute telemetry once per simulated second. Move all state updates to the main thread (see BUG-11).
- **Done when:** an 8 hour soak at 4x runs without an exception, flat memory and 60 FPS.

### BUG-10 (Medium): countdown badges are frozen at 30

- **Where:** `simulation.py` line 158 (assigned) and line 761 (read).
- **Evidence:** `signalText` is never written anywhere else, and the README screenshot shows 30 on all four signals.
- **Fix:** Set `signalText` from the green, yellow and red counters in `updateValues`.
- **Done when:** the badge counts down in a manual run and in a unit test of the update function.

### BUG-11 (High): no thread safety, blocking constructor, platform-specific assets

- **Where:** `simulation.py` lines 141-150, 185, 633-646, 664-671.
- **Evidence:** three daemon threads plus the Pygame loop mutate `vehicles`, `signals`, `redElapsed` and `currentGreen` with no lock (the repo's own plan lists this in Part 1). `SimulationApp.__init__` ends in a blocking loop. Fonts are 'Segoe UI' and 'Consolas', which exist only on Windows, so other systems fall back to default fonts with different metrics and the layout can overflow. Asset paths are relative, so the app fails unless the working directory is the repo root.
- **Fix:** One single-threaded fixed-timestep loop, state in a dataclass, bundled TTF fonts or a safe fallback, `pathlib` paths relative to the file, and a `main()` guarded by `if __name__ == '__main__'`.
- **Done when:** `import simulation` has no side effects and the app starts from any working directory on Linux, macOS and Windows.

### BUG-12 (High): the counterfactual explainer is not exact and can crash

- **Where:** `counterfactual_explainer.py` lines 55, 83-95, 113-121; `rl_state.py` line 235; `simulation.py` lines 978-980.
- **Evidence (reproduced unless noted):**
  1. Line 55 looks up `CANONICAL_PROFILES[active_profile]`, so any custom weights raise `KeyError: 'my_custom'`; it also ignores `agent.active_weights`.
  2. Lines 83-88 normalise by the sum of absolute values. For a mixed-sign case the three shares were 60.4%, -37.7% and -1.9%, summing to 20.8%, not 100%. The README says 'exact 100%'; the test (lines 159-160) only checks that the absolute values sum to 100, which is true by construction. The Pygame bar clamps negatives to zero and fills the remainder with purple, which misleads.
  3. `invert_clear_time_to_vehicles` uses only `PCU / s_sat`. Adding a truck also adds startup lag and, through the blockage factor, cuts seepage. Brute force over `compute_seepage_clear_time` on 174 random queues shows the analytic truck count is too high in 38 cases (21.8%) and never too low (for example 3 versus 2). The docs call this 'exact'.
  4. `min_weight_shift_l2` is the Euclidean distance to a hyperplane in R^3. Weights live on the simplex, and with C-GPI (a max over heads) the boundary is piecewise linear, so the distance is exact only while the maximising head does not change (by inspection).
  5. `wait_to_mask_flip = w_max - opposing wait` (line 121) ignores that the mask acts on the longer of the two waits and may already be active (by inspection).
- **Fix:** Pass the weights in explicitly. Define contribution\_i = w\_i x deltaQ\_i and report the signed contributions (they sum to the margin exactly) and each one's share of the margin. Find tipping points by a monotone search over added vehicles with the real `compute_seepage_clear_time` until the bucket changes, for trucks, buses, cars and bikes. Compute the boundary distance as the minimum over rival heads and actions, constrained to the simplex. Explain the mask case separately.
- **Done when:** property tests (random Q, random weights) assert contributions sum to the margin within 1e-9; the tipping point equals brute force on 1,000 random queues; custom weights do not raise.

### BUG-13 (High): the four profiles barely change behaviour

- **Where:** `rl_agent.py` lines 25-30 and 54-71; `run_experiments.py` lines 119-125.
- **Evidence:** in the bundled Q-bank, only 15 of 209 states (7.2%) have a different greedy C-GPI action across the four profiles. The benchmark uses `balanced` for S1-S3, so profile switching runs only in S4, where it changes mean delay by -0.25 s (not significant). The throughput and priority heads are both proportional to discharged PCU (priority weights only span 1.0 to 1.8), so the heads are close to collinear and different weight vectors rank actions almost the same way.
- **Fix:** Redesign the heads to conflict genuinely (for example delay of two-wheelers, delay of heavy vehicles, total throughput, worst-approach wait). Move the hard-coded reward constants (3.5, 1.2, 0.35, 0.25, 3.0, 0.30) into `SeepageParams`. Evaluate each profile on class-specific metrics in every scenario. Add specialist baselines (GAP-01).
- **Done when:** class-specific delays differ across profiles in the intended direction with significant paired tests and reported effect sizes.

### BUG-14 (Medium): the yellow flag in the state is always 0

- **Where:** `headless_runner.py` lines 244-254; `rl_state.py` lines 167-217.
- **Evidence (reproduced):** `step()` sets `is_yellow` back to 0 before the next state is built, so only 0 was seen over a full episode, and none of the 209 stored states has yellow = 1. The Pygame app decides while `currentYellow` is 0, too. The docs claim 576 states and 331.8 KB.
- **Fix:** Remove the field (5-tuple state) or model decisions taken during yellow. Update the state-size and memory figures in the docs.
- **Done when:** the documented state count equals the number of reachable states in a test.

### BUG-15 (Medium): tie-breaking and unvisited actions

- **Where:** `rl_agent.py` lines 207-219.
- **Evidence (reproduced):** `np.argmax` over an all-zero Q row returns action 0 (NS 5 s) for any unseen state, whatever the queues are. In the balanced head, 201 of 1,254 stored (state, action) rows (16%) are still all zero, so they were never updated.
- **Fix:** Break ties with a seeded RNG, fall back to the `T_clear` heuristic in unseen states, record visit counts, decay the learning rate per (state, action), and study optimistic versus pessimistic initial values.
- **Done when:** a test shows the action in an untrained state depends on the queues; visit counts are saved in the model.

### BUG-16 (Medium): small vehicles can pass a blocked heavy vehicle

- **Where:** `headless_runner.py` lines 299-328.
- **Evidence (by inspection, not reproduced end to end):** in the platoon loop, a vehicle that does not fit the remaining PCU budget is put back with `else` and no `break`, so smaller vehicles behind it can still be discharged. That suits two-wheelers but can starve trucks inside a queue under load. Rickshaws count as one vehicle in the burst discharge.
- **Fix:** State the rule in the docs. Limit bypass to two-wheelers, or use strict FIFO for the platoon. Add per-class delay metrics to detect starvation.
- **Done when:** a unit test fixes the intended order, and per-class delays appear in the CSV.

### BUG-17 (Medium): the test suite is weak

- **Where:** `tests/test_three_pillar_core.py`.
- **Evidence:** only 5 tests, all on the three pillar modules. `test_vehicle_conservation...` does not test conservation (it checks `alpha_seep` and that `T_clear` drops). The attribution assertion is a tautology (BUG-12). No test measures the documented latencies (docs say under 0.2 ms and 0.5 ms; the docstring says 1 ms). There are no tests for the environment, reward, save and load, CRN, metrics, mask edge cases (wait exactly 45, `t_req` above 15), or the explainer's tipping point against brute force. Bare `pytest` fails with `ModuleNotFoundError: No module named 'rl_state'`; only `python -m pytest` works.
- **Fix:** Add `conftest.py` or `pythonpath = ['.']` in `pyproject.toml`, and the tests listed in section 6 (OPS-05).
- **Done when:** bare `pytest` passes from a fresh clone and the new tests fail on the buggy code (write each as a failing reproduction first).

### BUG-18 (Medium): the wasted-green ratio is miscomputed

- **Where:** `headless_runner.py` lines 240 and 332-335, 368-370.
- **Evidence (by inspection):** the denominator adds the green duration once per macro step, but the numerator adds `green - t_clear_app` for each of the two approaches, so the ratio can exceed 1. It also reuses the encoder's `T_clear`, which includes lag and rounding.
- **Fix:** Measure wasted green directly: seconds of green in which no vehicle crossed the stop line, per approach, divided by green-seconds per approach.
- **Done when:** the ratio is always within \[0, 1\] in a property test and matches a hand-computed case.

### BUG-19 (Medium): unsafe pickle persistence

- **Where:** `rl_agent.py` lines 261-267; `simulation.py` lines 142-144.
- **Evidence:** `pickle.load` runs code embedded in a file. The bundled `seepage_vector_qbank.pkl` references only numpy globals (opcode scan, nothing executed), so it is safe today, but the loader has no allow-list, no schema version and no metadata, and `save` does not create the directory.
- **Fix:** Store models as `.npz` or JSON with a schema version and metadata (training episodes, seed range, profile weights, git commit, date), or load pickles through a restricted `Unpickler`.
- **Done when:** `load` rejects a file with an unknown schema and the model records how it was trained.

### BUG-20 (Low): dead code and lint

- **Evidence (pyflakes plus greps):** unused imports in `headless_runner.py` (lines 13, 16, 31, 44), `plot_paper_figures.py` (12, 16), `reward.py` (7), `rl_agent.py` (8), `run_experiments.py` (14, 20, 22), `simulation.py` (13, 25, 45), tests (11, 17); unused locals at `headless_runner.py` 295, `plot_paper_figures.py` 119, `simulation.py` 799; an unused `global nextGreen` (line 455); f-strings without placeholders (`run_experiments.py` 102 and 104, `simulation.py` 950). `reward.py` has no importers. `mask_activations` (`headless_runner.py` lines 112, 165, 389) is never incremented, so it is always 0. `simTime`, `cycleTimeCounter`, `waitingTimeByDirection`, `delayHistory` in `simulation.py` are never used. Mask cutoffs and constants are duplicated between `config.py` and `rl_agent.py`.
- **Fix:** Run `ruff` with the `F` rules, delete or wire up each item, and keep one source of truth for constants (a frozen `SeepageParams` loaded from config).
- **Done when:** `ruff check` is clean in CI.

### BUG-21 (Low): the mask and the state use different thresholds

- **Where:** `rl_agent.py` lines 100-105 versus `config.py` line 99.
- **Evidence:** the mask picks the minimum green with cutoffs 5.0 s and 10.0 s, while the state buckets use 4.0, 8.5 and 13.5 s. A `T_clear` of 4.5 s is bucket 1 (aligned to a 10 s green) yet the mask allows a 5 s green.
- **Fix:** Derive both from one set of cutoffs.
- **Done when:** a test checks that the mask's minimum green is the smallest green whose duration covers the encoder's bucket upper bound.

## 4. Pending work

The README, PRD and plans promise twelve deliverables that are missing, stubbed or only partly built; they are listed in the order they block the research claims.

| ID | Deliverable | Promised in | State now | Needed to close |
| --- | --- | --- | --- | --- |
| GAP-01 | Real baselines: fixed-time, Webster, queue-based actuated, trained scalar Q (M0-M2), single-objective specialists | PRD RQ1-RQ2; strategy sections 2 and 6; plan Task 2.2 | Only the untrained heuristic of BUG-01; a fixed-time class exists but is unused | Section below |
| GAP-02 | Statistical testing: paired t-test, Wilcoxon, 95% confidence intervals | Plan Task 4.3 | None; `scipy` is not in requirements | Section below |
| GAP-03 | Full metric set: adaptation latency (S4), per-class delay, queue length, stops, share of starved vehicles, decision source, mask activations, per-second logs | Plan Task 4.2; strategy phase 2 | 11 CSV columns; `mask_activations` is always 0 | Add the metrics and a per-decision log |
| GAP-04 | Figures: Fig. 1 architecture, Fig. 4-5 S4 time series and dashboard, training curves, sensitivity plots, vector output | Plan Task 5.1; README says vector figures | 3 PNG figures at 300 dpi; Fig. 3 clipped (BUG-03) | Generate as PDF or SVG; fix Fig. 3 |
| GAP-05 | Evidence for zero-retraining switching (RQ2) and a clean mask ablation | PRD RQ2-RQ3; ADR-003 | S4 shows -0.25 s, not significant; M3 is trained with the mask | Section below |
| GAP-06 | Training pipeline: command line, config, convergence logs, validation split, model metadata, repeat training seeds | Plan Task 2.3; strategy quick wins | One function with hard-coded settings; README says 1,000 episodes, `__main__` runs 200, the bundled model's budget is unknown | Add a trainer with logged curves and 5 or more training seeds |
| GAP-07 | Parameter sources and sensitivity analysis for `alpha_max`, `tau_seep`, `beta_block`, `s_burst`, `s_sat`, lag constants | Strategy section 6 items 5 and 7 | Constants have no citations; no sweep | Cite or calibrate; sweep and plot robustness |
| GAP-08 | External validity check: a second simulator (for example SUMO) or real counts | Strategy section 6 item 6 | None | At least one scenario cross-checked, or stated as a limitation |
| GAP-09 | Dashboard items promised: wait warning borders ('auroras'), class badges on vehicles, scenario selector, decision-source and mask-forced indicators, Q-value display, record and replay | README line 38; plan section 2.2 | Not implemented (grep finds no aurora or wait-border drawing); the shipped screenshot shows an empty t = 0 state | Implement on top of the renderer in BUG-08 |
| GAP-10 | Manuscript draft | Plan Task 5.2 | None in the repo | Draft after the experiments are valid |
| GAP-11 | Patent disclosure aligned with the current design | `PATENT_PROPOSALS.md` | Describes an older design (spatial footprint score, override guard) and links to code that no longer exists | See OPS-01 |
| GAP-12 | Wait information fine enough to anticipate the mask | Design | Wait buckets are 0-15, 15-40, over 40 s; the 45 s trigger cannot be anticipated from the state | See ADV-02 |

### GAP-01: baseline specification

Implement each as a controller with the same interface (`select_action(state, telemetry)`), run them on the same schedules, and give each its own row in the CSV.

1. **FIXED:** alternate NS and EW with 10 s green and 3 s yellow. The class already exists at `run_experiments.py` lines 25-35.
2. **WEBSTER:** cycle length C0 = (1.5 L + 5) / (1 - Y), where L is lost time per cycle and Y is the sum of critical flow ratios computed from the scenario's demand and saturation flow. Split green in proportion to the flow ratios and round to the 5, 10, 15 s action grid, or add a continuous-green option.
3. **QUEUE-ACTUATED:** give green to the axis with the larger PCU queue, with minimum green 5 s and maximum green 15 s. This is the honest version of what M0 accidentally is.
4. **Scalar Q (M0, M1, M2):** trained as in BUG-01.
5. **Specialists:** for each of the four profiles, a scalar Q-learner trained from scratch on that profile's scalarised reward with the same episode budget, used as the reference for RQ2.

A DQN baseline is optional and listed in the strategy file for a journal submission.

### GAP-02: statistics protocol

- Use at least 30 test seeds (disjoint from training, BUG-04) so that paired differences have usable power; 10 seeds gave |t| below 2.26 in three of four scenarios.
- Pair runs on identical arrival schedules (BUG-02) and run a paired t-test and a Wilcoxon signed-rank test per scenario and metric, comparing M4 with every baseline.
- Correct for multiple comparisons (Holm), report 95% bootstrap confidence intervals and an effect size (paired Cohen's d).
- Train at least 5 agents with different training seeds and report the spread across training runs as well as across test seeds, because tabular RL varies from run to run.
- Write the results to `experiments/stats_summary.csv` and print them in the figure captions.

### GAP-05: zero-retraining and mask ablation protocol

- **Regime shift:** at T/2 switch the weight vector. Compare (a) C-GPI with no retraining, (b) a specialist for the new profile trained from scratch, (c) an agent fine-tuned from the previous profile. Define adaptation latency as the time until the rolling class-delay is within 5% of the specialist's.
- **Arbitrary weights:** test 50 random points on the simplex, not only the four canonical ones, because ADR-003 claims exactness for arbitrary weights.
- **Clean mask ablation:** train a separate unmasked agent for M3 (the Bellman target without the mask) and compare it with the masked agent M4. Today both use one Q-bank trained under the mask, so M3 differs from M4 only at inference time.

## 5. Advancements and improvements

Twelve upgrades would turn the prototype into a defensible research system; P0 items unlock valid results, P1 items strengthen them, and P2 items are optional extensions. Effort is my estimate: S is up to one day, M two to four days, L a week or more.

| ID | Upgrade | Why (evidence) | Priority | Effort | Depends on |
| --- | --- | --- | --- | --- | --- |
| ADV-01 | One simulation core with 1 s ticks, shared by trainer, benchmark and the Pygame renderer | Fixes BUG-02, 05, 06, 08 at the root | P0 | L | None |
| ADV-02 | Finer, per-approach state (waits in 0-15, 15-30, 30-45, over 45 s; heavy-vehicle share; time in phase) | The 45 s trigger cannot be anticipated from 3 wait buckets (GAP-12); yellow bit is wasted (BUG-14) | P1 | M | ADV-01 |
| ADV-03 | Look-ahead starvation guard with a stated, tested bound | BUG-03: 0% of M4 runs stay within 45 s | P0 | M | ADV-01 |
| ADV-04 | Genuinely conflicting reward heads and stronger multi-objective baselines | BUG-13: profiles differ in 7.2% of states | P0 | M | ADV-01 |
| ADV-05 | Better learning algorithm and schedules | 16% of (state, action) rows never updated (BUG-15) | P1 | M | ADV-01 |
| ADV-06 | Calibrated, stochastic, more complete physics | Constants have no cited source (GAP-07) | P1 | L | None |
| ADV-07 | Exact, verified explanations with decision-source tags | BUG-12; explainer never runs in the benchmark | P0 | M | None |
| ADV-08 | Config-driven, parallel, reproducible experiment pipeline with CI smoke tests | Settings are hard-coded; CI does not run (OPS-02) | P1 | M | OPS-02 |
| ADV-09 | Safety layer and edge deployment export | Docs claim edge readiness but it was never measured | P2 | M | ADV-03 |
| ADV-10 | Dashboard and UX upgrade on top of the renderer | GAP-09 features missing; fonts and paths are Windows-bound (BUG-11) | P1 | M | BUG-08 fix |
| ADV-11 | Multi-intersection corridor, camera-based counting | Strategy lists these as ambitious | P2 | L | Everything above |
| ADV-12 | Installable package, typed code, container | No package metadata (OPS-02) | P1 | S | None |

### ADV-01: simulation core

- A `SimCore` class with `reset(seed)`, `tick()` and `step_macro(action)`. State lives in one dataclass; the signal controller enforces minimum green, yellow and all-red.
- The arrival schedule is generated at reset from `Random(seed)` and is independent of actions (BUG-02).
- Discharge per second follows the same 3-stage model used by the encoder, per approach (BUG-06); each vehicle records its arrival and discharge time (BUG-05).
- A metrics collector produces the full set in GAP-03 and per-second logs.
- Speed target: a 1,800 s episode with the learned agent in well under a second; if pure Python is too slow, vectorise the queues with numpy or use numba.
- Pygame consumes snapshots from the core and never mutates it.

### ADV-03: starvation guard with a bound

- Trigger on predicted wait, not current wait: mask when `wait + yellow + g_min_to_clear_head_of_queue >= W_max - margin`.
- Once forced, hold the starved approach green until its longest-waiting vehicle has been discharged.
- State the assumptions under which the bound holds (for example, the starved approach's arrival rate stays below its service capacity during forced service) and check the bound by exhaustive search over the discrete abstraction as well as by simulation.
- Report the measured exceedance share next to the proven bound.

### ADV-04: multi-objective part

- Reward heads that really trade off: delay of two-wheelers, delay of heavy vehicles, total throughput, worst-approach wait.
- Baselines to compare C-GPI against: retraining a scalar agent per weight vector, and one established multi-objective method such as envelope Q-learning or Pareto Q-learning.
- Sweep 21 weight vectors over the simplex, plot the achieved objective trade-off for C-GPI and for specialists, and report the gap.
- Successor-feature GPI is the principled generalisation of the current C-GPI. This is from my memory of the literature (Barreto and co-authors, 2017 onward); verify the citation before using it.

### ADV-05: learning

- Per-(state, action) learning-rate decay, visit counts saved in the model, epsilon tied to visits, seeded random tie-breaks.
- Try Expected SARSA or Double Q-learning to reduce maximisation bias; try n-step returns over the 5 to 15 s macro actions.
- Select hyper-parameters (alpha, gamma, epsilon schedule, bucket cutoffs) on the validation seeds only; log training curves.

### ADV-06: physics

- Add stochastic headways, startup lost time per phase, turning movements and per-approach lane counts; make every constant a documented parameter with a source.
- Fit parameters to published discharge data or a micro-simulator run, and report uncertainty.
- Robustness test: train under parameters theta, evaluate under theta perturbed by 20%.

### ADV-07: explainer

- Exact tipping points by search (BUG-12) for trucks, buses, cars and bikes, and for wait time.
- Tag every decision with its source: idle, starvation mask, learned policy, or unseen-state fallback.
- Write a JSON line per decision (state, mask, margin, signed contributions, flips, tipping points, narrative).
- Fidelity test: apply each reported tipping change to the state and verify that the decision flips or the bucket changes; report the percentage that do.

### ADV-08 to ADV-12: short specifications

- **ADV-08:** a single YAML or dataclass config; multiprocessing across seeds; each result folder stores git commit, config hash and library versions; `make reproduce` rebuilds every table and figure; a CI smoke benchmark (3 seeds) asserts equal arrivals across controllers and that M0, M1, M2 differ.
- **ADV-09:** minimum green, all-red clearance, fall back to fixed-time when the state is invalid or a detector fails, a decision-latency watchdog; export the policy as a JSON lookup table and measure latency on a Raspberry Pi class device before claiming edge readiness.
- **ADV-10:** scenario selector, weight sliders for arbitrary profiles, live charts of queue, delay and wait against the 45 s line, a mask timeline, a decision-log panel, screenshots and recordings, DPI scaling, colour-blind-safe palette, a help overlay; optionally a browser dashboard fed by the core's JSON log.
- **ADV-11:** only after the single-intersection results are valid.
- **ADV-12:** package layout `seepagerl/` with `core`, `agents`, `explain`, `viz`, `experiments`; command line `seepagerl train|eval|demo`; type hints checked by mypy; a headless Dockerfile.
