# Agent Execution Work Plan: SeepageRL Research Rebuild

**Purpose:** This is the implementation-facing companion to [the research-grade rearchitecture plan](research_grade_rearchitecture_plan.md). AI coding agents should use this file as the task order, file map, architecture contract, and completion checklist.  
**Authority:** This is the canonical implementation task plan, reconciled against the active working tree on 2026-12-17. It does not imply any result is scientifically validated.  
**Research stage:** Phases **A–G Completed** (`v6.0.0`, 2026-12-17). The modular `src/seepagerl/` package now owns the simulator, legal shield, predictors, SUMO Sublane calibration/validation bridge, unbiased controllers, statistical suite, counterfactuals, and immutable evidence generation under [`artifacts/runs/v6_sumo_clean/`](../artifacts/runs/v6_sumo_clean/manifest.json); root `v5.0.0` scripts remain preserved as compatibility wrappers, and legacy `models/`/`experiments/` remain exploratory. Empirical field CCTV calibration remains absent by design (`data/README.md`).

## 0. Instructions for agents working from this plan

1. Start each task by reading this plan, the linked research plan, `readme.md` (the current on-disk casing), `docs/current_implementation_map.md`, `docs/research_decisions.md`, the relevant source modules, and the current `git status`. The working tree has extensive user changes. Never reset, checkout, clean, or replace them to get a clean baseline.
2. Work only on the named task and its prerequisites. Do not change paper claims, model weights, or benchmark outputs as a side effect of a simulator or algorithm change.
3. Before changing a public interface, list its callers (`rg`) and update all callers and contracts in the same task. Preserve compatibility through an adapter when a broad migration would otherwise break the GUI or CLI.
4. Treat model parameters, training settings, selected checkpoints, and result CSVs as versioned research inputs. Never silently regenerate or overwrite them. Write each run to a unique `artifacts/runs/<run_id>/` directory.
5. Every behavior-changing task must include targeted tests, a concise change log, and a report of commands/results. A task is not done because it “looks right” or because the GUI runs.
6. Do not claim that a model is calibrated, physically accurate, safe, robust, or novel unless the task produces the specific evidence described in the acceptance criteria.
7. Keep a clear separation between (a) simulator truth, (b) detector observation, (c) controller prediction, (d) shield decision, and (e) observed evaluation metrics. Do not pass simulator-only hidden variables to the controller except in an explicitly named oracle ablation.
8. If a needed data source, geometry, objective definition, or safety assumption is unavailable, stop that dependent task and write the exact blocker into `docs/research_decisions.md`; continue only independent work.

## 1. Current repository map and change intent

The active runtime is still a flat Python application. A partial `src/seepagerl/` package now provides validated schemas, boundary dataclasses, and adapters that wrap the root modules; it does not yet own simulation, controller, or experiment behavior. Keep this hybrid explicit. Continue the migration in small compatibility-preserving steps, then move runtime modules only after interfaces and tests are stable.

| Current path | Current responsibility | Planned responsibility / change |
|---|---|---|
| `config.py` | Mixed global constants, profiles, demand scenarios, model paths | Split immutable schemas from versioned scenario/experiment configuration. Remove duplicated constants from modules. |
| `rl_state.py` | Seepage clearance estimate, bucket encoders, telemetry/state construction, inverse search | Split physical predictor, observation builder, and encoders. Clearly label estimates and units. Add uncertainty-aware outputs. |
| `headless_runner.py` | Discrete simulation, arrivals, queue state, discharge, reward calls, training | Separate simulator mechanics, signal automaton, arrival process, observation, metrics, and training orchestration. Preserve a one-call environment adapter. |
| `rl_agent.py` | Reward, EDF mask, vector learner, Q-bank persistence, edge controller | Split objectives, legal shield, preference-conditioned MORL learner, policy interface, and edge export. Remove any “special” algorithm label that is not formally distinguished. |
| `reward.py` | Duplicate reward wrapper/scalarizer | Move objective definitions/scalarization to one module; keep a compatibility wrapper only while callers migrate. |
| `run_experiments.py` | Controllers, training, evaluation, stats, sensitivity, manifest | Split baselines, protocol, training, evaluation, analysis, and manifest writer. Make run configuration explicit and immutable. |
| `counterfactual_explainer.py` | Q-value diagnostics and physical counterfactuals | Keep value-table arithmetic separate from model-based counterfactual simulation; add uncertainty and clear scope labels. |
| `simulation.py` | Pygame app, visual tracker, session adapter, CLI | Keep this as visualization only. It must call the same environment/policy interfaces as headless execution and contain no independent traffic physics. |
| `plot_paper_figures.py` | Paper figures from CSV/JSON | Read only a selected immutable run directory and validate the run schema before plotting. |
| `reproduce.py` | Unified CLI | Dispatch named commands to package modules; print run ID and output path. |
| `tests/test_three_pillar_core.py` | Broad mixed test suite | Split unit, integration, simulation-validation, agent, and experiment-protocol tests; keep a small compatibility suite during migration. |
| `src/seepagerl/{config,environment,control}` | Additive Phase B2 schemas and typed boundaries; `environment/signal.py` owns timing transitions used by both root runtime execution modes | Continue as contract/runtime migration. `Observation` remains exact synthetic telemetry; automaton handles signal timing only, not detector uncertainty or EDF service fairness. |
| `docs/*.md`, `improvements/*.md` | Conflicting and stale descriptions/plans | Use the file policy in §8. Keep one canonical system architecture and one canonical agent work plan. Archive or label superseded docs. |
| `models/*` | Existing learned tables and metadata | Preserve as legacy exploratory checkpoints until provenance is verified. New checkpoints require a complete run manifest and schema version. |
| `experiments/*` | Existing CSV/JSON and time-series outputs | Preserve as legacy exploratory results. New runs go to unique `artifacts/runs/<run_id>/`; do not imply these old outputs are final. |

## 2. Target folder layout

Create this structure incrementally. `src/seepagerl/config/schema.py`, `environment/types.py`, and `control/interfaces.py` already exist as an additive scaffold; extend or revise them after interface review. Do not duplicate these files or perform a bulk move before compatibility imports, tests, and reproduction commands are in place.

```text
adaptive-traffic-signal/
├── pyproject.toml
├── readme.md
├── reproduce.py                       # compatibility CLI, delegates into package
├── src/
│   └── seepagerl/
│       ├── __init__.py
│       ├── config/
│       │   ├── schema.py              # validated config dataclasses and units
│       │   ├── defaults.py            # conservative defaults only
│       │   └── load.py                # TOML/YAML loading + validation
│       ├── environment/
│       │   ├── types.py               # Vehicle, event, movement, measurement types
│       │   ├── arrivals.py            # independent exogenous arrival schedules
│       │   ├── discharge.py           # simulator discharge process
│       │   ├── signal.py              # finite-state legal signal automaton
│       │   ├── simulator.py           # exact-time event/substep environment
│       │   ├── observation.py         # sensor-like observations and noise
│       │   └── metrics.py              # cohort, censoring, and outcome accounting
│       ├── model/
│       │   ├── seepage.py              # controller-side clearance predictor
│       │   ├── calibration.py          # parameter fitting and uncertainty
│       │   └── validation.py           # held-out fit and cross-model validation
│       ├── control/
│       │   ├── interfaces.py           # Policy, Observation, Action, Decision contracts
│       │   ├── features.py             # count/PCU, pairwise, continuous encoders
│       │   ├── objectives.py           # objective vector, constraints, scalarization
│       │   ├── shield.py               # legal-phase shield; wait rule is separate
│       │   ├── morl.py                 # explicitly specified MORL/GPI implementation
│       │   ├── tabular.py              # transparent tabular controller, if retained
│       │   ├── neural.py               # matched DQN/PPO baseline, if retained
│       │   └── baselines.py            # fixed, Webster, actuated, max-pressure
│       ├── analysis/
│       │   ├── counterfactual.py       # table/value explanations
│       │   ├── physical_what_if.py     # simulator-based scenario perturbations
│       │   ├── statistics.py           # paired/hierarchical inference
│       │   └── figures.py              # plot builders
│       ├── experiments/
│       │   ├── protocol.py             # train/validation/test split and seeds
│       │   ├── train.py                # training orchestration
│       │   ├── evaluate.py             # per-episode results
│       │   ├── manifest.py             # hashes, versions, configs, seed provenance
│       │   └── run.py                  # end-to-end immutable run directory
│       └── visualization/
│           └── pygame_app.py            # UI adapter only
├── configs/
│   ├── intersection/                   # geometry and conflict matrix
│   ├── scenarios/                      # demand and vehicle-mix profiles
│   └── experiments/                    # named budgets and seed partitions
├── data/
│   ├── README.md                       # source, license, schema, calibration split
│   ├── raw/                            # immutable source data, if licensing permits
│   └── processed/                      # derived calibration/validation samples
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── validation/
│   └── regression/
├── artifacts/
│   ├── exploratory/                    # copied and labeled legacy outputs
│   └── runs/<run_id>/                  # immutable configs, model, raw metrics, report
└── docs/
    ├── research_decisions.md            # unresolved decisions and decision log
    ├── system_architecture_and_components.md
    ├── research_implementation_guide.md
    ├── function_contracts_and_pseudocode.md
    ├── architecture_decision_records_adrs.md
    └── paper_manuscript.md
```

### Migration rules

- Add `src/seepagerl` and package import tests first. Keep root-level modules as thin import shims until all documented commands use package modules.
- Move one responsibility at a time. Avoid circular imports: `environment` must not import `control`; `control` may depend on shared observation/action types; `analysis` may read saved run artifacts but must not mutate a live environment.
- Keep optional dependencies (Pygame, SUMO/TraCI, plotting) out of core simulator/controller imports. Core headless simulation should not require the GUI.
- Put all unit-bearing configuration in validated config objects. Store the resolved config snapshot in each run directory. Reject unknown fields and invalid phase/action settings.
- A run directory is append-free after completion. Partial runs are marked `status=incomplete`; a later run gets a new ID.

## 3. Target RL architecture contract

### 3.1 Problem definition

Define the first paper as one isolated signalized intersection and a constrained semi-Markov decision process (SMDP). The system state includes traffic queues and detector estimates plus the finite-state signal automaton. The controller observes a potentially noisy/partial observation, chooses a feasible phase and a green extension/termination decision, and receives elapsed-time vector costs/outcomes. The signal automaton advances through green, yellow, and all-red using exact elapsed time. Every action and observation must have an explicit schema and units.

Do not use “the state is Markov” as an assumption for the bucketed encoder. The simulator's queue order, class-specific vehicle ages, fractional discharge credits, active startup lag, and arrivals mean aggregation loses information. Call this a partially observed/aggregated controller, quantify the loss against richer state baselines, and add only features justified by ablation.

### 3.2 Observation

**Current contract limitation:** `HeadlessEnvContractAdapter` currently derives queue counts, waits, clearance estimates, and feature tuples directly from simulator telemetry and sets `observation_confidence=1.0`. This is a perfect-information synthetic observation. It hides future schedules and internal discharge credits, but it is not a detector-noise model and must not be described as one. Before using it for detector-limited claims, add an explicit observation model and uncertainty calibration.

Initial canonical observation fields should be:

| Field | Meaning and unit | Source visible to policy? |
|---|---|---|
| `queue_count[movement,class]` | Estimated queued vehicles by class | Detector estimate |
| `queue_pcu[movement]` | Estimated PCU queue under cited conversion factors | Derived from detector estimate |
| `oldest_wait[movement]` and wait quantiles | Seconds; do not substitute one directional max for all fairness outcomes | Detector/trajectory estimate |
| `arrival_rate[movement,class]` | Vehicles/s over a named lookback window | Estimated from observed arrivals |
| `occupancy_or_spillback[movement]` | Detector occupancy/blocked storage fraction | Detector estimate |
| `turn_mix[movement]` | Estimated left/through/right proportions | Detector estimate |
| `signal_state` | Current movement phase, color, min/max-green eligibility, elapsed green, transition remaining | Signal controller |
| `clearance_estimate[movement]` | Distribution or quantiles, not only a point prediction | Predictor using observable inputs |
| `observation_confidence` | Error/coverage metadata per detector estimate | Sensor model |

Truth-only values such as true future arrivals, hidden classes, exact vehicle-level wait, or simulator discharge RNG must never enter policy features in a detector-limited experiment. The present perfect-information adapter may expose exact queue counts and directional maximum wait by design; label that access accurately and compare with noisy/partial observation before making deployment claims. Tests must prove that future schedules and internal discharge state remain hidden. Oracle policies may access truth only under names containing `oracle` and must not be presented as deployable baselines.

### 3.3 Action and signal automaton

- Define a geometry-specific set of legal phases from a movement conflict matrix. Do not assume every directional approach maps one-to-one to a safe phase without proving that for the selected geometry.
- Policy action is `(phase_id, extension_or_termination)` or an equivalent typed object. The allowed green decision must respect configured min/max green. Yellow and all-red transitions are executed only by the signal automaton.
- Use a single `SignalAutomaton.transition(state, requested_action, elapsed_dt)` implementation for training, evaluation, edge export, and UI. Return executed action, transition event, and reason if the request was held/overridden.
- Report whether early gap-out observes an empty queue, a predicted gap, or a detector call. Specify minimum green and startup lost time interaction so that gap-out does not bypass a vehicle's startup phase.
- Time step and units must be explicit. If the traffic model advances at 0.1 or 1.0 seconds, all arrival, wait, discharge-credit, and action duration math must use that same clock. Avoid rounding arbitrary action durations up/down differently in different modules.

### 3.4 Independent safety and fairness layers

Implement two separate decisions:

1. **Legal phase shield (`control/shield.py`)**: masks only actions invalid under the conflict matrix and signal automaton (yellow/all-red, min/max green, valid transition). It must never claim a 60 s wait guarantee. Enumerate all automaton states/actions and prove no conflicting greens and no skipped clearance.
2. **Service/fairness scheduler**: either an explicitly heuristic EDF override or a constrained optimization component. It must not be hidden inside the legality mask. If kept heuristic, log proposed vs. executed action, intervention reason, occupied approaches masked, empty-approach masks, infeasible cases, and actual wait consequences. If a hard wait bound is claimed, document assumptions, prove feasibility under them, and report violations under assumption failures.

The existing `_compute_edf_mask_list` should initially be moved behind a compatibility adapter and treated as an experimental fairness heuristic. In the first implementation task, correct interface/state consistency and instrumentation; only redesign its scheduling rule after a clear deadline semantics and target objective have been approved in `docs/research_decisions.md`.

### 3.5 Objective vector and preference adaptation

Define raw outcomes separately from scalar rewards. Candidate vector for initial experiments:

1. (J_1): total vehicle-seconds of delay (or person-delay if occupancy data is available), summed at every simulation substep.
2. (J_2): tail waiting, predeclared as per-vehicle CVaR at a chosen quantile or a max-wait violation cost with threshold and probability target. Do not use “fairness” without a measurable definition.
3. (J_3): priority-class delay/service outcome only if an actual priority class and operational rule are represented. Otherwise remove “freight” as a generic proxy and use vehicle-class delay only as a disaggregated metric rather than a preference objective.

Keep raw costs in seconds/counts/vehicles, and define a minimization convention. If converting to rewards for RL, document scaling and ensure preference weights are applied to comparable, predeclared units. Remove positive reward baselines unless a derivation shows they preserve rankings for the variable-duration and terminal semantics in use. Never use a constant baseline as evidence of fairness.

The first multi-objective implementation must be described as one of these (choose and record one):

- **Preference-conditioned policy:** policy receives weights and learns/actions conditioned on them. Assess interpolation between sampled weights and distribution of training over weights.
- **Coverage set + standard GPI:** learn a set of policies and their vector action values; for preference vector `w`, select `argmax_a max_pi w·Q^pi(s,a)`. Document policy evaluation, coverage construction, approximation error, and why the result is empirical when Q estimates are approximate.

Do not keep separate per-profile vector Q tables and call them a new “C-GPI” method without formal definition. Verify that each stored Q vector actually estimates the vector return for its corresponding policy and transition semantics. Compare with a dense preference grid, specialists, and standard scalar RL.

### 3.6 State encoders to compare

- **E0 simple benchmark:** queue counts, PCU, current phase, elapsed phase time, and waits.
- **E1 current factorized encoder:** retain approach/pairwise decomposition in a clearly named module. Version its schema. Show exact current tuple construction and dimensions in docs.
- **E2 continuous controller:** normalized class counts, waits, pressure, clearance distribution and signal state; use a small DQN/PPO baseline or linear approximator.
- **E3 oracle diagnostic only:** true simulator state. It is an upper bound for representation loss, not a fair practical controller.

Run identical seeds, action sets, shield, training budgets, and tuning access. Report performance, unseen-state rates, and memory/latency. The E1 encoder is retained as the paper's method only if it provides a repeatable benefit or an explicitly valuable compactness/edge deployment result.

### 3.7 Seepage predictor and model uncertainty

- Rename the current `compute_seepage_clear_time` to distinguish predictor from simulator implementation (for example `predict_clearance_distribution`). Keep a deterministic point prediction only as a baseline.
- Simulator truth should represent arrivals, lateral filtering and discharge as explicit events/processes with calibrated parameters and stochastic variation. The predictor consumes observation fields and outputs a distribution/interval; it does not call hidden simulator state.
- Store source, units, estimated values, confidence intervals, and fitting split for every parameter. No hard-coded calibrated-looking constants without provenance.
- Evaluate predictor error by class mix, wait/red duration, density, and parameter perturbation. Report calibration curves and prediction interval coverage.
- Keep conversion factors like PCU distinct from physical discharge rates. Every parameter should carry units in its name or config schema.

## 4. Change plan by phase, exact files, and research impact

Tasks are ordered. An agent may take a task only after its listed prerequisites are complete or explicitly marked blocked. Agents should commit/document task boundaries separately in normal team workflows, but must not overwrite the user's existing modifications.

### Phase A — Freeze and reconcile current evidence (no controller changes)

**Working-tree status:** An A1 claim ledger exists at `artifacts/exploratory/README.md`, an A2 implementation map exists at `docs/current_implementation_map.md`, and this review added `artifacts/exploratory/worktree_snapshot.json` with full hashes for tracked and non-ignored untracked files at snapshot time. Treat these as existing work to review, not files to recreate. The full snapshot records the current tree after the benchmark; it cannot retroactively prove the exact dirty tree used to generate the historical outputs. A1 remains open until each run's exact resolved configuration, complete seeds, checkpoint, and source-at-run provenance are linked or the corresponding claims are labeled unverified. The A2 map now identifies the perfect-information observation interface and corrects the jitter attribute name; its remaining runtime facts still need review before that gate is closed.

**A1. Evidence snapshot and claim ledger**

- **Read/write:** `experiments/run_manifest.json`, all `experiments/*`, `models/*`, `readme.md`, `docs/paper_manuscript.md`; review existing `artifacts/exploratory/README.md`, `artifacts/exploratory/worktree_snapshot.json`, and `docs/research_decisions.md`. Refresh the full snapshot only when the working tree changes materially; keep a dated copy for each research run rather than overwrite a run's manifest.
- **Change:** Record current hashes and label all present data/models exploratory. Build a table for every headline number with exact source CSV, grouping/aggregation, seed list, scenario, model artifact, config, code revision, and analysis function. If a field cannot be traced, label “unverified,” do not infer provenance.
- **Do not:** edit numeric outputs or regenerate them to force agreement with README.
- **Research impact:** prevents result cherry-picking and separates implementation state from published claims.
- **Acceptance:** each current claimed result has a traceable source or is explicitly withdrawn; run-time manifests record full file hashes, HEAD and dirty status as applicable, resolved config, dependency versions, complete seed lists, checkpoint hashes, raw-output paths, and the exact included paths; current-tree snapshot is clearly distinguished from historical run provenance; existing model/experiment files remain preserved and are never edited to match prose.

**A2. Current behavior and interface map**

- **Read:** `config.py`, `rl_state.py`, `rl_agent.py`, `reward.py`, `headless_runner.py`, `run_experiments.py`, `counterfactual_explainer.py`, `simulation.py`, `reproduce.py`, `tests/test_three_pillar_core.py`.
- **Write/review:** maintain the existing `docs/current_implementation_map.md` with module-level data flow, state/action/reward schemas, actual training and evaluation call paths, and known mismatches against docs.
- **Change:** document current pairwise and per-approach factorization accurately; identify who computes masks, who records executed actions, and whether experience stores proposed or executed action; map RNG streams and all state variables hidden from the policy.
- **Research impact:** establishes a reproducible baseline design before changing scientific assumptions.
- **Acceptance:** a new agent can trace one decision from observation through current policy/mask/execution, reward, update, and saved metric without relying on stale docs; the map distinguishes the current heuristic mask and perfect-information simulation observation from the future legal shield and detector model.

### Phase B — Freeze scientific decisions and define interfaces

**B1. Decide scope and outcome semantics**

- **Write:** `docs/research_decisions.md` with date, decision, options, rationale, evidence, owner/agent, and status.
- **Required decisions:** target geometry; incoming approach vs. movement action; turns/pedestrians included or excluded; vehicle/person delay; priority class; tail fairness definition; episode horizon/censoring; calibration data availability; target venue claim scope.
- **Research impact:** removes ambiguous domain words and keeps the paper's claims aligned with measurable environment behavior.
- **Acceptance:** every reward/objective/profile has an explicit metric and the first paper's inclusions/exclusions are frozen before algorithm redesign.

**B2. Add package contracts before moving modules — scaffold exists; review/harden before closing**

- **Existing:** `src/seepagerl/control/interfaces.py`, `src/seepagerl/environment/types.py`, `src/seepagerl/config/schema.py`, package `__init__.py` files, `pyproject.toml` package configuration, and `tests/test_package_contracts.py` are present. Do not recreate them. Review their behavior and keep additive adapters until runtime migration.
- **Types:** Existing types include `Observation`, `SignalState`, `RequestedAction`, `ExecutedAction`, `DecisionRecord`, `StepResult`, and `EpisodeOutcomeSummary`. Revise the names/docs as needed to state that current `Observation` fields are perfect simulator-derived measurements; add explicit detector estimates separately when that model exists.
- **Compatibility:** root imports/CLI continue through thin adapters; do not move the GUI in this task.
- **Research impact:** prevents hidden state leakage and ensures all baselines receive the same information and actuator semantics.
- **Acceptance:** schema validation and adapters pass targeted tests; invalid actions fail before environment mutation; requested vs. executed action and override reason are unambiguous; exact simulator observations are not misrepresented as detector estimates. This remains a contract layer, not a legal shield or runtime package migration.

### Phase C — Simulator and calibrated traffic model

**C1. Exact-time simulator extraction**

- **Create:** `src/seepagerl/environment/{arrivals.py,discharge.py,signal.py,simulator.py,observation.py,metrics.py}`.
- **Migrate from:** `HeadlessTrafficEnv`, `QueuedVehicle`, `EpisodeMetrics` in `headless_runner.py`.
- **Change:** separate arrival schedule RNG, simulator dynamics RNG, observation/noise RNG, and agent RNG. Advance exact time; arrival times remain aligned across controllers even when action durations differ. Age each vehicle by actual interval. Make end-of-horizon/censoring rules explicit and metrics idempotent.
- **Important invariant:** vehicle identities reconcile as `initial + arrived = departed + queued + explicitly removed`; class-specific conservation also holds. No flow can be counted in both seepage stage and platoon stage.
- **Research impact:** removes duration-dependent input/metric bias and creates a valid experimental environment for causal policy comparison.
- **Acceptance:** deterministic replay from saved event stream; no controller-dependent arrival sequence; conservation holds each transition; all metrics are non-mutating and censoring is documented; episode length is exactly the configured horizon.

**C2. Signal automaton and legal shield — timing automaton implemented/integrated; shield and parity gate pending**

- **Implemented:** `src/seepagerl/environment/signal.py` owns green/yellow/all-red transitions and configured green budgets; `HeadlessTrafficEnv.step` and the live `begin_macro_action`/`tick_one_second` path both call it. Legacy timer/color fields are synchronized compatibility views. Focused automaton and full existing tests pass.
- **Next:** add `src/seepagerl/control/shield.py`; source conflict groups from configuration; move phase legality out of the EDF service heuristic. Check whether renderer has any independent signal transitions and remove duplication only after caller review.
- **Change:** the finite-state automaton owns signal timing; the independent shield checks legal requests only. EDF/fairness pressure stays a separate service scheduler.
- **Research impact:** disentangles traffic safety/legality from learned reward and starvation heuristics; enables a genuine invariant claim for the finite automaton.
- **Verified so far:** one deterministic differential fixture confirms macro-step and live-tick trace parity for an identical action, seed, and queue. **Remaining acceptance:** exhaustive state/action checks prove no simultaneous conflicting greens, no omitted clearance, and no min/max green violation; expand parity coverage across timing modes, repeated same-phase extensions, gap-out, horizon truncation, and zero-duration intergreen.

**C3. Model calibration and independent validation**

- **Create:** `src/seepagerl/model/{seepage.py,calibration.py,validation.py}`, `data/README.md`, and config files under `configs/scenarios/`.
- **Migrate from:** `compute_seepage_clear_time` in `rl_state.py`, discharge credit logic in `headless_runner.py`, constants and PCUs in `config.py`.
- **Change:** separate simulator discharge law from decision-side clearance predictor; define model parameters/distributions with units and provenance; add calibration/held-out split and parameter uncertainty. Keep old formulas behind a named `legacy_parametric` model for comparison.
- **Research impact:** determines whether “seepage-aware” is a real validated method contribution or only a synthetic hypothesis.
- **Acceptance:** held-out outcomes meet predeclared fit tolerances; predictor interval coverage is reported; a cross-model scenario is configured in SUMO sublane mode or another independent reference; all limitations/data licenses documented. If this gate cannot be met, rename the contribution synthetic and remove calibrated/physical claims.

### Phase D — Controller and safety/fairness redesign

**D1. Observation construction and feature ablation**

- **Create:** `src/seepagerl/control/features.py` and a feature schema/version.
- **Migrate from:** `build_seepage_rl_state`, `encode_leg_state`, `encode_pair_states_for_leg` in `rl_state.py`; feature vector in `NumpyDQNBaseline.encode_features`.
- **Change:** compute policy inputs exclusively from `Observation`; retain E0/E1/E2 encoders from §3.6. Add tests that mutate hidden queues/arrival schedules while holding the observation fixed and confirm the policy cannot distinguish them.
- **Research impact:** quantifies whether compact phase-competition features improve on a straightforward baseline and addresses partial observability honestly.
- **Acceptance:** explicit schema docs, coverage/aliasing diagnostics, no truth leakage, per-encoder ablation outputs.

**D2. Objective vector and SMDP target**

- **Create:** `src/seepagerl/control/objectives.py`.
- **Migrate from:** `compute_smdp_vector_reward` in `rl_agent.py` and `reward.py`, plus elapsed time logic in `HeadlessTrafficEnv.step` and learner updates.
- **Change:** compute objective increments from substep outcomes. Specify cost/reward sign, units, weights, duration integration, discount, terminal and residual handling. Remove arbitrary “fairness”/positive anchors or mathematically justify their invariance under variable duration. Keep physical metrics separate from scalar training utility.
- **Research impact:** ensures learned trade-offs correspond to stated travel-time/fairness/priority goals rather than reward-scale artifacts.
- **Acceptance:** hand-calculated one/two-transition SMDP examples agree with implementation; changing action duration without traffic benefit cannot gain reward merely by the baseline; each reward head maps to raw reported metrics.

**D3. Standard MORL/GPI implementation decision**

- **Create:** `src/seepagerl/control/morl.py`, retain `tabular.py` or `neural.py` as selected baselines.
- **Migrate from:** `DecomposedVectorQLearner` and `EdgeLookupController` in `rl_agent.py`; scalar models in `run_experiments.py`.
- **Change:** choose preference-conditioned policy or standard coverage-set/GPI per §3.5. Document what each Q vector estimates and how it is updated. Ensure action-value selection and bootstrap both use the same feasible-action mask and executed action semantics. Track state-action visits, reward vector, weight vector, policy source, and approximation uncertainty. Do not describe the current profile collection as a new C-GPI algorithm without proof.
- **Research impact:** makes the central RL contribution comparable to prior MORL/GPI and exposes if runtime profile switching actually preserves a useful Pareto set.
- **Acceptance:** synthetic finite MDP test validates vector return and preference selection exactly; dense weight-grid results compare GPI/conditioned policy with specialists; no performance or optimality guarantee is claimed beyond verified assumptions.

**D4. Fairness scheduler and wait rule**

- **Migrate from:** `_compute_edf_mask_list`, `compute_starvation_mask`, `is_starvation_mask_active` and edge-controller masking in `rl_agent.py`.
- **Change:** preserve current EDF behavior initially as `HeuristicEDFScheduler` with a compatibility wrapper. Log its decisions and infeasible fallbacks. Add alternative baseline (max-wait-first or constrained policy) only after B1 selects a formal objective. Handle maximum wait as a constraint or outcome, not as “safe action mask.”
- **Research impact:** isolates the effect of fairness scheduling from representation/RL and prevents false hard-bound claims.
- **Acceptance:** for all evaluation runs log mask/override rates, actual wait exceedance, max/CVaR wait, and cases where no policy action satisfies the target. Do not call it a guarantee unless formal conditions are proved and observed.

### Phase E — Baselines, training, and experiment protocol

**E1. Baseline policies**

- **Create:** `src/seepagerl/control/baselines.py` with fixed-time, Webster, actuated gap-out, max-pressure, scalar Q, neural baseline, and faithful FRAP/MORL comparison where applicable.
- **Migrate from:** `BaselineFixedTimerController`, `BaselineWebsterController`, `BaselineQueueActuatedController`, `ScalarQLearnerBaseline`, `NumpyDQNBaseline` in `run_experiments.py`.
- **Change:** all controllers receive the same `Observation`, propose actions against the same interface, pass through identical legal shield, and use identical simulator arrival schedules. State each baseline's tuning budget and sensor access.
- **Research impact:** establishes whether RL adds value beyond established traffic engineering/control methods, rather than only weak baselines.
- **Acceptance:** trace-level parity confirms same legal action/timing execution; each baseline has documented configs and a smoke run; hyperparameters are selected only on validation scenarios.

**E2. Independent train/validation/test protocol**

- **Create:** `src/seepagerl/experiments/{protocol.py,train.py,evaluate.py,manifest.py,run.py}` and schemas in `configs/experiments/`.
- **Migrate from:** all training and evaluation orchestration and statistical functions in `run_experiments.py`.
- **Change:** separate independent training runs from environment evaluation seeds. Pair controller comparisons on time-indexed exogenous arrivals, but give each controller independent exploration streams. Hold out demand mixes, shift timing, parameter ranges, and simulator configuration. Determine replicate count by a pilot and precision/power target. Save raw per-episode and per-decision logs.
- **Research impact:** supports statistical inference over learning variability, not only traffic seed variability, and avoids overfitting the fixed four scenarios.
- **Acceptance:** a clean run writes a new unique directory and complete manifest (source hash, model/config hashes, dependency versions, command, all seeds, train budgets, scenario, checkpoint, timestamp); stats are recomputed from raw records; repeated fixed-seed run is reproducible within declared tolerances.

**E3. Outcome definitions and statistics**

- **Migrate from:** `EpisodeMetrics`, `compute_statistical_summary`, `_bootstrap_ci_mean_diff`, `_holm_bonferroni`.
- **Change:** report completed trip/queue delay and right-censored residual population separately; mean and tail delays, throughput, queue growth/spillback, class outcomes, maximum/CVaR waiting, legal shield interventions, infeasible fairness cases, and compute cost. Under overload, focus on throughput and queue trend as delay may be unbounded/censored. Use paired seed differences; bootstrap at training-run/policy cluster level where relevant; adjust multiplicity over prespecified comparisons.
- **Research impact:** results distinguish efficiency, equity, stability, and implementation cost and cannot hide poor tail outcomes in a mean.
- **Acceptance:** analysis unit is explicit; test data are not used to select models; each plotted estimate includes a confidence interval and exact N/training replicate count.

### Phase F — Explanations, edge deployment, UI

**F1. Counterfactual and attribution boundaries**

- **Migrate from:** `counterfactual_explainer.py`, including `CounterfactualIntrospector` and its report.
- **Change:** split (i) arithmetic explanation of stored action values, (ii) preference-space boundary geometry, and (iii) simulator-based physical what-if. Add model/Q uncertainty, unseen-state flag, shield override explanation, and no-feasible-action explanation. A physical what-if reruns a declared model and perturbation; label results conditional on that model.
- **Research impact:** keeps interpretability useful while avoiding causal or physical claims from table arithmetic alone.
- **Acceptance:** algebraic identities tested against direct recomputation; perturbation sensitivity and ranking stability reported; all UI text distinguishes estimate, observation, and model-dependent what-if.

**F2. Edge artifact and GUI**

- **Migrate from:** `EdgeLookupController`, model persistence/export in `rl_agent.py`, and `SimSession`/`SimulationApp` in `simulation.py`.
- **Change:** version edge schema and embed policy/checkpoint hash, encoder schema, action semantics, objective profile and shield version. Simulator and GUI use the same policy/executor interface. UI is display/input only; no duplicated physics or policy decision logic. Expose controller proposal and shield execution separately.
- **Research impact:** demonstrates reproducible compact inference if edge execution is a claimed contribution, without conflating UI correctness with traffic validity.
- **Acceptance:** exported/imported policy produces identical decisions for a fixture set; invalid schema fails closed to a legal documented baseline; GUI/headless decision parity is verified from identical observations.

### Phase G — Documentation, paper, and public artifacts

**G1. Make docs canonical**

- **Rewrite after Phases B–E:** `docs/system_architecture_and_components.md`, `docs/function_contracts_and_pseudocode.md`, `docs/architecture_decision_records_adrs.md`, `docs/research_implementation_guide.md`, `docs/product_requirements_document_prd.md`, `improvements/research_strategy.md`, `improvements/project_audit_and_roadmap.md`, `improvements/implementation_and_frontend_plan.md`.
- **Rule:** `docs/system_architecture_and_components.md` describes implemented code; `docs/research_decisions.md` records unresolved/accepted choices; this plan describes tasks. Old plans should have a clear “superseded” banner and link, or be removed only after no active references remain.
- **Research impact:** prevents agents and authors from treating aspirations as completed results.
- **Acceptance:** every listed file path exists or is explicitly planned; every parameter/action/state definition agrees with source; no duplicated incompatible constants.

**G2. Paper/results only after complete run**

- **Update:** `readme.md`, `docs/paper_manuscript.md`, `plot_paper_figures.py`, and badges only after final frozen run directories exist.
- **Change:** generate tables/figures by `run_id`, never manually type derived values. Include literature novelty table, model validation, full baseline protocol, uncertainty, limitations, and exact number of independent training runs. Remove patent-confidential text or public IP claims only after the project owner decides publication status; do not expose confidential material in public docs by accident.
- **Research impact:** makes the paper a report of completed evidence instead of a promise list.
- **Acceptance:** one clean command reproduces paper tables/figures; CI checks manifest and figure inputs; all paper numeric claims map to raw artifacts.

## 5. Suggested future agent task packages

These packages can be assigned independently only after dependencies. They are designed to keep code edits reviewable and reduce conflicting simultaneous changes.

| Package | Work owner scope | Must wait for | Must not change |
|---|---|---|---|
| `A_EVIDENCE` | Review existing A1–A2 ledger/map; complete hashes and correct factual gaps | None | Controller algorithms, metrics CSVs |
| `B_SPEC` | Resolve B1 decisions; review/harden existing B2 schemas and adapters | A2 review | Traffic model, published numbers |
| `C_SIM` | C1 exact simulator and metrics | B1–B2 | RL algorithm, old result files |
| `C_SIGNAL` | C2 signal automaton and legal shield | B1–B2 | Fairness claims/reward algorithm |
| `C_CALIBRATION` | C3 parameter provenance/calibration harness | B1 and data availability | Tune on test set; fabricate source data |
| `D_RL` | D1–D4 encoders, objective, MORL, fairness scheduler | B2, C1/C2 interfaces | Simulator hidden-state access, final claim edits |
| `E_EXPERIMENTS` | E1–E3 baselines and protocol | C1/C2 and D interface freeze | Tune on test split; overwrite exploratory artifacts |
| `F_XAI_UI` | F1–F2 diagnostics and GUI adapter | B2/D interface freeze | Simulator/controller logic in GUI |
| `G_DOCS` | G1–G2 docs/manuscript/artifacts | Relevant implementation and final run complete | Invent or interpolate results |

Each package deliverable must include: changed files, interface changes, tests added/run, test output, known gaps, exact commit/source state, and whether any scientific claim changed.

## 6. Test and validation matrix agents must implement

Tests are listed here as required future work; this document itself does not run them.

| Layer | Required evidence |
|---|---|
| Config/schema | Reject negative rates, invalid probabilities, malformed phase conflicts, unsupported model schema, overlapping train/validation/test seeds |
| Signal automaton | Exhaustive legal transition table; min/max green, yellow/all-red and conflicting-phase invariants |
| Event simulator | Exact time, arrival parity across controllers, deterministic replay, per-class conservation, queue aging, no duplicate discharge, exact horizon and censoring |
| Calibration | Train/validation/test separation; unit-aware parameter bounds; held-out prediction errors and interval coverage |
| Observation boundary | No hidden truth leakage; detector noise reproducible and independent of policy exploration |
| Reward/objectives | Hand-computed interval rewards; duration/terminal semantics; raw metrics reconcile with vector sums |
| SMDP learner | Small exactly-solvable MDP/SMDP fixture; correct elapsed discount; terminal bootstrap off; vector estimates and preference selection consistent |
| Shield/scheduler | Legal shield invariants separate from EDF; proposed/executed action accounting; infeasible fallback metrics; no false hard guarantee |
| Baselines | Same observation/action/shield access; deterministic trace fixtures; validated timing for Webster/max-pressure/actuated |
| Experiment protocol | Full manifest, seed separation, immutable output, paired run alignment, independent training variation, reproducible analysis |
| Counterfactual | Value arithmetic identity; model-based what-if labeled conditional; error/uncertainty stability |
| GUI/edge | Same observation-to-decision fixture; valid export schema; fallback legality; UI cannot advance a second simulator or alter metrics |

## 7. Definition of done for the research rebuild

The project is ready to return to paper writing only when all are true:

- **The environment is specified and validated.** Geometry, conflict phases, vehicle classes, arrivals, discharge, detectors, warm-up, and censoring are explicit. Parameters have provenance. Independent validation evidence or a deliberately narrow synthetic scope is reported.
- **The controller is mathematically described.** State/observation, action, duration, vector outcome, discount/terminal rule, preference mechanism, and approximation assumptions match implementation.
- **The safety language is honest.** Legal phase constraints are enforced by a separately tested signal automaton. Any wait rule is described as empirical/heuristic unless formally guaranteed under stated assumptions.
- **The contribution is differentiated by literature.** Related methods and prior seepage/heterogeneous-flow evidence are compared. Novelty is a result of the comparison, not the method name.
- **The evidence is reproducible.** Independent training seeds, held-out scenario seeds, complete raw outputs, manifests, paired inference, and immutable figures exist. Model selection is not based on test data.
- **The outcome claim is meaningful.** M4 or successor is compared with max-pressure and fair strong baselines. It reports delay, throughput, tail waits, class externalities, violations, spillback/overload, and uncertainty.
- **Docs reflect code and evidence.** There is one authoritative current architecture and plan; no stale “completed” assertion points to absent or unverified work.

If a requirement cannot be met, narrow the research claim rather than relabeling an unvalidated model as real-world or safe.

## 8. Selected Research Decisions and Reopen Conditions

The delegated defaults are recorded in `docs/research_decisions.md` §2. Do not reopen them for convenience; update that decision log first if evidence or project goals change.

1. Paper 1 is a synthetic parametric benchmark. SUMO comparison is optional and does not count as field calibration.
2. Scope is one isolated four-arm intersection, single incoming approach phases, no pedestrians; turn intent is logged but not modeled as a path.
3. Primary delay is vehicle delay in seconds per vehicle; residual/censored vehicles are reported separately.
4. The current EDF rule is a heuristic scheduler, separate from legal signal timing. It is not a hard wait guarantee.
5. Rename `emergency_corridor` to `heavy_freight_priority` for new schemas; support old checkpoint reads explicitly and retrain before using new claims.
6. Migrate the package in phases. Use a longest-queue/queue-pressure proxy on the current sink-only intersection; call a baseline `MAX_PRESSURE` only after downstream queues and turn ratios exist.
7. Keep public technical project notes factual; make no patent/legal or novelty claims from them.

The algorithmic contribution remains a falsifiable research hypothesis, not a settled owner decision: compare the calibrated/parametric heterogeneity features, preference adaptation, and scheduler with strong baselines and ablations before selecting the paper's claim.

## 9. First execution order

1. `A_EVIDENCE`: current full-hash snapshot is present; complete historical run provenance or mark untraceable claims unverified.
2. `B_SPEC`: scope choices are recorded; finish review of typed interface action semantics and observation labels.
3. `C_SIGNAL`: timing automaton is integrated; basic macro/live trace parity is covered. Next add exhaustive transition/invariant checks, expand parity cases, and implement the independent legal-action shield.
4. `C_SIM`: preserve the current 1-second simulator; fix any discovered accounting defects and then move exact-time mechanics behind the package interface.
5. `C_CALIBRATION`: record SUMO unavailability as a current blocker; provide an optional, version-pinned integration design and do not claim cross-simulator validation until run.
6. `D_RL`: implement objective/encoder/profile migration and the longest-queue baseline; defer network Max-Pressure until downstream queues exist.
7. `E_EXPERIMENTS`: create immutable run manifests and run held-out experiments only after code/model interfaces freeze.
8. `F_XAI_UI`, then `G_DOCS`: connect the UI to stable interfaces and rewrite publication claims from completed evidence.

