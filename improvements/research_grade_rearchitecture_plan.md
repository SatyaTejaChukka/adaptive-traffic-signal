# Research-Grade Rearchitecture and Rectification Plan

**Status:** Research audit updated against the v5.0.0 working tree on 2026-12-17; scientific validation and the C–G rearchitecture phases are not complete.  
**Scope:** The complete SeepageRL repository, including the simulator, learned controllers, safety logic, evaluation artifacts, paper, and public claims.  
**Decision:** Pause publication claims and result regeneration until the model specification, simulator validity, and experimental protocol pass the gates below.

**Agent implementation instructions:** Use [agent_execution_work_plan.md](agent_execution_work_plan.md) as the canonical task order, file-by-file change list, package layout, interface contract, and acceptance checklist. This document explains the research rationale and scientific gates; it is not a second implementation checklist.

## 1. Research question and claim boundary

The repository's motivating problem is credible: fixed lane-based traffic assumptions can miss mixed vehicle behavior, including two-wheeler filtering and heterogeneous discharge, and signal controllers must trade efficiency against equitable waiting and priority service. The current repository does not yet demonstrate that its chosen seepage equations describe real intersections, that its waiting-time mask is a safety guarantee, or that its combination is novel. Existing research already includes phase-invariant FRAP representations, MORL/GPI applied to traffic control, action-masked safe signal control, constrained fairness control, and microscopic models for non-lane-based heterogeneous traffic. Combining those topics may yield a useful system, but the combination alone is not evidence of a novel algorithm.

The defensible candidate question is narrower:

> Can a calibrated, uncertainty-aware heterogeneous discharge model improve preference-conditioned signal control at a single mixed-traffic intersection, while a separately specified controller shield enforces legal phase transitions and a measurable waiting-time constraint, across held-out demand and simulator conditions?

Treat this as a hypothesis to test, not a novelty claim. A systematic literature review and an explicit comparison matrix must establish what is already known before claiming novelty. A possible contribution, if supported by evidence, is the *calibration and robust-control evaluation of seepage-aware, preference-conditioned control under heterogeneous traffic*, with interpretable model-based diagnostics. Do not claim FRAP, GPI, action masking, or counterfactual explanations as inventions of this project.

### Claim language to retire until proven

- “Exact safety,” “guarantees Wmax,” “100% fidelity,” and “exact physical tipping point.” The action mask is an approximate rule based on estimated clearance and service times; its deadlock fallback deliberately relaxes its constraint. State clearly whether claims are algebraic properties of the learned table, empirical observations, or formal guarantees.
- “Physics-informed” and “physical seepage” for equations with hand-selected parameters and no calibration evidence. Until validated, call this a *parametric discharge model* or *seepage-inspired model*.
- “FRAP” as the method name for the current custom encoder. FRAP is prior work; characterize the encoder as FRAP-inspired only where its representation and phase-competition properties match the paper.
- “Zero-retraining” as a performance guarantee. It means no additional optimization at profile-switch time; performance over unseen preferences still needs a Pareto/coverage evaluation.
- Any percent improvement or significance statement based on the checked-in CSVs until regenerated from a frozen, verified protocol.

## 2. Audit findings from the current repository

These findings describe the current working tree, not an assumed pristine commit. The active tree has extensive edits beyond its HEAD commit, including v5.0.0 source/docs/results and a new additive `src/seepagerl/` contract scaffold. Preserve those edits. `artifacts/exploratory/README.md` is an existing selected-file provenance ledger, and `docs/current_implementation_map.md` / `docs/research_decisions.md` already exist. Review and complete those Gate 0 artifacts instead of recreating them. The observation adapter is currently simulator-derived and perfect-information (`observation_confidence=1.0`); it is not yet a detector-noise model.

### Critical scientific blockers

1. **Results remain exploratory despite recent reconciliation.** The current `readme.md` headline M4 mean delays match the checked-in `benchmark_results.csv` when grouped over 30 test seeds (S1–S5: 18.492, 25.644, 28.182, 22.092, and 234.579 s); an earlier README/statistics mismatch has been corrected in the v5.0.0 working tree. The 60 s `W_target` being exceeded in some runs is not a data contradiction; it is evidence that the EDF rule is a heuristic target, not a hard guarantee. The run manifest names HEAD `1b724510…`, but HEAD does not include the extensive dirty working-tree changes. Its seed entries contain only first/last values, and it does not hash the full source, model, resolved configuration, and raw outputs. `artifacts/exploratory/README.md` records selected hashes and producer functions; `artifacts/exploratory/worktree_snapshot.json` now records a complete current-tree hash/status snapshot. That snapshot was collected after the benchmark and therefore cannot establish the exact dirty tree used to create the historical outputs. The run is not yet independently reproducible from its run manifest alone.
2. **The traffic model is not empirically grounded.** `config.py` sets burst flow, saturation flow, seepage fraction, blockage multiplier, PCUs, startup lag, class shares, and arrival probabilities as constants. `rl_state.py` uses a closed-form three-stage clearance estimator, while `headless_runner.py` separately simulates credit-based discharge. No calibration dataset, parameter estimation procedure, confidence interval, or independent validation is documented. A matching formula and simulator implementation do not independently validate either one.
3. **The state is an abstraction, not shown to be Markov.** The controller consumes bucketed approach and pairwise features while the simulator has queue order, vehicle-level age/cohort, turn intent, fractional discharge credits, residual startup lag, and stochastic schedules. The value function can therefore alias states with different future outcomes. Report it as an approximate-state controller and test the cost of abstraction against continuous/global-state baselines.
4. **The current reward heads and profile semantics need operational definitions.** “Commuter,” “fairness,” “freight,” and “emergency” are not all distinct measurable outcomes in the simulator. There are no pedestrians, actual emergency vehicles, emissions, route travel times, or movement-level conflict measurements in the environment. A freight-priority weight vector is not an emergency corridor model. Every head needs an observable definition, units, stakeholder rationale, and a reportable outcome.
5. **The starvation rule is not a hard bound.** `rl_agent.py::_compute_edf_mask_list` estimates downstream waiting against a threshold and includes a fallback that permits an action when no candidate is feasible. Its estimate depends on approximate clearance and green durations. The README correctly shows observed Wmax above 60 s in several scenarios. Model this as a heuristic intervention unless a formally verified shield and stated assumptions establish a bound.
6. **The manuscript overstates counterfactual scope.** Attribution sums and simplex distance can be exact with respect to stored Q-values and a specified utility function. The resulting action contrast is not automatically causal, robust to estimation error, or a guaranteed vehicle-count threshold in the real system. Explain these limits and provide uncertainty/sensitivity analysis.

### Engineering and documentation blockers

- The project contains multiple overlapping roadmaps with incompatible status labels. `improvements/project_audit_and_roadmap.md` calls work both resolved and pending; research strategy says evaluation is complete; PRD/ADR/implementation plan contain older constants, state definitions, and feature descriptions. Make one plan authoritative after this audit and mark the others historical or update them in a coordinated documentation pass.
- `docs/architecture_decision_records_adrs.md` claims 360 per-leg keys and 4 profiles, but the active code also has pairwise state features/banks. Paper/README descriptions do not consistently explain this actual factorization. Specify and diagram the implemented model before naming it.
- The tests currently present cover many more than the stale audit's “5 tests,” but the count and badge still need reconciliation. Tests are not evidence that a physical traffic model is valid or that experiment results are reproducible.
- The experiment bundle has a partial run manifest and a selected-file claim ledger, but no complete immutable run manifest tying dirty-tree source hashes, model hash, fully resolved parameters, complete seed lists, raw per-episode outputs, and statistics together. Current aggregate tables should be treated as exploratory.
- An additive `src/seepagerl/` package scaffold, `tests/test_package_contracts.py`, a `SignalAutomaton`, `docs/current_implementation_map.md`, `docs/research_decisions.md`, and an exploratory artifact ledger are present. The automaton now owns signal transitions in both legacy execution paths, while the root runtime still owns traffic physics and compatibility fields mirror automaton state. The separate legal-action shield, noisy detector model, package-native simulator, and independent traffic-model validation remain unimplemented. The current `Observation` contract is perfect-information simulator telemetry.
- Some claims in README imply a larger publication package than the checked-in artifacts establish. Do not repair prose by syncing all docs to the README; first decide which behavior and evidence are true.

## 3. Proposed target architecture

Keep a single-intersection scope for the first paper. Separate the *traffic model*, *controller*, *safety shield*, *learning objective*, and *evaluation harness* so that each can be independently inspected and ablated.

```mermaid
flowchart TD
    D[Calibrated heterogeneous traffic model] --> E[Single-step event simulator]
    E --> O[Noisy detector observations + uncertainty]
    O --> X[State estimator / feature encoder]
    X --> P[Preference-conditioned multi-objective controller]
    P --> H[Independent legal-action shield]
    H --> A[Signal state machine: min/max green, yellow, all-red]
    A --> E
    E --> R[Vector outcomes: delay, tail wait, throughput, class impacts]
    R --> P
    D --> V[Calibration + held-out validation]
    V --> E
    H --> T[Shield intervention and invariant logs]
    A --> T
    R --> Q[Paired evaluation + uncertainty]
    T --> Q
```

### 3.1 Environment and action semantics

- Define the intersection geometry and controlled movement groups first: approach, lane/movement, protected conflicts, turning paths, pedestrians/cyclists, and the legal signal phases. The present “one incoming approach at a time” setup may be a conservative experimental geometry, but it is not a generic four-way signal model. It needs conflict tables and a transportation-engineering review before being tied to MUTCD/IRC compliance.
- Use an event-driven or sub-second microscopic simulator with a documented time step. Arrivals must be inserted at their scheduled times; queues age for the exact elapsed time; vehicle conservation must hold across every transition. Macro-action wrappers may remain for learning, but they must not change the underlying physical clock.
- An action is a legal phase/movement and an extension or termination decision within configured minimum/maximum green. Yellow and all-red clearances are state-machine transitions that the controller cannot skip. At an episode horizon, define whether the episode drains traffic or reports right-censored residual travel times.
- Include turning movement, pedestrian demand and service, and blocked/overflow queues if these are within the paper's claim. Otherwise explicitly scope them out and avoid claims about overall intersection safety or deployability.

### 3.2 Heterogeneous discharge model

- Treat class-specific headways, saturation flow, startup lost time, lateral filtering, blocking, and lane/space interactions as random variables or calibrated conditional distributions, not unexplained constants.
- Calibrate from cited field/video data where possible. If field data are unavailable, use published ranges only to define parameter distributions, state that limitation, and validate behavioral outputs against an independent microscopic reference (for example, SUMO's sublane model) plus published aggregate observations. SUMO is a cross-model check, not ground truth. Verify the selected SUMO version/options because its sublane behavior and calibration require explicit setup.
- Keep a *predictor* for decision making separate from the *simulator* that generates outcomes. The predictor may estimate clearance distributions and uncertainty; it must not reuse the exact simulator function as its validation oracle.
- Track vehicle conservation, nonnegative capacity/queues, correct class accounting, cumulative arrival/departure curves, discharge headways, startup loss, and lateral interaction. Publish calibration data provenance and held-out fit diagnostics.

### 3.3 Observation and representation

- Start from a transparent per-approach/movement vector with queue by class, oldest wait and wait quantiles, red/green elapsed time, arrival rate, occupancy/spillback, turn mix, detector uncertainty, current signal state, and predicted clearance distribution.
- Benchmark three representations: (a) simple counts/PCU plus pressure features, (b) current bucketed pairwise factorization, and (c) continuous normalized features with a small neural baseline. Add ablations for class mix, seepage estimate, waiting features, phase symmetry, and uncertainty. This tells whether the custom representation helps.
- Preserve phase/approach symmetry only when the geometry truly has that symmetry. Represent each candidate movement and its conflicts explicitly rather than relying on a fixed North/East/South/West ordering.
- Quantify aggregation error and perceptual uncertainty. If detectors are partial/noisy, use a belief/state estimator or test the policy under explicit count/class/occupancy errors.

### 3.4 Learning method and objectives

- Frame the problem as a constrained semi-Markov decision process: variable duration, fixed legal transition dynamics, vector outcomes, and explicit terminal semantics. Use elapsed-time discounting only with a derivation consistent with the chosen reward units. Prefer cumulative delay/throughput increments per transition over unexplained reward-rate constants.
- Use clear objective heads such as (i) total person-delay or vehicle-delay, (ii) tail waiting/fairness (e.g., CVaR or a per-vehicle wait constraint), and (iii) class-specific priority service only when the priority class has a meaningful operational definition. Report all raw outcomes regardless of scalar weights.
- Treat profile weights as user preferences over these named objectives. Test a dense set of preferences and report the empirical Pareto/coverage frontier, policy-switch discontinuities, and worst-case performance. Compare a single conditioned controller with separately trained specialists and a MORL coverage-set/GPI baseline.
- If fairness is a requirement, formulate it as a constraint with a defined unit and allowed violation probability, or clearly call it a penalty. Do not add a positive baseline to imply fairness or stability. If a reward baseline is retained, show algebraically and experimentally that it does not induce duration/termination bias.
- Pick one algorithm after baselines and ablations. For a small state/action space, tabular/vector Expected SARSA can remain a useful transparent method; it must beat a strong max-pressure/actuated controller and matched neural baselines on the claimed objective. Avoid custom terms such as “C-GPI” until their algorithmic distinction from standard GPI/MORL is stated formally and measured.

### 3.5 Independent safety shield

- Split *legality* from *service fairness*. The legality shield checks phase conflict, minimum/maximum green, intergreen, and controller state; it is deterministic and independent of learned values. Verify its invariants exhaustively over the finite signal state machine.
- Handle maximum wait as a constrained scheduling objective with declared assumptions and measurable violation statistics. If an EDF/deadline rule is used as a heuristic override, report intervention rates, false interventions, infeasible states, actual wait violations, and performance cost. A rule that falls back when infeasible is not a guarantee.
- State assumptions needed for any bound (arrival envelope, detector coverage, service-time bound, actuator execution). If those assumptions cannot be met, report probabilistic/empirical tail guarantees instead.
- Test all policies with the same shield and also report unshielded proposals so the learning method's contribution is not conflated with the shield's.

### 3.6 Explainability scope

- Keep Q-value component attribution and preference-boundary calculations as diagnostics of the controller's *current estimates*. Label algebraic exactness precisely.
- Add uncertainty intervals from value-estimator ensembles or bootstrap resampling. Explain when action rankings are too close or the state is out of distribution.
- A physical counterfactual (“how many additional vehicles would change the decision?”) must re-run the observation/transition model under explicit assumptions and show sensitivity to model parameters. Do not call a bucket crossing a physical tipping point unless it predicts a measured outcome change.

## 4. Research and implementation sequence with gates

### Gate 0 — Freeze evidence and establish one source of truth

1. Save a read-only snapshot of the current tree and record `git status`, commit hash, source-file hashes, current model hashes, dependency lock/version output, and hashes of all experiment inputs/outputs. Do not overwrite existing generated outputs.
2. Build a claim ledger: each README/manuscript number, code path that produced it, model artifact, config, seed list, and analysis script. Mark unsupported or conflicting claims as withdrawn.
3. Reconcile actual behavior for the central loop, reward functions, profile handling, mask, models, and tests through code review and targeted invariant checks. Update the stale audit's status based on current source, not old line numbers.
4. Complete a scoped literature review: FRAP and phase competition; MORL/GPI for traffic; fairness-constrained TSC; action shields; heterogeneous/non-lane-based flow and seepage; simulation calibration and validation. Record method, assumptions, dataset/simulator, baselines, and what remains distinct.

**Exit:** a frozen reproducible snapshot and a claim matrix with no manuscript result lacking lineage.

### Gate 1 — Specify and validate the traffic model

1. Write a model specification for intersection geometry, conflict groups, arrival process, class/turn mix, signal timing, discharge, pedestrian scope, and episode/censoring rules.
2. Create calibration and held-out validation datasets or documented parameter ranges. Estimate uncertainty; do not tune on RL test seeds.
3. Implement deterministic replayable arrivals and exact clock accounting. Verify conservation and interval accounting by independent invariants.
4. Validate queue/discharge distributions against held-out observations and an independent sublane-capable simulator. Characterize where the simple simulator is valid and invalid.

**Exit:** pre-registered calibration tolerances and held-out fit pass; all flow-accounting invariants pass. If real data are unavailable, narrow claims to a synthetic benchmark and describe it as such.

### Gate 2 — Freeze the task, constraints, and baselines

1. Publish an MDP/SMDP specification: state/observation, action, transition, vector reward/cost, discount, terminal conditions, and legal signal automaton.
2. Choose objectives with stakeholder interpretation and physical units. Define how residual vehicles, vehicle cohorts, arrivals after warm-up, and overload are scored.
3. Define the shield independently from the learned policy and prove legal phase invariants. Define maximum-wait treatment as either a formal constrained objective with assumptions or an empirical target.
4. Implement and validate fixed/Webster, actuated/gap-out, max-pressure, FRAP or a faithful phase-competition baseline, scalar RL, vector/MORL-GPI, and a well-tuned neural DQN/PPO baseline where appropriate. Use identical information, action constraints, training budget accounting, and shield exposure.

**Exit:** every baseline has a tested implementation, matched observation/action access, documented tuning budget, and a small smoke scenario with traceable decisions.

### Gate 3 — Build the controller and verify mechanics

1. Implement observation extraction, optional uncertainty estimator, preference-conditioned policy, shield, signal executor, and event logger as separate modules with typed contracts.
2. Add independent tests for transition legality, intergreen timing, arrivals at boundaries, mass conservation, queue aging, elapsed-time reward, episode termination, state abstraction, action masks, deterministic replay, and save/load schema.
3. Log proposed action, shielded action, intervention cause, predictor distribution, observed outcomes, reward-vector increments, and profile preference for every decision.
4. Compare the current pairwise table to count/PCU, full-state tabular where feasible, and continuous neural baselines. Retain the pairwise design only if the ablation shows a repeatable benefit.

**Exit:** deterministic traces reproduce exactly; independent model and controller checks pass; mask/shield invariants are accurately scoped.

### Gate 4 — Experimental protocol and analysis

1. Separate training *runs* (independent initialization/exploration seeds), validation scenarios/seeds, and untouched test scenarios/seeds. Use enough independent training runs to estimate algorithm variance; choose test sample count from pilot variance/power, not a desired significance result.
2. Use paired exogenous arrival/incident schedules for policy comparisons where applicable. Keep controller exploration randomness, detector noise, and traffic randomness in separate streams. Confirm that different-duration policies see the same time-indexed arrival process.
3. Tune hyperparameters and baselines only on validation data. Evaluate held-out demand profiles, abrupt shifts, incidents, class-mix shifts, detector errors, discharge parameter shifts, and at least one independently implemented traffic model.
4. Report per-seed and per-training-run data, paired effect sizes, confidence intervals, and multiplicity-adjusted comparisons. Use a hierarchical/cluster bootstrap when observations share trained policies; do not treat thousands of episodes from one trained policy as independent training replicates.
5. Report mean and tail delay, completed travel time, residual/censored queue, throughput, queue spillback, per-class outcomes, max/CVaR wait, violation probability/count, shield intervention/infeasibility rates, emissions only if modeled, and computation/memory. Under oversaturation, emphasize stability/queue growth and throughput rather than only delay.
6. Publish complete configs, seeds, raw episode results, model artifacts, and an immutable manifest before generating tables and figures.

**Exit:** a one-command run from a clean checkout recreates tables and figures; results are stable across independent training runs and the conclusions survive validation/OOD analyses.

### Gate 5 — Rewrite docs and submit only supported claims

1. Replace conflicting historical roadmaps with links to this plan or archive them as superseded. Then synchronize README, PRD, contracts, ADRs, reproduction guide, and manuscript from actual code and frozen artifacts.
2. Complete related work and novelty matrix before stating a contribution. State which claims are prior methods, engineering integration, validated empirical findings, or new theory.
3. Write limitations prominently: single intersection, model assumptions, data source, shield assumptions, censoring, unmodeled pedestrians/turn conflicts, sim-to-sim transfer, and no field deployment unless actually performed.
4. Remove unsupported publication badges, p-values, speedup claims, safety language, and abstract numbers. Regenerate every figure and table directly from the frozen result bundle.

**Exit:** every paper statement maps to code, data, or citation; every result is reproducible; reviewer-facing limitations match the actual scope.

## 5. Required ablations and falsifiable hypotheses

| Hypothesis | Comparison | Evidence needed |
|---|---|---|
| H1: Heterogeneous discharge information improves decisions | count, static PCU, calibrated heterogeneous predictor, and oracle predictor | Paired outcomes by class and scenario; predictor calibration and error sensitivity |
| H2: Pairwise phase features add value beyond a simpler state | current factorization vs. count/PCU and continuous feature baseline | Independent training replicates, state coverage, performance and compute |
| H3: Runtime preference adaptation is useful without retraining | conditioned/GPI controller vs. separately trained specialists and fixed-weight policies | Dense preference grid; Pareto/coverage gap; profile switch response and externalities |
| H4: Waiting-time intervention improves tail equity at acceptable efficiency cost | same learned policy with/without shield; rule-based EDF and constrained baseline | Tail waits, violations, action intervention, infeasibility, mean delay/throughput |
| H5: Explanations are stable enough to help audit decisions | explanation on/off is irrelevant to control; perturb estimated Q/model/observations | Attribution error vs. exact table arithmetic, ranking stability, physical-counterfactual validation |
| H6: Gains transfer across traffic assumptions | calibrated simulator vs. parameter-shifted and independent sublane model | Held-out scenarios and paired robustness results |

No hypothesis is supported by reproducing a metric on the same simulator that generated the model assumptions alone.

## 6. Literature anchors checked for this audit

This is a targeted initial screen, not a completed systematic review.

- FRAP already proposes phase competition and symmetry/phase-invariant representations for traffic signal control: [Zheng et al., “Learning Phase Competition for Traffic Signal Control”](https://arxiv.org/abs/1905.04722).
- Multi-objective multi-agent traffic control using generalized policy evaluation/improvement was published before this project: [Almeida, Alegre, and Bazzan, 2024](https://comsis.org/archive.php?show=ppr15413). Standard MORL/GPI guarantees rely on policy-value assumptions and do not make an approximate learned bank automatically optimal or safe: [Alegre et al., “Sample-Efficient Multi-Objective Learning via Generalized Policy Improvement Prioritization”](https://arxiv.org/abs/2301.07784).
- Action masking for traffic signal safety already exists: [“Safe and Psychologically Pleasant Traffic Signal Control with Reinforcement Learning using Action Masking”](https://arxiv.org/abs/2206.10122). General RL shielding literature distinguishes a formally justified shield from reward shaping or heuristic masking: [Alshiekh et al., “Safe Reinforcement Learning via Shielding”](https://cdn.aaai.org/ojs/11797/11797-13-15325-1-2-20201228.pdf).
- Fairness has been formulated as a maximum-wait constraint in traffic control: [“Vehicle-Level Fairness-Oriented Constrained Multi-Agent Reinforcement Learning for Adaptive Traffic Signal Control”](https://ieeexplore.ieee.org/document/10907776/).
- Heterogeneous two-wheeler effects on saturation flow have been studied from Indian intersection data: [“Effects of Two-Wheelers on Saturation Flow at Signalized Intersections in Developing Countries”](https://ascelibrary.com/doi/abs/10.1061/%28ASCE%29TE.1943-5436.0000519). This makes calibration/validation more important, and makes “two-wheelers affect flow” alone insufficient as a novel claim.
- SUMO documents its sublane model as supporting multiple two-wheelers abreast and overtaking within lanes; it is a viable independent simulator check when configured and calibrated, not a source of ground truth: [SUMO Sublane Model documentation](https://sumo.dlr.de/daily/userdoc/Simulation/SublaneModel.html).
- Recent surveys continue to identify validation, robustness, and simulation-to-real transfer as key limitations of RL traffic control: [survey of DRL traffic signal control](https://www.sciencedirect.com/science/article/abs/pii/S0952197624002586), [systematic review of large-scale traffic control](https://link.springer.com/article/10.1007/s10462-026-11676-6).

## 7. Immediate next actions

1. Keep current benchmark CSVs, model files, and paper values labeled *exploratory*; preserve them. A full current-tree snapshot exists; complete the historical run provenance or mark any untraceable claim unverified.
2. The delegated scope decisions are now recorded in `docs/research_decisions.md`: synthetic benchmark, single-approach/no-pedestrian scope, vehicle delay, heuristic EDF, freight-priority naming, phased package migration, and no unsupported Max-Pressure label.
3. Review and correct `docs/current_implementation_map.md`; specifically distinguish perfect-information simulator observation, typed adapters, the integrated timing automaton, and the still-pending service/legal shield.
4. Continue from the integrated signal automaton: add the independent legal-action shield and differential trace checks; do not claim it protects real-world conflicts outside the specified simplified phase model.
5. Treat SUMO comparison as blocked until a SUMO binary/network is available. Do not describe the project as cross-validated until that experiment is actually completed.
6. Continue Gate 1 onward using this plan and its agent execution companion; update them when evidence changes a decision.
