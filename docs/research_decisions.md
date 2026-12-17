# Research Decisions & Open Governance Log (`Phase B1 / B2`)

**Companion Plans:**
- [`improvements/research_grade_rearchitecture_plan.md`](../improvements/research_grade_rearchitecture_plan.md)
- [`improvements/agent_execution_work_plan.md`](../improvements/agent_execution_work_plan.md)

This document records **resolved implementation/methodological decisions** and current completion state across Phases A–G (`schema_version = "6.0.0"`), separating verified synthetic + SUMO Sublane evidence from remaining empirical field-data limits.

---

## 1. Decisions Resolved in Audit & Rectification (`v5.0.0`)

| ID | Topic | Decision Executed | Rationale & Verification |
| :--- | :--- | :--- | :--- |
| **RD-01** | **Phase Phasing & Safety Scope** | Keep single-approach protected 4-phase split control (`North, East, South, West`) with `3s` Yellow + `2s` All-Red intergreen and adaptive Early Gap-Out (`3-6s`, `4-11s`, `5-16s`). | Eliminates permissive left/right collision conflicts on 4-arm intersection without separate protected turn phases (`test_single_approach_mutual_exclusion_and_all_red_clearance`). |
| **RD-02** | **Value Factorization** | Adopt additive **Pairwise-FRAP** ($Q_m = Q_m^{\text{self}} + \frac{1}{3}\sum_{q \neq d} C_m^{\text{pair}}$) with Normalized LMS updates (`0.75 / 0.25`). | Resolved single-leg `Q(ls)` global-value confounding; preserves pure-JSON lookup & exact linear counterfactual decomposition (`100%` fidelity across 200 audited states). |
| **RD-03** | **SMDP Duration Normalization** | Use continuous-time SMDP integral scaling `dt_smdp = (1 - gamma^(dt/5)) / (1 - gamma)` with `gamma = 0.90` and centered baselines `(2.5, 5.5, 2.5)`. | Eliminated duration phantom bias toward 16s phases (`S3` delay dropped `32.21s -> 28.18s`). |
| **RD-04** | **`W_max = 60s` Starvation Language** | Reframe `STARVATION_WAIT_THRESHOLD = 60.0s` honestly as a **heuristic bounded starvation-mitigation target (`W_target`)** rather than a 0% violation invariant. | 4-phase split switching incurs 5s intergreen + lag per switch; honest framing matches empirical `W_max` distributions cleanly. |
| **RD-05** | **`WEBSTER` Baseline Fairness** | Cap `BaselineWebsterController` cleanly at `MAX_GREEN_DURATION = 16s` matching RL and `QUEUE_ACTUATED`. | Ensures all adaptive/computed controllers operate under identical green-budget hardware constraints. |
| **RD-06** | **Repository Publication & IP Notices** | Remove contradictory `"CONFIDENTIAL — DO NOT PUBLISH BEFORE PATENT FILING"` notices from `PATENT_PROPOSALS.md` given public MIT `LICENSE`. | Aligns public MIT repository governance cleanly without stale IP contradictions. |

---

## 2. Scope Decisions Selected for the First Paper and Rebuild

**Decision authority:** The project owner delegated these choices to the assistant on 2026-12-17 (“proceed and do whatever you think is the best”). The choices below use the documented recommended defaults, with one correction where the current model cannot support a valid Max-Pressure comparison. Reopen a choice only when new evidence or a changed project goal requires it.

### Decision 1: Synthetic Benchmark vs. Empirical Field Calibration
- **Selected:** Frame Paper 1 as a **synthetic parametric benchmark study**. State that the discharge model is seepage-inspired and its parameters are not calibrated to this project's field data.
- **Validation:** Add an optional SUMO sublane cross-simulation comparison if the required SUMO binary and compatible network are available. This is independent simulator comparison, not empirical calibration or ground truth. SUMO is not currently found on PATH in this workspace.
- **Consequence:** Do not use “field calibrated,” “validated for Indian intersections,” or real-world deployment claims. If later field trajectory data become available with licensing and train/validation/test splits, create a separate calibration study.

### Decision 2: Intersection Geometry, Turns & Pedestrians
- **Selected:** Keep the present isolated four-arm, one-incoming-approach-at-a-time phase model. Log turning intent, but do not claim the simulator models turning trajectories or pedestrian interactions. Pedestrians are out of scope for Paper 1.
- **Consequence:** Describe phase protection only for the specified synthetic vehicle conflict abstraction. Do not imply general MUTCD/IRC compliance or intersection-wide safety.

### Decision 3: Primary Evaluation Unit
- **Selected:** Report vehicle delay in seconds per vehicle and class-disaggregated delay. Do not invent vehicle occupancy factors to report person-delay.
- **Consequence:** Define evaluation-cohort membership, warm-up, episode-end residual queues, and right-censoring. Report completed-vehicle delay separately from residual/censored waits, plus throughput and queue size.

### Decision 4: Maximum-Wait Fairness Operationalization
- **Selected:** Keep the current EDF rule as a **heuristic service-priority scheduler** with `W_target = 60 s`; separate its override from legal signal-transition logic and log proposals, execution, intervention reason, infeasible cases, and actual wait exceedances.
- **Consequence:** Do not call EDF a legal shield or a hard wait-time guarantee. Use an independent automaton for legal signal phases. A CVaR/chance-constrained learner is deferred until the heuristic ablation and objective specification are complete.

### Decision 5: Priority Profile Naming
- **Selected:** The objective currently called `emergency_corridor` is not an emergency-control mode because emergency vehicles and preemption are absent. Rename the new profile to `heavy_freight_priority` in the next model/config schema; retain a read-only load alias for legacy checkpoints and mark any result under the old key as freight-priority behavior.
- **Consequence:** Retrain checkpoints after the profile schema changes. Do not silently reinterpret or relabel old checkpoint vectors as emergency priority.

### Decision 6: Package Migration and Strong Baselines
- **Selected:** Continue the phased `src/seepagerl/` migration and immutable run-store work. Preserve root modules as compatibility adapters until parity is established.
- **Baseline correction:** The current isolated intersection has no downstream movement queues. A genuine network Max-Pressure score cannot be computed from this state. Implement and name a `LONGEST_QUEUE`/`QUEUE_PRESSURE_PROXY` baseline for the current sink-only abstraction; defer a baseline called `MAX_PRESSURE` until upstream/downstream movement queues and turning ratios are represented.
- **SUMO Binary:** Optional Eclipse SUMO `1.29.0` + `traci` + `sumolib` integration is isolated in `src/seepagerl/model/validation.py` and `sumo_simulation.py` (`pip install -e .[sumo]`); core CI runs without SUMO installed. No external network download at test runtime is authorized.

### Decision 7: Public Disclosure and Project Notes
- **Selected:** Keep the existing technical project notes in the public repository, consistent with the existing public MIT project state. Describe implementation facts and prior-art references; do not frame `PATENT_PROPOSALS.md` as a filed patent, legal opinion, or novelty determination. Reassess before any separate external publication or filing.

## 3. Prior Art and Novelty Boundary (Initial Literature Scan)

The following primary/authoritative sources establish that several proposed ingredients are already known. This is a starting scan, not a systematic review, and it does **not** establish novelty or freedom to publish a particular claim.

| Area | Prior work to account for | Consequence for this project |
|---|---|---|
| Pairwise phase competition / symmetry | FRAP explicitly models pairwise competition between conflicting traffic phases and symmetry in traffic states ([Zheng et al., CIKM 2019](https://arxiv.org/abs/1905.04722)). | Pairwise phase features and symmetry-aware phase competition are not new by themselves. Any distinction must be formalized against FRAP's representation, objective, and experiments. |
| Multi-objective RL and GPI for traffic | MORL/GPI has been applied to traffic signal control, including a 2024 study on generalized policy improvement ([Almeida et al., 2024](https://doi.org/10.2298/CSIS221210071A)); earlier multi-objective signal RL also exists ([Hou et al., 2010](https://doi.org/10.1155/2010/724035)). | Vector values, preference weights, or GPI alone are not a novelty claim. Compare against coverage-set/GPI and independently trained preference specialists. |
| Fairness / wait constraints | Fairness-aware DRL has studied delay and throughput fairness ([Raeis & Leon-Garcia, 2021](https://arxiv.org/abs/2107.10146)); constrained multi-objective traffic RL has treated fairness and environmental metrics as constraints ([Haydari et al., 2024](https://doi.org/10.1145/3676169)). | A wait threshold or EDF override is not a new fairness method. The project must distinguish a heuristic scheduler from formal constraints and compare with existing fairness formulations. |
| Max-Pressure | Network Max-Pressure uses movement queues, turn ratios, and downstream queue terms in a store-and-forward network model ([Varaiya, 2013](https://doi.org/10.1016/j.trc.2013.08.014)). | The sink-only isolated intersection lacks downstream movement queues, so a queue-count heuristic must not be called Max-Pressure or used to imply its stability guarantees. |
| Heterogeneous traffic / seepage | A recent mixed-traffic paper combines Max-Pressure and RL for an isolated intersection ([Agarwal et al., 2024](https://doi.org/10.1016/j.eswa.2024.124416)). | “Mixed traffic + RL” is too broad to claim as novel. Check exact model, data, and control overlap during the full review. |

### Candidate contribution to test, not a current claim

A possible contribution is an interpretable, class-aware **seepage discharge predictor** used as part of a preference-conditioned, factorized SMDP controller, with an independently logged service-priority override, under a clearly defined heterogeneous-traffic benchmark. This is only a research hypothesis. The present predictor and simulator share assumptions, the observation is perfect-information, and the experimental outputs are exploratory. Establishing a contribution requires (1) a systematic search and comparison matrix, (2) a separately validated predictor, (3) ablations showing that seepage and factorization each add value over simpler features and faithful FRAP/MORL baselines, and (4) replicated held-out evaluation. If those tests do not show a distinct benefit, frame the work as an engineering study or change the method.

## 4. Implementation Status

- **Phase A (`A_EVIDENCE`):** Preserved exploratory legacy outputs under `artifacts/exploratory/`, `models/`, and `experiments/` cleanly without overwriting them.
- **Phase B & C1–C2 (`B_SPEC`, `C_SIGNAL`, `C_SIM`):** Completed `src/seepagerl/config/schema.py`, `src/seepagerl/environment/{types,signal,arrivals,discharge,metrics,observation,simulator}.py`, and `src/seepagerl/control/{interfaces,shield}.py` with exhaustive BFS shield reachability, RNG stream separation, and macro/live trace parity (`54` tests).
- **Phase C3 (`C_CALIBRATION`):** Implemented `configs/literature_parameters.json`, `data/README.md`, and `src/seepagerl/model/{seepage,calibration,validation}.py` with optional Eclipse SUMO `1.29.0` Sublane (`SL2015`) discharge calibration (`24` trials: test `RMSE=0.921s, R2=0.777, PI80=1.00`) and closed-loop TraCI co-simulation (`sumo_simulation.py`). Empirical roadside CCTV calibration remains absent and out of scope per Decision 1.
- **Phase D (`D_RL`) & Phase E (`E_EXPERIMENTS`):** Completed `src/seepagerl/control/{features,objectives,fairness,baselines,morl}.py` (`E0CountPCUEncoder`, `E1PairwiseFRAPEncoder`, `E2ContinuousEncoder`, non-positive `r <= 0` SMDP cost objectives, `heavy_freight_priority` canonical rename with `emergency_corridor` read alias, `HeuristicEDFScheduler` decoupled from `LegalPhaseShield`, `FixedTimePolicy`, `WebsterFixedPolicy`, `LongestQueueProxyPolicy` labeled `QUEUE_PRESSURE_PROXY`, and `ContinuousDQNPolicy`) plus immutable `src/seepagerl/experiments/{protocol,train,evaluate,manifest,run}.py`.
- **Phase F & G (`F_XAI_UI`, `G_DOCS`):** Implemented conditional `[p10, p50, p90]` counterfactual diagnostics (`src/seepagerl/analysis/counterfactual.py`), Holm-Bonferroni & training-cluster inference (`statistics.py`), manifest-gated plots (`figures.py`), SHA256-verified `V6EdgePolicyController` (`edge_policy_v6.json`), and executed full run `artifacts/runs/v6_sumo_clean/` (`1,200` training episodes x `3` seed offsets, `30` test seeds, `15`-point simplex grid, and closed-loop SUMO Sublane validation).
- **Honest Scientific Outcome (`v6_sumo_clean`):** In `S1–S4` synthetic benchmarks (`900s`), `PAIRWISE_FRAP_MORL` (`26.18s`) significantly beats `FIXED` (`48.83s`), `WEBSTER` (`36.98s`), `TABULAR_E0` (`28.66s`), and `PAIRWISE_FRAP_UNMASKED` (`35.01s`, $p_{\text{Holm}} < 10^{-4}$), but trails continuous `44`-dim `DQN_E2` (`22.93s`) and `QUEUE_PRESSURE_PROXY` (`25.31s`) due to coarse discrete state bucketing and EDF churn (`accuracy vs. 194.9 KB JSON interpretability tradeoff`). In `240s` independent Eclipse SUMO `SL2015` closed-loop runs, `QUEUE_PRESSURE_PROXY` (`41.71s`) and `FIXED` (`42.71s`) slightly outperform policies trained purely in the synthetic simulator (`PAIRWISE_FRAP_MORL` `44.39s`, `DQN_E2` `43.80s`), quantifying the sim-to-sim transfer gap cleanly rather than masking it.
