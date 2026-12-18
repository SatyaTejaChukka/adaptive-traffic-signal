# 00 — Master Project Overview, Plain-English Intuition & AI Agent Onboarding Manual

> **Who Should Read This First:**
> - **Project Owner / Human Researcher (`SatyaTeja`):** Read Sections 1–4 first to understand *every piece* of what this project does in plain language—without needing prior PhD RL jargon—and *why* we are upgrading from the current **`v6.0.0`** prototype to **`v2 SeepageWM-CalQL` + `SeepageRL-10M`**.
> - **AI Coding Agents:** Read **this entire 5-part handbook (`docs/v2_master_guide/00..04`)** before editing code. It records every design decision, verified baseline metric, hardware limit, Windows setup trap, file map, versioning rule, and acceptance gate so zero context is ever lost between sessions.

---

## 1. Plain-English Explanation: What Is This Project Really Doing?

### 1.1 The Real-World Traffic Problem (Why Normal Signal RL Fails in India & Mixed Traffic)
Standard AI traffic-light papers assume Western, **lane-disciplined, single-vehicle-type traffic (`LBHO`)**: every car stays strictly behind the car in front of it in painted lanes, like beads on strings (**FIFO — First-In, First-Out**).

In Indian and South/Southeast Asian cities (**lane-less heterogeneous mixed traffic, `LLHE`**):
1. **Motorcycles (`bike`) & Auto-Rickshaws (`rickshaw`) do NOT wait at the back:** During a red light, bikes weave (*seep*) laterally through tiny empty gaps between stopped cars, buses, and trucks to pack right up against the stop line (**frontal seepage reservoir**). When the signal turns green, those packed two-wheelers burst out together fast (**high burst flow**).
2. **Buses & Trucks (`bus`, `truck`) block gaps and start slowly:** Heavy vehicles block the narrow gaps bikes use to filter forward (**pore blockage** $\rho_{\text{HV}}$) AND take longer to accelerate when a light turns green (**startup inertia lag** $\tau_{\text{lag}}$).
3. **Safety Constraint (No Left/Right Crossing Collisions):** Turning on N+S greens simultaneously causes permissive turn collisions on 4-arm intersections without dedicated turn-only lanes. So our traffic light gives **one incoming road approach (`North`, `East`, `South`, or `West`) green at a time**, separated by a mandatory **3-second Yellow + 2-second All-Red** clearance interval (`5s` safety gap on every switch), while letting green end early once its queue clears (**Early Gap-Out**: Quick `3–6s`, Standard `4–11s`, Flush `5–16s`).

### 1.2 What the Controller Must Balance Simultaneously
An operator does not care about *only* one number:
- **Efficiency (`PCU-Weighted Delay` & `Throughput`):** Clear commuters quickly.
- **Fairness & Gridlock Prevention:** Never let one side road wait forever while clearing the busy highway; never green-light traffic into an already-full downstream intersection (**spillback**).
- **Emissions (`HBEFA4` `CO2` / `PMx`):** Heavy braking/idling trucks pollute far more than small bikes.
- **Auditability ("Why did the AI pick North instead of East?"):** Traffic engineers will not deploy a black-box neural network unless it can prove *"Switching from East to North cuts downstream wait by X seconds with confidence ±Y, and cannot possibly violate hardware conflict rules."*

---

## 2. Where the Project Stands Today (`v6.0.0` Verified Baseline vs. Top-Tier Gap)

Before building `v2`, you must know **what already works cleanly** in the repo and **what concrete scientific gaps** forced the upgrade.

### 2.1 What Is Already Built & Verified (`v6.0.0`, Merged in PR #3 & PR #4)
The current repository already contains a complete, cleanly tested modular software engineering foundation under [`src/seepagerl/`](../../src/seepagerl/):
- **1-Second Modular Traffic Core:** [`simulator.py`](../../src/seepagerl/environment/simulator.py), [`arrivals.py`](../../src/seepagerl/environment/arrivals.py), [`discharge.py`](../../src/seepagerl/environment/discharge.py), [`metrics.py`](../../src/seepagerl/environment/metrics.py), [`observation.py`](../../src/seepagerl/environment/observation.py), and [`signal.py`](../../src/seepagerl/environment/signal.py) (`SignalAutomaton`).
- **Fail-Closed Hardware Safety Shield:** [`shield.py`](../../src/seepagerl/control/shield.py) (`LegalPhaseShield`) verifies every proposed action purely from `SignalState` (hardware timing/conflict safety is **completely decoupled** from queue/wait fairness heuristics).
- **SUMO Sublane (`SL2015`) Calibration & Closed-Loop Bridge:** [`validation.py`](../../src/seepagerl/model/validation.py), [`calibration.py`](../../src/seepagerl/model/calibration.py), [`configs/literature_parameters.json`](../../configs/literature_parameters.json), and interactive runner [`sumo_simulation.py`](../../sumo_simulation.py).
- **Reproducible Experiment & Manifest Engine:** [`run.py`](../../src/seepagerl/experiments/run.py), [`manifest.py`](../../src/seepagerl/experiments/manifest.py), [`statistics.py`](../../src/seepagerl/analysis/statistics.py), [`reproduce.py`](../../reproduce.py), and `58` passing `pytest` tests + `ruff` CI checks.

### 2.2 What `artifacts/runs/v6_sumo_clean/` Proved — And Why We Need `v2`
In our verified `v6_sumo_clean` benchmark (`1,200` training eps × `3` seed offsets, `30` paired test seeds, `24` SUMO calibration trials, `45` closed-loop SUMO `240s` runs):
1. **Tabular RL Hit a Discretization Ceiling:**
   - Mean `S1–S4` uncensored delay on the synthetic simulator:
     - `FIXED`: `48.83 ± 23.02s`
     - `WEBSTER` (cap `16s`): `36.98 ± 8.00s`
     - `PAIRWISE_FRAP_UNMASKED`: `35.01 ± 12.40s` (`52.75` starved veh/ep)
     - `TABULAR_E0`: `28.66 ± 4.78s`
     - **`PAIRWISE_FRAP_MORL` (our v6 tabular model):** `26.18 ± 5.31s` (`151–155` populated self-keys out of `360` per profile; `194.9 KB` JSON)
     - `QUEUE_PRESSURE_PROXY` (simple queue rule): `25.31 ± 5.39s`
     - **`DQN_E2` (continuous 44-D neural baseline):** **`22.93 ± 4.04s`**
   - *Lesson:* Discrete bucketing (`PAIRWISE_FRAP_MORL`) lost **`3.25s`** to continuous `DQN_E2` and **`0.87s`** to simple `QUEUE_PRESSURE_PROXY`. Training more episodes inside discrete buckets will NOT fix aliasing!
2. **Zero-Shot Sim-to-Sim Transfer Gap (`H6`):**
   - When policies trained on the custom 1-s Python equations were dropped into independent **Eclipse SUMO `SL2015`** physics (`240s` episodes): `QUEUE_PRESSURE_PROXY` got `41.71s`, `FIXED` got `42.71s`, `DQN_E2` got `43.80s`, and `PAIRWISE_FRAP_MORL` got `44.39s`.
   - *Lesson:* Top journals (`IEEE T-ITS`, `TR-C`, `NeurIPS`, `ICML`, `ICLR`) reject papers trained on self-written arrival/discharge equations. **We must train directly on calibrated `SL2015` SUMO physics driven by realistic statistical demand.**
3. **Single Isolated Node Without Network Spillback:**
   - Currently the simulator models 1 intersection whose outgoing cars disappear into infinite sinks. Real **Varaiya (2013) Max-Pressure** and urban gridlock mitigation require multi-intersection upstream/downstream links.

---

## 3. What `v2` (`SeepageWM-CalQL` + `SeepageRL-10M`) Builds Instead — In Plain English

To achieve **real research novelty** without dropping what already makes SeepageRL unique, `v2` upgrades four connected layers:

| Layer | Old (`v6.0.0`) | New (`v2 SeepageWM-CalQL`) | Why Reviewers Value This |
| :--- | :--- | :--- | :--- |
| **1. Data & Simulator** | Custom 1-s Python equations + stationary `random.random() < p` Poisson ticks on 1 isolated junction | **3-Layer Calibrated Generator**: Statistical surges (`NHPP` + `Cowan M3` / `Weibull` + `Dirichlet` + `T-REX` incidents) feeding **headless `libsumo` `SL2015`** across `1`-node & `2×2` / `4×4` networks gated by `GEH`, `SQV`, & `Indo-HCM 2017` | Eliminates synthetic-grid bias; proves physics realism against **Chennai trajectories**, **Athens pNEUMA**, and **Indo-HCM 2017**. |
| **2. State Encoder (`Seepage-GPI`)** | Discrete 360/480 buckets (`E1PairwiseFRAPEncoder`) | Continuous carriageway-width strips ($S$ lateral strips × longitudinal seepage/queue zones -> **`Seepage-ATS`** tokens) + FRAP competition + Neighbor Transformer | Eliminates `3.25s` bucket aliasing; transfers zero-shot across 3-leg, 4-leg, narrow `3.5m`, and wide `7.0m` roads. |
| **3. Multi-Objective Policy (`Cal-QL + RLPD + Envelope MOQ + CMDP`)** | Pure online Q-learning over 4 discrete weight profiles + heuristic post-hoc EDF wait mask | **Offline pre-training (`Cal-QL`)** on mixed traffic logs + **`50:50 RLPD` online fine-tuning** + **continuous preference conditioning ($\boldsymbol{\omega}$)** (`Envelope MOQ`) + **formal CMDP Lagrange constraints** (`spillback`, `starvation`) | Avoids unsafe trial-and-error from scratch, prevents offline->online unlearning dip, optimizes Pareto delay/seepage/emissions with formal safety/fairness constraints, guarded by hardware `LegalPhaseShield` (`TSLU`). |
| **4. World Model & Auditor (`ACTTIME`)** | Single-step fitted parametric $T_{\text{clear}}$ formula | **$K=3–5$ Physics-Informed World Model Ensemble** predicting future queues/waits + epistemic uncertainty $\sigma_M^2$ + **`ACTTIME` 3-level causal counterfactual audit** | Explains *and predicts* multi-step counterfactual consequences ("what if I chose East instead of North over the next 120s?") with quantified uncertainty. |

---

## 4. Complete Repository File Map (Exact On-Disk State)

AI agents **must** respect the separation between **frozen `v5` legacy**, **verified `v6` core (`src/seepagerl/`)**, and **upcoming `v2` modules (`seepage_gen/`, `src/seepagerl/v2/` or incremental modules)**:

```text
adaptive-traffic-signal/
├── config.py, rl_state.py, rl_agent.py, reward.py, counterfactual_explainer.py,
│   headless_runner.py, simulation.py, run_experiments.py, plot_paper_figures.py,
│   reproduce.py, sumo_simulation.py          # Legacy v5 shells + active CLIs (src/ auto-pathed)
├── src/seepagerl/
│   ├── config/schema.py                      # Fail-fast runtime/physics/timing schema validation
│   ├── environment/
│   │   ├── types.py                          # Observation, SignalState, RequestedAction (truth-isolated!)
│   │   ├── signal.py                         # SignalAutomaton (deterministic green/yellow/all-red FSM)
│   │   ├── arrivals.py, discharge.py, metrics.py, observation.py, simulator.py
│   ├── model/
│   │   ├── seepage.py, calibration.py        # SeepageClearancePredictor [p10,p50,p90], least-squares fit
│   │   └── validation.py                     # Eclipse SUMO SL2015 net/route builder & TraCI closed-loop eval
│   ├── control/
│   │   ├── interfaces.py                     # SignalController protocol & adapters
│   │   ├── shield.py                         # LegalPhaseShield (pure hardware legality — NEVER reads queues!)
│   │   ├── features.py                       # Observation-only encoders (E0, E1, E2)
│   │   ├── objectives.py                     # Non-positive SMDP costs & canonical heavy_freight_priority
│   │   ├── fairness.py                       # HeuristicEDFScheduler (explicitly separate from shield)
│   │   ├── baselines.py                      # Fixed, Webster, LongestQueueProxy, ContinuousDQN
│   │   └── morl.py                           # TabularE0, PairwiseFRAP, V6EdgePolicyController (schema 6.0.0)
│   ├── analysis/{counterfactual,statistics,figures}.py
│   └── experiments/{protocol,train,evaluate,manifest,run}.py
├── configs/literature_parameters.json        # ASCE / IRC:106 priors & SUMO SL2015 vType specs
├── data/README.md                            # Empirical dataset availability & scope log
├── artifacts/
│   ├── exploratory/                          # Legacy v5 snapshots & claim ledger (DO NOT OVERWRITE)
│   └── runs/v6_sumo_clean/                   # Immutable v6 benchmark + SUMO evidence & edge_policy_v6.json
├── tests/                                    # 58 pytest checks (core, B2 contracts, C1, C2 BFS, C3-F SUMO)
├── docs/
│   ├── paper_manuscript.md, research_decisions.md, system_architecture_and_components.md, ...
│   └── v2_master_guide/                      # THIS 5-part v2 Developer & Agent Handbook (00..04)
└── improvements/
    ├── seepage_wm_calql_v2_blueprint.md      # Full 49-page v2 theoretical blueprint & 185 citations
    └── laptop_execution_and_dataset_guide.md # Condensed laptop sizing cheat sheet
```

---

## 5. Mandatory Rules for Any AI Agent Working on This Repo

1. **Read All 5 Parts Before Coding (`docs/v2_master_guide/00..04.md`):** Never assume legacy `v5` or `v6` parameters without reading the current spec.
2. **Respect Frozen Artifacts:** NEVER overwrite `models/`, `experiments/`, `artifacts/exploratory/`, or `artifacts/runs/v6_sumo_clean/`. Write every new run to a new immutable directory `artifacts/runs/<run_id>/`.
3. **Never Mix `Observation` With Simulator Truth:** Controllers only consume `Observation` / SUMO detector queries — never ground-truth arrival schedules, jitter seeds, or unobservable queue internals unless explicitly labeled an *Oracle Ablation*.
4. **Keep Hardware Safety (`LegalPhaseShield` / `TSLU`) Pure:** Never allow learned policies or wait heuristics to bypass Yellow/All-Red clearance, min/max green bounds, or phase-conflict matrices.
5. **Respect This Laptop's Windows + Hardware Constraints (`Doc 04`):**
   - Always clear `PYTHONPATH=C:\Program Files\SUMO\tools` before importing `libsumo` in Python `3.13`.
   - Keep `libsumo` worker processes isolated from `rerun`/`pyarrow` UI processes (or keep `pyarrow>=23.0,<24` matching `libarrow2300`).
   - Never exceed **`4–5` parallel SUMO processes** (`16 GB RAM`) or **`<2 GB` VRAM** (`RTX 3050 4 GB` + `batch_size=256`, `float16` AMP, eager/`aot_eager`).
   - Global Python (`python`) is the user's primary environment (`C:\Users\satya\AppData\Local\Programs\Python\Python313\python.exe`). Keep `.github/workflows/ci.yml` lightweight (`pip install -e ".[dev]"`).
6. **Honest Reporting Rule:** Never claim empirical field calibration, real-world safety, or superiority without running the specified verification gate (`GEH/SQV/Indo-HCM`, `rliable` 95% stratified CIs, `ACTTIME` counterfactual NMAE, and `pytest`/`ruff`).

---

## Guide Index (`docs/v2_master_guide/`)
- **[`00_PROJECT_MASTER_OVERVIEW.md`](00_PROJECT_MASTER_OVERVIEW.md)** *(You are here)* — Intuition, `v6 -> v2` gap analysis, repo map, agent rules.
- **[`01_SYSTEM_ARCHITECTURE_AND_RL_DESIGN.md`](01_SYSTEM_ARCHITECTURE_AND_RL_DESIGN.md)** — `Seepage-GPI`, `Cal-QL + RLPD + Envelope MOQ + CMDP`, `Physics-Informed Ensemble WM`, `ACTTIME` Causal Auditor, `TSLU`, Offline LLM grounding, Baselines & Ablations.
- **[`02_DATA_GENERATION_AND_SIMULATION_GUIDE.md`](02_DATA_GENERATION_AND_SIMULATION_GUIDE.md)** — Three-layer synthetic pipeline (`seepage_gen`), NHPP/Cowan M3/Weibull/Dirichlet math, `SL2015` + `HBEFA4`, Calibration datasets & `GEH/SQV/Indo-HCM` gate, 4×8 Scenario Matrix, `Zarr -> Minari` corpus specs.
- **[`03_VERSIONING_WEIGHTS_AND_OBSERVABILITY.md`](03_VERSIONING_WEIGHTS_AND_OBSERVABILITY.md)** — Complete MLOps manual: Git/GitHub/DVC/Minari dataset versioning, W&B + DuckDB results/outputs noting, TensorBoard live weights/gradients/deltas/`ReDo`/`srank` weight-updation noting, Shadow UI (`Rerun`/`Viser`/`sumo-gui`).
- **[`04_PHASE_BY_PHASE_ROADMAP_AND_LAPTOP_SETUP.md`](04_PHASE_BY_PHASE_ROADMAP_AND_LAPTOP_SETUP.md)** — Local hardware/Windows audit, exact install steps & verification checks, detailed **Phase 0 -> Phase 5** implementation tasks, exit gates, and realistic wall-clock times.
