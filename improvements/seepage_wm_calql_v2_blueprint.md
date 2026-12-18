# Scaling SeepageRL to Top-Tier Publication: `SeepageWM-CalQL` & `SeepageRL-10M` Reference Blueprint

> **Document Provenance:** Complete structured reference archive of the user-provided 49-page v2 research blueprint (*"Scaling SeepageRL to Top-Tier Publication: Frontier Large-Data RL Paradigms, Calibrated Synthetic Traffic Generation, and Zero-Bottleneck Observability"*, December 17, 2026).  
> **Repository Baseline Note:** This document captures the **target v2 research roadmap**. Page 1 references an earlier GitDiagram snapshot (`rl_state.py`, `rl_agent.py`, `reward.py`, `counterfactual_explainer.py`, `simulation.py`, `headless_runner.py`); as of PR #4 (`5439d46`), the active repository has already modularized core simulation and safety into [`src/seepagerl/`](../src/seepagerl/) (`TrafficIntersectionSimulator`, `SignalAutomaton`, `LegalPhaseShield`, SUMO `SL2015` validation bridge, and immutable `artifacts/runs/`). Hardware budgets, Windows-vs-Linux `libsumo`/`torch.compile` compatibility, HBEFA4 subsegments, and external dataset links must be verified against this local machine and primary sources before executing Phase 0+.

---

## Executive Summary

Elevating `SatyaTejaChukka/adaptive-traffic-signal` (**SeepageRL**) into a top-tier publication at **NeurIPS, ICML, ICLR, KDD, AAAI, IEEE T-ITS, or *Transportation Research Part C*** requires moving decisively beyond online model-free DQN, FRAP, and MAPPO baselines. Building on SeepageRL's existing architectural DNA—seepage-aware state encoding (`rl_state.py` / `src/seepagerl/model/seepage.py`), constrained multi-profile vector Q-learning (`rl_agent.py` / `src/seepagerl/control/morl.py`, `reward.py`), counterfactual auditing (`counterfactual_explainer.py` / `src/seepagerl/analysis/counterfactual.py`), and interactive/headless runtimes (`simulation.py`, `headless_runner.py`, `sumo_simulation.py`)—the recommended target blueprint upgrades the system into **`SeepageWM-CalQL`**: a physics-informed, offline-to-online multi-objective constrained world-model framework built over a continuous-width **`Seepage General Plug-in (Seepage-GPI)`** attention backbone and trained on a calibrated 10-million-transition heterogeneous mixed-traffic corpus (**`SeepageRL-10M`**).

Four coupled engineering commitments drive the plan:
1. **Three-Layer Calibrated Synthetic Generation:** Replace stationary ad-hoc uniform arrival scripts with deep generative out-of-distribution (OOD) flow synthesis (`WGAN` + `Physics-Constrained Conditional Flow Matching`), stochastic Non-Homogeneous Poisson Processes (`NHPP`) with Cowan M3 / Weibull headways, and parallelized `libsumo` (`SL2015` sublane) microsimulation gated by `SQV`, `GEH`, and `Indo-HCM 2017` saturation-flow criteria.
2. **Empirical Anchoring + 10M Corpus:** Anchor micro-physics and demand priors in real corpora (**Chennai mixed-traffic trajectories**, **Athens pNEUMA drone swarms**, **Indo-HCM 2017**, and **UTD19 / PeMS** flow envelopes) while generating **10 million** closed-loop transitions (`SeepageRL-10M`) via calibrated simulation.
3. **Zero-Bottleneck Four-Plane Observability:** Decouple live visualization and weight/gradient/plasticity diagnostics from the PyTorch GPU hot training path using pre-allocated pinned-memory non-blocking copies, gated reference probe hooks, ZeroMQ drop-oldest streams, Aim + W&B telemetry, and a dedicated Rerun/Viser shadow evaluator targeting **<2% wall-clock step-time overhead**.
4. **Six-Month (24-Week) Execution & Reporting Protocol:** Sized at a modeled **4,110 CPU-core-hours** (~5.4 continuous CPU-days on 32 cores), **236.2 GPU-hours** (~9.8 single-GPU-days on 1x RTX 4090/A100, or ~5–6 wall-clock days overlapped / on 2x GPUs), and **80 GB** storage; evaluated across **10 independent seeds** with `rliable` statistics, T-REX extreme disruption sweeps, Sim2Signal gap audits, ACTTIME 3-level counterfactual validation, and Croissant 1.1 metadata.

---

## 1. High-Novelty, Large-Data RL Paradigms Beyond Standard DQN, FRAP, and MAPPO

### Why Standard Online RL-TSC Hits a Publication Ceiling
Incremental variants of online DQN, FRAP, CoLight, or MAPPO face steep reviewer resistance because standardized benchmarks expose four systematic weaknesses:
1. **Benchmark Fragility (`RESCO` & `LibSignal`):** `RESCO` (NeurIPS 2021) and its multi-agent follow-up (CIKM 2022) showed coordinated algorithms claiming SOTA on stylized $4\times 4$ grids (`MPLight`, `FMA2C`, `EPyMARL` `MAPPO`/`COMA`) struggle on irregular real-world cities like Cologne and Ingolstadt where simple independent learners (`IDQN`) often match or beat them. `LibSignal` (*Machine Learning*, 2023) showed on-policy actor-critic methods (`IPPO`, `MAPG`) require >10x more episodes than Q-learning yet still perform poorly after 200–2,000 episodes on complex networks.
2. **Deployment-Readiness & Constraint Gaps (Chen et al., 2022):** 62% of surveyed RL-TSC papers relied on synthetically generated networks/flows, 67% failed to specify detector hardware, and virtually all enforced min/max green limits through ad-hoc post-processing rather than formal constrained optimization.
3. **Out-of-Distribution Robustness & Sim-to-Real Transfer (`T-REX` & `Sim2Signal`):**
   - `T-REX` (2026) showed local value controllers like `IDQN` suffer epistemic-uncertainty collapse during unexpected lane blockages and probabilistic rerouting shockwaves, and naive domain randomization alone does not guarantee robustness without explicit robustness-aware design.
   - `Sim2Signal` (Sept 2026), testing 18 mitigation methods across 33 controlled CityFlow-to-SUMO gaps (`observation`, `action`, `transition`, `reward`), found methods that explicitly **estimate the dynamics gap** outperform blind invariance (DR / invariant representations), while naive mitigations can underperform direct transfer.
4. **Lane-Based Homogeneous Bias (`LBHO` vs. `LLHE`):** `FRAP` (CIKM 2019) compresses 8-phase complexity from $64n^8$ to $16n^4$ (40,000x reduction at $n=10$, 640,000x at $n=20$), and `Advanced-CoLight` (2022) pairs GAT with Efficient Pressure and ATS on Jinan/Hangzhou/NY—yet both assume discrete painted lanes and uniform footprints. In lane-less heterogeneous flow (`LLHE`), motorized two-wheelers (2W) and bicycles continuously **seep** through inter-vehicle pores during red phases to form frontal reservoirs, violating FIFO queue dynamics and shifting the congested branch of the fundamental diagram.

### Architectural Synthesis: Upgrading SeepageRL into `SeepageWM-CalQL`

```text
[Offline Dataset & LLM Dynamics Grounding]
                    |
                    v
Heterogeneous Seepage Traffic
   --> [Seepage-GPI Encoder: Lateral Area Occupancy + Neighbor Attention]
   --> [Cal-QL Envelope Policy (Preference Vector w + CMDP Safety Costs)] <--> [Ensemble World Model (Physics Priors + Imagined Rollouts)]
   --> [TSLU Safety Shield] --> Signal Phase Command
   --> [Counterfactual Auditor (from Ensemble World Model)] --> Operator Audit Trace
```

#### Paradigm 1: Constrained Multi-Objective Offline-to-Online RL (`Cal-QL + RLPD + Envelope MOQ + CMDP`)
- **Offline Traffic RL Precedents:**
  - `DataLight` (Zhang et al., ECML PKDD 2026): TD loss + eigensubspace regularization + CQL on Fixed-Time (`COD`) and mixed logs (+13.6% on NY1, +11.5% on NY2 under MOD over BCQ).
  - `OffLight` (Bokade & Jin, 2025): GMM-VGAE neighbor modeling + combined Importance Sampling and Return-Based Prioritized Sampling ($w_{\text{combined},t}^k = w_{\text{IS},t}^k \times w_{\text{RBPS}}^k$), cutting travel time by up to 7.8% and queue length by 11.2% across Jinan/Hangzhou/Manhattan, though limited by distribution shifts and no hard online safety guarantees.
- **Preventing the Offline-to-Online Unlearning Dip:**
  - Naive fine-tuning of pessimistic `CQL` suffers an unlearning dip because underestimated in-distribution Q-values make suboptimal exploratory actions temporarily attractive.
  - **`IQL` (ICLR 2022):** Avoids out-of-distribution action queries via asymmetric expectile regression ($\tau \in [0.5, 1)$): $L_V(\psi) = \mathbb{E}_{(s,a)\sim\mathcal{D}}[L_2^\tau(\bar{Q}_\theta(s,a) - V_\psi(s))]$, $L_2^\tau(u) = |\tau - \mathbb{I}(u < 0)| u^2$, plus Huber loss corruption resilience (ICLR 2024).
  - **`Cal-QL` (NeurIPS 2023):** Bounds CQL's push-down regularizer against the behavior policy's return $V^\mu(s)$ by pushing down $\max(Q(s,a), V^\mu(s))$ rather than $Q(s,a)$ (lifting normalized scores 44 -> 90 / +106.9% across 9/11 benchmarks). Pair with **`RLPD` (ICML 2023)** (**50:50 symmetric sampling** between offline and online replay buffers + critic `LayerNorm`) to stabilize Q-scales during live adaptation.
- **Compact Envelope MOQ + Dual Lagrangian CMDP:**
  - Single preference-conditioned vector critic $\mathbf{Q}(s,a,\boldsymbol{\omega};\theta) \in \mathbb{R}^m$ over $\boldsymbol{\omega} \in \Omega$ via Yang et al. (NeurIPS 2019) **Envelope MOQ-Learning**:
    $$(H\mathbf{Q})(s,\boldsymbol{\omega}) := \arg_{\mathbf{Q}}\sup_{a \in \mathcal{A},\, \boldsymbol{\omega}' \in \Omega} \boldsymbol{\omega}^\top \mathbf{Q}(s,a,\boldsymbol{\omega}'), \qquad (T\mathbf{Q})(s,a,\boldsymbol{\omega}) := \mathbf{r}(s,a) + \gamma \mathbb{E}_{s'}[(H\mathbf{Q})(s', \boldsymbol{\omega})]$$
    optimized via homotopic loss $L(\theta) = (1-\lambda)L_A(\theta) + \lambda L_B(\theta)$.
  - Keep vector reward compact at **$m = 3$**: **`[PCU-Weighted Delay, Seepage Discharge Throughput, HBEFA4 CO2/PMx Emissions]`**.
  - Delegate non-negotiable limits to a **CMDP** with parallel cost Q-heads $Q_{C_k}(s,a;\varphi_k)$ and dual Lagrange multipliers updated by projected gradient ascent:
    $$\lambda_k \leftarrow \max\!\left\{0,\, \lambda_k + \eta_\lambda \left(\hat{J}_{C_k}(\pi_\theta) - \bar{C}_k\right)\right\}$$
    enforcing **(1) downstream spillback events ($C_t^1$)** and **(2) cross-approach / cross-modal starvation disparity ($C_t^2$)** (following Motamed's constrained multi-objective TSC achieving spillback classifier AUC ~0.95 and 15–20% delay reductions), while auditing inter-modal travel-time fairness $\Delta F$ (2W, cars, buses) post-hoc along the Pareto frontier.

#### Paradigm 2: Cross-City Pre-Trained Trajectory & Generalist Models (`Seepage-GPI`)
- Reference foundation/transfer methods: `DTLight` (GPT-2 Decision Transformer offline + `COMPACTER++` low-rank adaptation in 10 online eps / 300 gradient updates/ep, up to +42.6%), `MADT` (March 2026; 37.7%–45.2% emergency vehicle reduction on LightSim), `CrossLight` (KDD 2024; offline trajectory dynamics reconstruction + MAML + Rank-and-Filter replay), `GESA` & `X-Light` (IJCAI 2024 `GPI` + 3-layer Lower Transformer on `(o,a,r)` + 3-layer Upper Transformer over $K$ temporal steps: +7.91% avg / +16.3% peak zero-shot across 7 cities), and `UniTSA` (IEEE TVT 2024).
- **`Seepage-GPI` Geometry-Agnostic Mixed-Traffic Backbone:**
  - Partition carriageway physical width $w$ (m) into $S$ width-normalized lateral strips (e.g., $S=4$ from kerbside 2W/3W to offside fast lane) crossed with longitudinal zones: `0–15 m` stop-line seepage reservoir, `15–60 m` main queue, and `60 m` to $L = V_{\max} t_{\text{duration}}$.
  - Movement token **`Seepage-ATS(l, m)`**:
    $$\text{Seepage-ATS}(l,m) = \left\{\, e_{\text{PCU}}(l,m),\, r_{\text{PCU}}(l,m),\, \rho_A(l),\, \phi_{\text{2W}}^{\text{front}}(l),\, \Delta Q_{\text{PCU}}(l),\, \bar{v}(l) \,\right\}$$
    combining PCU-weighted Efficient Pressure $e_{\text{PCU}}$, Effective Running Vehicles $r_{\text{PCU}}$, 2D area occupancy $\rho_A$, frontal 2W seepage reservoir fraction $\phi_{\text{2W}}^{\text{front}}$, queue-clearing velocity $\Delta Q_{\text{PCU}}$, and mean approach speed $\bar{v}$.
  - Feed `Seepage-GPI` tokens into a **FRAP pairwise competition head** followed by X-Light's **Lower Transformer** over $|N_i| \le 5$ neighbors (where `CoLight` showed attention peaks).

#### Paradigm 3: Physics-Informed Traffic World Models & Causal Counterfactual MBRL
- Precedents: `DreamerV3` (symlog RSSM, two-hot discrete critic, KL free-bits, unimix categoricals); `arXiv:2608.17739` (2026 probabilistic offline ensemble trained on ~1M SUMO transitions with macro-micro conservation + disagreement penalty to truncate unreliable imagined rollouts); conformal safety wrappers (`arXiv:2602.04821`).
- **`ACTTIME` (2026) Three-Level Counterfactual Audit:** Showed factual MSE alone does not imply counterfactual accuracy (25-D obs, 24-step history, 12-step rollout @ 10s on SUMO Cologne1 had **18.6%** ranking reversal between factual accuracy and Effect NMAE, and **29.4%** / 17.3% on SUMO between Effect NMAE and closed-loop ranking). SeepageRL must train its world model with decoupled history grounding and open-loop rollouts audited at all 3 levels:
  1. Factual MAE
  2. Counterfactual Effect NMAE vs. SUMO ground-truth branching
  3. Closed-loop decision regret / ranking reversal
- **`XGate` + `FELight` World-Model Counterfactual Auditor:** Probabilistic ensemble $M = \{M_1, \dots, M_K\}$ simulates counterfactual rollouts $\hat{\tau}^{(a')} = M(s_t, a')$ for every admissible phase $a'$, computing multi-objective regret $\Delta\hat{\mathbf{R}}(a^*, a')$, Integrated Gradients state attributions, and epistemic uncertainty $\sigma_M^2(s_t, a')$ (whose 1-Wasserstein fidelity bounds scale with model error & Lipschitz $L_M$).

#### Paradigm 4: Sim-to-Real Dynamics Grounding & Safety Shields (`0 ms` Runtime Overhead)
- Avoid slow per-step online LLMs (`LLMLight` / `LightGPT`).
- Use **offline LLM dynamics/curriculum grounding** (`PromptGAT` AAAI 2024: offline CoT dynamics priors via forward model $f_\phi^+$ & inverse model $h_\phi^-$ yielding $\hat{a}_t = h_\phi^-(s_t, f_\phi^+(s_t, a_t))$; `cMALC-D` 2025: quantized Qwen2.5-7B-Instruct via vLLM *between* MARL phases; `EvoSignal` Oct 2026).
- Optional vision branch if roadside cameras exist (`VLMLight` NeurIPS 2025 dual-branch; `VLALight` Sept 2026 0.5B @ 224 ms on RTX 4090; `Traffic-VL + SynTra-V` Nov 2026).
- **Mandatory Hardware Shield (`TSLU` / `NTCIP 1202 v02` 2D MMU):** Every RL recommendation must pass through a deterministic shield (`LemgoRL` TSLU / `NTCIP 1202` HILS ~1 ms middleware) enforcing conflict matrices, min/max greens, yellow, and all-red clearances.

### Comparative Paradigm Selection Matrix (`SeepageRL v2`)

| Paradigm Family | Representative SOTA | Novelty Ceiling (2026–2027) | Data / Sim Requirement | Control Latency | Seepage & Mixed-Traffic Fit | Target Venues |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard Online Model-Free** | IDQN, FRAP, Adv-CoLight, MAPPO | Low (saturated baseline) | 100k–500k online steps | 1–5 ms | Weak without lane-less width/area encoding | Baselines only |
| **Constrained MO Offline-to-Online RL** | DataLight, OffLight, Cal-QL, Envelope MOQ, CMDP | **High** (first seepage MO-CMDP offline-to-online) | 1M–10M mixed transitions + 10–50 online eps | 2–8 ms | **Excellent** (delay/seepage/emission Pareto + spillback safety) | NeurIPS, ICML, KDD, IEEE T-ITS |
| **Cross-City Trajectory & Generalists** | DTLight, CrossLight, GESA, X-Light (TonT), UniTSA | **High** (with continuous `Seepage-GPI`) | 10M–50M transitions across $\ge 6$ cities/topologies | 5–20 ms (distilled / LoRA) | **High** (replaces discrete lanes with lateral area strips) | KDD, ICLR, AAAI, TR-C |
| **Physics-Informed World Models & Causal MBRL** | DreamerV3-TSC, Ensemble WM, Conformal WM, ACTTIME | **Very High** (causal counterfactual audit + uncertainty) | 1M–10M transitions (factual logs suffice) | 10–40 ms (ensemble / latent rollout) | **Excellent** (captures non-FIFO seepage & epistemic risk) | NeurIPS, ICML, ICLR, TR-C |
| **Sim-to-Real Grounding & Foundation Hybrids** | PromptGAT, cMALC-D, VLMLight, VLALight, Traffic-VL | **High** (strongest as offline curriculum/grounding or dual-branch) | Real calibration + 100k–1M transitions | 0 ms extra (offline LLM) / 224 ms (VLA) / 9–12s (VLM) | Moderate-High (needs photorealistic renderer for vision) | AAAI, NeurIPS, CVPR, IEEE T-ITS |

**Strategic Selection:** Build **`SeepageWM-CalQL`** combining **Paradigm 1 + Paradigm 2 (`Seepage-GPI` + FRAP + Lower-Transformer) + Paradigm 3 (Physics-Informed Ensemble WM + ACTTIME Counterfactual Auditor)**, paired with **offline LLM curriculum/dynamics grounding** (`cMALC-D` / `PromptGAT`) and the **deterministic TSLU safety shield**.

---

## 2. Data Scale, Trajectory Budgets, and Real-World vs. Synthetic Datasets

### Empirical Data-Scale Benchmarks Across RL-TSC
- `DataLight`: `<5,000` expert tuples failed; stable offline training used `100,000` tuples (`10` eps/flow × `20k` each); cyclical Fixed-Time (`COD`) gave `11,240` transitions/ep @ `dt = 20s`.
- `CrossLight`: Last `50` converged epochs/city × `18,000` steps/intersection/city (`dt = 10s`).
- `DTLight`: Fine-tunes online adapters in `10` episodes (`300` gradient updates/ep).
- 2026 SUMO mixed-traffic world model (`arXiv:2608.17739`): **~1M offline transitions**.
- `cMALC-D`: `500` eps × `360` steps = **`180,000` steps/curriculum phase**.
- Motamed CMDP D3QN: **`500` training hours** (`500` eps) + `50` test eps.

### Exact Trajectory, Storage, RAM & CPU Budgets (`dt = 10s`, 360 trans/int-hr)
Per-intersection transition schema (`Seepage-ATS`):
- `s_t` + `s_{t+1}`: `2 × (8 movements × 6 features + 8-D active phase + 4-D timing/spillback)` = `2 × 60 float32` = **480 B**
- Action (`4 B`) + valid mask (`8 B`) + reward vector (`12 B`) + 2-D CMDP cost (`8 B`) + preference vector (`12 B`) + done/trunc flags (`2 B`) + metadata (`16 B`)
- **Totals:** **542 B raw (`544 B` aligned FP32)**, **302 B (FP16)**, or **1,582 B** appending `4 × 20 × 4` FP16 spatial BEV occupancy grids.

Multiprocessing `libsumo` `SL2015` sizing (`lat_res = 0.6 m`, step `0.5 s`, 85% parallel efficiency):
- **Isolated 4-leg junction:** `24 s` wall-clock per 1-hr episode/core (**15 RL-trans/s/core**, ~`350 MB` RAM/worker) -> `10M` transitions = `27.23h` (8 cores) / `13.62h` (16c) / `6.81h` (32c) / `3.40h` (64c).
- **4×4 Grid (16 junctions):** `180 s` wall-clock per 1-hr episode/core (`5,760` trans/ep = **32 RL-trans/s/core**, ~`850 MB` RAM/worker) -> `10M` transitions = `12.77h` (8c) / `6.38h` (16c) / `3.19h` (32c) / `1.60h` (64c).
- **Storage across tiers (`1M / 5M / 10M / 50M`):**
  - Vector-FP32 Memmap (raw): `0.51 / 2.53 / 5.07 / 25.33 GB`
  - Blosc-compressed Zarr (~2.2x): `0.23 / 1.15 / 2.30 / 11.51 GB` (`10M = 2.30 GB`)
  - With `4x20x4` FP16 BEV Grid Zarr: `0.59 / 2.95 / 5.89 / 29.47 GB`
- **Target Corpus:** **`SeepageRL-10M` (10M transitions = 27,778 intersection-hours)** — generated in ~**5.0 wall-clock hours** on 32 CPU cores (~3.40h for 5M isolated/corridor + ~1.60h for 5M `4x4` grids).

### Stratified Behavior-Policy Mixture for `SeepageRL-10M`

| Behavior Policy Tier | Share | Transitions | Controller Source | Scientific Role in Offline Learning |
| :--- | :---: | :---: | :--- | :--- |
| **1. Legacy Cyclical & Actuated** | 25% | 2.5M | Webster Fixed-Time + SUMO Actuated / NEMA | Mirrors municipal deployment logs (`COD`); anchors Cal-QL $V^\mu(s)$. |
| **2. Seepage-Aware Heuristics** | 30% | 3.0M | SOTL + Efficient-MP + PCU-weighted Advanced-MP | High-throughput stabilizing trajectories across regimes without RL overfitting. |
| **3. Multi-Profile RL Checkpoints** | 30% | 3.0M | Medium + Expert SeepageRL/FRAP/CoLight swept across $\boldsymbol{\omega}$ | Supplies high-return Pareto trajectories for trajectory stitching. |
| **4. Exploratory & Extreme Stress** | 15% | 1.5M | $\varepsilon$-greedy ($\varepsilon \in [0.1, 0.3]$) + `T-REX` incidents & lane blockages | Populates counterfactual actions & spillback recovery transitions for world model & CMDP. |

### Real-World vs. Synthetic Dataset Inventory & Co-Training Ratio
*(Plain caveat: no open real-world dataset contains closed-loop Indian non-lane signal control logs; open datasets provide micro-physics calibration, demand priors, and leaderboard baselines.)*

| Dataset | Location & Scale | Heterogeneity & Seepage | Resolution / Access | Exact Role in SeepageRL v2 |
| :--- | :--- | :--- | :--- | :--- |
| **Chennai Mixed-Traffic** (Kanagaraj et al., TRR 2015) | Saidapet arterial (`245m x 11.2m`), `3,005` veh, `30 min` (`6,010 vph`) | `2,078` leader-follower pairs (`1,099` 2W, `623` cars, `249` 3W, `107` bus/truck); lateral overlap | `0.5s` (`111,629` obs); academic portal (`toledo.net.technion.ac.il`) | **Primary SL2015 micro-physics calibration** (lateral accel, transverse placement, staggered following). |
| **pNEUMA Drone Swarm** (Barmpounakis & Geroliminis, TRC 2020) | Central Athens (`1.3 km^2`, ~`500k` trajectories, `58` bus stations) | Urban signalized `2W` filtering past lane-bound cars | `25 Hz` (`23.97 FPS`); CC BY 4.0 / BY-NC 4.0 EPFL portal | **Signalized seepage validation** (reconstruct pre-timed cycles; calibrate frontal 2W reservoir). |
| **Indian Aerial & Arterial Sets** (`JATAYU v1.0`, `IITG Delhi`, `BMD-45`) | `JATAYU`: `215k` boxes/~`30k` imgs; `IITG`: `>36k` veh / `~9M` pos | `10` Indo-HCM classes; non-linear speed-density bands | Open GitHub/HF (verify IITG release) | Macroscopic speed-density envelopes & modal priors. |
| **Indo-HCM (2017)** (CSIR-CRRI + IITs/NITs) | Pan-India national highway capacity manual (Ch. 6) | Dynamic PCU (Chandra), Stream Equivalency $S_e$, piecewise $SF_0(w)$ | Published standard | **Mandatory macroscopic capacity validation oracle** across widths `3.5–12.0 m`. |
| **UTD19 & Caltrans PeMS / LargeST** | `UTD19`: 41 cities, `23,767` detectors (`>271M` rec); `PeMS`: CA | Homogeneous / no HV splits | 3–5 min (`UTD19`), 30s–5 min (`PeMS`) | Extract realistic diurnal NHPP $\lambda(t)$ surge shapes & cross-city surge priors. |
| **inD** (RWTH Aachen) | 4 German urban intersections (`>13,500` trajectories) | Mixed motorized + VRUs, lane-disciplined | `25 Hz`; non-commercial academic | Secondary contrast (`LBHO` vs. `LLHE`). |
| **RESCO & LibSignal** | Cologne, Ingolstadt, Salt Lake, Jinan (12), Hangzhou (16), NY (48/196), Atlanta, LA | Standard benchmark layouts & real camera/taxi OD | Open GPL-3.0 / CC BY-NC-SA | Mandatory apples-to-apples leaderboard baselines (`LBHO` and seepage-injected `LLHE`). |

- **Co-Training Split (`MetaGenSim` Oct 2026 principle):**
  1. **100%** real-world empirical anchoring of vehicle kinematics, modal splits, diurnal curves, and `SL2015` parameters.
  2. Proposed **20% real-calibrated / 80% targeted stochastic & generative corpus split** (explicitly ablated in Phase 4).
  3. **50:50 RLPD** symmetric mini-batch mixing during target online adaptation.

---

## 3. Architectural Design of Synthetic Traffic Data Generation in Python

### Four-Tier Synthetic Generation Paradigm Comparison

| Tier | Python Stack | Realism & Seepage Fidelity | OOD Controllability | Compute Cost | Key Failure Modes / Reviewer Objections |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Tier A: Ad-Hoc Uniform** | Naive `randomTrips.py -p`, constant rates | Very Low (stationary, zero platooning) | Low (scalar scaling) | Negligible (`<1s`) | Triggers RESCO synthetic-grid bias; collapses under surges. |
| **Tier B: Statistical Stochastic** | NumPy/SciPy Lewis-Shedler NHPP, Weibull + Cowan M3, Dirichlet perturbations | Medium–High (rush surges, 2W bunching, camera noise) | **Very High** (interpretable analytical DR & curricula) | Very Low (`~10ms`/XML) | Misses nonlinear spatial-temporal network route correlations without OD priors. |
| **Tier C: Calibrated Micro-Physics** | Eclipse SUMO `SL2015` via parallel `libsumo` + HBEFA4 + `GEH`/`SQV`/`Indo-HCM` gate | **High** (emergent 2W seepage, virtual lanes, spillback) | High (`T-REX` incident injection, Krauss/IDM) | Moderate (~3–7h for 10M on 32c) | Uncalibrated SL2015 breaks realism; `lat_res < 0.5m` slows sharply; multi-threaded `libsumo` crashes (use OS processes). |
| **Tier D: Deep Generative Flows** | PyTorch WGAN (`GeneraLight`), Physics-Constrained CFM, Physics-Informed CVAE (`lambda = P*d`) | Very High for macro OD & route matrices (needs micro-sim for signal closed-loop) | **Very High** (Wasserstein `epsilon`, STL-guided OOD) | Moderate (~4 GPU-h pretrain, fast sample) | Pure GANs suffer mode collapse (`DoppelGANger` 87% collapse); unconstrained outputs break conservation/non-negativity. |

### Mathematical Foundations & Quantitative Validation Benchmarks

#### 1. Stochastic Arrivals, Bunching & Domain Randomization (`Tier B`)
- **Non-Homogeneous Poisson Process (NHPP) via Lewis-Shedler Thinning:**
  $$\lambda(t) = \lambda_{\text{base}} + \sum_{m=1}^{M} \lambda_m \exp\!\left(-\frac{(t - \mu_m)^2}{2\sigma_m^2}\right)$$
  Draw candidates from homogeneous $\lambda_{\max} = \sup_{t\in[0,T]}\lambda(t)$, accept with probability $\lambda(t)/\lambda_{\max}$. *(Benchmark: $\lambda_{\text{base}}=400$ veh/hr peaking at `1,800` at $t=1800$, $\sigma=600$s has exact analytical expectation `983.3 veh/hr` -> 100 MC check `992.9 +/- 30.9`, Fano `0.963`).*
- **Weibull & Cowan M3 Platoon Headways:**
  - Weibull $k$ controls dispersion ($\text{CV} = \sqrt{\Gamma(1+2/k)/\Gamma(1+1/k)^2 - 1}$): $k=0.6 \Rightarrow \text{CV}=1.758$ (bursty), $k=1.0 \Rightarrow 1.000$ (Poisson), $k=2.0 \Rightarrow 0.523$ (metered).
  - **Cowan M3** (preferred for Indian mixed traffic below ~400 PCU/hr) splits into bunched fraction $(1-\alpha)$ at minimum headway $\tau$ and free fraction $\alpha$ following shifted exponential rate $\lambda = \frac{\alpha q}{1 - \tau q}$:
    $$F(h) = \begin{cases} 0, & h < \tau \\ 1 - \alpha \exp(-\lambda(h-\tau)), & h \ge \tau \end{cases}, \qquad \mathbb{E}[H] = \tau + \frac{\alpha}{\lambda} = \frac{1}{q}$$
    At $q = 1200$ veh/hr, $\tau = 1.2$s: $\mathbb{E}[H] = 3.000$ s identically while CV sweeps `1.428` (70% bunching) to `0.600` (0% bunching).
- **OD & Modal Perturbations + `LemgoRL` Sensor DR:**
  - Perturb $OD'_{ij}(t) = OD_{ij}(t)\cdot \xi_{ij}$; sample modal shares via **Dirichlet** centered on Indian urban mix (`45% 2W @ 0.30, 15% 3W @ 0.80, 28% Car @ 1.00, 12% Heavy @ 2.20` -> `~0.799 PCU/veh`, so `1,800 veh/hr = 1,438 PCU/hr`).
  - `LemgoRL` sensor & dynamics DR: car-following `UD({Krauss, IDM})`, volume scale `~ U(0.85, 1.18)`, camera miss / false-positive / wave noise `eta_queue, eta_queue,pos, eta_wave ~ U(0, 0.06)`, wait-time dropout `eta_wait ~ U(0, 0.10)`.

#### 2. Calibrated SUMO `SL2015` Priors & Statistical Validation Gate (`Tier C`)
Set `--lateral-resolution` to evenly divide approach width (e.g., `0.6 m` for `3.6 m` lanes -> 6 sublanes, or `0.5`/`0.7 m` for `3.5 m` Indian lanes). Initial calibration priors (to refine against Chennai & pNEUMA during Phase 0):

| Vehicle Class (`vType`) | Length × Width (m) | Typical Share | `minGapLat` Prior (m) | `latAlignment` (LHT) | `lcSublane` / `lcPushy` / `lcAssertive` | `lcImpatience` / `sigma` | `HBEFA4` Emission Family |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`moto_2w`** | 1.8 × 0.60 | 35–55% | 0.10–0.25 | arbitrary / compact | 0.2 / 0.85 / 0.85 | 0.8 / 0.6 | HBEFA4 4-stroke / 2-stroke MC & Moped |
| **`auto_3w`** | ~3.2 × 1.40 | 10–20% | 0.20–0.35 | left / compact | 0.6 / 0.65 / 0.70 | 0.6 / 0.5 | HBEFA4 light petrol / CNG proxy |
| **`car`** | 4.0 × 1.60 | 20–35% | 0.30–0.50 | center / nice | 1.0 / 0.35 / 0.45 | 0.3 / 0.5 | HBEFA4 `PC_petrol_Euro-4..6d` |
| **`lcv`** | 5.0 × 1.90 | 3–8% | 0.40–0.60 | center / left | 1.2 / 0.20 / 0.30 | 0.2 / 0.4 | HBEFA4 LCV petrol/diesel |
| **`bus_hv`** | 10.3×2.50 / 7.5×2.50 | 4–10% | 0.40–0.70 | left / center | 1.5 / 0.10 / 0.20 | 0.1 / 0.4 | HBEFA4 Urban Bus / HGV |

*(Verify exact installed SUMO `HBEFA4` subsegment strings locally before generating `.rou.xml`; note HBEFA4 removes aggregated `HDV` classes and uniquely models non-exhaust `PMx`.)*

- **Automated Statistical & Physics Validation Gate:**
  - $\text{GEH} = \sqrt{2(M - C)^2/(M + C)} < 5.0$ on $\ge 85\%$ of links, paired with symmetric **`SQV`**:
    $$\text{SQV} = \frac{1}{1 + \sqrt{\frac{(M-C)^2}{f \cdot C}}} \in [0, 1]$$
    ($f=1{,}000$ hourly links, $10{,}000$ daily, $30$ trip travel times; `>0.90` very good, `>0.85` good, `>0.80` acceptable).
  - **`Indo-HCM 2017` Saturation Flow Gate:** $SF = USF_0(w)\cdot w \cdot f_{bb} \cdot f_{br} \cdot f_{is}$ where base $USF_0(w)$ is `630 PCU/hr/m` ($w < 7.0\text{ m}$), `1140 - 60w` ($7.0 \le w \le 10.5\text{ m}$), `500 PCU/hr/m` ($w > 10.5\text{ m}$) — at $w=7.0\text{m}$, `Indo-HCM` gives `5,040 PCU/hr` (+37% over legacy linear `IRC:SP-41` `3,675 PCU/hr`), validated alongside empirical 2W seepage ratio $R_s$.

#### 3. Deep Generative OOD Flow Synthesis (`Tier D`) & 3-Layer Pipeline (`seepage_gen`)
- **Deep Generative Modules:** `GeneraLight`-style 1D WGAN ($\epsilon \in \{0, 0.005, 0.01, 0.05, 0.1\}$ Wasserstein-distance OOD sweeps), **Physics-Constrained Conditional Flow Matching (`CFM`)** ($v_\epsilon(x,t,c)$ trained on straight paths $u_t(x|x_0,x_1) = x_1 - x_0$ with non-negativity + capacity conservation projection), and Physics-Informed `CVAE` ($\lambda = Pd$) when OD matrices are missing.
- **3-Layer Package Structure (`seepage_gen/`):**
  1. `seepage_gen/macro_od.py`: Loads empirical seeds -> samples flow matrices via CFM / WGAN -> enforces non-negative feasible counts.
  2. `seepage_gen/arrival_synth.py`: NHPP Lewis-Shedler thinning + Cowan M3/Weibull headways + Dirichlet modal splits -> `.rou.xml` + per-episode DR & `T-REX` configs.
  3. `seepage_gen/sim_worker.py`: Spawns $W$ OS processes (strictly 1 `libsumo` instance/process), uses variable subscriptions (up to `50,000 veh/s`), reuses net via `traci.load()`, checks `GEH`/`SQV`/`Indo-HCM` gate ($\pm 15\%$ on $SF_0(w)$ & positive $R_s$), writes lock-free Zarr chunks -> `Minari` snapshots.

---

## 4. Complete Software & Zero-Bottleneck Observability Stack

### Three Hot-Path Bottlenecks to Eliminate
1. **Host-to-Device GPU Syncs:** Calling `.item()`, `.cpu()`, `.numpy()`, `print(loss)`, or `torch.cuda.synchronize()` inside gradient loops stalls CUDA and forces `torch.compile` graph breaks (>50% throughput drop).
2. **GUI / Socket TraCI Overhead:** Coupling `sumo-gui` or socket `traci` incurs 10x–50x slowdown vs. headless `libsumo`.
3. **Serialized HDF5 I/O Locks:** 32–64 workers writing shared non-SWMR HDF5 contend on a single writer lock.

### Decoupled Four-Plane Stack (`<2%` Overhead Budget)

```text
[Parallel libsumo Workers] --> [TorchRL Memmap & Zarr Store] --> [Compiled PyTorch GPU Trainer (On-Device Metrics)]
                                             |
                       [Shared Mem Weights / Pinned Async Copy / ZeroMQ Drop-Oldest]
            +--------------------+--------------------+--------------------+
            v                    v                    v                    v
   Plane 1: Data QA     Plane 2: Shadow UI   Plane 3: Telemetry   Plane 4: Neural Internals
  (Polars + DuckDB      (Dedicated CPU ->    (Aim + W&B +         (Gated Probe Pass every 2k:
   + Plotly HTML)        Rerun + Viser UI)    TensorBoard Prof.)   ReDo, GraMa, srank, DfI, Ent.)
```

| Stack Layer | Primary Choice | Alternatives Considered | Rationale |
| :--- | :--- | :--- | :--- |
| **RL Engine & Vectorization** | PyTorch 2.x (`torch.compile(mode="reduce-overhead")`) + TorchRL (`ParallelEnv`, `TensorDictReplayBuffer`, `OfflineToOnlineReplayBuffer`) | Ray RLlib, CleanRL, SB3, Tianshou | TorchRL supports `worker_affinity`, `SharedMemWeightSyncScheme`, `LazyMemmapStorage` without Ray overhead; keep learner loops CleanRL-readable. |
| **Offline & Replay Storage** | Zarr (parallel staging) -> Minari (`HDF5`/`Parquet`) + TorchRL `LazyMemmapStorage` | Plain HDF5, RLDS, CSV/Pickle | True multi-worker parallel chunk writes + framework-agnostic Minari release format. |
| **Synthetic Data QA (Plane 1)** | Polars + DuckDB + Plotly/uPlot HTML | Pandas + Matplotlib | Fast out-of-core Arrow/Zarr Q-Q, Indo-HCM FDs, GEH/SQV heatmaps post-batch. |
| **Live Traffic & Control UI (Plane 2)** | `rerun-sdk` (Arrow gRPC port `9876`, `.rrd`) + `viser` (Python WebSocket sliders/gizmos) | Foxglove, MeshCat, FastAPI+React | Scrub backwards across counterfactual branches in Rerun; sweep $\boldsymbol{\omega}$ and inject incidents interactively in Viser (`FastAPI+Redis` only if multi-user portal needed later). |
| **Experiment & Scalar Tracking (Plane 3)** | Aim (self-hosted high-frequency) + W&B (paper sweeps/reports); TensorBoard for `torch.profiler` | MLflow, ClearML, Comet | Local unlimited Aim queries + W&B sweep dashboards + Chrome profiler traces. |
| **IPC & Backpressure Shield** | ZeroMQ (`PUB/SUB`, `CONFLATE=1` / bounded HWM) + PyTorch Shared Memory | REST polling, blocking queues | Slow UI viewers drop stale frames cleanly and never stall training workers. |

### Four-Stage Zero-Stall Instrumentation & Neural Plasticity Probes
1. **On-Device Scalar Accumulation ($N_{\log}=500$):** Accumulate GPU buffers purely on device (`td_loss, cql_penalty, q_mean, q_std, grad_norm, lambda_dual`); every `500` updates run fused `torch._foreach_norm`, enqueue non-blocking `host_pinned.copy_(..., non_blocking=True)` on secondary CUDA stream + `torch.cuda.Event` -> background thread flushes to Aim/W&B/Rerun.
2. **Gated Uncompiled Probe Pass ($N_{\text{diag}}=2,000$):** Run read-only diagnostic forward/backward over a fixed 256-sample validation batch through an uncompiled wrapper sharing weights (zero `torch.compile` graph breaks) to log histograms and deep RL plasticity metrics:
   - **$\tau$-Dormant Neuron Ratio (Sokar et al., ICML 2023):** $s_i^\ell = \frac{\mathbb{E}|h_i^\ell(x)|}{\text{mean layer } |h^\ell|} \le \tau$; trigger selective **`ReDo` neuron re-initialization** if $>15\%$.
   - **Gradient Capacity Score (`GraMa`, NeurIPS 2025):** Measures gradient norm density on non-ReLU/residual layers (`SiLU`/`GELU` Transformers & RSSMs).
   - **Effective Feature Rank ($\text{srank}_{0.01}$, Kumar et al., ICLR 2021):** Detects implicit under-parameterization under high replay ratios (triggers `LayerNorm` / lower UTD).
   - **Weight Norm, Orthogonality (`DfI(W) = ||W^T W - I||_F^2`), & Q-Scale:** Monitors Hessian conditioning and `Cal-QL` handover stability.
   - **Spatial Attention Entropy:** Shannon entropy of `Seepage-GPI` / Lower-Transformer neighbor weights.
3. **Isolated Shadow Evaluator (1 dedicated CPU core):** Runs `libsumo` `SL2015` live every `500–1,000` updates pulling weights via `SharedMemWeightSyncScheme`, streaming bounding boxes, seepage trails, Pareto coordinates, & regret bars to Rerun/Viser.
4. **Hardware Profiling Gate:** Verify `<2%` overhead before sweeps using NVIDIA `nsys`, `torch.profiler`, and NUMA pinning (`numactl` on multi-socket Linux servers).

---

## 5. Six-Month (24-Week) Roadmap, Compute Sizing & Publication Strategy

### Reference Compute Budget (Modeled for `32-Core CPU + 1x RTX 4090/A100 80GB`)
- **Total:** **4,110 CPU-core-hours** (~5.4 continuous days on 32c / ~2.7 days on 64c), **236.2 GPU-hours** (~9.8 GPU-days sequential, ~5–6 wall days overlapped/2xGPU), **80 GB storage**:
  - Phase 0 (W1–3): `0` / `0` / `0`
  - Phase 1 (W4–7): `400 CPU-core-hrs` (`9.7%`), `4.0 GPU-hrs` (`1.7%`), `15 GB`
  - Phase 2 (W8–12): `230 CPU-core-hrs` (`5.6%`), `28.8 GPU-hrs` (`12.2%`), `12 GB`
  - Phase 3 (W13–17): `1,896 CPU-core-hrs` (`46.1%`), `118.5 GPU-hrs` (`50.2%`), `25 GB`
  - Phase 4 (W18–21): `1,584 CPU-core-hrs` (`38.5%`), `85.0 GPU-hrs` (`36.0%`), `28 GB`
  - Phase 5 (W22–24): Packaging & manuscripts (`0`)

### Phased Gates & Deliverables
- **Phase 0 — Codebase Refactor & Calibrated `SL2015` Physics Engine (W1–3):** Wrap modular simulator + `libsumo` `SL2015` + HBEFA4 + deterministic TSLU matrix (`3s` Y / `2s` AR) in Gymnasium/TorchRL env. Calibrate against Chennai & pNEUMA (`Exit Gate`: $\ge 85\%$ links `GEH < 5` & `SQV >= 0.85`; saturation within $\pm 10\%$ of `Indo-HCM` across $w \in \{3.5, 7.0, 10.5\}\text{ m}$; zero concurrency crashes on 32-core `libsumo`).
- **Phase 1 — Hybrid Synthetic Generator & `SeepageRL-10M` (W4–7):** Build `seepage_gen` (`NHPP`, `Cowan M3`/`Weibull`, `Dirichlet`, `Physics-Constrained CFM`, `GeneraLight WGAN`, `LemgoRL`/`T-REX`). Generate `10M` transitions (`5M` isolated/corridor + `5M` `4x4` grid) -> Zarr -> Minari (`Exit Gate`: zero NaNs, exact headway CVs, calibrated seepage ratios $R_s$).
- **Phase 2 — Core `SeepageWM-CalQL` & Zero-Bottleneck Observability (W8–12):** Implement `Seepage-GPI + FRAP/Lower-Transformer`, `Cal-QL + Envelope MOQ + Lagrangian CMDP`, `K=5` Physics-Informed World Model + causal counterfactual auditor, and 4-plane observability (`<2%` overhead). Pre-train 5 seeds offline (`Exit Gate`: offline beats every dataset behavior policy; Cal-QL eliminates CQL dip; dormant ratio `<10%`).
- **Phase 3 — Offline-to-Online Fine-Tuning, Multi-City Transfer & 12-Baseline Suite (W13–17):** 10-seed online fine-tuning (`50:50 RLPD`, `cMALC-D`, `PromptGAT`), zero-shot + 10-ep `COMPACTER++/LoRA` transfer to irregular RESCO Cologne/Ingolstadt + unseen 3/5-leg Indian corridors vs `12` baselines (`Exit Gate`: significant `rliable` IQM ATT, spillback compliance, Pareto hypervolume across both `LBHO` & `LLHE`).
- **Phase 4 — Stress Tests, 8-Point Ablations & Statistical Precipice Audit (W18–21):** Run 8-point ablation suite + `T-REX` + `Sim2Signal` 4-gap + `ACTTIME` 3-level counterfactual audit (`1,000` live branching points), aggregated via **`rliable`** (`10` seeds: IQM, 95% stratified bootstrap CIs, Performance Profiles, Probability of Improvement).
- **Phase 5 — Artifact Packaging & Dual-Venue Submission (W22–24):** Docker/Singularity + pinned deps + Minari/HF dataset w/ **Croissant 1.1 JSON-LD + Gebru Datasheet** + `.rrd` Rerun interactive artifacts + manuscripts.

### Complete Baseline & Ablation Design
- **12 Baselines (under identical TSLU hardware shield):**
  - *(1–4) Classical Engineering:* Webster Fixed-Time ($C_0 = (1.5L+5)/(1-Y)$), SUMO Gap-Actuated / NEMA Ring-and-Barrier, `SOTL` (6 rules), PCU-weighted `Advanced-MP`.
  - *(5–8) Online Model-Free RL:* `IDQN`, `FRAP`, `Advanced-CoLight`, `MAPPO` (w/ PopArt normalization).
  - *(9–12) Offline / Cross-City / World-Model RL:* `DataLight`, `OffLight`, `DTLight`, `DreamerV3-TSC`.
- **8-Point Structured Ablation Matrix:**
  1. `w/o Seepage-GPI` (discrete counts vs. continuous strips + frontal 2W reservoir)
  2. `w/o Cal-QL Reference Calibration` (vanilla CQL online fine-tuning)
  3. `w/o 50:50 RLPD Symmetric Sampling` (pure online buffer fine-tuning)
  4. `w/o Envelope MOQ Optimality Filter` (fixed scalarized weights)
  5. `w/o Lagrangian CMDP Constraints` (unconstrained reward vs. spillback/starvation heads)
  6. `w/o Physics-Informed World-Model Supervision` (purely data-driven RSSM)
  7. `w/o Stratified Stochastic & Generative Data + Real/Synth Sweep` (uniform `randomTrips` vs. NHPP/Cowan/CFM + sweep `20/80` split)
  8. `w/o PromptGAT / cMALC-D Dynamics Grounding` (blind DR vs. dynamics-aware grounding under Sim2Signal)
- **Metric Pillars (`10` seeds via `rliable`):**
  - *Efficiency:* Average Travel Time (`ATT`), PCU-weighted control delay, throughput, fixed-window queue length.
  - *Safety, Equity & Emissions:* Spillback violation rate, 2D Time-to-Collision (`2D-TTC`), post-hoc modal fairness $\Delta F$, Pareto Hypervolume over $\boldsymbol{\omega}$, `HBEFA4` `CO2`/`PMx`.
  - *Counterfactual & WM Fidelity:* Factual MAE, Counterfactual Effect NMAE, Offline Decision Regret, Ranking Reversal Rate (`ACTTIME`), epistemic calibration.

### Dual-Publication Strategy & Key Risks
- **Track 1A — Benchmark & Dataset (`NeurIPS Evaluations & Datasets`):** `9 pp` + Croissant 1.1 + RAI + Gebru Datasheet + open license (*"SeepageBench & SeepageRL-10M"*).
- **Track 1B — ML/RL Method (`ICML / ICLR / AAAI / KDD`):** Method focus (*"SeepageWM-CalQL"*).
- **Track 2 — Flagship Journal (`IEEE T-ITS` / `Transportation Research Part C`):** *Editorial safeguard:* explicitly disclose conference lineage per IEEE/Elsevier rules and anchor title, abstract lead, and Figure 1 in **transportation phenomena** (non-FIFO seepage, Indo-HCM validation, HBEFA4 emissions, TSLU/HILS safety compliance) to avoid desk redirection.
- **4 Preemptive Guardrails:**
  1. `SL2015` cost below `0.4 m` -> use `0.6 m` (`0.5 m` for `3.5 m` lanes) + validate sensitivity vs `0.3 m` on 50 test episodes; OS-process `libsumo` (`traci.load()` + `worker_affinity`).
  2. Plasticity collapse / Q-divergence -> LayerNorm + Cal-QL + gated `srank_0.01` & $\tau$-dormant probes + automated `ReDo` (>15%).
  3. Interventional overfitting -> keep 15% exploratory/incident data tier + ACTTIME open-loop training + report ensemble disagreement bounds honestly.
  4. Simulation-only skepticism -> anchor every parameter to Chennai / pNEUMA / Indo-HCM + Sim2Signal / T-REX + parallel RESCO / LibSignal runs.

---

## Works Cited (Blueprint Bibliography `#1–#185`)

1. GitDiagram — `SatyaTejaChukka/adaptive-traffic-signal`: https://gitdiagram.com/satyatejachukka/adaptive-traffic-signal
2. Source Repository: https://github.com/SatyaTejaChukka/adaptive-traffic-signal/
3. SUMO Sublane Model Documentation: https://sumo.dlr.de/docs/Simulation/SublaneModel.html
4. GeneraLight (CIKM 2022): https://jhc.sjtu.edu.cn/~gjzheng/files/papers/cikm2022_generalight/cikm2022_generalight_paper.pdf
5. GEH statistic (Wikipedia): https://en.wikipedia.org/wiki/GEH_statistic
6. Saturation Flow at Signalized Intersections in Mixed Traffic (ResearchGate): https://www.researchgate.net/publication/351811412_MODELLING_SATURATION_FLOW_AT_SIGNALIZED_INTERSECTIONS_IN_MIXED_TRAFFIC_CONDITIONS_ARTIFICIAL_NEURAL_NETWORK_APPROACH
7. pNEUMA | Open-Traffic Downloads: https://open-traffic.epfl.ch/index.php/downloads/
8. Fitting Empirical Fundamental Diagrams (ResearchGate): https://www.researchgate.net/publication/363563906_Fitting_Empirical_Fundamental_Diagrams_of_Road_Traffic_A_Comprehensive_Review_and_Comparison_of_Models_Using_an_Extensive_Data_Set
9. Indo-HCM 2017 PDF (Scribd reference): https://www.scribd.com/document/410431558/Indo-HCM-2017-pdf
10. Kanagaraj et al. (TRR 2015), Chennai Trajectory Data: https://toledo.net.technion.ac.il/files/2016/01/TRR_KanagarajEtAl_15.pdf
11. Host-to-device syncs — PyTorch DevLog: https://docs.pytorch.org/devlogs/eager/2026-08-11-hidden-h2d-sync/
12. AI Performance Engineering (GPU / LLM Inference): https://bittla.me/ask-ai-performance-engineering.html
13. Rerun SDK: https://rerun.com/
14. High-Performance Visual Interactive Simulation: https://mediatum.ub.tum.de/doc/1795625/1795625.pdf
15. Viser RSS benchmark: https://www.roboticsproceedings.org/rss22/p175.pdf
16. Internal analytical sizing / verification note (`unknown url` placeholder in blueprint)
17. NguenEtAl 2026 (T-REX): https://toledo.net.technion.ac.il/files/2026/09/ETRR_NguenEtAl_26.pdf
18. google-research/rliable: https://github.com/google-research/rliable
19. Sim2Signal (arXiv 2609.01676v2): https://arxiv.org/html/2609.01676v2
20. NeurIPS 2026 Evaluations & Datasets: https://neurips.cc/virtual/2026/loc/atlanta/events/evaluations-datasets-2026
21. ACTTIME (OpenReview): https://openreview.net/pdf/2e70de4262923c236351c6eafcdfa7d0c339c9a7.pdf
22. RESCO (NeurIPS 2021): https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/f0935e4cd5920aa6c7c996a5ee53a70f-Paper-round1.pdf
23. Cooperative MARL (CIKM 2022 MATCS): https://people.engr.tamu.edu/guni/papers/CIKM22-MATCS.pdf
24. LibSignal (arXiv 2211.10649 abstract): https://arxiv.org/abs/2211.10649
25. LibSignal PDF: https://arxiv.org/pdf/2211.10649
26. Chen et al. (2022) Real-world RL for TSC survey: https://ppms.cit.cmu.edu/media/project_files/2022_ATT_The_Real_Deal_RL_for_TSC_OTeQ3pE.pdf
27. Sim2Signal GitHub: https://github.com/DaRL-LibSignal/Sim2Signal
28. Sim2Signal (arXiv 2609.01676 abstract): https://arxiv.org/abs/2609.01676
29. FRAP (Zheng et al., CIKM 2019): https://jhc.sjtu.edu.cn/~gjzheng/files/papers/cikm2019_frap/cikm2019_frap_paper.pdf
30. Efficient Pressure / Advanced-CoLight (arXiv 2112.10107v3): https://arxiv.org/abs/2112.10107
31. RL Traffic Signal Control for Queue (arXiv 2509.21745): https://arxiv.org/html/2509.21745
32. Seepage of Smaller Vehicles under Heterogeneous Traffic: https://www.researchgate.net/publication/275715930_Seepage_of_Smaller_Vehicles_under_Heterogeneous_Traffic_Conditions
33. Modeling Seepage Behavior Using Agent-Based Sim: https://www.researchgate.net/publication/301635579_Modeling_Seepage_Behavior_of_Smaller_Vehicles_in_Mixed_Traffic_Conditions_Using_an_Agent_Based_Simulation
34. Area Occupancy Characteristics (Mallikarjuna & Rao, HKSTS 2006): https://www.hksts.org/en/upload/subpage7/11/self/Mallikarjuna-2006-2-3-223.pdf
35. OffLight (Bokade & Jin, ResearchGate): https://www.researchgate.net/publication/385720580_OffLight_An_Offline_Multi-Agent_Reinforcement_Learning_Framework_for_Traffic_Signal_Control
36. DataLight (arXiv 2303.10828 PDF): https://arxiv.org/pdf/2303.10828
37. DataLight abstract: https://arxiv.org/abs/2303.10828
38. OffLight (arXiv 2411.06601v3): https://arxiv.org/html/2411.06601v3
39. Multi-Agent Cooperative Decision-Making Survey (MDPI Machines): https://www.researchgate.net/journal/Machines-2075-1702/publication/417873470
40. Cal-QL (AlphaXiv): https://www.alphaxiv.org/abs/2303.05479
41. Cal-QL (OpenReview): https://openreview.net/forum?id=GcElvidYSw
42. IQL / Berkeley Deep RL HW5: https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw5.pdf
43. Towards Robust Offline RL (ICLR 2024): https://proceedings.iclr.cc/paper_files/paper/2024/file/43d7bc009cf5171e7af77a91ee4bb890-Paper-Conference.pdf
44. Cal-QL (arXiv 2303.05479): https://arxiv.org/abs/2303.05479
45. RLPD / Efficient Online RL with Offline Data (ICML 2023): https://www.researchgate.net/publication/368304109_Efficient_Online_Reinforcement_Learning_with_Offline_Data
46. Policy Decorator (ICLR 2025): https://proceedings.iclr.cc/paper_files/paper/2025/file/45c361d4117d598d4bb6568b407e9ac9-Paper-Conference.pdf
47. Envelope MOQ-Learning (Yang et al., NeurIPS 2019): http://papers.neurips.cc/paper/9605-a-generalized-algorithm-for-multi-objective-reinforcement-learning
48. C-MORL (arXiv 2410.02236v1): https://arxiv.org/html/2410.02236v1
49. Motamed CMDP Safe Multi-Objective DRL for TSC (SciSpace): https://scispace.com/pdf/constrained-multi-objective-deep-reinforcement-learning-for-z2tdn2n6xbxw.pdf
50. SUMO Emissions Documentation: https://sumo.dlr.de/docs/Models/Emissions.html
51. Fairness-Oriented MORL (arXiv 2507.09311): https://arxiv.org/pdf/2507.09311
52. DTLight (arXiv 2312.07795): https://arxiv.org/abs/2312.07795
53. DTLight HTML: https://arxiv.org/html/2312.07795v1
54. MADT Emergency Preemption (ResearchGate): https://www.researchgate.net/publication/403111206
55. CrossLight (KDD 2024): http://zhoujingbo.github.io/paper/2024CrossLightKDD.pdf
56. X-Light (IJCAI 2024): https://ijcai.org/proceedings/2024/11
57. GESA / Scenario-Agnostic RL for TSC: https://pure.eur.nl/ws/files/184255650/A_General_Scenario-Agnostic_Reinforcement_Learning_for_Traffic_Signal_Control.pdf
58. IJCAI 2024 / 0011: https://ijcai.org/proceedings/2024/0011.pdf
59. arXiv 2404.12090v3: https://arxiv.org/pdf/2404.12090
60. UniTSA (arXiv 2312.05090): https://arxiv.org/abs/2312.05090
61. Universal-Light GitHub: https://github.com/wmn7/Universal-Light
62. NeurIPS 2020 Reference: https://proceedings.neurips.cc/paper/2020/file/29e48b79ae6fc68e9b6480b677453586-Paper.pdf
63. CoLight (CIKM 2019): http://faculty.ist.psu.edu/jessieli/Publications/2019-CIKM-colight.pdf
64. Single-agent DreamerV3 for Adaptive TSC (Scholar-Inbox): https://www.scholar-inbox.com/paper/Li2025ARXIV_Single_agent_Reinforcement_Learning
65. DreamerV3 overview: https://www.emergentmind.com/topics/dreamerv3-algorithm
66. Single-agent RL Model (ResearchGate): https://www.researchgate.net/publication/397223581
67. Physics-Informed Offline MARL WM (arXiv 2608.17739v1): https://arxiv.org/html/2608.17739v1
68. Uncertainty-Aware Conformal Control (arXiv 2602.04821v1): https://arxiv.org/html/2602.04821v1
69. ActTime (arXiv 2610.25764v1): https://arxiv.org/html/2610.25764v1
70. XGate (MDPI Electronics): https://www.mdpi.com/1424-8220/25/7/2183
71. FELight (IEEE CSDL): https://www.computer.org/csdl/journal/tk/2024/09/10471901/1VpXQpAzm0w
72. LLMLight (Scribd): https://www.scribd.com/document/825086715/LLMLight-Large-Language-Models-as-Traffic-Signal-Control-Agent
73. Dual LLM Herald-Guided TSC (arXiv 2511.00136v1): https://arxiv.org/html/2511.00136v1
74. Simulation Case Stats (ResearchGate): https://www.researchgate.net/figure/The-statistics-of-the-simulation-case_tbl2_383693377
75. EvoSignal (arXiv 2610.09563): https://arxiv.org/pdf/2610.09563
76. PromptGAT (AAAI 2024): https://par.nsf.gov/servlets/purl/10525336
77. PromptGAT (AlphaXiv 2308.14284): https://www.alphaxiv.org/abs/2308.14284
78. cMALC-D (arXiv 2508.20818v1): https://arxiv.org/html/2508.20818v1
79. VLMLight (NeurIPS 2025 / AlphaXiv): https://www.alphaxiv.org/abs/2505.19486
80. VLALight (arXiv 2609.30709v1): https://arxiv.org/html/2609.30709v1
81. Traffic-VL + SynTra-V (arXiv 2611.06353v1): https://arxiv.org/html/2611.06353v1
82. LemgoRL (arXiv 2307.11357): https://arxiv.org/pdf/2307.11357
83. NTCIP 1202 HILS (arXiv 2605.20136v1): https://arxiv.org/html/2605.20136v1
84. Surprising Effectiveness of PPO in Cooperative MARL: https://www.researchgate.net/publication/349727671_The_Surprising_Effectiveness_of_PPO_in_Cooperative_Multi-Agent_Games
85. OffLight (arXiv 2411.06601v1): https://arxiv.org/html/2411.06601v1
86. SUMO Traffic Lights Docs: https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html
87. SUMO NEMA Phases Docs: https://sumo.dlr.de/docs/Simulation/NEMA.html
88. Webster's Method (MindSpan): https://mindspaneducation.com/learn/traffic-engineering/webster-signal-design/
89. SOTL (arXiv 1104.2829v1): https://arxiv.org/html/1104.2829v1
90. IIT Madras Mixed Traffic Data: https://wsai.iitm.ac.in/projects/synchronized-multi-scale-and-multi-sensor-traffic-data-from-indian-urban-roads/
91. IIT Guwahati Drone Mixed-Traffic Models: https://www.iitg.ac.in/iitg_press_details?p=0250/iit-guwahati-researchers-use-drones-and-ai-to-decode-traffic-patterns-on-indian-roads
92. Trajectory Data Mixed Traffic (ResearchGate): https://www.researchgate.net/publication/284708700_Trajectory_Data_and_Flow_Characteristics_of_Mixed_Traffic
93. Leader-Follower Identification Calibration (arXiv 2405.10665v1): https://arxiv.org/html/2405.10665v1
94. Multispecies Urban Traffic Filtering (PMC): https://pmc.ncbi.nlm.nih.gov/articles/PMC12634425/
95. DRIFT Open Drone Dataset (arXiv 2504.11019v1): https://arxiv.org/html/2504.11019v1
96. Cycle-Level Distribution-Based Calibration (TIB): https://www.tib-op.org/ojs/index.php/scp/article/download/3289/3818
97. JATAYU Indian UAV Dataset (ResearchGate): https://www.researchgate.net/publication/384202669_JATAYU_A_Large-scale_Indian_UAV_Dataset_for_Vehicle_Detection_and_Tracking
98. IITG Indian Traffic Models (Rediff): https://m.rediff.com/business/report/iit-guwahati-researchers-use-drones-and-ai-for-indian-traffic-models/20261105.htm
99. Indo-HCM Overview (Scribd): https://www.scribd.com/document/414476739/StudyTeamForewordAckandExecutiveSummary16-11-2017-Final
100. Jagtap Chowk Signalized Saturation Analysis (Scribd): https://www.scribd.com/document/894991872/Traffic-Engineering-Project
101. Traffic Flow Datasets Overview (DeepSData): https://www.deepsdata.com/en/guide/traffic-flow-forecasting-datasets-where-to-find.html
102. Real-time Freeway Speed / PeMS (BTS): https://rosap.ntl.bts.gov/view/dot/64516/dot_64516_DS1.pdf
103. inD Intersection Dataset (levelXData): https://levelxdata.com/ind-dataset/
104. Pi-Star-Lab / RESCO GitHub: https://github.com/Pi-Star-Lab/RESCO
105. Traffic Signal Control Benchmarks: https://traffic-signal-control.github.io/
106. MetaGenSim / Co-Training Synthetic vs Real (arXiv 2610.19479v1): https://arxiv.org/html/2610.19479v1
107. SUMO Traffic Modeling Tutorial (SciSpace): https://scispace.com/pdf/traffic-modeling-with-sumo-a-tutorial-1ool9fe9.pdf
108. SUMO `randomTrips` List Archive: https://www.eclipse.org/lists/sumo-user/msg13080.html
109. SPIE ITS Reference: https://spie.org/Publications/Proceedings/Volume/14550
110. Dynamic Spatio-Temporal Attention Network (Emerald): https://www.emerald.com/ec/article/doi/10.1108/EC-09-2024-0900/1337273/Residual-dynamic-spatio-temporal-graph-attention
111. Gap-Acceptance Models Review (Scribd): https://www.scribd.com/document/319210931/A-Review-of-Gap-Acceptance-Capacity-Models
112. Libsumo Documentation: https://sumo.dlr.de/docs/Libsumo.html
113. SUMO Multi-Threading Issue `#12893`: https://github.com/eclipse-sumo/sumo/issues/12893
114. Physics-Aware VAE Urban Demand (OpenReview): https://openreview.net/pdf/19708f7c66b205bf2cfb9d6fd272a9e1e624f1cb.pdf
115. Guided Conditional Diffusion (ResearchGate): https://www.researchgate.net/publication/364954181_Guided_Conditional_Diffusion_for_Controllable_Traffic_Simulation
116. Coarse-to-Fine Diffusion (arXiv 2608.14570): https://arxiv.org/pdf/2608.14570
117. End-to-End Probabilistic Flow Constraints: https://cdn.amazon.science/4b/d1/f2664dd0469d82c9d252c523376f/scipub-approval152134-41510481-endtoend-probabilistic-framework-for-learning-with-hard-constraints.pdf
118. Language-Guided Diffusion (`CTG`, PMLR v229): https://proceedings.mlr.press/v229/zhong23a/zhong23a.pdf
119. Physics-Informed Diffusion Vehicle Speed (arXiv 2602.05028v1): https://arxiv.org/html/2602.05028v1
120. ICLR 2025 Conference Index: https://iclr.cc/virtual/2025/papers.html
121. LEAD (CVPR 2026): https://www.cvlibs.net/publications/Nguyen2026CVPR.pdf
122. CaRL (CoRL 2025): https://www.cvlibs.net/publications/Jaeger2025CORL.pdf
123. Behavior Cloning Survey (Autonomous Driving): https://d1qx31qr3h6wln.cloudfront.net/publications/beyond_bc_survey_preprint.pdf
124. Non-Collaborative Traffic Signal Thesis: http://ethesisarchive.library.tu.ac.th/thesis/2022/TU_2022_6122040832_17491_25938.pdf
125. Headway Distributions under Mixed Traffic (ResearchGate): https://www.researchgate.net/publication/321757079_Headway_distribution_models_of_two-lane_roads_under_mixed_traffic_conditions_a_case_study_from_India
126. Microscopic Car-Following (Open-Exam-Prep): https://open-exam-prep.com/study-guides/ptoe/traffic-flow-theory/microscopic-car-following/
127. Dynamic PCU Effect (ResearchGate): https://www.researchgate.net/publication/285649972_Effect_of_traffic_volume_on_PCU_of_vehicles_under_heterogeneous_traffic_conditions
128. Comparison of SUMO and SiMTraM for Indian Traffic: https://www.researchgate.net/publication/311731248_Comparison_of_SUMO_and_SiMTraM_for_Indian_Traffic_Scenario_Representation
129. Validating Area Occupancy-Based PCU (ASCE): https://ascelibrary.org/doi/10.1061/JTEPBS.0000184
130. SUMO Randomness Docs: https://sumo.dlr.de/docs/Simulation/Randomness.html
131. Parameterizing Electric Energy Consumption in SUMO (ResearchGate): https://www.researchgate.net/publication/382349579_Comparing_and_Parameterizing_the_Electrical_Energy_Consumption_Models_in_SUMO
132. SUMO HBEFA4 Documentation: https://sumo.dlr.de/docs/Models/Emissions/HBEFA4-based.html
133. SUMO Vehicle Type Defaults: https://sumo.dlr.de/docs/Vehicle_Type_Parameter_Defaults.html
134. Scalable Quality Value (`SQV`, Friedrich et al.): https://www.researchgate.net/publication/332063787_Scalable_GEH_A_Quality_Measure_for_Comparing_Observed_and_Modeled_Single_Values_in_a_Travel_Demand_Model_Validation
135. Space Syntax & Transportation Planning: https://www.hvl.no/siteassets/hvl-internett/arrangement/2022/13sss/371bielik.pdf
136. Bus Bay / Blockage Study (IRJMETS): https://www.irjmets.com/uploadedfiles/paper/volume_3/issue_10_october_2021/16632/final/fin_irjmets1634111798.pdf
137. Vehicle Composition on Saturation Flow (ResearchGate): https://www.researchgate.net/publication/339679226_Effect_of_Vehicle_Composition_on_Saturation_Flow_at_Signalized_Intersections_in_Mixed_Traffic_Conditions
138. ANN Service Quality of 2Ws (Emerald): https://www.emerald.com/jtran/article/179/5/390/1303650/ANN-modelling-for-service-quality-assessment-of
139. Elucidating Flow Matching Design Choice (Berkeley): https://www.stat.berkeley.edu/~mmahoney/pubs/4603_Elucidating_the_Design_Ch.pdf
140. Zero-Shot Network Dynamics via Weight Flow (Tsinghua): https://fi.ee.tsinghua.edu.cn/public/publications/c689d416-ffff-11f0-b382-2aaffa21d846.pdf
141. Libsumo Parallel Issue `#7694`: https://github.com/eclipse-sumo/sumo/issues/7694
142. SUMO TraCI Subscriptions Docs: https://sumo.dlr.de/docs/TraCI/index.html
143. Minari / Collaborative RL Dataset Infrastructure (arXiv 2611.18644v1): https://arxiv.org/html/2611.18644v1
144. HDF5 vs. OME-Zarr I/O Costs: https://medium.com/@camilolaitonb/hdf5-vs-ome-zarr-at-terabyte-scale-the-hidden-i-o-costs-that-hidden-a-gpu-clusters-d2219d2b7d51
145. Efficiently Utilizing GPU in PyTorch: https://medium.com/codex/efficiently-utilizing-your-gpu-while-training-ai-models-in-pytorch-c52823b2f489
146. 7 PyTorch Compile Moves: https://medium.com/@bhagyarana80/7-pytorch-compile-moves-that-slash-training-time-cb664e666d14
147. Your GPU Is Bored Playbook: https://rajeshscribe.com/blogs/your-gpu-is-bored
148. HDF5 vs Zarr vs Parquet (CASRAI): https://casrai.org/compare/hdf5-vs-zarr-vs-parquet
149. TorchRL LiberoEnv Docs: https://docs.pytorch.org/rl/main/reference/generated/torchrl.envs.LiberoEnv.html
150. TorchRL Vectorized Envs Docs: https://docs.pytorch.org/rl/main/reference/envs_vectorized.html
151. Modern RL Ecosystems 2026: https://labhub.hopto.org/blog/culture/2026-05-16-modern-reinforcement-learning-ecosystems-2026-rllib-stable-baselines-3-tianshou-cleanrl-openspiel-gymnasium-acme-pufferlib-deep-dive?lang=en
152. CleanRL Reference (ResearchGate): https://www.researchgate.net/publication/398213621_CleanQRL_Lightweight_Single-File_Implementations_of_Quantum_Reinforcement_Learning_Algorithms
153. TorchRL Modules Docs: https://docs.pytorch.org/rl/0.14/reference/modules_rnn.html
154. TorchRL Data Package Docs: https://docs.pytorch.org/rl/0.6/reference/data.html
155. Minari PDF (arXiv 2611.18644): https://arxiv.org/pdf/2611.18644
156. Zarr vs HDF5 Discussion `#1954`: https://github.com/zarr-developers/zarr-python/discussions/1954
157. krshydv RL Derivative Hedging: https://github.com/krshydv/Reinforcement-Learning-Derivative-Hedging
158. AI-Driven Adaptive Multi-Intersection Review (IJERT): https://www.ijert.org/design-and-analysis-of-an-ai-driven-adaptive-multi-intersection-traffic-signal-coordination-system-for-smart-urban-mobility-a-review-ijertv15is100975
159. VLink OpenRobotics White Paper: https://discourse.openrobotics.org/t/vlink-technical-white-paper-on-communication-for-autonomous-vehicles-and-embodied-ai/60544
160. General thread reference in source doc (`r/rust`)
161. MLOps Courses: https://www.mlopscourses.com/
162. Train Track Software Comparison: https://zipdo.co/best/train-track-software/
163. ML Experiment Tracking Tools 2026: https://sourceforge.net/software/ml-experiment-tracking/
164. PyTorch CUDA Semantics Docs: https://docs.pytorch.org/docs/stable/notes/cuda.html
165. Obando-Ceron et al. (2024, `srank` / Value-Based Deep RL): https://raw.githubusercontent.com/mlresearch/v235/main/assets/obando-ceron24a/obando-ceron24a.pdf
166. arXiv 2402.12479v2: https://arxiv.org/html/2402.12479v2
167. Sokar et al. / ReDo / Measure gradients not activations (arXiv 2505.24061v1): https://arxiv.org/html/2505.24061v1
168. Frobenius-Isometry Reinitialization (ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/file/8a47999fdfecfd0ab2730487d87b0b47-Paper-Conference.pdf
169. `GraMa` / Measure gradients, not activations (NeurIPS 2025): https://papers.nips.cc/paper_files/paper/2025/file/722f3f9298a961d2639eadd3f14a2816-Paper-Conference.pdf
170. Plasticity Loss in Deep RL Survey (arXiv 2411.04832v3): https://arxiv.org/html/2411.04832v3
171. Automated Extraction & Validation of Croissant Metadata (arXiv 2610.07132v1): https://arxiv.org/html/2610.07132v1
172. Self-Organizing Traffic Signals Graphical Eval (Purdue): https://docs.lib.purdue.edu/cgi/viewcontent.cgi?article=1042&context=civeng
173. Deep RL at Edge of Statistical Precipice (Agarwal et al., NeurIPS 2021): https://proceedings.neurips.cc/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf
174. Conditional Diffusion & 2D-TTC Safety (arXiv 2607.18637v1): https://arxiv.org/html/2607.18637v1
175. `RLiable` Google Research Blog: https://research.google/blog/rliable-towards-reliable-evaluation-reporting-in-reinforcement-learning/
176. IEEE T-ITS Submission Guide (2026): https://manusights.com/blog/ieee-transactions-on-intelligent-transportation-systems-submission-guide
177. NeurIPS 2026 Blog: https://blog.neurips.cc/2026/
178. Camera-Ready Skills Checklists: https://github.com/aalquwayfili/camera-ready-skills
179. arXiv `cs.AI` Feb 2026: https://www.arxiv.org/list/cs.AI/2026-02?skip=1775&show=500
180. ICLR 2027 Author Guidelines: https://iclr.cc/Conferences/2027/AuthorGuidelines
181. @brycewang-stanford: https://www.ayclaude.com/creators/brycewang-stanford
182. IEEE T-ITS Official Portal: https://ieee-itss.org/pub/t-its/
183. S-Logix Impact Factors: https://slogix.in/research/journals/list-of-all-scie-and-scopus-indexed-computer-science-journals-with-high-impact-factor/
184. Elsevier Submission Guide: https://manusights.com/blog/analytic-methods-in-accident-research-submission-guide
185. Open Science in Transportation (arXiv 2601.14429v2): https://arxiv.org/html/2601.14429v2
