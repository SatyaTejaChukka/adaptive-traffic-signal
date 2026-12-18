# 01 — System Architecture & Deep Multi-Objective World-Model RL Design (`SeepageWM-CalQL`)

This document specifies **what we are building algorithmically** in `v2` (`SeepageWM-CalQL`), explaining both the **plain-English intuition** and the **exact mathematical definitions, tensor shapes, constraints, baselines, and ablation criteria** an AI coding agent needs to implement it cleanly.

---

## 1. End-to-End Block Diagram & Signal Flow

```text
                [Offline Grounding (0 ms at runtime)]
     Chennai/pNEUMA Priors + PromptGAT / cMALC-D Regime Context
                                  │
                                  ▼
  Eclipse SUMO SL2015 Intersection / 2x2 / 4x4 Network (State s_t)
                                  │
         (Physical lane/approach widths w_l, detector speeds & counts;
          plus LemgoRL observation noise under DR / Sim2Signal sweeps)
                                  │
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ MODULE 1: Seepage-GPI + Pairwise-FRAP + Lower-Transformer Encoder   │
  │ - Partitions width w_l into S=4 lateral strips x 3 longitudinal     │
  │   zones (0-15m frontal seepage, 15-60m main queue, 60m-L_eff)       │
  │ - Emits continuous token Seepage-ATS(l, m) (NO discrete buckets!)   │
  │ - Pairwise FRAP competition + Lower-Transformer over |N_i| <= 5     │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  │ Latent movement/junction embedding h_t
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ MODULE 2: Policy & Value Core (Cal-QL + RLPD + Envelope MOQ + CMDP) │
  │ - Preference input omega = [w_delay, w_throughput, w_emissions]     │
  │ - Vector Q-Critic Q(s,a,omega;theta) in R^3 via Envelope Bellman    │
  │ - Dual CMDP Cost Heads Q_Ck for Spillback (c1) & Starvation (c2)    │
  │   with projected Lagrange multipliers lambda_1, lambda_2            │
  │ - Pre-trained offline (Cal-QL lower bound V^mu), fine-tuned online  │
  │   with 50:50 RLPD symmetric offline/online replay sampling          │
  └───────────────┬───────────────────────────────┬─────────────────────┘
                  │ Proposed phase a_raw          │ Simulated queries a'
                  ▼                               ▼
  ┌──────────────────────────────┐  ┌───────────────────────────────────┐
  │ MODULE 3: TSLU / Legal Shield│  │ MODULE 4: Physics-Informed        │
  │ - LegalPhaseShield (`signal`)│  │ Ensemble World Model (K=3..5)     │
  │ - Pure SignalState only:     │  │ - Predicts next state s_{t+1},    │
  │   conflict matrix, min/max   │  │   reward r_t, CMDP costs c_t,     │
  │   green, 3s Y + 2s AR        │  │   & disagreement variance sigma^2 │
  │ - Cannot be bypassed!        │  │ - Powers ACTTIME Causal Auditor   │
  └───────────────┬──────────────┘  └────────────────┬──────────────────┘
                  ▼                                  ▼
     Executed Phase in SUMO              Audit Trace (Regret + 1-Wasserstein
      (with Early Gap-Out)               Uncertainty + Gradient Attribution)
```

---

## 2. Module 1: `Seepage-GPI` Geometry-Agnostic State Encoder

### Why Discrete `E1` Tuples Failed in `v6`
In `v6`, [`E1PairwiseFRAPEncoder`](../../src/seepagerl/control/features.py) squeezed queues into coarse discrete buckets (`LEG_CLEAR_TIME_CUTOFFS = (0, 2.5, 6.0, 11.0)`, `360` self / `480` pair states). Two intersections with `2` vs `5` bikes and `1` vs `2` trucks often collapsed into the **same tuple**, which cost `PAIRWISE_FRAP_MORL` **`3.25s`** compared to continuous `DQN_E2`. Furthermore, `E1` hardcodes `4` identical arms and cannot transfer cleanly to a `3`-arm T-junction or wide vs. narrow Indian arterials.

### How `Seepage-GPI` Fixes Both Problems
1. **Width-Normalized Lateral Strips + Longitudinal Zones:**
   - Every approach $l$ has physical carriageway width $w_l$ (in meters, e.g., `3.5 m` = 1 narrow lane, `7.0 m` = 2 lanes).
   - Partition width $w_l$ into **$S = 4$ virtual lateral strips** (spanning kerbside `2W/3W` filtering path to offside fast-vehicle stream), rather than rigid lane counts.
   - Cross lateral strips with **3 longitudinal physical zones**:
     - **Zone 1 (`0–15 m` behind stop line):** Frontal seepage reservoir (stores filtered 2W/3W).
     - **Zone 2 (`15–60 m`):** Stopped/queuing mixed platoon core.
     - **Zone 3 (`60 m` to $L_{\text{eff}} = V_{\max} t_{\text{duration}}$):** Approaching moving vehicles (`ATS` running flow).
2. **Continuous Movement Token `Seepage-ATS(l, m)` (`6` core floats + metadata = compact input):**
   For each incoming movement/approach $(l, m)$:
   $$\text{Seepage-ATS}(l,m) = \left\{\, e_{\text{PCU}}(l,m),\, r_{\text{PCU}}(l,m),\, \rho_A(l),\, \phi_{\text{2W}}^{\text{front}}(l),\, \Delta Q_{\text{PCU}}(l),\, \bar{v}(l) \,\right\}$$
   - **$e_{\text{PCU}}(l,m)$:** PCU-weighted **Efficient Pressure** (upstream approach occupancy/PCU minus downstream receiving link occupancy/PCU on multi-junction networks; degenerates cleanly to sink-only queue pressure on isolated intersections).
   - **$r_{\text{PCU}}(l,m)$:** PCU-weighted **Effective Running Vehicles** approaching green within stopping horizon.
   - **$\rho_A(l) \in [0, 1]$:** **Two-dimensional Area Occupancy** ($\frac{\sum (\text{veh length}_i \times \text{width}_i)}{w_l \cdot L_{\text{zone}}}$) — captures true narrow bikes fitting beside wide buses far better than vehicle counts (Mallikarjuna & Rao, 2006).
   - **$\phi_{\text{2W}}^{\text{front}}(l) \in [0, 1]$:** **Frontal 2W/3W Seepage Reservoir Fraction** in Zone 1 (`0–15 m`) measuring accumulated burst potential vs. heavy-vehicle pore blockage.
   - **$\Delta Q_{\text{PCU}}(l)$:** **Instantaneous queue-clearing velocity** (critical in `LLHE` to tell an actively discharging plateau apart from a gridlocked stalled queue).
   - **$\bar{v}(l)$:** Mean longitudinal approach speed ($\text{m/s}$).
3. **Standardized Per-Junction Vector (`~60 float32` -> `240 B/state`, `544 B/transition`):**
   - `8` standardized movement tokens (padded/masked cleanly with General Plug-In geometry invariance for 3-leg T, 4-leg, or 5-leg junctions!) × `6` features = **`48 float32`**
   - Active phase / legal mask flags = **`8 float32`**
   - Elapsed green, red durations, downstream spillback warning flags = **`4 float32`**
   - **Total observation vector $s_t \in \mathbb{R}^{60}$!** *(Do NOT include `4x20x4` BEV image tensors inside the main RL replay buffer on our `4 GB` RTX 3050; keep `60` continuous floats so transitions stay `544 B` aligned in FP32.)*
4. **Backbone Architecture (Laptop-Sized `d_model = 128`):**
   - Linear token embedding + valid-movement mask -> **FRAP Pairwise Phase-Competition Interaction Head** (maintains permutation/rotation symmetry across opposing approaches) -> **2-Layer Lower Transformer** (`4` heads, `dim_feedforward=256`, `norm_first=True`, LayerNorm) attending over up to **`|N_i| <= 5` spatial neighbor intersections** (masked self-attention: empty neighbors on isolated `1`-junction runs simply attend to self cleanly!).

---

## 3. Module 2: Action Space & Hardware Safety Shield (`LegalPhaseShield` / `TSLU`)

1. **Action Semantics (Preserved cleanly from `v6` across every junction):**
   - On 4-arm junctions (`North`, `East`, `South`, `West` single-approach protected split phasing), action $a \in \{0..11\}$ chooses **`(approach_d, mode_m)`**:
     - `mode 0`: Quick (`min=3s, max=6s, allow_gap_out=True`)
     - `mode 1`: Standard (`min=4s, max=11s, allow_gap_out=True`)
     - `mode 2`: Flush (`min=5s, max=16s, allow_gap_out=True`)
   - Switching to a different approach enforces **`3s` Yellow + `2s` All-Red** (`5s` intergreen). On multi-junction grids (`E3_CORRIDOR_2X2`), each junction runs one local factorized head using the same `dt = 10s` decision interval (or synchronous macro-tick) gated through its local `LegalPhaseShield`.
2. **Non-Negotiable Safety Shield Separation (`TSLU` / `NTCIP 1202` 2D MMU):**
   - [`LegalPhaseShield`](../../src/seepagerl/control/shield.py) (`NTCIP 1202` / `LemgoRL TSLU` equivalent) checks **only** physical signal state (`current_approach`, `color`, `green_elapsed`, `conflict_matrix`, `min_green`, `max_green`, `yellow`, `all_red`).
   - It **never** looks at queues, waits, rewards, or Lagrange multipliers, guaranteeing **0% collision/timing violations** (`shield_blocks` and overrides logged explicitly).

---

## 4. Module 3: Offline-to-Online Multi-Objective Constrained RL Core

This combines **4 tightly linked ideas** into one clean algorithm (`Cal-QL` + `RLPD` + `Envelope MOQ` + `Lagrangian CMDP`):

### 4.1 Why Offline Pre-Training + Online Fine-Tuning (`Cal-QL` + `RLPD`)?
- **Problem with pure online RL:** Starting with random weights in a real/microscopic city creates catastrophic gridlock for the first hundreds of episodes.
- **Problem with pure offline RL (`CQL` / `DataLight`):** `CQL` pushes down Q-values everywhere outside the dataset. When you turn online fine-tuning on, underestimated dataset Q-values cause an **initial unlearning collapse** (random bad actions temporarily look higher than good policy actions!).
- **Solution 1 — `Cal-QL` Lower Bound (Nakamoto et al., NeurIPS 2023):**
  Compute each offline trajectory's actual Monte-Carlo return $V^\mu(s_t)$ under the behavior policy that collected it. Modify CQL's push-down penalty so Q-values of out-of-distribution/unseen actions are pushed down relative to $\max(Q_\theta(s,a), V^\mu(s))$, **preventing Q-values from collapsing below the behavior policy's calibrated floor!**
- **Solution 2 — `RLPD` `50:50` Symmetric Sampling (Ball et al., ICML 2023) + Critic `LayerNorm`:**
  During online fine-tuning, every `256`-sample gradient mini-batch draws **`128` transitions from the frozen offline `Minari/Zarr` buffer + `128` transitions from the live online SUMO replay buffer**, paired with **`LayerNorm`** inside critic hidden layers to stabilize Q-value scale and eliminate catastrophic forgetting.

### 4.2 Compact 3-Head Envelope Multi-Objective Q-Learning (`Envelope MOQ`)
Rather than training 4 separate scalar tables (or fixing static weights), feed any continuous preference vector $\boldsymbol{\omega} = [w_1, w_2, w_3]^\top \in \Delta^2$ ($\sum w_i = 1, w_i \ge 0$) directly into ONE preference-conditioned critic $\mathbf{Q}_\theta(s, a, \boldsymbol{\omega}) \in \mathbb{R}^3$ optimizing **3 compact non-positive cost/efficiency heads ($m = 3$)**:
1. **`r_delay` (PCU-Weighted Delay):** $-\text{cumulative PCU-wait / } \Delta t$ (scaled & non-positive!).
2. **`r_throughput` (Seepage Discharge Throughput):** $-\text{unserved PCU queue / discharge deficit}$ (aligned non-positive or bounded throughput deficit so no idle green extension ever looks falsely rewarding!).
3. **`r_emissions` (`HBEFA4` `CO2`/`PMx` Fuel/Emission Proxy):** $-\left(\text{CO}_2\text{ kg} + \alpha_{\text{PM}} \text{PM}_x\text{ g}\right)$ queried directly from calibrated `HBEFA4` vehicle emissions in SUMO! *(Important: verify exact HBEFA4 class names inside installed SUMO `1.29.0` in Phase 0!)*

**Envelope Bellman Update (Yang et al., NeurIPS 2019):**
$$(H\mathbf{Q})(s,\boldsymbol{\omega}) := \arg_{\mathbf{Q}}\sup_{a \in \mathcal{A},\, \boldsymbol{\omega}' \in \Omega} \boldsymbol{\omega}^\top \mathbf{Q}(s,a,\boldsymbol{\omega}'), \qquad (T\mathbf{Q})(s,a,\boldsymbol{\omega}) := \mathbf{r}(s,a) + \gamma_{\text{eff}} \mathbb{E}_{s'}[(H\mathbf{Q})(s',\boldsymbol{\omega})]$$
optimized with homotopic loss $L(\theta) = (1 - \lambda_{\text{hom}}) L_A(\theta) + \lambda_{\text{hom}} L_B(\theta)$ (`L_A`: smooth L2 vector critic loss, `L_B`: scalarized utility alignment $\boldsymbol{\omega}^\top |\mathbf{Q} - \mathbf{y}|$, ramping $\lambda_{\text{hom}}$ `0 -> 1` cleanly over training). At test time, moving a slider on $\boldsymbol{\omega}$ adapts signal policy instantaneously (`0` retraining!).

### 4.3 Formal Constrained MDP (`CMDP`) Fairness & Spillback Heads (Not Ad-Hoc Penalties!)
Do NOT bury hard operational constraints inside a fixed weighted sum where high commuter weights can cause downstream intersection spillback or starve side streets! Train **2 separate parallel cost critics** $Q_{C_k}(s, a; \varphi_k)$:
- **Cost 1 ($C_t^1$) — Downstream Spillback Rate:** Indicator/excess occupancy whenever downstream receiving link congestion $> 85\%$ causes blocking back into the junction. Budget limit $\bar{C}_1$ (e.g., $\le 2\%$).
- **Cost 2 ($C_t^2$) — Cross-Approach Starvation Exceedance Rate:** Penalty whenever an occupied waiting approach exceeds $W_{\text{target}} = 60.0\text{ s}$ (explicitly audited cleanly as a chance/budget constraint $\bar{C}_2$).

During policy improvement / action selection, maximize Lagrangian-adjusted score:
$$\mathcal{J}_{\text{Lag}}(s,a,\boldsymbol{\omega}) = \boldsymbol{\omega}^\top \mathbf{Q}_\theta(s,a,\boldsymbol{\omega}) - \sum_{k=1}^{2} \lambda_k Q_{C_k}(s,a;\varphi_k), \qquad \lambda_k \leftarrow \max\!\left\{0,\; \lambda_k + \eta_\lambda \left(\hat{J}_{C_k}(\pi) - \bar{C}_k\right)\right\}$$
- **If spillback rises above $\bar{C}_1$:** Dual multiplier $\lambda_1$ automatically increases until spillback falls back under budget, then relaxes cleanly!
- **Inter-modal fairness ($\Delta F$ across `2W`, `Car`, `Bus/Truck`):** Audited post-hoc across the $\boldsymbol{\omega}$ Pareto frontier cleanly via `rliable`.

---

## 5. Module 4: Physics-Informed Ensemble World Model & Causal Counterfactual Auditor (`ACTTIME`)

### 5.1 What the World Model Predicts (Compact Ensemble `K = 3–5`)
Instead of relying on our static single-step $T_{\text{clear}}$ formula for counterfactuals, train a probabilistic ensemble of **$K = 3$ (laptop fast) to $K = 5$ (final) neural dynamics members** $M = \{M_1, \dots, M_K\}$:
- **Inputs:** Latent embedding $h_t$ (or history window of $H=12$–$24$ steps) + candidate action $a_t$
- **Outputs:** Predicted next state $\hat{s}_{t+1}^{(k)} = (\hat{\mu}_k, \hat{\sigma}_k)$, predicted 3-D reward vector $\hat{\mathbf{r}}_t^{(k)}$, and predicted CMDP costs $\hat{\mathbf{c}}_t^{(k)}$.
- **Physics-Informed Conservation Regularizer:** Penalize predicted vehicle mass violations: outgoing + residual next queue must match incoming + current queue minus physical `Indo-HCM` capacity ceiling, and clamp predicted seepage ratios $\hat{\phi}_{\text{2W}} \in [0, 1]$.
- **Epistemic Uncertainty Penalty (`XGate` / Offline WM `arXiv:2608.17739`):** Disagreement across ensemble members $\sigma_M^2(s_t, a') = \text{Var}_k[\hat{\mu}_k(s_t, a')]$ detects out-of-distribution states and **truncates unreliable imagined rollouts** before they poison actor/critic updates!

### 5.2 Three-Level `ACTTIME` Counterfactual Audit (Resolving Heuristic Explanations)
A classic mistake (`ACTTIME` 2026) is assuming low 1-step factual prediction error proves counterfactual explanations are right (across 10 models on Cologne1, 18.6% swapped rankings between factual MSE and counterfactual Effect NMAE!). Therefore, we audit the World Model and explain actions via `XGate`-style multi-step branching:
1. For any decision point $s_t$, roll out every legal phase $a' \in \mathcal{A}_{\text{legal}}(s_t)$ forward over `H = 6–12` steps (`60–120s`) inside ensemble $M$: $\hat{\tau}^{(a')} = M(s_t, a')$.
2. Compute **Multi-Objective Counterfactual Regret:**
   $$\Delta \hat{\mathbf{R}}(a^*, a') = \hat{\mathbf{R}}(\hat{\tau}^{(a^*)}) - \hat{\mathbf{R}}(\hat{\tau}^{(a')}) \pm z \cdot \sigma_M(s_t, a')$$
   plus **Integrated Gradients** input attribution showing which approach/feature (`frontal 2W seepage`, `opp wait`, `spillback pressure`) drove $a^*$.
3. **Verify at 3 Mandatory Audit Levels (`Phase 4 Exit Gate`):**
   - **Level 1 (Factual MAE):** Accuracy along actually taken trajectories.
   - **Level 2 (Counterfactual Effect NMAE):** Fork SUMO `libsumo` snapshots cleanly from `1,000` live decision states for alternative actions $a' \neq a^*$, measure true SUMO outcome difference vs World Model predicted $\Delta \hat{\mathbf{R}}$!
   - **Level 3 (Decision-Ranking Reversal Rate):** Percentage of states where World Model counterfactual preference disagrees with ground-truth SUMO outcome ranking!

---

## 6. Offline Dynamics/Curriculum Grounding (`0 ms` Online LLM Latency)

We **do not** run slow LLMs during live traffic control (`LLMLight` takes seconds/decision). On our `4 GB` RTX 3050 laptop:
- Use external scripts / PromptGAT-style regime lookup configs **strictly between training stages** to structure difficult traffic curricula (e.g., ordering scenarios from clear `SC2 -> SC1 -> SC3 -> SC4 -> SC6/SC7`) and explicit dynamics parameter priors (monsoon braking friction shift vs aggressive 2W lane pushing) -> **`0 ms` overhead at inference time!**

---

## 7. Complete Evaluation Matrix: `12` Baselines & `8`-Point Ablations

Every controller **must** run through the exact same `LegalPhaseShield` hardware safety check, same evaluation episodes, and **`rliable`** multi-seed statistics (`IQM`, 95% stratified bootstrap CIs, Performance Profiles, Probability of Improvement):

### 7.1 `12` Baselines Across 4 Families
1. **Classical Engineering (`1–4`):**
   - `FIXED_WEBSTER` ($C_0 = (1.5L + 5)/(1 - Y)$, capped identically at max green `16s`)
   - `SUMO_ACTUATED_NEMA` (Gap-out loop/detector actuated controller)
   - `SOTL` (Self-Organizing Traffic Lights, 6 local platoon/spillback thresholds)
   - `ADVANCED_MP_PCU` (PCU-weighted Effective Running Pressure / `QUEUE_PRESSURE_PROXY` on isolated)
2. **Online Model-Free RL (`5–8`):**
   - `IDQN` (Independent DQN)
   - `FRAP` (Pairwise competition RL)
   - `ADVANCED_COLIGHT` (GAT + Efficient Pressure)
   - `MAPPO` (Actor-critic with PopArt value normalization)
3. **Offline, Generalist & World-Model RL (`9–12`):**
   - `DATALIGHT` (Offline CQL + eigensubspace baseline)
   - `OFFLIGHT` (GMM-VGAE + Importance Sampling / RBPS offline MARL)
   - `DTLIGHT` (Distilled Decision Transformer + `COMPACTER++` adapter)
   - `DREAMERV3_TSC` (Single-agent RSSM world-model RL)

*(Note: On laptop `Mode A`, implement & benchmark `1–6` + `9` + `12` across `5–10` seeds first, then add remaining heavy baselines on final top sweeps/cloud burst if needed — keep exact interface parity across all!)*

### 7.2 `8`-Point Structured Causal Ablation Suite (Proving Every Component Earns Its Keep)
1. **`w/o Seepage-GPI`** -> standard discrete count/lane state vs. lateral strips + frontal 2W reservoir
2. **`w/o Cal-QL Reference Calibration`** -> vanilla pessimistic `CQL` fine-tuned online (proves elimination of unlearning dip)
3. **`w/o 50:50 RLPD Symmetric Sampling`** -> pure online replay fine-tuning (tests forgetting & Q-stability)
4. **`w/o Envelope MOQ Optimality Filter`** -> fixed scalarized weights (proves continuous Pareto generalization)
5. **`w/o Lagrangian CMDP Constraints`** -> unconstrained reward vs. explicit spillback/starvation dual heads
6. **`w/o Physics-Informed World-Model Supervision`** -> unconstrained purely data-driven RSSM
7. **`w/o Stratified Statistical + Generative Data & Real/Synth Mix Sweep`** -> naive uniform `randomTrips` vs. `NHPP/Cowan M3/CFM`, plus sweeping the `20/80` real/synthetic mix ratio
8. **`w/o Dynamics Grounding (Blind DR vs. Grounded Dynamics)`** -> evaluated directly under `Sim2Signal` (`observation`, `action`, `transition`, `reward`) and `T-REX` incident disruption suites!
