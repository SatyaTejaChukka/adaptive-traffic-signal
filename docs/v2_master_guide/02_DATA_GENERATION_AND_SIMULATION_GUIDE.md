# 02 — Data Generation, Statistical Demand Modeling & SUMO `SL2015` Simulation Guide

This document explains **exactly how training data is generated** for `SeepageRL v2`, resolving the common confusion between Python scripts, statistical models, real datasets, and SUMO simulation software.

---

## 1. Clearing Up the Core Confusion: What Data Does Signal-Control RL Actually Use?

In supervised learning (like image classification), you download a static CSV/folder and run `model.fit(X, y)`.  
In **Reinforcement Learning (RL)** for traffic signals, changing a green light *changes future queue lengths and waiting times*. A static video file cannot answer *"What would have happened if I had given East green for 11 seconds instead of North?"*

Therefore, **dataset generation in RL has three connected stages**:

| Stage | What It Generates | Tool / Method | Why You Need Both Statistics AND SUMO |
| :--- | :--- | :--- | :--- |
| **Stage 1: Demand & Scenario Synthesis** | Vehicle spawn timestamps, vehicle classes (`bike/3w/car/bus/truck`), turn intentions (`L/S/R`), incident schedules | Python Statistical Models (`NHPP` + `Cowan M3` / `Weibull` + `Dirichlet` + `T-REX` / `CFM`) | Naive `random.random() < p` Python loops produce unrealistic uniform arrivals. Statistical distributions reproduce rush-hour waves and bunched platoons. |
| **Stage 2: Closed-Loop Physics Execution** | Vehicle motion, `2W` lateral filtering between buses, braking, signal phase transitions, spillback, `HBEFA4` emissions | **Eclipse SUMO `1.29.0` (`SL2015` via fast `libsumo`)** | Statistics only decide *when vehicles spawn*. **SUMO** computes the true traffic physics (`544 B` transitions `(s_t, a_t, r_t, c_t, s_{t+1})`) calibrated against real traffic standards (`Indo-HCM 2017`, `Chennai`, `pNEUMA`). |
| **Stage 3: Stratified Multi-Policy Collection** | Stored training corpus on SSD (`Zarr` -> `Minari`) | Running `4` different policy tiers across Stage 1+2 | Offline `Cal-QL` needs to see bad fixed-time congestion, good heuristics, RL checkpoints, and exploratory edge cases so it learns cause-and-effect without blinding itself. |

---

## 2. Empirical Data Anchors & Co-Training Mix (`20%` Real / `80%` Statistical+Generative)

Plain caveat to state in every paper: **No open public dataset provides closed-loop adaptive signal logs from Indian lane-less intersections.** Open datasets are used strictly to **calibrate physics, extract demand curves, and run leaderboard comparisons**:

| Source Dataset | Location & Size | What It Gives SeepageRL v2 |
| :--- | :--- | :--- |
| **Chennai Mixed-Traffic** (Kanagaraj et al., TRR 2015) | Saidapet arterial (`245 m x 11.2 m`), `3,005` veh, `30 min`, `0.5s` (`2,078` leader-follower pairs: `1,099` 2W, `623` cars, `249` 3W, `107` bus/truck) | **Primary SUMO `SL2015` micro-physics calibration** (lateral acceleration, gap-pushing, staggered car-following). |
| **pNEUMA Drone Swarm** (EPFL, TRC 2020) | Central Athens (`1.3 km^2`, ~`500k` trajectories, `25 Hz`) | **Signalized seepage calibration**: verifies bike filtering to front of red queues beside lane-bound cars & reconstructs pre-timed signal cycles. |
| **Indian Aerial / Arterial Sets** (`JATAYU v1.0`, `IITG`, `BMD-45`) | Indian UAV & highway tracks (`10` Indo-HCM classes) | Speed-density envelopes and realistic modal compositions. |
| **Indo-HCM (2017)** (CSIR-CRRI + IITs/NITs) | National Highway Capacity Manual, Ch. 6 | **Mandatory macroscopic capacity validation oracle** across approach widths `w = 3.5..12.0 m` + Dynamic PCU (Chandra). |
| **UTD19 & Caltrans PeMS / LargeST** | `41` cities / `23,767` loop detectors + California freeways | Empirical diurnal arrival rate shapes $\lambda(t)$ and surge volatility priors. |
| **RESCO & LibSignal + inD** | Cologne, Ingolstadt, Salt Lake, Jinan, Hangzhou, NY, German urban nodes | Mandatory standard apples-to-apples benchmark layouts (`LBHO` + seepage-injected `LLHE`). |

Per **MetaGenSim (2026)** co-training evidence (blindly flooding with uniform synthetic data hurts, whereas aligning synthetic distributions with real priors yields +150% gains):
- **Recommended Split:** **`~20%`** replayed/calibrated empirical flows (`pNEUMA`, `RESCO Cologne/Ingolstadt`, `Jinan/Hangzhou`) + **`~80%`** statistical NHPP/Cowan/Dirichlet/CFM scenarios + `T-REX` disruptions, followed by **`50:50 RLPD`** mixing during online fine-tuning.

---

## 3. Mathematical Formulation of the Statistical Generator (`seepage_gen/`)

Implement three clean, decoupled Python modules under `src/seepage_gen/`:

### Layer 1 — `macro_od.py`: Route Flows & Deep OOD Flow Synthesis (`Tier D`)
- Loads empirical seed OD/route flows (`pNEUMA`, `RESCO`, `Chennai` priors).
- Samples macro arrival intensity profiles and OD splits, optionally augmented by:
  - **Physics-Constrained Conditional Flow Matching (`CFM`):** Regresses time-dependent flow velocity $v_\varepsilon(x, t, c)$ along straight paths $u_t(x \mid x_0, x_1) = x_1 - x_0$ conditioned on metadata $c$ (peak, freight surge, incident), projected strictly onto non-negative outflow-capacity constraints (avoids mode collapse common in vanilla GANs).
  - **Controlled Wasserstein OOD Shifts (`GeneraLight`-style 1D WGAN):** Generates graduated distribution shifts at Wasserstein radius $\varepsilon \in \{0, 0.005, 0.01, 0.05, 0.1\}$.

### Layer 2 — `arrival_synth.py`: Statistical Arrivals, Platoon Bunching & Domain Randomization (`Tier B`)
Replaces legacy [`arrivals.py`](../../src/seepagerl/environment/arrivals.py) static coin flips with vectorized NumPy/SciPy sampling writing SUMO `.rou.xml` + per-episode DR configs:
1. **Non-Homogeneous Poisson Waves (`Lewis-Shedler Thinning`):**
   $$\lambda(t) = \lambda_{\text{base}} + \sum_{m=1}^{M} \lambda_m \exp\!\left(-\frac{(t - \mu_m)^2}{2\sigma_m^2}\right)$$
   Draw candidate timestamps at rate $\lambda_{\max} = \sup_{t \in [0,T]} \lambda(t)$ and accept each at probability $\lambda(t)/\lambda_{\max}$.  
   *(Verification fixture: $\lambda_{\text{base}}=400\text{ veh/hr}$ peaking at $+1{,}800$ around $t=1{,}800$ with $\sigma=600\text{ s}$ integrates analytically to `983.3 veh/hr`.)*
2. **Platoon Headways (`Weibull` & `Cowan M3`):**
   - **Weibull($k$):** Coefficient of variation $\text{CV} = \sqrt{\Gamma(1+2/k)/\Gamma(1+1/k)^2 - 1}$ sweeps smoothly from strongly bursty ($k=0.6 \Rightarrow \text{CV}=1.758$), through memoryless Poisson ($k=1.0 \Rightarrow \text{CV}=1.000$), to metered platoons ($k=2.0 \Rightarrow \text{CV}=0.523$).
   - **Cowan M3 (`1975` — preferred for mixed traffic below ~400 PCU/hr):** Splits arrival stream into a bunched platoon share $(1-\alpha)$ at minimum headway $\tau$ and free-flowing share $\alpha$ with rate $\lambda = \frac{\alpha q}{1 - \tau q}$:
     $$F(h) = \begin{cases} 0, & h < \tau \\ 1 - \alpha \exp(-\lambda(h-\tau)), & h \ge \tau \end{cases}, \qquad \mathbb{E}[H] = \tau + \frac{\alpha}{\lambda} = \frac{1}{q}$$
     *(Verification fixture: at $q=1{,}200\text{ veh/hr}, \tau=1.2\text{ s}$, $\mathbb{E}[H] = 3.000\text{ s}$ exact while CV sweeps `1.428` at `70%` bunching to `0.600` at `0%` bunching.)*
3. **Dirichlet Modal Perturbation & Dynamic True PCU:**
   Sample modal split vector $\mathbf{p}_{\text{cls}} \sim \text{Dirichlet}(\kappa \cdot \bar{\mathbf{p}})$ centered on scenario mix (e.g., Indian urban mix `45% 2W @ 0.30, 15% 3W @ 0.80, 28% Car @ 1.00, 12% Heavy @ 2.20` $\approx 0.799\text{ PCU/veh}$, where `1,800 veh/hr = 1,438 PCU/hr`).
4. **Domain Randomization (`LemgoRL` + `T-REX`):**
   - Car-following model $\sim \text{UD}(\{\text{Krauss}, \text{IDM}\})$, volume scale $\sim U(0.85, 1.18)$.
   - Detector noise injected **only into `Observation` (`ObservationBuilder`)**: queue miss / false-positive / wave rates $\eta_{\text{queue}}, \eta_{\text{queue,pos}}, \eta_{\text{wave}} \sim U(0, 0.06)$, wait-time dropout $\eta_{\text{wait}} \sim U(0, 0.10)$.
   - Random mid-episode single-lane closures (`T-REX` blockage windows).

### Layer 3 — `sim_worker.py`: Calibrated SUMO `SL2015` Execution & Validation Gate (`Tier C`)
Spawns $W$ **OS multiprocessing workers** (**strictly 1 `libsumo` instance per process; NEVER multi-threading**, to avoid `std::bad_alloc` crashes!), clears `PYTHONPATH`, uses `traci.load()` to reuse compiled `.net.xml` cleanly, and collects variables via **TraCI/libsumo subscriptions**.

#### Initial `SL2015` Vehicle Class & Sublane Priors
Set `--lateral-resolution` evenly dividing carriageway width (`0.6 m` for `3.6 m` lanes -> 6 sublanes, or `0.5`/`0.7 m` for `3.5 m` Indian lanes; avoid `<0.4 m` to preserve throughput):

| `vType` | Length × Width | Typical Share | `minGapLat` (m) | `latAlignment` (LHT) | `lcSublane / lcPushy / lcAssertive` | `lcImpatience / sigma` | `HBEFA4` Family *(verify installed subsegments in SUMO 1.29.0)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `moto_2w` | 1.8 × 0.60 | 35–55% | 0.10–0.25 | arbitrary / compact | 0.2 / 0.85 / 0.85 | 0.8 / 0.6 | HBEFA4 4-stroke / 2-stroke MC & Moped |
| `auto_3w` | 3.2 × 1.40 | 10–20% | 0.20–0.35 | left / compact | 0.6 / 0.65 / 0.70 | 0.6 / 0.5 | HBEFA4 light petrol / CNG proxy |
| `car` | 4.0 × 1.60 | 20–35% | 0.30–0.50 | center / nice | 1.0 / 0.35 / 0.45 | 0.3 / 0.5 | HBEFA4 `PC_petrol_Euro-4..6d` |
| `lcv` | 5.0 × 1.90 | 3–8% | 0.40–0.60 | center / left | 1.2 / 0.20 / 0.30 | 0.2 / 0.4 | HBEFA4 LCV petrol/diesel |
| `bus_hv` | 10.3×2.50 / 7.5×2.50 | 4–10% | 0.40–0.70 | left / center | 1.5 / 0.10 / 0.20 | 0.1 / 0.4 | HBEFA4 Urban Bus / HGV |

*(Refine behavioral priors via `Chennai` & `pNEUMA` trajectory calibration in Phase 0; remember our `v6` spawn-tuning lesson: use `departSpeed="0"` or moderated `lcPushy` when dense red spawns occur so SUMO avoids lateral teleport warnings.)*

#### Mandatory Physics & Statistical Validation Gate (Run Before Large Corpus Generation!)
1. **Link Flow Match (`GEH` + `SQV`):**
   $$\text{GEH} = \sqrt{\frac{2(M - C)^2}{M + C}} < 5.0 \;\text{on } \ge 85\%\text{ of links}, \qquad \text{SQV} = \frac{1}{1 + \sqrt{\frac{(M - C)^2}{f \cdot C}}} \ge 0.85$$
   (`f = 1,000` hourly links, `10,000` daily, `30` travel times; `>0.90` very good, `>0.85` good, `>0.80` acceptable).
2. **`Indo-HCM 2017` Saturation Flow Gate:**
   $$SF = USF_0(w) \cdot w \cdot f_{bb} \cdot f_{br} \cdot f_{is}, \qquad USF_0(w) = \begin{cases} 630, & w < 7.0\text{ m} \\ 1140 - 60w, & 7.0 \le w \le 10.5\text{ m} \\ 500, & w > 10.5\text{ m} \end{cases}$$
   At $w = 7.0\text{ m}$, `Indo-HCM` predicts `5,040 PCU/hr` (`+37%` higher than linear `IRC:SP-41` `3,675 PCU/hr` because of lateral 2W packing). Calibrated SUMO discharge must stay within **$\pm 10\%–15\%$** of `Indo-HCM` across $w \in \{3.5, 7.0, 10.5\}\text{ m}$ and reproduce empirical positive 2W seepage ratios $R_s$.

---

## 4. Exact Scenarios, Geometries & Behavior Tiers (`1.5M` Laptop Corpus vs. `10M` Cloud Tier)

### 4.1 Road Network Topologies (Run with `dt = 10s` RL step, `0.5s` SUMO physics step)
1. **`E1_ISO_SYMM` (Isolated 4-Arm Symmetrical, `3.5 m` & `7.0 m` lanes):** `360` transitions per 1-hr episode.
2. **`E2_ISO_ASYM` (Isolated 4-Arm Asymmetric Indian Arterial, `7.0 m` N/S vs `3.5 m` E/W):** `360` transitions/ep; breaks directional symmetry overfitting.
3. **`E3_CORRIDOR_2X2` (2×2 Coupled 4-Junction Network):** **`1,440` transitions/ep** (`4 × 360`); fits comfortably inside `16 GB RAM` (`4` workers max) while unlocking genuine **upstream-downstream spillback (`C_t^1`)** and **Varaiya Max-Pressure** baselines!
4. **`E4_HELD_OUT_T` (Unseen 3-Leg T-Junction):** Held out strictly for Phase 3 zero-shot & `10`-episode `Seepage-GPI` cross-topology transfer evaluation.

*(Optional Cloud Tier: `RESCO Cologne 8-node`, `Ingolstadt 21-node`, and `4×4` `16-junction` Hangzhou/Jinan grids -> run locally as 1-worker evals or scale collection onto a 32–64 vCPU VM for full `SeepageRL-10M`.)*

### 4.2 `8` Scenario Families Across Demand Regimes
`SC1_2W_SURGE` (Cowan M3 `65%` bunched morning 2W peak) • `SC2_BALANCED_DIURNAL` (twin-peak Weibull $k=0.85$) • `SC3_FREIGHT_BLOCK` (`42%` bus/truck pore-blocking heavy corridor) • `SC4_REGIME_SHOCK` (mid-hour `SC1 -> SC3` jump) • `SC5_CRITICAL_VC` (`V/C ~ 0.92–1.05` + `LemgoRL` DR) • `SC6_SPILLBACK_OVER` (`V/C ~ 1.25` saturation & spillback) • `SC7_TREX_INCIDENT` (single-lane closure + camera dropout) • `SC8_EMPIRICAL_PRIOR` (`~20%` share calibrated to Chennai/pNEUMA/RESCO).

### 4.3 `4`-Tier Stratified Behavior-Policy Mixture
Collect every topology × scenario slice using `4` distinct behavior tiers (matching DataLight/OffLight/MADT best practice):
- **25% Legacy Cyclical & Actuated:** Webster Fixed-Time + SUMO Actuated / NEMA (`anchors Cal-QL` $V^\mu(s)$).
- **30% Seepage-Aware Heuristics:** `QUEUE_PRESSURE_PROXY` / `Advanced-MP` / `SOTL`.
- **30% Multi-Profile RL Checkpoints:** Intermediate + expert agents swept across preference vector $\boldsymbol{\omega}$.
- **15% Exploratory ($\varepsilon \in [0.1, 0.3]$) + `T-REX` Incident Stress:** Populates counterfactual branches & spillback recovery transitions.

---

## 5. Exact Transition Tuple Schema & Storage Pipeline (`Zarr` -> `Minari` -> `LazyMemmapStorage`)

Each RL decision transition saved to disk uses **542 B raw (`544 B` aligned `FP32`, vector-only)**:
- `obs` (`float32[60]`, `240 B`) & `next_obs` (`float32[60]`, `240 B`): padded `8 × 6` `Seepage-ATS` tokens + `8` phase/mask flags + `4` timing/spillback flags.
- `action` (`int32`, `4 B`), `valid_action_mask` (`bool[12]`, `12 B` or packed `8 B`), `reward_vec` (`float32[3]`, `12 B` = `[r_delay, r_throughput, r_emissions]`).
- `cmdp_cost_vec` (`float32[2]`, `8 B` = `[c_spillback, c_starvation]`), `preference_w` (`float32[3]`, `12 B`).
- `done` / `truncated` (`bool[2]`, `2 B`), `mc_return_v_mu` (`float32[3]` for `Cal-QL`), & episode/scenario metadata (`16 B`).

**Pipeline Flow & Sizes:**
- **Laptop Corpus (`1.5M` transitions):** `1,000` isolated (`E1+E2`) + `790` `2×2` (`E3`) episodes = **`~815 MB` raw FP32 -> `~360 MB` Blosc-Zarr**.
- **Full Blueprint Corpus (`SeepageRL-10M`: `10M` transitions):** `5M` isolated/corridor + `5M` `4×4` = **`5.07 GB` raw FP32 -> `2.30 GB` Blosc-Zarr**.
- Workers append chunks lock-free into `artifacts/datasets/<dataset_id>.zarr/` -> batch QA (`Polars` + `DuckDB` + `Plotly` HTML report verifying zero NaNs, target CVs, `GEH/SQV`, and `Indo-HCM` compliance) -> finalize into `Minari` snapshot + memory-mapped `LazyMemmapStorage` for GPU training without loading the corpus into RAM.
