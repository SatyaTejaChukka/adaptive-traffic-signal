# SeepageRL v2 Laptop Execution Plan: Data Generation, Live Observability, Tool Stack, Scenarios & Time Budget

**Target Machine (`SatyaTeja` — Verified Locally):**
- **CPU:** 12th Gen Intel Core `i5-12450H` (`8` physical cores [`4P + 4E`], `12` logical threads, `2.00 GHz` base)
- **RAM:** `16.0 GB` (`15.7 GB` usable) — **primary concurrency cap**
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,095.5 MB` VRAM, Driver `610.91`, CUDA `13.3` UMD)
- **Storage:** `477 GB` SSD (`~356 GB` free)
- **Python Environment:** Global Python `3.13.17` (`C:\Users\satya\AppData\Local\Programs\Python\Python313\python.exe`) with dependencies managed in [`requirements.txt`](../requirements.txt) and [`pyproject.toml`](../pyproject.toml)

**Companion Blueprint:** [`improvements/seepage_wm_calql_v2_blueprint.md`](seepage_wm_calql_v2_blueprint.md)  
**Baseline Codebase (`v6.0.0`):** [`src/seepagerl/`](../src/seepagerl/) (`SignalAutomaton`, `LegalPhaseShield`, `TrafficIntersectionSimulator`, SUMO `SL2015` validation)

---

## 1. Complete Architecture: How Data Generation, Simulation, Training & Live UI Fit Together

Never feed naive `random.random() < p` Poisson loops directly into training, and never render GUI traffic inside the hot RL gradient loop. Run a **decoupled 4-stage pipeline**:

```text
[Stage 1: Statistical & Empirical Demand Synthesis (Python)]
   NHPP rush surges + Cowan M3 / Weibull platoon headways + Dirichlet class mixes
   + LemgoRL sensor noise + T-REX incident specs  ==>  `.rou.xml` + `.sumocfg`
                                    │
                                    ▼
[Stage 2: Closed-Loop Physics Generation (`libsumo` SL2015, 4-5 OS Workers Max)]
   Validates against GEH < 5, SQV >= 0.85, and Indo-HCM 2017 SF_0(w)
   Collects transitions under 4 behavior policies ==> Zarr chunks -> Minari snapshot
                                    │
                                    ▼
[Stage 3: GPU RL & World-Model Training (`RTX 3050`, LazyMemmap SSD Streaming)]
   Offline Cal-QL + Envelope MOQ + CMDP + K=3..5 World Model -> 50:50 RLPD Online
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        ▼ (Async pinned copy /500)  ▼ (Uncompiled probe /2k)    ▼ (1 Shadow CPU worker /1k)
[TensorBoard & W&B Curves]   [Weights, Grads, ReDo, srank]  [Rerun / Viser / SUMO-GUI]
```

---

## 2. Exact Software & Libraries to Use (All Verified on This Machine)

Every package below is already included in [`requirements.txt`](../requirements.txt) and tested for Python `3.13` Windows compatibility:

| Pipeline Role | Software / Library | Verified Version | Exact Purpose & Why Chosen |
| :--- | :--- | :--- | :--- |
| **Statistical Demand Generation** | `numpy`, `scipy` (`scipy.stats`), `scikit-learn` | `2.5.5`, `1.18.1`, `1.10.0` | NHPP **Lewis-Shedler thinning**, **Cowan M3 / Weibull** headway dispersion, **Dirichlet** modal splits (`2W/3W/Car/Bus/Truck`), and LHS domain-randomization sweeps. |
| **Data QA & Distribution Checks (Plane 1)** | `polars`, `duckdb`, `plotly` | `2.2.0`, `2.0.1`, `7.2.0` | Fast batch SQL/Arrow checks on generated episodes before training: headway CV Q-Q plots, `GEH < 5`, `SQV >= 0.85`, and `Indo-HCM 2017` saturation-flow curves exported to HTML. |
| **Micro-Physics Traffic Engine** | **Eclipse SUMO `1.29.0`** via **`libsumo`** (`SL2015`) | `1.29.0` | In-process C++ simulation (**`~343–400 steps/s`** measured locally on isolated `SL2015`, `1.74x+` faster than socket `traci`), simulating real 2W lateral seepage, acceleration, spillback, and `HBEFA4` emissions. |
| **Offline Corpus & SSD Streaming** | `zarr`, `minari`, `tensordict`, `pyarrow` (`>=23.0,<24`) | `3.4.2`, `0.6.0`, `0.15.7` | Lock-free multi-worker chunk writes (`zarr`) -> standardized `minari` datasets -> `LazyMemmapStorage` streaming (`256` batches) from NVMe SSD so `16 GB RAM` never overflows. |
| **RL Environment & Deep Learning** | `torch` (`+cu128`), `torchrl`, `gymnasium` | `2.11.0+cu128`, `0.15.0`, `1.4.0` | Eager CUDA + `float16` AMP (or `torch.compile(..., backend="aot_eager")`) on `RTX 3050` for `Seepage-GPI`, `Cal-QL + Envelope MOQ + CMDP`, and `K=3–5` World Model ensemble. |
| **Live Curves, Weights & Grads (Planes 3–4)** | **`TensorBoard`** (local UI) + **`Weights & Biases (wandb)`** | `2.22.0`, `0.31.3` | Browser dashboard (`localhost:6006`) plotting loss/delay/reward/$\lambda_k$ live (`N_log=500`), plus **`add_histogram` layer weight/gradient norms & deep RL plasticity health** (`N_diag=2000`). |
| **Live Traffic & Interactive Weight Control (Plane 2)** | **`sumo-gui` / `netedit`**, **`rerun-sdk`**, **`viser`**, `pyzmq`, `pygame` | `0.47.0`, `1.1.1`, `27.3.0`, `2.6.1` | Standalone Shadow Evaluator worker pulls latest weights every `500–1,000` updates to stream live intersection traffic, preference-weight ($\boldsymbol{\omega}$) sliders, and time-scrubbable `.rrd` counterfactual rollouts without slowing training. |
| **Statistical Paper Reporting** | `rliable`, `matplotlib`, `seaborn` | `1.2.0`, `3.11.2`, `0.13.2` | Interquartile Mean (`IQM`), 95% stratified bootstrap CIs, Performance Profiles, and Probability of Improvement across seeds. |

### Critical Windows Configuration Rules Observed on This Laptop
1. **`PYTHONPATH` Shadowing Rule:** Windows currently defines `PYTHONPATH=C:\Program Files\SUMO\tools`, whose bundled `_libsumo.pyd` links `python311.dll` and fails on Python `3.13`. Always clear `PYTHONPATH` in training/generation scripts (e.g., `$env:PYTHONPATH = ''` in PowerShell or strip it at module startup in `seepage_gen`) so global PyPI `libsumo 1.29.0` loads from `site-packages`.
2. **Arrow DLL Isolation (`libsumo` vs. `rerun`):** `libsumo 1.29.0` embeds `libarrow2300` (Arrow 23). Do **not** import `libsumo` and `rerun` (`pyarrow 26.0.1`) in the same Windows process; either run `rerun` in the decoupled Plane 2 UI process (recommended) or install `pip install "pyarrow>=23.0,<24"` (`requirements.txt` already pins `>=23.0,<24`).
3. **`torch.compile` on Windows:** Use eager CUDA or `backend="aot_eager"`. `backend="inductor"` raises `TritonMissing` on native Windows (unless running in WSL2 Ubuntu).
4. **No Local 7B LLM:** With `4 GB` VRAM, do not run local `Qwen2.5-7B`; author `PromptGAT` dynamics shifts via scripted configs or external APIs (`0 GB` local VRAM).

---

## 3. How to Monitor Live Training, Weight Updates & Graphs Without Slowing Down

Do **not** embed `sumo-gui`, Pygame, `.item()`, or Matplotlib plots inside GPU update steps. Use two browser tabs + optional Shadow UI:

### Tab 1: Live Curves, Weight Histograms, Gradients & Plasticity (`TensorBoard` + `W&B`)
Launch locally in a separate terminal while training runs:
```powershell
tensorboard --logdir artifacts\v2_tb --port 6006
```
Open `http://localhost:6006` to watch in real time:
1. **Every `500` gradient steps (`On-Device Async Copy` — <2% overhead):**
   - `train/td_loss`, `train/cql_pushdown_loss`, `train/wm_nll_loss`, `train/q_mean`, `train/q_std`
   - `cmdp/spillback_cost_c1`, `cmdp/starvation_cost_c2`, `cmdp/lambda_spillback`, `cmdp/lambda_starvation`
   - `eval_shadow/avg_delay_sec`, `eval_shadow/throughput_vps`, `eval_shadow/w95_sec`, `eval_shadow/hbefa4_co2_g`
2. **Every `2,000` gradient steps (`Gated Uncompiled Validation Probe`, fixed `256`-sample batch):**
   - **`Histograms` tab (`add_histogram`):** Every layer's **weights (`W`)** and **gradients (`dL/dW`)** updating live so you immediately detect vanishing/exploding layers or frozen heads.
   - **Plasticity health scalars:**
     - **$\tau$-Dormant Neuron Ratio:** Trigger selective **`ReDo` re-initialization** if $>15\%$.
     - **Effective Feature Rank ($\text{srank}_{0.01}$):** Catch representation collapse under high offline-to-online replay.
     - **`GraMa` Gradient Capacity & `Seepage-GPI` Spatial Attention Entropy:** Verify neighbor attention does not collapse to a constant weight.

### Tab 2: Live Traffic Simulation, Interactive Preference Weights & Counterfactuals (`Shadow Worker`)
Run `1` dedicated CPU worker (or evaluate saved checkpoints interactively) every `500–1,000` updates:
- **`sumo_simulation.py` / `sumo-gui`:** Visual inspection of lateral 2W filtering, stopped queues, and phase colors ([validation.py](../src/seepagerl/model/validation.py)).
- **`Rerun` + `Viser` (via ZeroMQ `CONFLATE=1` drop-oldest):**
  - Time-scrub backwards over `.rrd` episodes to inspect counterfactual rollouts (`ACTTIME` phase-branch comparisons).
  - Drag `Viser` preference sliders (`w_delay, w_throughput, w_emissions`) live to watch the signal policy shift priorities in real time without retraining.

---

## 4. Scenario & Environment Matrix (Laptop-Sized Corpus: `1.5M` Transitions)

Because **RL needs diverse counterfactual closed-loop outcomes across congestion regimes**, we scale our `v6` synthetic scenarios into **4 SUMO `SL2015` geometries × 8 stochastic demand/disruption families × 4 behavior policies**:

### A. 4 Road Network Geometries (`--lateral-resolution 0.5` or `0.6 m`, `step = 0.5 s`)

| Env ID | Layout & Purpose | Junction Count | Transitions / 1-hr Ep (`dt=10s`) | Target Worker Cap (`16 GB RAM`) |
| :--- | :--- | :---: | :---: | :---: |
| **`E1_ISO_SYMM`** | Isolated 4-arm intersection (`w = 3.5 / 7.0 m` variants) | `1` | `360` | `5` CPU workers (`~1.8 GB` total) |
| **`E2_ISO_ASYM`** | Asymmetric Indian 4-arm (`N/S` `7.0 m` arterial vs `E/W` `3.5 m` side street) | `1` | `360` | `5` CPU workers |
| **`E3_CORRIDOR_2X2`** | **2×2 arterial network (4 coupled junctions)** — enables genuine downstream queue spillback & real **Varaiya Max-Pressure** on 16 GB RAM | `4` | `1,440` | `4` CPU workers (`~2.2 GB` total) |
| **`E4_HELD_OUT_T`** | **Unseen 3-leg T-junction** (held out strictly for Phase 3 zero-shot & 10-ep `Seepage-GPI` transfer tests) | `1` | `360` (eval/transfer) | `4` CPU workers |

*(Keep full `4×4` 16-junction `RESCO Cologne/Ingolstadt/Hangzhou` networks for held-out evaluation and single-worker/small-batch tests locally, or burst them to a 32–64 vCPU cloud VM if scaling to `SeepageRL-10M`.)*

### B. 8 Statistical & Disruption Scenario Families (Covering `V/C` `0.35` to `1.30`)

| Scenario Family | Arrival Process & Headways | Modal / Uncertainty Setup | Role in Training & Validation |
| :--- | :--- | :--- | :--- |
| **`SC1_2W_SURGE`** | NHPP single Gaussian morning wave, **Cowan M3 (`65%` bunched, $\tau=1.2\text{s}$)** | Dirichlet centered `[50% 2W, 15% 3W, 25% Car, 10% HV]` | High frontal seepage accumulation & burst discharge |
| **`SC2_BALANCED_DIURNAL`** | Dual-peak NHPP ($\lambda_{\text{base}}=400 \to 1{,}600$ veh/hr), **Weibull ($k=0.85$)** | Balanced Dirichlet `[35% 2W, 12% 3W, 35% Car, 18% HV]` | General undersaturated-to-moderate flow tracking |
| **`SC3_FREIGHT_BLOCK`** | Moderate NHPP (`V/C ~ 0.78`), Weibull ($k=1.1$) | Heavy Dirichlet `[20% 2W, 8% 3W, 30% Car, 42% Bus/Truck]` | Severe pore blockage + startup inertia + emissions trade-off |
| **`SC4_REGIME_SHOCK`** | Step + smooth transition mid-episode (`SC1 -> SC3` across hour) | Modal mix + OD split shift mid-episode | Tests adaptation without catastrophic forgetting |
| **`SC5_CRITICAL_VC`** | Sustained near-capacity (`V/C ~ 0.92–1.05`), fluctuating OD | `LemgoRL` DR: volume `~ U(0.85, 1.18)`, Krauss/IDM random choice | Near-saturation stability & threshold sensitivity |
| **`SC6_SPILLBACK_OVER`** | `V/C ~ 1.25` peak surge on `E3_CORRIDOR_2X2` | Saturated downstream links | Generates CMDP spillback (`C_t^1`) & starvation (`C_t^2`) violations |
| **`SC7_TREX_INCIDENT`** | Random 5–10 min single-lane blockage + rerouting shockwave | `LemgoRL` detector noise (`0–6%` miss/false pos, `0–10%` wait dropout) | Epistemic robustness & world-model uncertainty grounding |
| **`SC8_EMPIRICAL_PRIOR`** | Calibrated from `Chennai`, `pNEUMA`, `RESCO`, `Indo-HCM 2017` profiles (`~20%` corpus share) | Anchored physical speeds, lateral alignment & cycle priors | Grounds synthetic generator to empirical city distributions |

### C. Recommended Laptop Corpus Size (`1.5M` Transitions, Expandable to `10M`)
- **Isolated (`E1 + E2` across `SC1–SC8`):** `1,000` × 1-hr episodes = **`360,000` transitions**
- **Coupled `2×2` Corridor (`E3_CORRIDOR_2X2` across `SC1–SC8`):** `790` × 1-hr episodes × `4` junctions = **`1,137,600` transitions**
- **Total Corpus:** **`~1.50M` transitions (`~4,160` intersection-hours)** across **4 stratified behavior policies**:
  - `25%` (`375k`): Legacy Fixed / Webster / SUMO Actuated (`V^\mu` anchor)
  - `30%` (`450k`): Seepage-Aware `QUEUE_PRESSURE_PROXY` / `Advanced-MP` / `SOTL`
  - `30%` (`450k`): Trained & intermediate Multi-Profile RL checkpoints swept across $\boldsymbol{\omega}$
  - `15%` (`225k`): Exploratory ($\varepsilon \in [0.1, 0.3]$) + `SC7_TREX_INCIDENT` / `SC6_SPILLBACK_OVER`
- **Storage Footprint (Vector-Only `Seepage-ATS`, `544 B/trans` FP32):**
  - **`~815 MB` raw FP32 / `~360 MB` Blosc-Zarr** — fits easily in SSD cache while leaving >`350 GB` free.

---

## 5. Exact Time Estimates on Your Laptop (`i5-12450H` + `16 GB` + `RTX 3050 4 GB`)

### Verified Micro-Benchmarks (Directly Measured on This Machine)
- **SUMO `SL2015` via `libsumo`:** `0.175s` for `60s` (`~343 steps/s`), `1.500s` for `600s` `S2_BALANCED` (`399.9 steps/s`). Expect `~10–14s` per `1-hr` (`3,600s` @ `0.5s` physics step + `dt=10s` RL step) isolated episode/worker, and `~35–55s` per `1-hr` `2×2` 4-junction episode/worker under `4–5` parallel workers.
- **`RTX 3050 4 GB` CUDA (`633,084`-param prototype):** Compact Transformer + Critic + `K=5` WM at `batch_size=256`, `float16` AMP ran `200` steps in `17.207s` (`11.6 updates/s`, `55.1 MB` peak VRAM; ~`50k` updates = `~72 min` before loop/GradScaler optimization).

### Phase-by-Phase Laptop Execution Schedule

| Phase | Scope on This Laptop (`Mode A` Pilot/Core) | Concurrency & Memory | Estimated Compute Time | Run Pattern |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | `Gymnasium` + `libsumo` `SL2015` wrapper, `GEH < 5` / `SQV >= 0.85` / `Indo-HCM 2017` calibration gate (`Chennai`/`pNEUMA` priors) | `4–5` CPU workers, `<2.5 GB` RAM | **`~1–2 hours`** (compute tests) | Daytime interactive |
| **Phase 1** | Statistical NHPP/Cowan/Dirichlet generator + `1.5M` `SL2015` Zarr/Minari corpus + `Polars/DuckDB/Plotly` QA report | `5` workers (isolated) -> `4` workers (`2×2`), `~360 MB` Zarr | **`~4–6 hours`** total | **1 overnight batch** (chunked/resumable) |
| **Phase 2** | Train `SeepageWM-CalQL` (`K=3..5` WM + `Cal-QL` + `Envelope MOQ` + `CMDP`) offline for `3–5` seeds (`50k–80k` updates/seed) + `TensorBoard` weights/plasticity + `ACTTIME` audit | `RTX 3050` (`<0.5 GB` VRAM, SSD memmap `<3 GB` RAM) | **`~4–7 hours`** (`~1.2 hrs/seed`) | **1 overnight run** |
| **Phase 3** | Online `50:50 RLPD` fine-tuning (`5` seeds), zero-shot & `10-ep` transfer to `E4_HELD_OUT_T`, plus `8–12` comparable baselines under identical TSLU shield + `Rerun`/`Viser` shadow evals | `4` parallel `libsumo` rollout workers + `RTX 3050` | **`~10–16 hours`** total | **2 overnight batches** |
| **Phase 4** | Structured ablations + `T-REX` stress + `Sim2Signal` gap check + `10`-seed `rliable` confirmation on final top models | `4–5` workers + `RTX 3050` | **`~10–18 hours`** total | **2 overnight batches** |
| **Total (`Mode A`)** | Complete verified local proof & IEEE T-ITS / TR-C core evidence (**`1.5M` corpus**) | Safe `<8 GB` active RAM, `<1 GB` VRAM | **`~30–50 hours` compute** | **~5–6 overnight runs** + daytime dev |

*(If scaling afterward to the full **`10M` corpus + `10` seeds × `12` baselines × `8` ablations on `4×4` RESCO grids**, keep all code & hyperparams validated under `Mode A` on your laptop, then run the `10M` generation and `10`-seed `4×4` sweeps on a 32–64 vCPU + RTX 4090/A100 cloud instance for ~1–2 days instead of locking your laptop for 2–4 weeks.)*
