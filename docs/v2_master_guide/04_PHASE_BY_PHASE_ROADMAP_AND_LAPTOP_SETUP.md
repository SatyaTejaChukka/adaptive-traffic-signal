# 04 — Phase-by-Phase Development Roadmap, Laptop Setup & Agent Execution Checklist

This document is the **actionable step-by-step build manual** for moving `SeepageRL` from **`v6.0.0`** (`artifacts/runs/v6_sumo_clean/`) to **`v2 SeepageWM-CalQL`** cleanly on this laptop without OOM crashes, DLL errors, or wasted compute.

---

## 1. Verified Hardware & Software Setup (`SatyaTeja` Laptop)

### 1.1 Measured Specs & Operating Caps
- **CPU:** `12th Gen Intel(R) Core(TM) i5-12450H` (`8` physical cores [`4P + 4E`], `12` logical processors, `2.00 GHz`) -> **Cap parallel `libsumo` workers at `4–5` OS processes** (`~2.0–3.5 GB` RAM total).
- **RAM:** `16.0 GB` (`15.7 GB` usable) -> **Never load full Zarr corpora into RAM.** Always stream `256`-sample batches from SSD via `LazyMemmapStorage` (`<3 GB` Python/PyTorch RAM).
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,095.5 MB` VRAM, Driver `610.91`, CUDA `13.3` UMD) -> Keep `d_model <= 128`, `batch_size = 256`, `float16` AMP, vector-only `Seepage-ATS` (`60 float32`, zero BEV image grids).
- **Storage:** `477 GB` SSD (`~356 GB` free) -> Ample space for `1.5M` corpus (`~360 MB` Zarr), TensorBoard logs, and checkpoints.
- **Primary Environment:** Global Python `3.13.17` (`C:\Users\satya\AppData\Local\Programs\Python\Python313\python.exe`), `GitHub CLI gh 2.108.0`, Eclipse SUMO `1.29.0`.

### 1.2 Mandatory Setup & Troubleshooting Checklist (Already Audited Here)
If setting up cleanly or debugging on Windows:
1. **Install All Libraries Globally:**
   ```powershell
   python -m pip install -r requirements.txt
   python -m pip install -e . --no-deps
   # Optional extra versioning/checkpoint tools:
   python -m pip install dvc safetensors mlflow "pyarrow>=23.0,<24"
   ```
2. **Fix 1 — `PYTHONPATH` Shadowing on `libsumo`:**
   Windows System Env sets `PYTHONPATH=C:\Program Files\SUMO\tools`, whose `_libsumo.pyd` links `python311.dll` and fails on Python `3.13`. Always set `$env:PYTHONPATH = ''` (or strip `SUMO\tools` inside worker bootstrap) so global PyPI `libsumo 1.29.0` loads from `site-packages`.
3. **Fix 2 — `libarrow2300` vs. `pyarrow 26` Isolation:**
   `libsumo 1.29.0` embeds Arrow 23; do **not** import `rerun` (`pyarrow 26`) inside the same Windows process as `libsumo`. Either keep `rerun` in the standalone Plane 2 UI process or install `pyarrow>=23.0,<24`.
4. **Fix 3 — `torch.compile` on Windows:**
   Use eager CUDA (`float16` AMP) or `torch.compile(..., backend="aot_eager")`. Do **not** pass `backend="inductor"` on native Windows (`TritonMissing` error unless running inside WSL2 Ubuntu).
5. **Fix 4 — GitHub PR Workflow:**
   Code pushes to `origin` (`SatyaTejaChukka/adaptive-traffic-signal`) and merges cleanly into `upstream` (`bindujabavurupudi/adaptive-traffic-signal`) via `gh pr create` / `gh pr merge`. Keep `.github/workflows/ci.yml` on `pip install -e ".[dev]"` so GitHub Actions stays under `1` minute without downloading CUDA wheels.

---

## 2. Phase-by-Phase Execution Plan (Human + AI Agent Specification)

Follow phases **strictly in order**—never start Phase $N+1$ until Phase $N$'s **Exit Gate** passes!

---

### Phase 0 — Gymnasium / `libsumo SL2015` Wrapper & Physics Calibration Gate
**Goal:** Replace slow TraCI sockets with a clean multi-junction `Gymnasium`/`TorchRL` environment running `libsumo SL2015`, verify `HBEFA4` emissions, and calibrate behavioral priors against `Indo-HCM 2017` + `Chennai`/`pNEUMA` targets.

- **Modules to Create / Update:**
  - `src/seepage_gen/__init__.py` & `src/seepage_gen/sumo_env.py`: `Gymnasium` env wrapping `libsumo` (`SL2015`, `step=0.5s`, `dt=10s`, `traci.load()`, variable subscriptions), emitting `60-float32` `Seepage-ATS` observations strictly separated from hidden truth (`Observation`), enforcing `LegalPhaseShield` (`3s` Yellow + `2s` All-Red, min/max green, conflict matrix).
  - `src/seepage_gen/networks.py`: Builds SUMO `.net.xml` templates for `E1_ISO_SYMM` (`3.5/7.0/10.5 m`), `E2_ISO_ASYM`, `E3_CORRIDOR_2X2`, and `E4_HELD_OUT_T` via `netconvert`.
  - `src/seepage_gen/calibration_gate.py`: Computes `GEH`, `SQV`, `Indo-HCM 2017` saturation flow $SF_0(w)$, `2W` seepage fraction $R_s$, and verifies exact installed `SUMO 1.29.0` `HBEFA4` emission class strings.
  - `tests/test_v2_phase0_env.py`: Verifies `libsumo` step speed, `Observation` purity, `LegalPhaseShield` invariance, `HBEFA4` queries, and zero crashes across `4–5` parallel OS worker processes.
- **Estimated Time (`SatyaTeja` Laptop):** `1–2 hours` compute tests (plus `1–2 days` coding).
- **Exit Gate (Must Pass Before Phase 1):**
  - [ ] `GEH < 5.0` on `>= 85%` calibrated test links & **`SQV >= 0.85`**.
  - [ ] SUMO `SL2015` saturation flow matches `Indo-HCM 2017` within **`±10–15%`** across `w = 3.5, 7.0, 10.5 m` with positive 2W seepage ratio $R_s$.
  - [ ] `4–5` parallel `libsumo` processes complete `100` multi-episode reloads with zero crashes and `< 3.5 GB` RAM.

---

### Phase 1 — Hybrid Statistical Demand Generator & `1.5M` Corpus (`Zarr` -> `Minari`)
**Goal:** Build the statistical + generative demand generator and collect the **1.5M-transition** stratified offline dataset (`Mode A`) cleanly validated before GPU training.

- **Modules to Create:**
  - `src/seepage_gen/macro_od.py`: Loads `Chennai`/`pNEUMA`/`RESCO` empirical priors (`~20%` share) + Physics-Constrained `CFM` / `GeneraLight WGAN` OOD flow matrix sampler (`epsilon in {0, 0.005, 0.01, 0.05, 0.1}`).
  - `src/seepage_gen/arrival_synth.py`: NHPP **Lewis-Shedler thinning** (`SC1..SC8`), **Cowan M3 / Weibull** headway sampler, **Dirichlet** modal splits, `LemgoRL` detector noise, and `T-REX` incident injection -> `.rou.xml`.
  - `src/seepage_gen/sim_worker.py` & `src/seepage_gen/collect_corpus.py`: Resumable OS multiprocessing collector (`5` workers isolated / `4` workers `2×2`) sweeping `4` behavior policy tiers (`25%` Fixed/Actuated, `30%` Queue/MP, `30%` RL checkpoints, `15%` Exploratory + `T-REX`), computing Monte-Carlo returns $V^\mu(s)$ (`Cal-QL`) and writing lock-free `Zarr` chunks -> `Minari`.
  - `src/seepage_gen/qa_report.py`: Runs **`Polars` + `DuckDB` + `Plotly`** outputting `artifacts/datasets/<dataset_id>/qa_report.html` (headway CVs, Q-Q checks, zero NaNs, `GEH/SQV`, class splits).
  - `tests/test_v2_phase1_synth.py`: Analytical vs empirical Monte-Carlo tests for NHPP expectation (`983.3 veh/hr`), Cowan M3 exact mean headway (`3.000s`), Weibull CVs, and Zarr round-trip integrity.
- **Estimated Time (`SatyaTeja` Laptop):** **`4–6 hours`** compute (`1` overnight chunked batch for `1.5M` transitions -> `~360 MB` Blosc-Zarr). *(Note: Do NOT build the `30%` RL-checkpoint tier manually until bootstrap Phase 2 policies exist—collect `70%` Fixed/Heuristic/Exploratory first, or iteratively bootstrap `30%` RL checkpoints cleanly!)*
- **Exit Gate (Must Pass Before Phase 2):**
  - [ ] `qa_report.html` confirms `0` NaNs/Infs, statistical headway CV match, valid CMDP/reward shapes (`544 B` FP32 vector), and `dataset_manifest.json` SHA-256 recorded.

---

### Phase 2 — `SeepageWM-CalQL` Core, `ACTTIME` Auditor & Zero-Bottleneck Observability
**Goal:** Build and offline-pretrain the continuous `Seepage-GPI` network, `Cal-QL + Envelope MOQ + Lagrangian CMDP` learner, `K=3–5` Physics-Informed World Model, `ACTTIME` counterfactual auditor, and async TensorBoard/W&B telemetry (`<2%` overhead).

- **Modules to Create:**
  - `src/seepagerl/v2/encoders.py`: Continuous `Seepage-GPI` strip/zone encoder + `FRAP` pairwise head + 2-layer Lower Transformer (`d_model=128`, LayerNorm).
  - `src/seepagerl/v2/agent.py`: `Cal-QL` vector critic (`m=3` heads: delay, throughput, HBEFA4 emissions) + `Envelope MOQ` convex-envelope operator $H$ with homotopic loss + `2` CMDP Lagrange heads ($C_t^1$ spillback, $C_t^2$ starvation) + `TSLU` action masking.
  - `src/seepagerl/v2/world_model.py`: Probabilistic $K=3–5$ dynamics/reward/cost ensemble + conservation regularizer + epistemic variance $\sigma_M^2$.
  - `src/seepagerl/v2/counterfactual.py`: `XGate` + `ACTTIME` multi-step counterfactual rollout engine, regret $\Delta\hat{\mathbf{R}}(a^*, a')$, and Integrated Gradients attributions.
  - `src/seepagerl/v2/observability.py`: Pinned-memory non-blocking scalar logger (`N_log=500`), gated uncompiled validation probe (`N_diag=2,000`: weight/grad histograms, `delta_W_rel`, $\tau$-dormant `ReDo` >15%, `srank_0.01`, `GraMa`, `DfI(W)`, attention entropy), `safetensors` checkpoints, and DuckDB/W&B `manifest.json` logger.
  - `tests/test_v2_phase2_core.py`: Shapes, rotation/flip invariance, `Cal-QL` lower-bound inequality, CMDP Lagrange update test, `<2%` logging overhead profiler test (`torch.profiler`), and `ReDo` reset trigger test.
- **Estimated Time (`SatyaTeja` Laptop):** **`4–7 hours`** offline GPU pretraining on `RTX 3050` across `3–5` seeds (`~1.2 hrs/seed`, `<1 GB` VRAM, SSD memmap `<3 GB` RAM).
- **Exit Gate (Must Pass Before Phase 3):**
  - [ ] Offline `Cal-QL` policy beats **every** individual behavior policy inside `SeepageRL` offline dataset across `SC1–SC8`.
  - [ ] TensorBoard shows smooth weight/grad histograms, `tau-dormant < 10%`, stable `srank`, and `<2%` logging overhead.

---

### Phase 3 — `50:50 RLPD` Online Fine-Tuning, Cross-Topology Transfer & Baselines
**Goal:** Run `50:50 RLPD` online adaptation inside live `libsumo SL2015` (proving `Cal-QL` prevents CQL's fine-tuning dip), run `Rerun`/`Viser` Shadow UI live checks, test transfer to `E4_HELD_OUT_T` (3-leg) & RESCO layouts, and benchmark comparable baselines under identical TSLU shields.

- **Modules to Create:**
  - `src/seepagerl/v2/train_online.py`: Offline-to-online `50:50 RLPD` trainer pulling `4` parallel `libsumo` rollout workers + `LazyMemmapStorage` offline buffer, plus optional `PromptGAT` / offline curriculum scripts and `1` isolated CPU Shadow Evaluator feeding `Rerun`/`Viser` via `pyzmq`.
  - `src/seepagerl/v2/baselines.py`: Clean `libsumo` implementations of `FIXED_WEBSTER`, `SUMO_ACTUATED_NEMA`, `SOTL`, `ADVANCED_MP_PCU`, `IDQN`, `FRAP`, `DATALIGHT`, `DREAMERV3_TSC` (plus `ADVANCED_COLIGHT`, `MAPPO`, `OFFLIGHT`, `DTLIGHT` as capacity allows).
  - `tests/test_v2_phase3_rlpd.py`: `RLPD` 50/50 batch ratio check, zero-unlearning dip smoke test, and zero-shot `E4_HELD_OUT_T` 3-arm execution check.
- **Estimated Time (`SatyaTeja` Laptop):** **`10–16 hours`** total across `5` seeds (`2` overnight batches).
- **Exit Gate (Must Pass Before Phase 4):**
  - [ ] `SeepageWM-CalQL` eliminates the vanilla-CQL unlearning dip during online handover.
  - [ ] Statistically significant `rliable` IQM improvements over classical & `IDQN`/`FRAP` baselines on both undersaturated & spillback regimes (`E1, E2, E3`) and transfers cleanly onto unseen `E4_HELD_OUT_T` (`0` TSLU shield failures).

---

### Phase 4 — Ablations, `T-REX`, `Sim2Signal`, `ACTTIME` 3-Level Audit & `rliable` Confirmation
**Goal:** Produce causal scientific proof: `8`-point ablations, `T-REX` lane-closure/rerouting disruptions, `Sim2Signal` (`observation/action/transition/reward`) gap evaluation, and `1,000`-point `ACTTIME` 3-level counterfactual audit across `10` seeds of top models.

- **Modules to Create:**
  - `src/seepagerl/v2/eval_audits.py`:
    - Runs `8`-point ablation toggles (`w/o Seepage-GPI`, `Cal-QL`, `RLPD`, `Envelope MOQ`, `CMDP`, `Physics WM`, `Stratified Data`, `Dynamics Grounding`).
    - Runs `ACTTIME` branching: snapshots `1,000` live SUMO states, steps rival candidate actions inside ground-truth SUMO, logs **Factual MAE**, **Counterfactual Effect NMAE**, and **Ranking Reversal Rate** vs. World Model uncertainty $\sigma_M^2$.
    - Aggregates raw per-episode CSV/Parquet files via **`rliable`**: `IQM`, 95% stratified bootstrap CIs, Performance Profiles, and Probability of Improvement (`rliable_summary.json` + publication PDF/PNG plots).
- **Estimated Time (`SatyaTeja` Laptop):** **`10–18 hours`** (`2` overnight batches under `Mode A`; if running all `12` baselines × `10` seeds × `4×4` RESCO grids at `10M` scale, burst finalized scripts to a cloud 32–64 vCPU + RTX 4090/A100 instance for `~1–2` days).

---

### Phase 5 — Dataset Packaging (`Croissant 1.1` + Gebru Datasheet) & Paper Manuscripts
**Goal:** Package reproducible Docker/Conda/pip artifacts, generate dataset datasheet + **Croissant 1.1 JSON-LD** metadata alongside `.rrd` Rerun demo recordings, update `docs/paper_manuscript.md` directly from verified `rliable_summary.json` & `manifest.json`, and run final CI & submission checks (`IEEE T-ITS` / `TR-C` transportation framing or `NeurIPS`/`ICML`/`ICLR` submission).

---

## 3. Summary Time Chart (`Mode A` Laptop vs. `Mode B` Cloud-Burst)

| Execution Option | Total Data | Compute Time on Your Laptop | Ideal When |
| :--- | :--- | :--- | :--- |
| **`Mode A` (Recommended First):** All dev, `E1–E4` (`2×2` max), `1.5M` corpus, `3–5` ablation seeds, `10` seeds on top models | **`~1.5M` (`~360 MB` Zarr)** | **`~30–50 compute hrs`** (**5–6 overnight runs** + normal coding) | Developing, debugging, proving all hypotheses locally at zero cloud cost (`IEEE T-ITS` / `TR-C` quality). |
| **`Mode B` (Full `10M` Blueprint + `4×4` Grids):** Local `Mode A` validation + cloud burst for full `10M` × `10`-seed `12`-baseline matrix | **`10M` (`2.30 GB` Zarr)** | *~2–4 weeks if local*; **`~1–2 days`** on cloud 32–64 vCPU + A100/4090 VM | Final camera-ready `10M` / `4×4` RESCO sweep for `NeurIPS Datasets` / `ICML` / `ICLR`. |
