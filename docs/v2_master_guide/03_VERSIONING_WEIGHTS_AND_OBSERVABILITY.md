# 03 — Versioning, Results/Outputs Noting, Weight Updation & Live Observability

This manual answers a critical engineering question directly:
> *"What software and structured logs should we use to track code versions, dataset versions, experiment results/outputs, live weight updates during training, and live traffic visualization?"*

---

## 1. Master MLOps Matrix: Which Software Tracks What

Never mix code, giant datasets, evaluation CSVs, and neural weights into one messy folder. Track **five clean layers**, each using the right tool:

| What You Are Tracking | Primary Software / Format | Already Installed / Included? | Where Data Lives | Why This Tool |
| :--- | :--- | :--- | :--- | :--- |
| **1. Code, Network XMLs & Configs** | **`Git` + `GitHub` + `gh CLI 2.108.0`** | **Yes** (repo + `gh`) | Git history (`SatyaTejaChukka` -> `bindujabavurupudi` PRs) | Tracks exact commits, PR reviews, CI checks, and release tags (`v6.0.0`, `v2.0-phase1`). |
| **2. Large Datasets (`360 MB+`) & Checkpoints** | **`Minari 0.6.0` + `Zarr 3.4.2` + `DVC`** (`3.67.1` optional) + `Safetensors` | `Minari`, `Zarr` **Yes**; `DVC`/`Safetensors` via `pip` | `artifacts/datasets/`, `checkpoints/` (`.dvc` pointers in Git) | Keeps Git fast while cryptographically hashing gigabytes of transitions and weights. |
| **3. Experiment Results & Version Outputs** | **`Weights & Biases (wandb 0.31.3)`** + **Immutable `manifest.json`** + **`DuckDB 2.0.1` Index** *(or offline `MLflow`)* | **Yes** (`wandb`, `duckdb`, [`manifest.py`](../../src/seepagerl/experiments/manifest.py)) | `artifacts/runs/<run_id>/` + W&B Run Table | Compares `v2.0` vs `v2.1` vs `v2.2` metrics (`rliable` IQM, CI, SUMO results) with exact commit SHA links. |
| **4. Live Weight Updates, Grads & Plasticity** | **`TensorBoard 2.22.0`** (`localhost:6006`) + **Non-Blocking Probe Hooks** + **Step Checkpoints (`.pt` / `.safetensors`)** | **Yes** (`tensorboard`, `torch`) | `artifacts/tb/<run_id>/` + `checkpoints/<run_id>/` | Plots live curves (`N_log=500`), weight/grad histograms (`N_diag=2000`), **`||\Delta W||_2` update ratios**, and **`ReDo` / `srank` plasticity**. |
| **5. Live Traffic, Preference Sliders & Replay** | **`sumo-gui` / `netedit`** + **`Rerun 0.47.0`** + **`Viser 1.1.1`** + **`pyzmq 27.3.0`** | **Yes** | Standalone Shadow CPU Worker (`artifacts/rrds/`) | Time-scrubs episodes backwards (`.rrd`), shifts $\boldsymbol{\omega}$ live via sliders, and inspects SUMO sublanes at `<2%` training overhead. |

*(Note: The blueprint also mentions `Aim` for self-hosted scalars, which does not ship a Windows Py3.13 wheel. On this Windows laptop, **`TensorBoard` + `W&B` (or optional local `MLflow`)** covers 100% of scalar/weight/profiler tracking cleanly.)*

---

## 2. How to Version Code, Datasets & Models Cleanly

### 2.1 Code Versioning (`Git` + `GitHub`)
- Every milestone phase creates a PR from `SatyaTejaChukka:main` -> `bindujabavurupudi:main` gated by GitHub Actions CI.
- Tag finalized milestone releases cleanly (`git tag -a v2.0-phase1 -m "Calibrated 1.5M SL2015 corpus"`).
- **Rule:** Never commit `.zarr/`, large `.pt`/`.safetensors` checkpoints, TensorBoard event files, or raw `sumo_gui_runs/` into standard Git history! Keep them in `.gitignore` and track pointers/manifests instead.

### 2.2 Dataset & Large Checkpoint Versioning (`Minari` + `DVC` / `W&B Artifacts`)
Option A (**`Minari` + SHA-256 `manifest.json` — zero extra infra**):
- Freeze each generated corpus under an immutable version ID: `artifacts/datasets/seepagerl_v2_1p5M_sl2015_c1/` with a `dataset_manifest.json` recording generator seed, git commit, NHPP/Cowan params, `GEH/SQV/Indo-HCM` QA scores, and chunk SHA-256 hashes.
- Use `Minari` metadata & `LazyMemmapStorage` index cleanly so every training run logs `dataset_id` + `dataset_sha256`.

Option B (**Add `DVC` (`dvc 3.67.1`) for team sync**):
```powershell
pip install dvc safetensors
dvc init
dvc add artifacts\datasets\seepagerl_v2_1p5M_sl2015_c1
git add artifacts\datasets\seepagerl_v2_1p5M_sl2015_c1.dvc .gitignore
git commit -m "data(v2): register 1.5M calibrated SL2015 dataset pointer"
```
`DVC` tracks tiny `.dvc` hash files in Git while storing the actual `~360 MB` data in `.dvc/cache` (or syncing to Google Drive / S3 if sharing with teammates).

---

## 3. How to Record & Compare Results and Outputs Per Version

Every training, ablation, or evaluation execution **must** write an immutable folder:
```text
artifacts/runs/<run_id>/                       # e.g. v2_calql_seed0_20261220
├── manifest.json                              # git HEAD, dirty flag, dataset hash, hyperparameters, hardware/lib versions
├── config_snapshot.json                       # Exact model, network, seed, and preference settings
├── train_scalars.parquet                      # Loss, reward, delay, CMDP duals across steps
├── weight_updates_log.csv                     # Periodic weight norm, grad norm, ||delta_W||, dormant %, srank
├── checkpoints/
│   ├── step_010000.safetensors                # (~1.3 MB compact weights!) + .opt.pt if resumable
│   ├── step_050000.safetensors
│   └── best_eval_iqm.safetensors
├── eval_episodes.parquet                      # Raw per-seed, per-scenario outcomes (NEVER only averages!)
├── acttime_counterfactual_audit.json          # Level 1 Factual MAE, Level 2 Effect NMAE, Level 3 Ranking Reversal
├── rliable_summary.json                       # Multi-seed IQM, 95% stratified bootstrap CIs, PoI
└── qa_report.html                             # Polars + Plotly visual verification
```

### Querying Across All Versions in One Place
1. **Weights & Biases (`wandb`, online or offline mode):**
   - Pass `--project seepagerl-v2 --name <run_id>` so W&B automatically records git commit, system GPU/VRAM charts, hyperparameter diff table, `eval_iqm`, Pareto hypervolume, and artifact links across all runs. *(Run `wandb offline` if internet is unavailable, then `wandb sync` later.)*
2. **100%-Local SQL Registry (`DuckDB 2.0.1` + `Polars 2.2.0`):**
   - Append one row per finalized run into `artifacts/runs_catalog.parquet`, and inspect versions anytime in 1 command:
     ```powershell
     python -c "import duckdb; print(duckdb.sql(\"SELECT run_id, git_commit, dataset_id, eval_iqm_att, w95, spillback_rate, cm_violation FROM 'artifacts/runs_catalog.parquet' ORDER BY eval_iqm_att\").df())"
     ```
   *(Optionally add `pip install mlflow` -> `mlflow ui --port 5000` if you want a 100%-local browser comparison UI without W&B cloud.)*

---

## 4. Live Weight Updation, Gradient & Plasticity Noting (Step-by-Step)

To watch neural weights changing smoothly without slowing GPU training (`<2%` step overhead):

### 4.1 Zero-Stall Rules Inside the PyTorch Hot Loop
**NEVER** call `.item()`, `.cpu()`, `.numpy()`, `print(loss)`, or `torch.cuda.synchronize()` on every batch inside the training loop (causes >50% GPU slowdown!). Follow the blueprint's 4-stage protocol:

1. **Stage A — On-Device Scalar Accumulation (`Every N_log = 500` gradient steps):**
   - Accumulate `td_loss`, `calql_loss`, `wm_loss`, `q_mean`, `q_std`, `c1_spill`, `c2_starve`, `lambda_1`, `lambda_2` in pre-allocated CUDA scalar buffers.
   - Compute layer-wise parameter & gradient L2 norms cleanly on GPU via fused `torch._foreach_norm`.
   - Every `500` steps, enqueue one `host_pinned.copy_(gpu_buf, non_blocking=True)` on a secondary CUDA stream + `torch.cuda.Event`, and flush asynchronously from a background Python logging thread to **TensorBoard** and **W&B**.

2. **Stage B — Gated Uncompiled Probe Pass for Weight & Plasticity Histograms (`Every N_diag = 2,000` steps):**
   - Run one **read-only** forward + backward pass over a fixed `256`-sample validation batch through an uncompiled reference wrapper sharing the exact same parameter tensors (zero interference with `torch.compile`).
   - Record **explicit weight-update diagnostics** to **TensorBoard (`Histograms`, `Distributions`, `Scalars`)**, **W&B**, and `weight_updates_log.csv`:

| Logged Diagnostic | Formula / Source | What It Tells You Live | Automatic Alert / Action |
| :--- | :--- | :--- | :--- |
| **`weights/<layer>` & `grads/<layer>`** | `writer.add_histogram(...)` | Live shape & drift of `Seepage-GPI`, `FRAP`, `Critic`, `WorldModel` weights/grads | Spot dead/saturated layers visually in TensorBoard |
| **Weight Update Ratio (`delta_W_rel`)** | $\frac{\|W_l^{(t)} - W_l^{(t-\Delta)}\|_2}{\|W_l^{(t)}\|_2 + 10^{-8}}$ | Verifies weights are actually updating smoothly (`~1e-4`–`1e-2`) vs. stuck/exploding | Alerts if `< 1e-6` (frozen) or `> 0.2` (LR too high) |
| **Weight Orthogonality (`DfI(W)`)** | $\|W_l^\top W_l - I\|_F^2$ & $\|W_l\|_F$ | Tracks Hessian conditioning and `Cal-QL` Q-scale stability across offline->online handover | Flags diverging critic norms |
| **$\tau$-Dormant Neuron Ratio** (Sokar et al., ICML 2023) | $s_i^\ell = \frac{\mathbb{E}|h_i^\ell(x)|}{\text{mean}_j \mathbb{E}|h_j^\ell(x)|} \le \tau$ | Measures dead ReLU/inactive neurons missed by loss curves | Trigger selective **`ReDo` neuron reset** if ratio **$> 15\%$** |
| **Effective Feature Rank ($\text{srank}_{0.01}$)** (Kumar et al., ICLR 2021) | Singular value spectrum of penultimate activations $\Phi$ | Detects representation collapse under high replay ratios | Signals need for `LayerNorm` / lower UTD ratio |
| **`GraMa` Gradient Capacity Score** (NeurIPS 2025) | Gradient density on non-ReLU (`SiLU`/`GELU`) layers | Detects inactive Transformer / RSSM units where raw activation norms fail | Flags dead attention/world-model blocks |
| **Spatial Attention Entropy** | $H(\alpha) = -\sum_j \alpha_j \log \alpha_j$ on `Seepage-GPI` | Confirms neighbor Transformer focuses meaningfully vs. uniform/single-neighbor collapse | Flags collapsed multi-junction routing |

3. **Stage C — Versioned Weight Checkpoints (`Every 5,000–10,000` steps):**
   - Save compact **`safetensors`** (`~1.3 MB` for `633k` params) + JSON summary (`step`, `delta_W_rel`, `dormant_pct`, `eval_shadow_delay`) so any prior checkpoint can be reloaded for counterfactual debugging, rollback, or multi-profile comparison.

4. **Stage D — Profiler Overhead Verification (`Once per Phase` before long sweeps):**
   - Verify logging consumes **`<2%`** of step time using `torch.profiler` (`tensorboard` profiler plugin) before launching 6-hour overnight runs!

---

## 5. Live Observability Console Workflow (What Terminals You Open During Training)

When running a training job cleanly on this laptop:

- **Terminal 1 (GPU Trainer + Async Telemetry):**
  Runs Python `SeepageWM-CalQL` training (GPU `<1 GB` VRAM, SSD memmap streaming, `PYTHONPATH` cleared if running `libsumo` rollouts).
- **Terminal 2 (Live Graphs & Weight Histograms Browser Tab):**
  ```powershell
  tensorboard --logdir artifacts\tb --port 6006
  ```
  Open **`http://localhost:6006`** -> watch `Scalars` (delay, throughput, emissions, CMDP duals, losses, `delta_W_rel`, dormant %) and `Histograms` (every layer's weight & gradient tensor updating cleanly every `2,000` steps).
- **Terminal 3 (Optional Standalone Shadow Evaluator / Traffic Viewer):**
  Runs on `1` dedicated CPU core, pulls the latest saved checkpoint or shared-memory weights every `500–1,000` updates, executes `1` closed-loop `SL2015` test intersection episode, and streams to:
  - **`Rerun` (`rerun-sdk`)** or **`Viser` (`http://localhost:8080`)** over `pyzmq` (`CONFLATE=1` drop-oldest) — run strictly in its own process cleanly isolated from `libsumo` workers!
  - Or run [`sumo_simulation.py`](../../sumo_simulation.py) on any saved checkpoint afterward to inspect `2W` lateral seepage inside `sumo-gui`.
