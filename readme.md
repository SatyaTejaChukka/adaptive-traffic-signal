# SeepageRL: Parametric Seepage-Aware Multi-Objective Traffic Signal Control

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Verification Suite](https://img.shields.io/badge/pytest-58%20passed-brightgreen.svg)](tests/)

**Study Scope:** Synthetic Parametric Benchmark + Optional Eclipse SUMO (`SL2015`) Sublane Cross-Simulation ([`docs/research_decisions.md`](docs/research_decisions.md))  
**Canonical Evidence Bundle (`v6.0.0`):** [`artifacts/runs/v6_sumo_clean/manifest.json`](artifacts/runs/v6_sumo_clean/manifest.json)  
**Exploratory Precursor (`v5.0.0`):** Frozen legacy artifacts retained under `models/` and `experiments/` ([`artifacts/exploratory/README.md`](artifacts/exploratory/README.md))

---

## 1. Overview & Architecture

Traffic signal controllers built for lane-disciplined homogeneous traffic miss lateral filtering (**parametric seepage**) by two-wheelers (`bike`, `rickshaw`) at red stop lines and startup inertia lag induced by heavy vehicles (`bus`, `truck`). **SeepageRL** provides a modular research testbed (`src/seepagerl/`) built around a single-approach protected 4-phase controller (`North`, `East`, `South`, `West`) with Adaptive Early Gap-Out (`3–6s`, `4–11s`, `5–16s`) and mandatory `3s` Yellow + `2s` All-Red intergreens:

- **Isolated Simulation & Hardware Safety (`environment/`, `control/shield.py`):** Unified 1-second `TrafficIntersectionSimulator` with separated `arrival_rng`, `dynamics_rng`, `observation_rng`, and `agent_rng` streams, `SignalAutomaton` FSM, and independent fail-closed `LegalPhaseShield` enforcing hardware phase legality purely on `SignalState`.
- **SUMO Sublane (`SL2015`) Calibration & Uncertainty (`model/`):** Fits `SeepageClearancePredictor` (`[p10, p50, p90]` bootstrap intervals) against controlled Eclipse SUMO `1.29.0` sublane queue-discharge trials (`configs/literature_parameters.json`; `data/README.md` documents absence of roadside CCTV data).
- **Observation-Only Encoders & Unbiased SMDP MORL (`control/`):** Compares discrete `TABULAR_E0`, unmasked & EDF-masked `PAIRWISE_FRAP_MORL`, `QUEUE_PRESSURE_PROXY` (sink-only queue-pressure baseline), `FIXED`, `WEBSTER` (`MAX_GREEN = 16s`), and `44`-dim `DQN_E2` under non-positive SMDP costs (`r <= 0`), canonical preference schema (`heavy_freight_priority` + legacy `emergency_corridor` read alias), and decoupled `HeuristicEDFScheduler`.
- **Auditable Edge Export & Conditional Counterfactuals (`analysis/`, `edge_policy_v6.json`):** Compiles multi-profile tables into a `194.9 KB` SHA256-verified pure-JSON runtime (`V6EdgePolicyController`) paired with `[p10, p50, p90]` conditional counterfactual diagnostics (`counterfactual_sample.json`).

![SeepageRL Unified Console](images/dashboard_screenshot.png)

---

## 2. Verified Empirical Findings (`artifacts/runs/v6_sumo_clean/`)

Executed end-to-end (`350.7s`, `6` workers) across `24` SUMO Sublane calibration trials, `1,200`-episode training × `3` seed offsets, `30` paired CRN held-out `TEST_SEEDS`, `15`-point simplex grid coverage, and `45` closed-loop Eclipse SUMO `1.29.0` (`SL2015`) evaluations:

| Controller (`S1–S4`, `900s`) | `S1_2W_SURGE` (s) | `S2_BALANCED` (s) | `S3_FREIGHT` (s) | `S4_REGIME_SHIFT` (s) | `S1–S4` Mean ± SD (s) | $W_{\max}$ (s) | Starved | `S5_OVERLOAD` (s) | **SUMO `240s` Mean ± SD** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FIXED` | 28.17 | 51.10 | 80.44 | 35.60 | 48.83 ± 23.02 | 164.19 | 82.44 | 210.40 | 42.71 ± 2.26s |
| `WEBSTER` (cap 16s) | 27.89 | 38.03 | 47.04 | 34.97 | 36.98 ± 8.00 | 112.44 | 58.50 | 140.70 | — |
| `PAIRWISE_FRAP_UNMASKED` | 21.19 | 41.20 | 49.15 | 28.49 | 35.01 ± 12.40 | 122.42 | 52.75 | **109.24** | — |
| `TABULAR_E0` | 23.09 | 30.42 | 34.28 | 26.85 | 28.66 ± 4.78 | 76.02 | 15.01 | 129.46 | 44.81 ± 2.55s |
| **`PAIRWISE_FRAP_MORL`** | **19.83** | **29.08** | **31.99** | **23.80** | **26.18 ± 5.31** | **73.70** | **12.50** | 128.46 | 44.39 ± 2.90s |
| `QUEUE_PRESSURE_PROXY` | 19.10 | 27.80 | 31.55 | 22.79 | 25.31 ± 5.39 | 71.79 | 8.88 | 127.14 | **41.71 ± 2.93s** |
| **`DQN_E2`** (`44`-dim) | **18.30** | **25.03** | **27.27** | **21.12** | **22.93 ± 4.04** | **64.36** | **3.91** | 125.16 | 43.80 ± 3.36s |

Key verified conclusions (full report in [`docs/paper_manuscript.md`](docs/paper_manuscript.md)):
1. **SUMO Sublane Calibration:** Held-out `SL2015` clearance fit achieves `MAE = 0.722s, RMSE = 0.921s, R² = 0.777, PI80 = 1.00`.
2. **Synthetic Gains vs. Discretization Tradeoff:** `PAIRWISE_FRAP_MORL` beats `FIXED`, `WEBSTER`, `TABULAR_E0`, and unmasked `PAIRWISE_FRAP_UNMASKED` across `S1–S4` ($p_{\text{Holm}} < 10^{-4}$), cutting starved counts from `52.75` to `12.50`, while continuous `DQN_E2` and exact `QUEUE_PRESSURE_PROXY` lead in raw mean synthetic delay (`22.93s` / `25.31s` vs `26.18s`).
3. **Zero-Shot SUMO Transfer Gap (`H6`):** Inside independent SUMO `SL2015` closed-loop runs (`0` shield blocks), synthetic-trained RL policies transfer safely but trail `QUEUE_PRESSURE_PROXY` (`41.71s`) and `FIXED` (`42.71s`), proving that domain adaptation inside SUMO is needed before cross-simulator superiority claims.

| SUMO Sublane Fit | Held-Out S1–S4 Ablation | SUMO Closed-Loop Cross-Val |
| :---: | :---: | :---: |
| ![Calibration](artifacts/runs/v6_sumo_clean/figures/fig_c3_sumo_calibration.png) | ![Ablation](artifacts/runs/v6_sumo_clean/figures/fig_e_test_ablation.png) | ![SUMO Eval](artifacts/runs/v6_sumo_clean/figures/fig_h6_sumo_cross_val.png) |

---

## 3. Quick Start & Reproduction

```powershell
# Core install + editable package
pip install -r requirements.txt
pip install -e . --no-deps

# Optional Eclipse SUMO 1.29.0 + TraCI support (for SUMO calibration & GUI runner)
pip install -e ".[sumo]"

# Verification (ruff + 58 pytest checks + 3-seed smoke check)
python reproduce.py verify

# Reproduce full immutable Phase C3-G benchmark + SUMO run
python reproduce.py scientific --run-id my_repro_run

# Interactive Pygame demo (or --headless)
python reproduce.py demo
python reproduce.py demo --headless --scenario S2_BALANCED --seed 42 --duration 300
```

### Eclipse SUMO Interactive GUI / Headless Runner (`sumo_simulation.py`)

```powershell
python sumo_simulation.py
python sumo_simulation.py --scenario S3_FREIGHT --seed 7 --duration 600
python sumo_simulation.py --controller edge --model artifacts/runs/v6_sumo_clean/edge_policy_v6.json --profile heavy_freight_priority
```

Saved scenarios retain `.net.xml`, `.rou.xml`, `.sumocfg`, and `summary.json` under `artifacts/sumo_gui_runs/`. Open any saved scenario in NetEdit via `netedit --sumocfg-file <path-to-eval.sumocfg>`.

### Pygame Hotkeys (`simulation.py`)
`1`–`4` switch canonical preference weights (`balanced`, `commuter_priority`, `freight_priority`, `heavy_freight_priority` via legacy `emergency_corridor` key map) • `M` toggle RL vs. Fixed • `S` toggle EDF mask • `N` cycle scenarios • `Space` pause • `+`/`-` speed • `B`/`T` inject surge • `P` capture screenshot.

---

## 4. Repository Layout

```text
├── src/seepagerl/
│   ├── config/          # Fail-fast configuration schemas (schema.py)
│   ├── environment/     # 1-s SimCore, SignalAutomaton, RNG-isolated arrival/discharge/metrics/observation
│   ├── model/           # SeepageClearancePredictor, least-squares fitting, optional SUMO SL2015 TraCI bridge
│   ├── control/         # Encoders (E0/E1/E2), unbiased r<=0 SMDP, LegalPhaseShield, EDF, Baselines, MORL & Edge V6
│   ├── analysis/        # Conditional counterfactuals, Holm-Bonferroni stats, manifest-gated plotting
│   └── experiments/     # Protocol, multiprocess trainer, evaluator, SHA256 manifests, pipeline runner
├── artifacts/
│   ├── exploratory/     # Ledger & snapshot clarifying frozen v5.0.0 runs
│   └── runs/v6_sumo_clean/ # Immutable verified C3-G benchmark, edge_policy_v6.json (194.9 KB), figures & manifest
├── configs/             # literature_parameters.json (ASCE / IRC:106 priors + SUMO SL2015 vType specs)
├── data/                # README documenting empirical dataset scope
├── tests/               # 58 pytest checks (core physics, B2 contracts, C1 simulator, C2 automaton/shield, C3-F pipeline)
├── docs/                # Architecture specs, research_decisions.md, canonical paper_manuscript.md & guides
├── reproduce.py         # Unified CLI (verify | train | eval | figures | demo | scientific | all)
├── sumo_simulation.py   # SUMO GUI / headless TraCI runner for queues & V6EdgePolicyController
└── simulation.py        # 1480x892 Pygame console wrapping HeadlessTrafficEnv
```
