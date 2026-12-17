# Exploratory Artifact Ledger (Phase A1 / Gate 0)

**Benchmark Generation Timestamp:** `2026-12-17T12:17:55` (as recorded in `experiments/run_manifest.json`)
**Recorded HEAD Commit:** `1b724510f7b47109231c13896e4f13101fb1a341` (the manifest does not identify the dirty-tree diff used by the run)
**Python / Packages:** Python `3.13.17`, NumPy `2.5.5`, Pandas `3.1.2`
**Status:** Exploratory claim ledger for the v5.0.0 run. The ledger records selected file hashes and result lineage; it is not itself an immutable snapshot or complete run manifest. The run manifest's commit identifies HEAD, while the working tree contains uncommitted source and artifact changes. See [`worktree_snapshot.json`](worktree_snapshot.json) for a full current-tree file/status snapshot. Phases C–G await §8 owner decisions in [`docs/research_decisions.md`](../../docs/research_decisions.md).

---

## 1. Selected File SHA256-16 Provenance Ledger

These short hashes are useful for quick comparison, but they do not replace the full SHA256 values in the current worktree snapshot. The list below is intentionally selected and does not include every generated figure, model metadata file, dependency, or run input.

### Source Modules
| File | SHA256 (first 16 hex) | Role |
| :--- | :---: | :--- |
| [`config.py`](../../config.py) | `B360A376184F0720` | Physics parameters, discretization cutoffs, profiles, scenarios, disjoint seeds |
| [`rl_state.py`](../../rl_state.py) | `0EFDA70E9022B2D1` | Parametric `compute_seepage_clear_time`, `LegStateTuple`, `PairStateTuple`, inverse search |
| [`rl_agent.py`](../../rl_agent.py) | `3FD0DC056097D81D` | SMDP integral reward, Pairwise-FRAP Q-bank, `_compute_edf_mask_list`, `EdgeLookupController` |
| [`reward.py`](../../reward.py) | `E137486F85683073` | Vector reward & validated profile scalarization wrapper |
| [`counterfactual_explainer.py`](../../counterfactual_explainer.py) | `CE10B6649AFD48E2` | 3-head attribution, 2D Simplex^3 clipping, joint policy tipping search |
| [`headless_runner.py`](../../headless_runner.py) | `CC80413B3EA25124` | Unified 1s simulation core (`HeadlessTrafficEnv`), CRN schedules, Q-bank trainer |
| [`simulation.py`](../../simulation.py) | `63D63923B4180990` | `1480x892` Pygame console wrapping `HeadlessTrafficEnv` (`SimSession`, `SimulationApp`) |
| [`run_experiments.py`](../../run_experiments.py) | `FD2B1F2487B482F9` | 10-controller benchmark, Holm-Bonferroni/Wilcoxon stats, validation, robustness, fidelity |
| [`plot_paper_figures.py`](../../plot_paper_figures.py) | `35B6C19BE9F61942` | 300-DPI PNG + PDF figure builder (`fig1`–`fig6`) |
| [`reproduce.py`](../../reproduce.py) | `2B1F92C3AD4604A8` | Unified CLI entry point |
| [`pyproject.toml`](../../pyproject.toml) | `A935DF5D7023EA51` | Editable package manifest (`setuptools`, `seepagerl` + root modules, `pytest`/`ruff`) |

### Phase B2 Additive Contract Modules (`src/seepagerl/`)
| File | SHA256 (first 16 hex) | Role |
| :--- | :---: | :--- |
| [`src/seepagerl/__init__.py`](../../src/seepagerl/__init__.py) | `BF6BDFFDE81B3DD4` | Package root exporting `5.0.0` version & schema/adapter namespaces |
| [`src/seepagerl/config/schema.py`](../../src/seepagerl/config/schema.py) | `9571BF2E88DA6D1A` | Fail-fast `SeepagePhysicsConfig`, `SignalTimingConfig`, `ApproachConflictConfig`, `ScenarioConfig`, `SeedPartitionConfig`, `PreferenceWeightConfig`, `validate_runtime_config` |
| [`src/seepagerl/environment/types.py`](../../src/seepagerl/environment/types.py) | `213183AB7E98BE08` | Truth-hiding `Observation`, `SignalState`, `RequestedAction`, `ExecutedAction`, `StepOutcome`, `StepResult`, `DecisionRecord`, `EpisodeOutcomeSummary` |
| [`src/seepagerl/control/interfaces.py`](../../src/seepagerl/control/interfaces.py) | `19732272D1D6372E` | `SignalController` protocol & adapters (`VectorPolicyAdapter`, `HeadlessEnvContractAdapter`) |

### Model & Policy Artifacts
| File | SHA256 (first 16 hex) | Size | Schema / Keys |
| :--- | :---: | :---: | :--- |
| [`models/seepage_vector_qbank.npz`](../../models/seepage_vector_qbank.npz) | `BBBC622E80DDCE9D` | `122,964 B` | Schema `5.0.0`, `193` self leg states, `270` pair states |
| [`models/seepage_edge_policy.json`](../../models/seepage_edge_policy.json) | `9845414EED450A6E` | `172,015 B` | Pure-Python JSON lookup (`self_tables` + `pair_tables` + safety spec) |
| [`models/seepage_vector_unmasked.npz`](../../models/seepage_vector_unmasked.npz) | `8D2A7A74E112CB08` | `139,614 B` | Schema `5.0.0` ablation without EDF starvation masking |

### Experiment Result Artifacts
| File | SHA256 (first 16 hex) | Scope & Replicates |
| :--- | :---: | :--- |
| [`experiments/benchmark_results.csv`](../../experiments/benchmark_results.csv) | `DD4C984C221D91A2` | `1,500` runs (`10` controllers x `5` scenarios x `30` `TEST_SEEDS 1..30`) |
| [`experiments/stats_summary.csv`](../../experiments/stats_summary.csv) | `7CFB765C5585E286` | Paired t-test, Wilcoxon, CI95 bootstrap, Holm-Bonferroni & global Holm across `S1..S5` |
| [`experiments/validation_check.json`](../../experiments/validation_check.json) | `187926DA761775D7` | `20` disjoint `VAL_SEEDS 50001..50020` across `S1..S4` |
| [`experiments/simplex_sweep.csv`](../../experiments/simplex_sweep.csv) | `41DE11313CF0569F` | `4` canonical + `25` Dirichlet Simplex + `2` specialist policies (`VAL_SEEDS[:10]`) |
| [`experiments/training_seed_variance.csv`](../../experiments/training_seed_variance.csv) | `36069AB8147BC7AB` | `5` independent `2,500`-ep training seeds evaluated on `VAL_SEEDS[:10]` (`S2_BALANCED`) |
| [`experiments/robustness_perturbed.csv`](../../experiments/robustness_perturbed.csv) | `B1734AF813EFBED8` | `6` blind physics/jitter regimes evaluated on `VAL_SEEDS[:10]` (`S2_BALANCED`) |
| [`experiments/sensitivity_results.csv`](../../experiments/sensitivity_results.csv) | `FF764C94F10C9B4B` | `12`-cell blind `alpha_max x beta_block` grid on `VAL_SEEDS[:5]` (`S2_BALANCED`) |
| [`experiments/counterfactual_fidelity.json`](../../experiments/counterfactual_fidelity.json) | `81AA632BB9BAA33C` | `200` audited states (`40/40 = 100.0%` joint decision flips verified) |
| [`experiments/latency_memory.json`](../../experiments/latency_memory.json) | `BCB3492F615CF9D1` | Runtime microbenchmarks + `.npz` / `.json` memory sizes |
| [`experiments/decisions_audit.jsonl`](../../experiments/decisions_audit.jsonl) | `3E17258ED4DB8475` | `12` RL `SimSession` counterfactual audit records (regenerated under `5.0.0` schema) |

---

## 2. Claim-to-Artifact Traceability Ledger

| Reported Claim / Figure | Exact Producer Function | Source Data File | Grouping / Seed Partition |
| :--- | :--- | :--- | :--- |
| Delay reductions (`S1=18.49s`, `S2=25.64s`, `S3=28.18s`, `S4=22.09s`, `S5=234.58s`) | `run_benchmark_suite` (`run_experiments.py`) | `experiments/benchmark_results.csv` | Mean across `TEST_SEEDS 1..30`, `1,800s` w/ `300s` warmup |
| Holm-Bonferroni & Wilcoxon significance (`p_holm`, `cohens_d`) | `compute_statistical_summary` (`run_experiments.py`) | `experiments/stats_summary.csv` | Paired per-seed differences (`M4 - baseline`), `n=30` |
| Disjoint validation generalization (`S1=18.90s..S3=29.31s`) | `run_validation_check` | `experiments/validation_check.json` | Mean across `VAL_SEEDS 50001..50020` |
| Seed variance (`25.84s–27.01s`, mean `26.48s +/- 0.48s`) | `run_training_seed_variance` | `experiments/training_seed_variance.csv` | `5` training seed offsets `0..4`, evaluated on `VAL_SEEDS[:10]` |
| Blind jitter robustness (`27.01s` nom vs `27.32s` +15% / `27.76s` +25%) | `run_perturbed_robustness_test` | `experiments/robustness_perturbed.csv` | `true_params != SeepageParams()`, `VAL_SEEDS[:10]` |
| Pareto trade-off (`canonical_commuter` `24.97s` bike vs `canonical_freight` `26.96s` HV) | `run_simplex_and_specialist_validation` | `experiments/simplex_sweep.csv` | `S2_BALANCED`, `VAL_SEEDS[:10]` |
| Joint counterfactual decision-flip fidelity (`100.0%`, `40/40` / `200`) | `run_counterfactual_fidelity_audit` | `experiments/counterfactual_fidelity.json` | `200` generated states (`seed=2026`), full joint check |
| Latency (`0.00043 ms` switch, `0.170 ms` M4, `0.233 ms` Edge JSON, `2.077 ms` explain) | `run_latency_and_memory_benchmark` | `experiments/latency_memory.json` | `500` action / `100` explanation iterations |
| Publication figures (`fig1`–`fig6`) | `plot_fig1`..`plot_fig6` (`plot_paper_figures.py`) | Reads `experiments/*.csv` directly | `300-DPI` PNG + PDF in `images/paper_figures/` |

---

## 3. Scope & Epistemic Caveats Recorded in Gate 0
1. All evaluation metrics above originate from our custom 1-second synthetic discrete-time simulator (`HeadlessTrafficEnv`); micro-simulator cross-validation (e.g., SUMO sublane) and empirical CCTV/loop dataset calibration remain pending owner scope sign-off in [`docs/research_decisions.md`](../../docs/research_decisions.md).
2. Unpaired test statistics treat the single trained policy evaluated across `30` disjoint test seeds as paired replicates; independent training-seed variability (`n=5`) is reported separately in `experiments/training_seed_variance.csv`.
3. `M3_VECTOR_UNMASKED` vs masked controllers under `S5_OVERLOAD_STRESS` demonstrates a fairness-vs-throughput divergence (`90.6s`, `0.520 veh/s`, `69.3%` starved vs `234.6s`, `0.411 veh/s`, `94.7%` starved), not superiority on equity.
