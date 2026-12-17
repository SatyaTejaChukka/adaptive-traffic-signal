# Function Contracts and Signatures

**Project Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Language Standard:** Python 3.10+ (`numpy`, `dataclasses`, `typing`)  
**Canonical Contracts Note:** This document specifies the legacy root (`v5.0.0`) modules kept as compatibility shells. Authoritative `v6.0.0` typed contracts live in `src/seepagerl/` (`config/schema.py`, `environment/types.py`, `control/{interfaces,features,objectives,fairness,baselines,morl}.py`, `model/{seepage,calibration,validation}.py`) and are summarized in [`docs/system_architecture_and_components.md`](system_architecture_and_components.md).

---

## 1. Pillar 1 Contracts (`rl_state.py`)

### 1.1 `SeepageParams`
Reads defaults directly from `config.py`:
- `s_burst: float = 3.60`, `s_sat: float = 1.20`
- `alpha_max: float = 0.75`, `tau_seep: float = 12.0`
- `tau_lag_max: float = 3.50`, `lambda_hv: float = 0.45`, `beta_block: float = 1.50`
- `yellow_duration: float = 3.0`, `all_red_duration: float = 2.0`
- `starvation_wait_threshold: float = 60.0`, `lookahead_margin: float = 10.0`
- `leg_clear_time_cutoffs: Tuple[float, float, float, float] = (0.0, 2.5, 6.0, 11.0)`
- `leg_wait_time_cutoffs: Tuple[float, float, float] = (12.0, 26.0, 40.0)`
- `pair_opp_clear_cutoffs: Tuple[float, float] = (0.0, 6.0)`
- `commuter_baseline: float = 2.5`, `fairness_baseline: float = 5.5`, `freight_baseline: float = 2.5`
- `stochastic_jitter: float = 0.0`

### 1.2 Key Functions
- `compute_seepage_clear_time(vehicle_counts, red_elapsed_sec, params, in_motion=False) -> Tuple[float, Dict[str, float]]`: Strictly conserves 2Ws/3Ws across `alpha_seep in [0, alpha_max]` and returns `0.0` for empty queues.
- `encode_leg_state(...) -> LegStateTuple`: Returns 5-tuple `(is_curr, b_t, b_w, dom, rel_p)` in `2 x 5 x 4 x 3 x 3 = 360` per-leg self states.
- `encode_pair_states_for_leg(...) -> Tuple[PairStateTuple, PairStateTuple, PairStateTuple]`: Returns 3 pairwise-competition tuples `(is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q)` (`480` states).
- `build_seepage_rl_state(queues, red_elapsed, current_phase, params=SeepageParams(), active_platoon_in_motion=False) -> Tuple[StateTuple, Dict[str, Any]]`: Returns 8-tuple state plus full `telemetry` (`leg_states`, `pair_states`, `t_clear_by_approach`, `wait_by_approach`, `approach_counts`).
- `find_min_vehicles_to_reach_clear_time(...) -> int`: Exact search over `compute_seepage_clear_time()` (`-1` if unreachable within `max_add`).

---

## 2. Pillar 2 Contracts (`rl_agent.py`)

- `compute_smdp_vector_reward(..., gamma=config.GAMMA) -> np.ndarray`: Returns `np.ndarray` of shape `(3,)` (`[r_commuter, r_fairness, r_freight]`) using continuous SMDP integral scaling `dt_smdp`.
- `_compute_edf_mask_list(...) -> List[float]` & `compute_starvation_mask(...) -> np.ndarray`: Pure-Python EDF + empty-leg mask (`shape=(12,)`, entries in `{0.0, -inf}`) guaranteeing at least one finite action and shared identically between `DecomposedVectorQLearner` and `EdgeLookupController`.
- `DecomposedVectorQLearner`:
  - `select_action(state, mask, training=False, telemetry=None) -> Tuple[int, np.ndarray]` (deterministic tie-break when `training=False`)
  - `update(state, executed_action, reward_vec, next_state, next_mask, elapsed_dt, telemetry=None, next_telemetry=None, done=False) -> Dict[str, float]`
  - `save(filepath, metadata=None)` / `load(filepath)` / `export_edge_policy_json(filepath)` using `.npz` + `_meta.json` and pure-JSON edge lookup export (`schema_version = "5.0.0"` with `self_tables` + `pair_tables`).
- `EdgeLookupController`: Zero-NumPy pure-Python controller with integrated `_compute_edf_mask_list` safety and EDF-valid watchdog fallback.

---

## 3. Pillar 3 Contracts (`counterfactual_explainer.py`)

- `CounterfactualIntrospector(params: SeepageParams = SeepageParams())`
- `explain_decision(..., full_q_bank=None, full_pair_bank=None, ...) -> CounterfactualReport`
- Guarantees `sum(component_contributions.values()) == scalar_margin`, non-negative margins under unconstrained `learned_cgpi`, exact multi-head 2D Simplex$^3$ convex polygon clipping distance (`_min_cgpi_simplex_distance`), and true joint 4-leg physical tipping search (`_find_joint_vehicle_flip`).
