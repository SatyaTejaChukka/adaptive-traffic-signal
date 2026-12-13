# Function Contracts and Signatures

**Project Repository:** `SatyaTejaChukka/adaptive-traffic-signal`  
**Language Standard:** Python 3.10+ (`numpy`, `dataclasses`, `typing`)

---

## 1. Pillar 1 Contracts (`rl_state.py`)

### 1.1 `SeepageParams`
Reads defaults directly from `config.py`:
- `s_burst: float = 3.60`, `s_sat: float = 1.20`
- `alpha_max: float = 0.75`, `tau_seep: float = 12.0`
- `tau_lag_max: float = 3.50`, `lambda_hv: float = 0.45`, `beta_block: float = 1.50`
- `yellow_duration: float = 3.0`, `all_red_duration: float = 2.0`
- `starvation_wait_threshold: float = 60.0`, `lookahead_margin: float = 10.0`
- `leg_clear_time_cutoffs: Tuple[float, float, float, float] = (0.0, 2.5, 5.0, 10.0)`
- `leg_wait_time_cutoffs: Tuple[float, float, float] = (15.0, 30.0, 45.0)`
- `fairness_baseline: float = 7.0`
- `stochastic_jitter: float = 0.0`

### 1.2 Key Functions
- `compute_seepage_clear_time(vehicle_counts, red_elapsed_sec, params) -> Tuple[float, Dict[str, float]]`: Strictly conserves 2Ws/3Ws across `alpha_seep in [0, alpha_max]` and returns `0.0` for empty queues.
- `encode_leg_state(app_idx, curr_phase, t_clear_by_approach, wait_by_approach, approach_counts, params) -> LegStateTuple`: Returns 5-tuple `(is_curr, b_t, b_w, dom, rel_p)` in `2 x 5 x 4 x 3 x 3 = 360` per-leg states.
- `build_seepage_rl_state(queues, red_elapsed, current_phase, params=SeepageParams()) -> Tuple[StateTuple, Dict[str, Any]]`: Returns 8-tuple state plus full `telemetry` including `leg_states`, `t_clear_by_approach`, `wait_by_approach`, and `approach_counts`.
- `find_min_vehicles_to_reach_clear_time(current_counts, red_elapsed_sec, target_t_clear, vehicle_class="truck", params=SeepageParams()) -> int`: Exact monotone search over `compute_seepage_clear_time()`.

---

## 2. Pillar 2 Contracts (`rl_agent.py`)

- `compute_smdp_vector_reward(...) -> np.ndarray`: Returns `np.ndarray` of shape `(3,)` (`[r_commuter, r_fairness, r_freight]`).
- `_compute_edf_mask_list(...) -> List[float]` & `compute_starvation_mask(...) -> np.ndarray`: Pure-Python EDF + empty-leg mask (`shape=(12,)`, entries in `{0.0, -inf}`) guaranteeing at least one finite action and shared identically between `DecomposedVectorQLearner` and `EdgeLookupController`.
- `DecomposedVectorQLearner`:
  - `select_action(state, mask, training=False, telemetry=None) -> Tuple[int, np.ndarray]`
  - `update(state, executed_action, reward_vec, next_state, next_mask, elapsed_dt, telemetry=None, next_telemetry=None) -> Dict[str, float]`
  - `save(filepath, metadata=None)` / `load(filepath)` / `export_edge_policy_json(filepath)` using `.npz` + `_meta.json` and pure-JSON edge lookup export (`schema_version = "3.0.0"`).
- `EdgeLookupController`: Zero-NumPy pure-Python controller with integrated `_compute_edf_mask_list` safety and watchdog monitoring.

---

## 3. Pillar 3 Contracts (`counterfactual_explainer.py`)

- `CounterfactualIntrospector(params: SeepageParams = SeepageParams())`
- `explain_decision(state, q_vectors_active, q_bank_state, mask, active_profile, t_clear_by_approach, wait_by_approach, w_max=60.0, active_weights=None, chosen_action_override=None, decision_source="learned_cgpi", opp_counts=None, opp_red_elapsed=0.0, full_q_bank=None, leg_states_by_approach=None, approach_counts_by_approach=None, red_elapsed_by_approach=None) -> CounterfactualReport`
- Guarantees `sum(component_contributions.values()) == scalar_margin`, non-negative margins under unconstrained `learned_cgpi`, exact simplex-constrained boundary distance, and separate `tipping_phase` tracking when opposing queues are empty.
