"""
Pillar 2: Seepage-FRAP-EDF Multi-Profile Vector Q-Learning with Constrained Generalized
Policy Improvement (C-GPI) and Predictive Multi-Leg EDF Starvation Masking.

Architecture (`SCHEMA_VERSION = "4.0.0"`):
  - Per-leg FRAP-style phase-invariant state encoder: `LegStateTuple = (is_curr, b_t, b_w, dom, rel_p)`
  - 3 duration modes per approach (`GREEN_MODE_SPECS`: `3-6s`, `4-11s`, `5-16s`) with Early Gap-Out
  - 4-profile Expected-SARSA SMDP Q-bank `(3, 3)` per leg state -> zero-retraining C-GPI across legs
  - Earliest-Deadline-First (EDF) multi-leg predictive starvation masking
"""

import io
import json
import math
import os
import pickle
import random
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

import config
from rl_state import (
    LegStateTuple,
    SeepageParams,
    StateTuple,
    encode_all_leg_states,
)

ACTION_SPACE: Dict[int, Tuple[str, int, int]] = config.ACTION_SPACE
APPROACH_ORDER: Tuple[str, str, str, str] = config.APPROACH_ORDER
NUM_ACTIONS: int = len(ACTION_SPACE)
NUM_MODES: int = len(config.GREEN_MODE_SPECS)
CANONICAL_PROFILES: Dict[str, np.ndarray] = config.CANONICAL_PROFILES

SCHEMA_VERSION = "4.0.0"


def canonical_state_key(state: StateTuple) -> Tuple[int, ...]:
    """Extracts the 7-tuple rotation-invariant key (omitting absolute `current_phase` at index 4)."""
    return (state[0], state[1], state[2], state[3], state[5], state[6], state[7])


def abs_to_rel_action(abs_action: int, current_phase: int) -> int:
    """Maps absolute action index (0..11) to relative offset action (0..11)."""
    target_phase = int(abs_action) // 3
    g_idx = int(abs_action) % 3
    offset = (target_phase - int(current_phase)) % 4
    return offset * 3 + g_idx


def rel_to_abs_action(rel_action: int, current_phase: int) -> int:
    """Maps relative offset action (0..11) to absolute action index (0..11)."""
    offset = int(rel_action) // 3
    g_idx = int(rel_action) % 3
    target_phase = (int(current_phase) + offset) % 4
    return target_phase * 3 + g_idx


def _abs_indices_from_rel(current_phase: int) -> List[int]:
    return [abs_to_rel_action(a, current_phase) for a in range(NUM_ACTIONS)]


def _rel_indices_from_abs(current_phase: int) -> List[int]:
    return [rel_to_abs_action(r, current_phase) for r in range(NUM_ACTIONS)]


class _RestrictedUnpickler(pickle.Unpickler):
    """Allows only safe numpy / builtin numeric reconstruction when reading legacy pickles."""

    _SAFE_MODULES = {"numpy", "numpy.core.multiarray", "numpy._core.multiarray", "builtins"}

    def find_class(self, module: str, name: str) -> Any:
        if module in self._SAFE_MODULES and name in {"_reconstruct", "ndarray", "dtype", "scalar"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Blocked unsafe pickle global: {module}.{name}")


def compute_smdp_vector_reward(
    discharged_counts_by_class: Dict[str, int],
    cumulative_queue_pcu_sec: float,
    cumulative_wait_sec: float,
    cumulative_priority_wait_sec: float,
    elapsed_dt: float,
    phase_switched: bool,
    params: SeepageParams = SeepageParams(),
    max_wait_sec: float = 0.0,
    cumulative_hv_wait_sec: Optional[float] = None,
    wasted_green_sec: float = 0.0,
) -> np.ndarray:
    """
    Computes the 3-component duration-normalized SMDP reward rate vector:
      r_vec[0] = r_commuter : rapid 2W/passenger car clearance rate minus switch overhead
      r_vec[1] = r_fairness : negative queue PCU, wait, max-wait, and wasted-green pressure
      r_vec[2] = r_freight  : heavy-vehicle (bus/truck) clearance minus heavy-vehicle wait
    """
    del cumulative_priority_wait_sec  # Kept in signature for compatibility
    dt = max(float(elapsed_dt), 1.0)

    n_bike = discharged_counts_by_class.get("bike", 0)
    n_rick = discharged_counts_by_class.get("rickshaw", 0)
    n_car = discharged_counts_by_class.get("car", 0)
    n_bus = discharged_counts_by_class.get("bus", 0)
    n_truck = discharged_counts_by_class.get("truck", 0)

    dt_units = dt / 5.0
    switch_pen = params.switch_overhead if phase_switched else 0.0

    # Head 0: Commuter / Two-Wheeler Clearance (SMDP sojourn-integrated)
    commuter_score = 1.25 * n_bike + 1.10 * n_rick + 1.00 * n_car + 0.30 * n_bus + 0.20 * n_truck
    r_commuter = (
        params.commuter_scale * (commuter_score / dt) - 0.60 * (wasted_green_sec / dt)
    ) * dt_units - switch_pen

    # Head 1: System-Wide Fairness & Waiting Pressure (SMDP sojourn-integrated)
    # Positive baseline keeps steady-state Q > 0 to avoid SMDP discounting bias toward long dt
    mean_queue_pcu = cumulative_queue_pcu_sec / dt
    mean_wait_pressure = (cumulative_wait_sec / dt) * 0.10
    r_fairness = (
        params.fairness_baseline
        - (
            params.queue_pcu_penalty * mean_queue_pcu
            + params.mean_wait_penalty * mean_wait_pressure
            + params.max_wait_penalty * (max_wait_sec / 5.0)
            + 1.20 * (wasted_green_sec / dt)
        )
    ) * dt_units

    # Head 2: Heavy Freight & Transit Progression (SMDP sojourn-integrated)
    freight_score = 4.0 * n_truck + 3.5 * n_bus + 0.20 * n_car
    hv_wait_rate = ((cumulative_hv_wait_sec if cumulative_hv_wait_sec is not None else 0.0) / dt) * 0.10
    r_freight = (
        params.freight_discharge_scale * (freight_score / dt)
        - params.freight_wait_penalty * hv_wait_rate
    ) * dt_units - (0.60 * switch_pen)

    return np.array([r_commuter, r_fairness, r_freight], dtype=np.float64)


def min_green_for_clear_time(
    t_req: float,
    duration_options: Tuple[int, int, int] = config.GREEN_DURATION_OPTIONS,
) -> int:
    """
    Returns the smallest max-green option in duration_options whose budget
    covers the clearance requirement (aligned to GREEN_MODE_SPECS).
    """
    if t_req <= float(duration_options[0]):
        return int(duration_options[0])
    elif t_req <= float(duration_options[1]):
        return int(duration_options[1])
    return int(duration_options[2])


def _compute_edf_mask_list(
    wait_by_approach: Dict[str, float],
    t_clear_by_approach: Dict[str, float],
    q_count_by_approach: Dict[str, int],
    w_max: float = config.STARVATION_WAIT_THRESHOLD,
    enable_mask: bool = True,
    current_phase: int = 0,
    yellow_sec: float = float(config.YELLOW_DURATION),
    all_red_sec: float = float(config.ALL_RED_DURATION),
    margin: float = config.STARVATION_LOOKAHEAD_MARGIN,
    green_mode_specs: Tuple[Tuple[int, int, bool, str], ...] = config.GREEN_MODE_SPECS,
    duration_options: Tuple[int, int, int] = config.GREEN_DURATION_OPTIONS,
) -> List[float]:
    """
    Pure-Python EDF starvation + empty-leg mask computation (zero-NumPy) shared
    between `compute_starvation_mask` and `EdgeLookupController`.
    """
    mask = [0.0] * NUM_ACTIONS
    if not enable_mask:
        return mask

    q_occ = [app for app in APPROACH_ORDER if q_count_by_approach.get(app, 0) > 0]
    if not q_occ:
        return mask

    for a_idx, (app_str, _, _) in ACTION_SPACE.items():
        if q_count_by_approach.get(app_str, 0) <= 0:
            mask[a_idx] = -math.inf

    intergreen = float(yellow_sec) + float(all_red_sec)
    effective_limit = float(w_max) - float(margin)
    edf_deadline = float(w_max) - 2.0
    max_wait = max(wait_by_approach.get(app, 0.0) for app in q_occ)

    # Case A: Active starvation override when most-starved approach enters critical window
    if max_wait >= effective_limit:
        starved_app = max(
            q_occ,
            key=lambda app: (
                wait_by_approach.get(app, 0.0),
                t_clear_by_approach.get(app, 0.0),
                q_count_by_approach.get(app, 0),
            ),
        )
        s_idx = APPROACH_ORDER.index(starved_app)
        t_starved = float(t_clear_by_approach.get(starved_app, 0.0))
        if max_wait >= float(w_max):
            allowed = (
                {s_idx * NUM_MODES + 0, s_idx * NUM_MODES + 1, s_idx * NUM_MODES + 2}
                if t_starved > float(duration_options[0])
                else {s_idx * NUM_MODES + 0, s_idx * NUM_MODES + 1}
            )
        else:
            min_green = min_green_for_clear_time(t_starved, duration_options=duration_options)
            allowed = {
                a_idx
                for a_idx, (app_str, _, green_sec) in ACTION_SPACE.items()
                if app_str == starved_app and green_sec >= min_green
            }
            if not allowed:
                allowed = {s_idx * NUM_MODES + 0, s_idx * NUM_MODES + 1}
        for a_idx in range(NUM_ACTIONS):
            if a_idx not in allowed:
                mask[a_idx] = -math.inf
        return mask

    # Case B: Predictive Multi-Leg EDF Look-Ahead using expected gap-out green time
    min_g0, max_g0, gap0 = int(green_mode_specs[0][0]), int(green_mode_specs[0][1]), bool(green_mode_specs[0][2])
    for a_idx, (app_str, phase_int, _) in ACTION_SPACE.items():
        if not math.isfinite(mask[a_idx]):
            continue
        switch_cost = intergreen if phase_int != int(current_phase) else 0.0
        spec = green_mode_specs[a_idx % NUM_MODES]
        min_g, max_g, gap_out = int(spec[0]), int(spec[1]), bool(spec[2])
        t_app = float(t_clear_by_approach.get(app_str, 0.0))
        exp_g = min(float(max_g), max(float(min_g), float(math.ceil(t_app)))) if gap_out else float(max_g)

        rem_sorted = sorted(
            (opp for opp in q_occ if opp != app_str),
            key=lambda opp: (wait_by_approach.get(opp, 0.0), q_count_by_approach.get(opp, 0)),
            reverse=True,
        )
        t_sim = switch_cost + exp_g
        feasible = True
        for opp in rem_sorted:
            t_sim += intergreen
            if wait_by_approach.get(opp, 0.0) + t_sim > edf_deadline:
                feasible = False
                break
            t_opp = float(t_clear_by_approach.get(opp, 0.0))
            opp_g = min(float(max_g0), max(float(min_g0), float(math.ceil(t_opp)))) if gap0 else float(max_g0)
            t_sim += opp_g
        if not feasible:
            mask[a_idx] = -math.inf

    # Case C: Deadlock-free fallback if EDF left 0 finite actions
    if not any(math.isfinite(m) for m in mask):
        mask = [-math.inf] * NUM_ACTIONS
        starved_app = max(
            q_occ,
            key=lambda app: (wait_by_approach.get(app, 0.0), q_count_by_approach.get(app, 0)),
        )
        min_green = min_green_for_clear_time(
            t_clear_by_approach.get(starved_app, 0.0),
            duration_options=duration_options,
        )
        for a_idx, (app_str, _, green_sec) in ACTION_SPACE.items():
            if app_str == starved_app and green_sec >= min_green:
                mask[a_idx] = 0.0

    return mask


def compute_starvation_mask(
    wait_by_approach: Dict[str, float],
    t_clear_by_approach: Dict[str, float],
    q_count_by_approach: Dict[str, int],
    w_max: float = config.STARVATION_WAIT_THRESHOLD,
    enable_mask: bool = True,
    current_phase: int = 0,
    yellow_sec: float = float(config.YELLOW_DURATION),
    all_red_sec: float = float(config.ALL_RED_DURATION),
    margin: float = config.STARVATION_LOOKAHEAD_MARGIN,
) -> np.ndarray:
    """
    Computes the Predictive Multi-Leg EDF Starvation Action Mask M(s,a) in {0.0, -inf}^12.
    """
    mask_list = _compute_edf_mask_list(
        wait_by_approach=wait_by_approach,
        t_clear_by_approach=t_clear_by_approach,
        q_count_by_approach=q_count_by_approach,
        w_max=w_max,
        enable_mask=enable_mask,
        current_phase=current_phase,
        yellow_sec=yellow_sec,
        all_red_sec=all_red_sec,
        margin=margin,
    )
    return np.asarray(mask_list, dtype=np.float64)


def is_starvation_mask_active(mask: np.ndarray, q_count_by_approach: Dict[str, int]) -> bool:
    """
    Returns True only when the EDF mask actually restricts at least one occupied approach,
    ignoring routine suppression of empty (0-vehicle) approaches.
    """
    return any(
        q_count_by_approach.get(ACTION_SPACE[a][0], 0) > 0 and not np.isfinite(mask[a])
        for a in range(NUM_ACTIONS)
    )


def _synthetic_telemetry_from_state(state: StateTuple) -> Dict[str, Any]:
    """Reconstructs approximate per-approach telemetry when a caller omits telemetry."""
    curr = int(state[4]) % 4
    t_self_map = (0.0, 2.0, 4.5, 9.0, 14.0)
    t_opp_map = (0.0, 2.0, 4.5, 11.0)
    w_opp_map = (5.0, 22.0, 48.0)

    t_clear_by_app: Dict[str, float] = {}
    wait_by_app: Dict[str, float] = {}
    counts_by_app: Dict[str, Dict[str, int]] = {}
    hv_flag = int(state[5])
    b_w_opp = min(2, max(0, int(state[6])))
    argmax_rel = int(state[7])

    for i, app in enumerate(APPROACH_ORDER):
        rel = (i - curr) % 4
        if rel == 0:
            t_val = t_self_map[min(4, max(0, int(state[0])))]
            w_val = 5.0
        else:
            b_idx = min(3, max(0, int(state[rel])))
            t_val = t_opp_map[b_idx]
            w_val = w_opp_map[b_w_opp] if rel == argmax_rel else 5.0
        t_clear_by_app[app] = t_val
        wait_by_app[app] = w_val
        if t_val > 0.0:
            counts_by_app[app] = {
                "bike": 0,
                "rickshaw": 0,
                "car": max(1, int(round(t_val))),
                "bus": 0,
                "truck": 2 if hv_flag == 1 else 0,
            }
        else:
            counts_by_app[app] = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}

    return {
        "t_clear_by_approach": t_clear_by_app,
        "wait_by_approach": wait_by_app,
        "approach_counts": counts_by_app,
    }


class DecomposedVectorQLearner:
    """
    Multi-Profile FRAP-Style Per-Leg Reward-Decomposed Vector Q-Learner with
    Constrained Generalized Policy Improvement (C-GPI) and SMDP updates.
    """

    def __init__(
        self,
        active_profile: str = "balanced",
        alpha: float = config.ALPHA_INIT,
        alpha_min: float = config.ALPHA_MIN,
        gamma: float = config.GAMMA,
        epsilon: float = config.EPSILON_START,
        agent_seed: int = 10042,
    ) -> None:
        if active_profile not in CANONICAL_PROFILES:
            raise ValueError(f"Unknown profile: {active_profile}")
        self.active_profile: str = active_profile
        self.active_weights: np.ndarray = CANONICAL_PROFILES[active_profile].copy()
        self.alpha: float = alpha
        self.alpha_min: float = alpha_min
        self.gamma: float = gamma
        self.epsilon: float = epsilon
        self.rng: random.Random = random.Random(agent_seed)
        self.params: SeepageParams = SeepageParams()

        # Per-leg Q-Bank: leg_state (5-tuple) -> np.ndarray of shape (3 modes, 3 objectives)
        self.q_bank: Dict[str, Dict[LegStateTuple, np.ndarray]] = {
            prof_name: {} for prof_name in CANONICAL_PROFILES
        }
        # Visit counts per canonical leg-state-mode: leg_state -> np.ndarray of shape (3,)
        self.visit_counts: Dict[LegStateTuple, np.ndarray] = {}
        self.training_metadata: Dict[str, Any] = {}

    def _ensure_leg_state(self, leg_state: LegStateTuple) -> LegStateTuple:
        key = tuple(int(x) for x in leg_state)
        for prof_name in CANONICAL_PROFILES:
            if key not in self.q_bank[prof_name]:
                self.q_bank[prof_name][key] = np.zeros((NUM_MODES, 3), dtype=np.float64)
        if key not in self.visit_counts:
            self.visit_counts[key] = np.zeros(NUM_MODES, dtype=np.int64)
        return key  # type: ignore[return-value]

    def _leg_states_from_inputs(
        self,
        state: StateTuple,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[LegStateTuple, LegStateTuple, LegStateTuple, LegStateTuple]:
        curr_phase = int(state[4]) % 4
        if telemetry is not None and "leg_states" in telemetry:
            ls_dict = telemetry["leg_states"]
            return tuple(ls_dict[app] for app in APPROACH_ORDER)  # type: ignore[return-value]
        tel = (
            telemetry
            if (
                telemetry is not None
                and "t_clear_by_approach" in telemetry
                and "wait_by_approach" in telemetry
                and "approach_counts" in telemetry
            )
            else _synthetic_telemetry_from_state(state)
        )
        return encode_all_leg_states(
            curr_phase=curr_phase,
            t_clear_by_approach=tel["t_clear_by_approach"],
            wait_by_approach=tel["wait_by_approach"],
            approach_counts=tel["approach_counts"],
            params=self.params,
        )

    def has_visited_leg(self, leg_state: LegStateTuple) -> bool:
        key = tuple(int(x) for x in leg_state)
        if key not in self.visit_counts:
            return False
        return bool(np.sum(self.visit_counts[key]) > 0)

    def has_visited_state(
        self,
        state: StateTuple,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> bool:
        leg_states = self._leg_states_from_inputs(state, telemetry)
        return any(self.has_visited_leg(ls) for ls in leg_states)

    def set_active_profile(
        self,
        profile_name: str,
        custom_weights: Optional[np.ndarray] = None,
    ) -> None:
        """
        Switches the active reward preference vector w_runtime in <1 ms with zero retraining.
        Supports both named canonical profiles and arbitrary continuous custom_weights in R^3.
        """
        if custom_weights is not None:
            w = np.asarray(custom_weights, dtype=np.float64)
            if w.shape != (3,) or np.any(w < 0) or np.sum(w) <= 0:
                raise ValueError("custom_weights must be a non-negative 3-element vector with sum > 0.")
            self.active_weights = w / np.sum(w)
            self.active_profile = profile_name
        else:
            if profile_name not in CANONICAL_PROFILES:
                raise ValueError(f"Unknown canonical profile: {profile_name}")
            self.active_profile = profile_name
            self.active_weights = CANONICAL_PROFILES[profile_name].copy()

    def _assemble_q_matrix(
        self,
        prof_name: str,
        leg_states: Tuple[LegStateTuple, LegStateTuple, LegStateTuple, LegStateTuple],
    ) -> np.ndarray:
        prof_bank = self.q_bank[prof_name]
        return np.vstack([prof_bank[self._ensure_leg_state(ls)] for ls in leg_states])

    def compute_cgpi_q_values(
        self,
        state: StateTuple,
        weights: Optional[np.ndarray] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluates Constrained Generalized Policy Improvement (C-GPI) across the 4-profile
        per-leg Q-bank and returns Q-values indexed by absolute action indices (0..11):
          q_cgpi[a] = max_{m in 1..M} (w^T Q_m(ls_{a//3}, a%3))
        """
        leg_states = self._leg_states_from_inputs(state, telemetry)
        for ls in leg_states:
            self._ensure_leg_state(ls)
        w = self.active_weights if weights is None else np.asarray(weights, dtype=np.float64)

        q_cgpi = np.full(NUM_ACTIONS, -np.inf, dtype=np.float64)
        effective_q_vectors = np.zeros((NUM_ACTIONS, 3), dtype=np.float64)

        for prof_name in CANONICAL_PROFILES:
            q_mat_abs = self._assemble_q_matrix(prof_name, leg_states)
            scalar_vals = q_mat_abs @ w
            improved = scalar_vals > q_cgpi
            q_cgpi[improved] = scalar_vals[improved]
            effective_q_vectors[improved] = q_mat_abs[improved]

        return q_cgpi, effective_q_vectors

    def _argmax_with_rng_ties(self, masked_q: np.ndarray) -> int:
        max_val = np.max(masked_q)
        best_actions = [
            int(a) for a in range(NUM_ACTIONS)
            if np.isfinite(masked_q[a]) and masked_q[a] >= max_val - 1e-12
        ]
        if not best_actions:
            return int(np.argmax(masked_q))
        if len(best_actions) == 1:
            return best_actions[0]
        return self.rng.choice(best_actions)

    def select_action(
        self,
        state: StateTuple,
        mask: np.ndarray,
        training: bool = False,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, np.ndarray]:
        """
        Selects an absolute action (0..11) using per-leg C-GPI + Predictive EDF Mask M(s,a).
        Does NOT hard-prune unvisited actions during evaluation.
        """
        valid_actions = [a for a in range(NUM_ACTIONS) if np.isfinite(mask[a])]
        if not valid_actions:
            valid_actions = list(range(NUM_ACTIONS))

        leg_states = self._leg_states_from_inputs(state, telemetry)
        for ls in leg_states:
            self._ensure_leg_state(ls)
        abs_visits = np.concatenate([self.visit_counts[ls] for ls in leg_states])

        is_seen = any(
            self.has_visited_leg(ls)
            or any(np.any(self.q_bank[p][ls] != 0.0) for p in CANONICAL_PROFILES)
            for ls in leg_states
        )
        q_cgpi, effective_q_vectors = self.compute_cgpi_q_values(state, telemetry=telemetry)
        masked_q = q_cgpi + mask

        if training and self.rng.random() < self.epsilon:
            total_v = max(1, int(np.sum(abs_visits[valid_actions])))
            q_valid = masked_q[valid_actions]
            q_span = max(10.0, float(np.max(q_valid) - np.min(q_valid))) if len(q_valid) > 1 else 10.0
            c_ucb = max(4.0, 0.5 * q_span)
            ucb_scores = [
                float(masked_q[a]) + c_ucb * float(math.sqrt(math.log(total_v + 1.0) / (1.0 + abs_visits[a])))
                for a in valid_actions
            ]
            chosen_action = valid_actions[int(np.argmax(ucb_scores))]
            return int(chosen_action), effective_q_vectors

        if not training and not is_seen and telemetry is not None and "t_clear_by_approach" in telemetry:
            t_map = telemetry["t_clear_by_approach"]
            valid_apps = {ACTION_SPACE[a][0] for a in valid_actions}
            pref_app = max(valid_apps, key=lambda app: t_map.get(app, 0.0))
            t_req = t_map.get(pref_app, 0.0)
            target_g = min_green_for_clear_time(t_req)
            pref_candidates = [a for a in valid_actions if ACTION_SPACE[a][0] == pref_app]
            if pref_candidates:
                best_a = min(pref_candidates, key=lambda a: abs(ACTION_SPACE[a][2] - target_g))
                return int(best_a), effective_q_vectors

        chosen_action = self._argmax_with_rng_ties(masked_q)
        return chosen_action, effective_q_vectors

    def update(
        self,
        state: StateTuple,
        executed_action: int,
        reward_vec: np.ndarray,
        next_state: StateTuple,
        next_mask: np.ndarray,
        elapsed_dt: float,
        telemetry: Optional[Dict[str, Any]] = None,
        next_telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """
        Performs synchronous off-policy Expected-SARSA / SMDP Vector Bellman updates across
        all M=4 profile heads on the selected leg's `LegStateTuple`.
        """
        leg_states = self._leg_states_from_inputs(state, telemetry)
        next_leg_states = self._leg_states_from_inputs(next_state, next_telemetry)
        for ls in next_leg_states:
            self._ensure_leg_state(ls)

        leg_idx = int(executed_action) // NUM_MODES
        mode_idx = int(executed_action) % NUM_MODES
        curr_ls = self._ensure_leg_state(leg_states[leg_idx])

        self.visit_counts[curr_ls][mode_idx] += 1
        n_visits = int(self.visit_counts[curr_ls][mode_idx])
        alpha_eff = max(self.alpha_min, self.alpha / (1.0 + 0.01 * max(0, n_visits - 1)))

        effective_gamma = self.gamma ** (max(float(elapsed_dt), 1.0) / 5.0)
        td_norms: Dict[str, float] = {}
        next_mask_arr = np.asarray(next_mask, dtype=np.float64)
        valid_next = [a for a in range(NUM_ACTIONS) if np.isfinite(next_mask_arr[a])]
        if not valid_next:
            valid_next = list(range(NUM_ACTIONS))
        eps_target = 0.05

        for prof_name, w_m in CANONICAL_PROFILES.items():
            q_curr = self.q_bank[prof_name][curr_ls][mode_idx]
            q_next_mat = self._assemble_q_matrix(prof_name, next_leg_states)

            next_scalar = (q_next_mat @ w_m) + next_mask_arr
            best_next_act = int(np.argmax(next_scalar))
            mean_valid_q = np.mean(q_next_mat[valid_next], axis=0)
            q_next_expected = (1.0 - eps_target) * q_next_mat[best_next_act] + eps_target * mean_valid_q

            td_target = reward_vec + effective_gamma * q_next_expected
            td_error_vec = td_target - q_curr
            self.q_bank[prof_name][curr_ls][mode_idx] = q_curr + alpha_eff * td_error_vec
            td_norms[prof_name] = float(np.linalg.norm(td_error_vec))

        return td_norms

    def get_state_q_bank(
        self,
        state: StateTuple,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, np.ndarray]:
        """Returns all 4 profile (12, 3) Q-matrices assembled from the 4 approach leg states."""
        leg_states = self._leg_states_from_inputs(state, telemetry)
        for ls in leg_states:
            self._ensure_leg_state(ls)
        return {
            prof: self._assemble_q_matrix(prof, leg_states)
            for prof in CANONICAL_PROFILES
        }

    def save(self, filepath: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Saves the per-leg Q-bank, visit counts, and metadata safely to `.npz` + `_meta.json`.
        """
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        if metadata is not None:
            self.training_metadata = dict(metadata)

        states = sorted(self.q_bank["balanced"].keys())
        state_dim = len(states[0]) if states else 5
        states_arr = np.array(states, dtype=np.int64) if states else np.zeros((0, state_dim), dtype=np.int64)
        visits_arr = (
            np.stack([self.visit_counts.get(s, np.zeros(NUM_MODES, dtype=np.int64)) for s in states], axis=0)
            if states
            else np.zeros((0, NUM_MODES), dtype=np.int64)
        )

        arrays: Dict[str, np.ndarray] = {
            "states": states_arr,
            "visits": visits_arr,
        }
        for prof in CANONICAL_PROFILES:
            arrays[f"q_{prof}"] = (
                np.stack([self.q_bank[prof][s] for s in states], axis=0)
                if states
                else np.zeros((0, NUM_MODES, 3), dtype=np.float64)
            )

        out_npz = filepath if filepath.endswith(".npz") else os.path.splitext(filepath)[0] + ".npz"
        np.savez_compressed(out_npz, **arrays)

        meta_path = os.path.splitext(out_npz)[0] + "_meta.json"
        meta_payload = {
            "schema_version": SCHEMA_VERSION,
            "architecture": "Seepage-FRAP-EDF",
            "num_states": len(states),
            "num_modes": NUM_MODES,
            "num_actions": NUM_ACTIONS,
            "profiles": {k: v.tolist() for k, v in CANONICAL_PROFILES.items()},
            "training_metadata": self.training_metadata,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2)

    def load(self, filepath: str) -> None:
        """Loads model from `.npz` (preferred) or legacy `.pkl` via RestrictedUnpickler."""
        npz_path = filepath if filepath.endswith(".npz") else os.path.splitext(filepath)[0] + ".npz"
        if os.path.exists(npz_path):
            meta_path = os.path.splitext(npz_path)[0] + "_meta.json"
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("schema_version") != SCHEMA_VERSION:
                    raise ValueError(
                        f"Incompatible model schema {meta.get('schema_version')}; expected {SCHEMA_VERSION}"
                    )
                self.training_metadata = meta.get("training_metadata", {})

            with np.load(npz_path, allow_pickle=False) as data:
                states_arr = data["states"]
                visits_arr = data["visits"].astype(np.int64)
                prof_arrays = {
                    prof: data[f"q_{prof}"].astype(np.float64)
                    for prof in CANONICAL_PROFILES
                }
                self.q_bank = {p: {} for p in CANONICAL_PROFILES}
                self.visit_counts = {}
                for idx, row in enumerate(states_arr):
                    st = tuple(int(x) for x in row)
                    self.visit_counts[st] = visits_arr[idx]
                    for prof in CANONICAL_PROFILES:
                        self.q_bank[prof][st] = prof_arrays[prof][idx]
            return

        if os.path.exists(filepath) and filepath.endswith(".pkl"):
            with open(filepath, "rb") as f:
                raw = f.read()
            loaded = _RestrictedUnpickler(io.BytesIO(raw)).load()
            self.q_bank = loaded
            self.visit_counts = {}
            return

        raise FileNotFoundError(f"Model file not found: {filepath}")

    def export_edge_policy_json(self, filepath: str) -> Dict[str, Any]:
        """
        Exports compact pre-computed per-leg C-GPI scalar Q-vectors (3 floats per leg state)
        for all 4 canonical profiles into pure JSON for zero-NumPy edge deployment.
        """
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        policy_table: Dict[str, Dict[str, List[float]]] = {p: {} for p in CANONICAL_PROFILES}
        for key in sorted(self.q_bank["balanced"].keys()):
            st_key = ",".join(str(x) for x in key)
            for prof_name, w_vec in CANONICAL_PROFILES.items():
                best_mode_vals = [-math.inf] * NUM_MODES
                for src_prof in CANONICAL_PROFILES:
                    vals = self.q_bank[src_prof][key] @ w_vec
                    for m_idx in range(NUM_MODES):
                        if float(vals[m_idx]) > best_mode_vals[m_idx]:
                            best_mode_vals[m_idx] = float(vals[m_idx])
                policy_table[prof_name][st_key] = [round(v, 5) for v in best_mode_vals]

        payload = {
            "schema_version": SCHEMA_VERSION,
            "architecture": "Seepage-FRAP-EDF",
            "num_states": len(self.q_bank["balanced"]),
            "num_modes": NUM_MODES,
            "num_actions": NUM_ACTIONS,
            "action_space": {str(k): list(v) for k, v in ACTION_SPACE.items()},
            "safety": {
                "w_max": config.STARVATION_WAIT_THRESHOLD,
                "lookahead_margin": config.STARVATION_LOOKAHEAD_MARGIN,
                "yellow_duration": config.YELLOW_DURATION,
                "all_red_duration": config.ALL_RED_DURATION,
                "enable_starvation_mask": config.ENABLE_STARVATION_MASK,
                "duration_options": list(config.GREEN_DURATION_OPTIONS),
                "green_mode_specs": [[int(m[0]), int(m[1]), bool(m[2]), str(m[3])] for m in config.GREEN_MODE_SPECS],
            },
            "profiles": policy_table,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        return payload


class EdgeLookupController:
    """
    Zero-NumPy, pure-Python edge inference controller reading `seepage_edge_policy.json`
    with integrated pure-Python EDF starvation masking and invalid-state watchdog.
    """

    def __init__(self, json_path: str, active_profile: str = "balanced", max_latency_ms: float = 5.0) -> None:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.profiles: Dict[str, Dict[str, List[float]]] = data["profiles"]
        self.active_profile = active_profile if active_profile in self.profiles else "balanced"
        self.max_latency_ms = max_latency_ms
        self.watchdog_fallbacks = 0
        self.params = SeepageParams()
        safety = data.get("safety", {})
        self.w_max: float = float(safety.get("w_max", config.STARVATION_WAIT_THRESHOLD))
        self.lookahead_margin: float = float(safety.get("lookahead_margin", config.STARVATION_LOOKAHEAD_MARGIN))
        self.yellow_duration: float = float(safety.get("yellow_duration", config.YELLOW_DURATION))
        self.all_red_duration: float = float(safety.get("all_red_duration", config.ALL_RED_DURATION))
        self.enable_starvation_mask: bool = bool(safety.get("enable_starvation_mask", config.ENABLE_STARVATION_MASK))
        self.duration_options: Tuple[int, int, int] = tuple(
            int(x) for x in safety.get("duration_options", config.GREEN_DURATION_OPTIONS)
        )  # type: ignore[assignment]
        specs_raw = safety.get("green_mode_specs", config.GREEN_MODE_SPECS)
        self.green_mode_specs = tuple((int(x[0]), int(x[1]), bool(x[2]), str(x[3])) for x in specs_raw)

    def select_action(
        self,
        state: StateTuple,
        mask_forced: bool = False,
        forced_action: int = 1,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> int:
        if mask_forced:
            return int(forced_action)
        t0 = time.perf_counter()
        curr_phase = int(state[4]) % 4 if len(state) >= 5 else 0
        tel = (
            telemetry
            if (
                telemetry is not None
                and "t_clear_by_approach" in telemetry
                and "wait_by_approach" in telemetry
                and "approach_counts" in telemetry
            )
            else _synthetic_telemetry_from_state(state)
        )
        q_counts = {a: sum(tel["approach_counts"].get(a, {}).values()) for a in APPROACH_ORDER}
        mask_list = _compute_edf_mask_list(
            wait_by_approach=tel["wait_by_approach"],
            t_clear_by_approach=tel["t_clear_by_approach"],
            q_count_by_approach=q_counts,
            w_max=self.w_max,
            enable_mask=self.enable_starvation_mask,
            current_phase=curr_phase,
            yellow_sec=self.yellow_duration,
            all_red_sec=self.all_red_duration,
            margin=self.lookahead_margin,
            green_mode_specs=self.green_mode_specs,
            duration_options=self.duration_options,
        )

        leg_states = encode_all_leg_states(
            curr_phase=curr_phase,
            t_clear_by_approach=tel["t_clear_by_approach"],
            wait_by_approach=tel["wait_by_approach"],
            approach_counts=tel["approach_counts"],
            params=self.params,
        )
        table = self.profiles.get(self.active_profile, {})

        best_action: Optional[int] = None
        best_score = -math.inf
        missing = False
        for i, ls in enumerate(leg_states):
            st_key = ",".join(str(x) for x in ls)
            mode_scores = table.get(st_key)
            if mode_scores is None or len(mode_scores) != NUM_MODES:
                missing = True
                break
            for m_idx, sc in enumerate(mode_scores):
                a_idx = i * NUM_MODES + m_idx
                if not math.isfinite(mask_list[a_idx]):
                    continue
                if float(sc) > best_score:
                    best_score = float(sc)
                    best_action = a_idx

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if missing or best_action is None or elapsed_ms > self.max_latency_ms:
            self.watchdog_fallbacks += 1
            return ((curr_phase + 1) % 4) * NUM_MODES + 1
        return int(best_action)
