"""
Pillar 2: Constrained Pairwise-FRAP Reward-Decomposed Vector Q-Learner (`Seepage-FRAP-EDF`),
Constrained Generalized Policy Improvement (C-GPI), Predictive Multi-Leg EDF Action Masking,
zero-NumPy EdgeLookupController, and safe `.npz` + JSON persistence.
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
    PairStateTuple,
    SeepageParams,
    StateTuple,
    encode_all_leg_states,
    encode_pair_states_for_leg,
)

APPROACH_ORDER: Tuple[str, str, str, str] = config.APPROACH_ORDER
ACTION_SPACE: Dict[int, Tuple[str, int, int]] = config.ACTION_SPACE
NUM_MODES: int = len(config.GREEN_DURATION_OPTIONS)
NUM_ACTIONS: int = len(ACTION_SPACE)
CANONICAL_PROFILES: Dict[str, np.ndarray] = config.CANONICAL_PROFILES
SCHEMA_VERSION = "5.0.0"


def compute_smdp_vector_reward(
    discharged_counts_by_class: Dict[str, int],
    cumulative_queue_pcu_sec: float,
    cumulative_wait_sec: float,
    elapsed_dt: float,
    phase_switched: bool,
    params: SeepageParams = SeepageParams(),
    max_wait_sec: float = 0.0,
    cumulative_hv_wait_sec: float = 0.0,
    cumulative_commuter_wait_sec: float = 0.0,
    cumulative_queue_veh_sec: float = 0.0,
    cumulative_hv_veh_sec: float = 0.0,
    cumulative_commuter_veh_sec: float = 0.0,
    wasted_green_sec: float = 0.0,
    cumulative_priority_wait_sec: Optional[float] = None,
    gamma: float = config.GAMMA,
) -> np.ndarray:
    """
    Computes the balanced, centered 3-component SMDP reward vector using continuous-time
    SMDP integral discounting `dt_smdp = (1 - gamma^(dt/5)) / (1 - gamma)` to prevent duration bias:
      r_vec[0] = r_commuter : 2W/rickshaw/car clearance rate minus commuter wait & empty waste
      r_vec[1] = r_fairness : linear system-wide delay/PCU/max-wait fairness around positive baseline
      r_vec[2] = r_freight  : bus/truck progression minus HV mean wait & switch overhead
    """
    if float(elapsed_dt) <= 0.0:
        return np.zeros(3, dtype=np.float64)

    dt = float(elapsed_dt)
    dt_units = dt / 5.0
    dt_smdp = ((1.0 - (gamma ** dt_units)) / (1.0 - gamma)) if (0.0 < float(gamma) < 1.0) else dt_units

    n_bike = max(0, int(discharged_counts_by_class.get("bike", 0)))
    n_rick = max(0, int(discharged_counts_by_class.get("rickshaw", 0)))
    n_car = max(0, int(discharged_counts_by_class.get("car", 0)))
    n_bus = max(0, int(discharged_counts_by_class.get("bus", 0)))
    n_truck = max(0, int(discharged_counts_by_class.get("truck", 0)))

    q_pcu = max(0.0, float(cumulative_queue_pcu_sec))
    w_all = max(0.0, float(cumulative_wait_sec))
    max_w = max(0.0, float(max_wait_sec))
    wasted = min(dt, max(0.0, float(wasted_green_sec)))
    wasted_ratio = wasted / dt

    # Linear O(1) mean waits per queued vehicle (avoiding O(N^2) cumulative wait explosion)
    if cumulative_queue_veh_sec > 0.0:
        mean_veh_wait = w_all / float(cumulative_queue_veh_sec)
    else:
        mean_veh_wait = w_all / dt

    if cumulative_commuter_veh_sec > 0.0:
        comm_mean_wait = max(0.0, float(cumulative_commuter_wait_sec)) / float(cumulative_commuter_veh_sec)
    else:
        comm_mean_wait = mean_veh_wait

    hv_wait_val = float(cumulative_hv_wait_sec)
    if hv_wait_val == 0.0 and cumulative_priority_wait_sec is not None:
        hv_wait_val = float(cumulative_priority_wait_sec)
    if cumulative_hv_veh_sec > 0.0:
        hv_mean_wait = max(0.0, hv_wait_val) / float(cumulative_hv_veh_sec)
    else:
        hv_mean_wait = max(0.0, hv_wait_val) / dt

    # Extra idle switch penalty prevents preferring switches on an empty intersection
    is_idle_step = (q_pcu <= 1e-6) and ((n_bike + n_rick + n_car + n_bus + n_truck) == 0)
    switch_pen = (params.switch_overhead * 5.0 + (2.0 if is_idle_step else 0.0)) if phase_switched else 0.0

    # Hold/idle baseline scaled strictly below active-queue reward so empty holding < busy service
    idle_discount = 0.25 if is_idle_step else 1.0

    # Head 0: Commuter & Two-Wheeler Clearance (orthogonal to heavy freight)
    commuter_score = 1.50 * n_bike + 1.25 * n_rick + 0.70 * n_car
    r_commuter = (
        params.commuter_baseline * idle_discount
        + params.commuter_scale * (commuter_score / dt)
        - 0.10 * comm_mean_wait
        - 2.20 * wasted_ratio
    ) * dt_smdp - switch_pen

    # Head 1: System-Wide Fairness & Waiting Pressure
    mean_queue_pcu = q_pcu / dt
    r_fairness = (
        params.fairness_baseline * idle_discount
        - params.queue_pcu_penalty * mean_queue_pcu
        - params.mean_wait_penalty * mean_veh_wait
        - params.max_wait_penalty * max_w
        - 2.50 * wasted_ratio
    ) * dt_smdp - switch_pen

    # Head 2: Heavy Freight & Transit Progression (orthogonal to two-wheelers)
    freight_score = 4.20 * n_truck + 3.60 * n_bus
    r_freight = (
        params.freight_baseline * idle_discount
        + params.freight_discharge_scale * (freight_score / dt)
        - params.freight_wait_penalty * hv_mean_wait
        - 1.80 * wasted_ratio
    ) * dt_smdp - (0.75 * switch_pen)

    return np.array([r_commuter, r_fairness, r_freight], dtype=np.float64)


def min_green_for_clear_time(
    t_req: float,
    duration_options: Tuple[int, int, int] = config.GREEN_DURATION_OPTIONS,
) -> int:
    """
    Returns the smallest max-green option in `duration_options` whose budget
    covers `t_req` clearance time (aligned to GREEN_MODE_SPECS).
    """
    if t_req <= float(duration_options[0]):
        return int(duration_options[0])
    if t_req <= float(duration_options[1]):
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
    identically between `compute_starvation_mask` and `EdgeLookupController`.
    """
    mask = [0.0] * NUM_ACTIONS
    if not enable_mask:
        return mask

    curr_idx = int(current_phase) % 4
    q_occ = [app for app in APPROACH_ORDER if q_count_by_approach.get(app, 0) > 0]
    if not q_occ:
        # Hold current approach Quick mode (6s min-3s gap-out) to prevent wasted intergreen switching
        for a_idx in range(NUM_ACTIONS):
            mask[a_idx] = 0.0 if a_idx == curr_idx * NUM_MODES else -math.inf
        return mask

    for a_idx, (app_str, _, _) in ACTION_SPACE.items():
        if q_count_by_approach.get(app_str, 0) <= 0:
            mask[a_idx] = -math.inf

    intergreen = float(yellow_sec) + float(all_red_sec)
    effective_limit = float(w_max) - float(margin)
    edf_deadline = float(w_max) - 2.0
    max_wait = max(wait_by_approach.get(app, 0.0) for app in q_occ)

    # Case A: Active starvation override when most-starved occupied approach enters critical window
    if max_wait >= effective_limit:
        starved_app = max(
            q_occ,
            key=lambda app: (
                wait_by_approach.get(app, 0.0),
                t_clear_by_approach.get(app, 0.0),
                q_count_by_approach.get(app, 0),
            ),
        )
        t_starved = float(t_clear_by_approach.get(starved_app, 0.0))
        min_green = min_green_for_clear_time(t_starved, duration_options=duration_options)
        # Consistent enforcement both pre-threshold [W_max-margin, W_max) and >= W_max:
        # allow green modes whose max_green covers t_starved (no re-enabling tiny 6s for 14s heavy platoons)
        allowed = {
            a_idx
            for a_idx, (app_str, _, green_sec) in ACTION_SPACE.items()
            if app_str == starved_app and green_sec >= min_green
        }
        if not allowed:
            s_idx = APPROACH_ORDER.index(starved_app)
            allowed = {s_idx * NUM_MODES + (NUM_MODES - 1)}
        for a_idx in range(NUM_ACTIONS):
            if a_idx not in allowed:
                mask[a_idx] = -math.inf
        return mask

    # Case B: Predictive Multi-Leg EDF Look-Ahead using actual required clearance per opposing leg
    min_g0 = int(green_mode_specs[0][0])
    max_g_top = float(duration_options[-1])
    for a_idx, (app_str, phase_int, _) in ACTION_SPACE.items():
        if not math.isfinite(mask[a_idx]):
            continue
        switch_cost = intergreen if phase_int != curr_idx else 0.0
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
            opp_req = min(max_g_top, max(float(min_g0), float(math.ceil(t_opp))))
            t_sim += opp_req
        if not feasible:
            mask[a_idx] = -math.inf

    # Case C: Deadlock-free fallback if EDF leaves 0 finite actions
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
        if not any(math.isfinite(m) for m in mask):
            s_idx = APPROACH_ORDER.index(starved_app)
            mask[s_idx * NUM_MODES + (NUM_MODES - 1)] = 0.0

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
    """Computes the Predictive Multi-Leg EDF Starvation Action Mask M(s,a) in {0.0, -inf}^12."""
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
    Returns True only when the EDF mask restricts at least one occupied approach,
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
    t_opp_map = (0.0, 4.0, 9.0, 14.0)
    w_opp_map = (10.0, 35.0, 52.0)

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
            w_val = w_opp_map[b_w_opp] if rel == argmax_rel else 10.0
        t_clear_by_app[app] = t_val
        wait_by_app[app] = w_val
        if t_val > 0.0:
            n_hv = 2 if (hv_flag == 1 and rel == argmax_rel) else 0
            n_car = max(0 if n_hv > 0 else 1, int(round(t_val * config.S_SAT)) - 2 * n_hv)
            counts_by_app[app] = {"bike": 0, "rickshaw": 0, "car": n_car, "bus": 0, "truck": n_hv}
        else:
            counts_by_app[app] = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}

    return {
        "t_clear_by_approach": t_clear_by_app,
        "wait_by_approach": wait_by_app,
        "approach_counts": counts_by_app,
    }


class _RestrictedUnpickler(pickle.Unpickler):
    _SAFE_MODULES = {"numpy", "numpy.core.multiarray", "numpy._core.multiarray", "builtins"}

    def find_class(self, module: str, name: str) -> Any:
        if module in self._SAFE_MODULES and name in {"_reconstruct", "ndarray", "dtype", "scalar"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Blocked unsafe pickle global: {module}.{name}")


class DecomposedVectorQLearner:
    """
    Multi-Profile Pairwise-FRAP Reward-Decomposed Vector Q-Learner:
      Q_m(s, a=(d, k)) = Q_self_m(ls_d, k) + (1/3) * sum_{q != d} C_pair_m(p_{d, q}, k)
    Updated cleanly with normalized linear semi-gradient TD(0), C-GPI, and EDF safety masking.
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

        # Factored per-leg + pairwise competition Vector Q-Banks: key -> (3 modes, 3 objectives)
        self.q_bank: Dict[str, Dict[LegStateTuple, np.ndarray]] = {
            prof_name: {} for prof_name in CANONICAL_PROFILES
        }
        self.pair_bank: Dict[str, Dict[PairStateTuple, np.ndarray]] = {
            prof_name: {} for prof_name in CANONICAL_PROFILES
        }
        self.visit_counts: Dict[LegStateTuple, np.ndarray] = {}
        self.pair_visit_counts: Dict[PairStateTuple, np.ndarray] = {}
        self._prof_visit_counts: Dict[str, Dict[LegStateTuple, np.ndarray]] = {
            prof_name: {} for prof_name in CANONICAL_PROFILES
        }
        self.training_metadata: Dict[str, Any] = {}

    def _ensure_leg_state(self, leg_state: LegStateTuple) -> LegStateTuple:
        key = tuple(int(x) for x in leg_state)
        for prof_name in CANONICAL_PROFILES:
            if key not in self.q_bank[prof_name]:
                self.q_bank[prof_name][key] = np.zeros((NUM_MODES, 3), dtype=np.float64)
            if key not in self._prof_visit_counts[prof_name]:
                self._prof_visit_counts[prof_name][key] = np.zeros(NUM_MODES, dtype=np.int64)
        if key not in self.visit_counts:
            self.visit_counts[key] = np.zeros(NUM_MODES, dtype=np.int64)
        return key  # type: ignore[return-value]

    def _ensure_pair_state(self, pair_state: PairStateTuple) -> PairStateTuple:
        key = tuple(int(x) for x in pair_state)
        for prof_name in CANONICAL_PROFILES:
            if key not in self.pair_bank[prof_name]:
                self.pair_bank[prof_name][key] = np.zeros((NUM_MODES, 3), dtype=np.float64)
        if key not in self.pair_visit_counts:
            self.pair_visit_counts[key] = np.zeros(NUM_MODES, dtype=np.int64)
        return key  # type: ignore[return-value]

    def _leg_and_pair_states_from_inputs(
        self,
        state: StateTuple,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[
        Tuple[LegStateTuple, LegStateTuple, LegStateTuple, LegStateTuple],
        Tuple[Tuple[PairStateTuple, PairStateTuple, PairStateTuple], ...],
    ]:
        curr_phase = int(state[4]) % 4
        if (
            telemetry is not None
            and "leg_states" in telemetry
            and "pair_states" in telemetry
        ):
            ls_dict = telemetry["leg_states"]
            ps_dict = telemetry["pair_states"]
            return (
                tuple(ls_dict[app] for app in APPROACH_ORDER),  # type: ignore[return-value]
                tuple(ps_dict[app] for app in APPROACH_ORDER),
            )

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
        if telemetry is not None and "leg_states" in telemetry:
            legs = tuple(telemetry["leg_states"][app] for app in APPROACH_ORDER)
        else:
            legs = encode_all_leg_states(
                curr_phase=curr_phase,
                t_clear_by_approach=tel["t_clear_by_approach"],
                wait_by_approach=tel["wait_by_approach"],
                approach_counts=tel["approach_counts"],
                params=self.params,
            )
        pairs = tuple(
            encode_pair_states_for_leg(
                i,
                curr_phase=curr_phase,
                t_clear_by_approach=tel["t_clear_by_approach"],
                wait_by_approach=tel["wait_by_approach"],
                params=self.params,
            )
            for i in range(4)
        )
        return legs, pairs  # type: ignore[return-value]

    def _leg_states_from_inputs(
        self,
        state: StateTuple,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[LegStateTuple, LegStateTuple, LegStateTuple, LegStateTuple]:
        legs, _ = self._leg_and_pair_states_from_inputs(state, telemetry)
        return legs

    def has_visited_leg(self, leg_state: LegStateTuple) -> bool:
        key = tuple(int(x) for x in leg_state)
        v = self.visit_counts.get(key)
        if v is not None and int(np.sum(v)) > 0:
            return True
        return any(
            key in self.q_bank[p] and bool(np.any(self.q_bank[p][key] != 0.0))
            for p in CANONICAL_PROFILES
        )

    def has_visited_state(
        self,
        state: StateTuple,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> bool:
        legs, _ = self._leg_and_pair_states_from_inputs(state, telemetry)
        return any(self.has_visited_leg(ls) for ls in legs)

    def set_active_profile(
        self,
        profile_name: str,
        custom_weights: Optional[np.ndarray] = None,
    ) -> None:
        if custom_weights is not None:
            w = np.asarray(custom_weights, dtype=np.float64)
            if w.shape != (3,) or np.any(w < 0) or np.sum(w) <= 0:
                raise ValueError("custom_weights must be a non-negative 3-element vector with sum > 0.")
            self.active_weights = w / np.sum(w)
            self.active_profile = profile_name
        else:
            resolved_name = (
                "emergency_corridor"
                if profile_name == "heavy_freight_priority" and "heavy_freight_priority" not in CANONICAL_PROFILES
                else profile_name
            )
            if resolved_name not in CANONICAL_PROFILES:
                raise ValueError(f"Unknown canonical profile: {profile_name}")
            self.active_profile = resolved_name
            self.active_weights = CANONICAL_PROFILES[resolved_name].copy()

    def _assemble_q_matrix(
        self,
        prof_name: str,
        leg_states: Tuple[LegStateTuple, LegStateTuple, LegStateTuple, LegStateTuple],
        pair_states: Tuple[Tuple[PairStateTuple, PairStateTuple, PairStateTuple], ...],
    ) -> np.ndarray:
        """Read-only fast assembly of (12, 3) Q_self + (1/3) * sum Q_pair (never mutates q_bank)."""
        s_bank = self.q_bank[prof_name]
        p_bank = self.pair_bank[prof_name]
        out = np.zeros((NUM_ACTIONS, 3), dtype=np.float64)
        inv3 = 1.0 / 3.0
        for leg_i in range(4):
            b = leg_i * NUM_MODES
            e = b + NUM_MODES
            q_s = s_bank.get(leg_states[leg_i])
            if q_s is not None:
                out[b:e] = q_s
            p_acc = None
            for ps in pair_states[leg_i]:
                q_p = p_bank.get(ps)
                if q_p is not None:
                    p_acc = q_p.copy() if p_acc is None else (p_acc + q_p)
            if p_acc is not None:
                out[b:e] += p_acc * inv3
        return out

    def compute_cgpi_q_values(
        self,
        state: StateTuple,
        weights: Optional[np.ndarray] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Read-only C-GPI evaluation across all 4 canonical profile heads (0..11)."""
        legs, pairs = self._leg_and_pair_states_from_inputs(state, telemetry)
        w = self.active_weights if weights is None else np.asarray(weights, dtype=np.float64)

        q_cgpi = np.full(NUM_ACTIONS, -np.inf, dtype=np.float64)
        effective_q_vectors = np.zeros((NUM_ACTIONS, 3), dtype=np.float64)

        for prof_name in CANONICAL_PROFILES:
            q_mat_abs = self._assemble_q_matrix(prof_name, legs, pairs)
            scalar_vals = q_mat_abs @ w
            improved = scalar_vals > q_cgpi
            q_cgpi[improved] = scalar_vals[improved]
            effective_q_vectors[improved] = q_mat_abs[improved]

        return q_cgpi, effective_q_vectors

    def _argmax_with_rng_ties(
        self,
        masked_q: np.ndarray,
        valid_actions: Optional[List[int]] = None,
        deterministic_ties: bool = False,
    ) -> int:
        candidates = (
            [a for a in valid_actions if np.isfinite(masked_q[a])]
            if valid_actions is not None
            else [a for a in range(NUM_ACTIONS) if np.isfinite(masked_q[a])]
        )
        if not candidates:
            candidates = valid_actions if valid_actions else list(range(NUM_ACTIONS))
        max_val = max(float(masked_q[a]) for a in candidates)
        best_actions = [a for a in candidates if float(masked_q[a]) >= max_val - 1e-12]
        if len(best_actions) == 1 or deterministic_ties:
            return int(best_actions[0])
        return int(self.rng.choice(best_actions))

    def select_action(
        self,
        state: StateTuple,
        mask: np.ndarray,
        training: bool = False,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, np.ndarray]:
        """Read-only action selection using Pairwise-FRAP C-GPI + EDF Mask M(s,a)."""
        valid_actions = [a for a in range(NUM_ACTIONS) if np.isfinite(mask[a])]
        if not valid_actions:
            valid_actions = list(range(NUM_ACTIONS))

        legs, _ = self._leg_and_pair_states_from_inputs(state, telemetry)
        is_seen = any(self.has_visited_leg(ls) for ls in legs)

        q_cgpi, effective_q_vectors = self.compute_cgpi_q_values(state, telemetry=telemetry)
        masked_q = q_cgpi + mask

        if training and self.rng.random() < self.epsilon:
            prof_v_map = self._prof_visit_counts.get(self.active_profile, self.visit_counts)
            prof_visits = np.concatenate([
                prof_v_map.get(ls, np.zeros(NUM_MODES, dtype=np.int64))
                for ls in legs
            ])
            undervisited = [a for a in valid_actions if prof_visits[a] < 8]
            if undervisited:
                return int(self.rng.choice(undervisited)), effective_q_vectors
            if self.rng.random() < 0.5:
                return int(self.rng.choice(valid_actions)), effective_q_vectors
            total_v = max(1, int(np.sum(prof_visits[valid_actions])))
            q_valid = masked_q[valid_actions]
            q_span = max(8.0, float(np.max(q_valid) - np.min(q_valid))) if len(q_valid) > 1 else 8.0
            c_ucb = max(6.0, 0.75 * q_span)
            ucb_scores = [
                float(masked_q[a]) + c_ucb * float(math.sqrt(math.log(total_v + 1.0) / (1.0 + prof_visits[a])))
                for a in valid_actions
            ]
            max_u = max(ucb_scores)
            best_u = [valid_actions[i] for i, sc in enumerate(ucb_scores) if sc >= max_u - 1e-12]
            chosen_action = self.rng.choice(best_u)
            return int(chosen_action), effective_q_vectors

        if not training and not is_seen:
            tel = (
                telemetry
                if (telemetry is not None and "t_clear_by_approach" in telemetry)
                else _synthetic_telemetry_from_state(state)
            )
            t_map = tel["t_clear_by_approach"]
            valid_apps = {ACTION_SPACE[a][0] for a in valid_actions}
            pref_app = max(valid_apps, key=lambda app: t_map.get(app, 0.0))
            t_req = t_map.get(pref_app, 0.0)
            target_g = min_green_for_clear_time(t_req)
            pref_candidates = [a for a in valid_actions if ACTION_SPACE[a][0] == pref_app]
            if pref_candidates:
                best_a = min(pref_candidates, key=lambda a: abs(ACTION_SPACE[a][2] - target_g))
                return int(best_a), effective_q_vectors

        chosen_action = self._argmax_with_rng_ties(
            masked_q,
            valid_actions=valid_actions,
            deterministic_ties=(not training),
        )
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
        done: bool = False,
    ) -> Dict[str, float]:
        """
        Normalized linear semi-gradient Expected-SARSA / Q update over Q_self and Q_pair
        across all M=4 profile heads with exact terminal `done` gating.
        """
        legs, pairs = self._leg_and_pair_states_from_inputs(state, telemetry)
        next_legs, next_pairs = self._leg_and_pair_states_from_inputs(next_state, next_telemetry)

        leg_idx = int(executed_action) // NUM_MODES
        mode_idx = int(executed_action) % NUM_MODES
        curr_ls = self._ensure_leg_state(legs[leg_idx])
        curr_ps_list = [self._ensure_pair_state(ps) for ps in pairs[leg_idx]]

        self.visit_counts[curr_ls][mode_idx] += 1
        for ps in curr_ps_list:
            self.pair_visit_counts[ps][mode_idx] += 1

        effective_gamma = 0.0 if done else (self.gamma ** (max(float(elapsed_dt), 1.0) / 5.0))
        td_norms: Dict[str, float] = {}
        next_mask_arr = np.asarray(next_mask, dtype=np.float64)
        valid_next = [a for a in range(NUM_ACTIONS) if np.isfinite(next_mask_arr[a])]
        if not valid_next:
            valid_next = list(range(NUM_ACTIONS))
        eps_target = min(0.05, self.epsilon)

        for prof_name, w_m in CANONICAL_PROFILES.items():
            self._prof_visit_counts[prof_name][curr_ls][mode_idx] += 1
            n_visits_prof = int(self._prof_visit_counts[prof_name][curr_ls][mode_idx])
            alpha_eff = max(self.alpha_min, self.alpha / (1.0 + 0.025 * (max(0, n_visits_prof - 1) ** 0.75)))

            q_self_vec = self.q_bank[prof_name][curr_ls][mode_idx]
            q_pair_sum = np.zeros(3, dtype=np.float64)
            for ps in curr_ps_list:
                q_pair_sum += self.pair_bank[prof_name][ps][mode_idx]
            q_curr = q_self_vec + (q_pair_sum / 3.0)

            if done:
                td_target = reward_vec
            else:
                q_next_mat = self._assemble_q_matrix(prof_name, next_legs, next_pairs)
                next_scalar = (q_next_mat @ w_m) + next_mask_arr
                best_next_act = self._argmax_with_rng_ties(next_scalar, valid_actions=valid_next)
                mean_valid_q = np.mean(q_next_mat[valid_next], axis=0)
                q_next_expected = (1.0 - eps_target) * q_next_mat[best_next_act] + eps_target * mean_valid_q
                td_target = reward_vec + effective_gamma * q_next_expected

            td_error_vec = td_target - q_curr
            # Normalized LMS step for Q = Q_self + (1/3)*sum_{j=1..3} Q_pair:
            # 0.75*alpha on Q_self + 0.25*alpha on each Q_pair => net step alpha * td_error_vec
            self.q_bank[prof_name][curr_ls][mode_idx] = q_self_vec + (0.75 * alpha_eff) * td_error_vec
            for ps in curr_ps_list:
                self.pair_bank[prof_name][ps][mode_idx] += (0.25 * alpha_eff) * td_error_vec
            td_norms[prof_name] = float(np.linalg.norm(td_error_vec))

        return td_norms

    def get_state_q_bank(
        self,
        state: StateTuple,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, np.ndarray]:
        """Read-only retrieval of all 4 profile (12, 3) effective Q-matrices."""
        legs, pairs = self._leg_and_pair_states_from_inputs(state, telemetry)
        return {
            prof: self._assemble_q_matrix(prof, legs, pairs)
            for prof in CANONICAL_PROFILES
        }

    def save(self, filepath: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        if metadata is not None:
            self.training_metadata = dict(metadata)

        states = sorted(
            k for k in self.q_bank["balanced"].keys()
            if np.sum(self.visit_counts.get(k, 0)) > 0
            or any(np.any(self.q_bank[p][k] != 0.0) for p in CANONICAL_PROFILES)
        )
        pair_states = sorted(
            k for k in self.pair_bank["balanced"].keys()
            if np.sum(self.pair_visit_counts.get(k, 0)) > 0
            or any(np.any(self.pair_bank[p][k] != 0.0) for p in CANONICAL_PROFILES)
        )

        states_arr = np.array(states, dtype=np.int64) if states else np.zeros((0, 5), dtype=np.int64)
        visits_arr = (
            np.stack([self.visit_counts.get(s, np.zeros(NUM_MODES, dtype=np.int64)) for s in states], axis=0)
            if states else np.zeros((0, NUM_MODES), dtype=np.int64)
        )
        pairs_arr = np.array(pair_states, dtype=np.int64) if pair_states else np.zeros((0, 5), dtype=np.int64)
        pair_visits_arr = (
            np.stack([self.pair_visit_counts.get(p, np.zeros(NUM_MODES, dtype=np.int64)) for p in pair_states], axis=0)
            if pair_states else np.zeros((0, NUM_MODES), dtype=np.int64)
        )

        arrays: Dict[str, np.ndarray] = {
            "states": states_arr,
            "visits": visits_arr,
            "pair_states": pairs_arr,
            "pair_visits": pair_visits_arr,
        }
        for prof in CANONICAL_PROFILES:
            arrays[f"q_{prof}"] = (
                np.stack([self.q_bank[prof][s] for s in states], axis=0)
                if states else np.zeros((0, NUM_MODES, 3), dtype=np.float64)
            )
            arrays[f"pq_{prof}"] = (
                np.stack([self.pair_bank[prof][p] for p in pair_states], axis=0)
                if pair_states else np.zeros((0, NUM_MODES, 3), dtype=np.float64)
            )

        out_npz = filepath if filepath.endswith(".npz") else os.path.splitext(filepath)[0] + ".npz"
        np.savez_compressed(out_npz, **arrays)

        meta_path = os.path.splitext(out_npz)[0] + "_meta.json"
        meta_payload = {
            "schema_version": SCHEMA_VERSION,
            "architecture": "Seepage-Pairwise-FRAP-EDF",
            "num_states": len(states),
            "num_pair_states": len(pair_states),
            "num_modes": NUM_MODES,
            "num_actions": NUM_ACTIONS,
            "profiles": {k: v.tolist() for k, v in CANONICAL_PROFILES.items()},
            "training_metadata": self.training_metadata,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2)

    def load(self, filepath: str) -> None:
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
                pair_states_arr = data["pair_states"] if "pair_states" in data else np.zeros((0, 5), dtype=np.int64)
                pair_visits_arr = data["pair_visits"].astype(np.int64) if "pair_visits" in data else np.zeros((0, NUM_MODES), dtype=np.int64)

                self.q_bank = {p: {} for p in CANONICAL_PROFILES}
                self.pair_bank = {p: {} for p in CANONICAL_PROFILES}
                self.visit_counts = {}
                self.pair_visit_counts = {}
                for prof in CANONICAL_PROFILES:
                    q_arr = data[f"q_{prof}"].astype(np.float64)
                    pq_arr = data[f"pq_{prof}"].astype(np.float64) if f"pq_{prof}" in data else np.zeros((len(pair_states_arr), NUM_MODES, 3), dtype=np.float64)
                    for idx, row in enumerate(states_arr):
                        st = tuple(int(x) for x in row)
                        self.q_bank[prof][st] = q_arr[idx]
                    for idx, row in enumerate(pair_states_arr):
                        ps = tuple(int(x) for x in row)
                        self.pair_bank[prof][ps] = pq_arr[idx]
                for idx, row in enumerate(states_arr):
                    self.visit_counts[tuple(int(x) for x in row)] = visits_arr[idx]
                for idx, row in enumerate(pair_states_arr):
                    self.pair_visit_counts[tuple(int(x) for x in row)] = pair_visits_arr[idx]
            return

        if os.path.exists(filepath) and filepath.endswith(".pkl"):
            with open(filepath, "rb") as f:
                raw = f.read()
            self.q_bank = _RestrictedUnpickler(io.BytesIO(raw)).load()
            self.pair_bank = {p: {} for p in CANONICAL_PROFILES}
            self.visit_counts = {}
            self.pair_visit_counts = {}
            return

        raise FileNotFoundError(f"Model file not found: {filepath}")

    def export_edge_policy_json(self, filepath: str) -> Dict[str, Any]:
        """
        Exports pure-JSON Pairwise-FRAP Q tables (only visited states; zero mutations)
        alongside safety parameters for EdgeLookupController deployment.
        """
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        visited_legs = sorted(
            k for k in self.q_bank["balanced"].keys()
            if np.sum(self.visit_counts.get(k, 0)) > 0
            or any(np.any(self.q_bank[p][k] != 0.0) for p in CANONICAL_PROFILES)
        )
        visited_pairs = sorted(
            k for k in self.pair_bank["balanced"].keys()
            if np.sum(self.pair_visit_counts.get(k, 0)) > 0
            or any(np.any(self.pair_bank[p][k] != 0.0) for p in CANONICAL_PROFILES)
        )

        # Export raw 3x3 objective vectors per profile so EdgeLookupController computes exact C-GPI without lossy compression
        def _serialize_table(bank: Dict[str, Dict[Any, np.ndarray]], keys: List[Any]) -> Dict[str, Dict[str, List[List[float]]]]:
            out: Dict[str, Dict[str, List[List[float]]]] = {p: {} for p in CANONICAL_PROFILES}
            for k in keys:
                s_k = ",".join(str(x) for x in k)
                for p in CANONICAL_PROFILES:
                    mat = bank[p].get(k)
                    if mat is not None:
                        out[p][s_k] = [[round(float(v), 5) for v in row] for row in mat]
            return out

        payload = {
            "schema_version": SCHEMA_VERSION,
            "architecture": "Seepage-Pairwise-FRAP-EDF",
            "num_states": len(visited_legs),
            "num_pair_states": len(visited_pairs),
            "num_modes": NUM_MODES,
            "num_actions": NUM_ACTIONS,
            "action_space": {str(k): list(v) for k, v in ACTION_SPACE.items()},
            "canonical_profiles": {k: [float(v) for v in w] for k, w in CANONICAL_PROFILES.items()},
            "safety": {
                "w_max": config.STARVATION_WAIT_THRESHOLD,
                "lookahead_margin": config.STARVATION_LOOKAHEAD_MARGIN,
                "yellow_duration": config.YELLOW_DURATION,
                "all_red_duration": config.ALL_RED_DURATION,
                "enable_starvation_mask": config.ENABLE_STARVATION_MASK,
                "duration_options": list(config.GREEN_DURATION_OPTIONS),
                "green_mode_specs": [[int(m[0]), int(m[1]), bool(m[2]), str(m[3])] for m in config.GREEN_MODE_SPECS],
            },
            "self_tables": _serialize_table(self.q_bank, visited_legs),
            "pair_tables": _serialize_table(self.pair_bank, visited_pairs),
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        return payload


class EdgeLookupController:
    """
    Zero-NumPy, pure-Python edge inference controller reading `seepage_edge_policy.json`
    with exact Pairwise-FRAP C-GPI scoring, EDF safety masking, and EDF-respecting watchdog.
    """

    def __init__(self, json_path: str, active_profile: str = "balanced", max_latency_ms: float = 5.0) -> None:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.canonical_profiles: Dict[str, List[float]] = data.get(
            "canonical_profiles",
            {k: list(map(float, w)) for k, w in CANONICAL_PROFILES.items()},
        )
        if active_profile not in self.canonical_profiles:
            raise ValueError(f"Unknown canonical profile: '{active_profile}'")
        self.active_profile = active_profile
        self.active_weights = list(self.canonical_profiles[active_profile])
        self.self_tables: Dict[str, Dict[str, List[List[float]]]] = data.get("self_tables", {})
        self.pair_tables: Dict[str, Dict[str, List[List[float]]]] = data.get("pair_tables", {})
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

    def set_active_profile(self, profile_name: str, custom_weights: Optional[List[float]] = None) -> None:
        if custom_weights is not None:
            if len(custom_weights) != 3 or any(x < 0.0 for x in custom_weights) or sum(custom_weights) <= 0.0:
                raise ValueError("custom_weights must be a non-negative 3-element sequence with sum > 0.")
            s = float(sum(custom_weights))
            self.active_weights = [float(x) / s for x in custom_weights]
            self.active_profile = profile_name
        else:
            if profile_name not in self.canonical_profiles:
                raise ValueError(f"Unknown canonical profile: '{profile_name}'")
            self.active_profile = profile_name
            self.active_weights = list(self.canonical_profiles[profile_name])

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
        valid_actions = [a for a in range(NUM_ACTIONS) if math.isfinite(mask_list[a])]
        if not valid_actions:
            valid_actions = list(range(NUM_ACTIONS))

        if telemetry is not None and "leg_states" in telemetry:
            leg_states = tuple(telemetry["leg_states"][a] for a in APPROACH_ORDER)
        else:
            leg_states = encode_all_leg_states(
                curr_phase=curr_phase,
                t_clear_by_approach=tel["t_clear_by_approach"],
                wait_by_approach=tel["wait_by_approach"],
                approach_counts=tel["approach_counts"],
                params=self.params,
            )

        if telemetry is not None and "pair_states" in telemetry:
            pair_states = tuple(telemetry["pair_states"][a] for a in APPROACH_ORDER)
        else:
            pair_states = tuple(
                encode_pair_states_for_leg(
                    i,
                    curr_phase=curr_phase,
                    t_clear_by_approach=tel["t_clear_by_approach"],
                    wait_by_approach=tel["wait_by_approach"],
                    params=self.params,
                )
                for i in range(4)
            )

        w0, w1, w2 = self.active_weights
        best_action: Optional[int] = None
        best_score = -math.inf

        for a_idx in valid_actions:
            leg_i = a_idx // NUM_MODES
            m_idx = a_idx % NUM_MODES
            s_key = ",".join(str(x) for x in leg_states[leg_i])
            p_keys = [",".join(str(x) for x in ps) for ps in pair_states[leg_i]]

            # Require self leg state to exist; missing optional pairs degrade gracefully to 0
            has_self = any(s_key in self.self_tables.get(p, {}) for p in self.canonical_profiles)
            if not has_self:
                continue

            best_cgpi_a = -math.inf
            for prof in self.canonical_profiles:
                s_mat = self.self_tables.get(prof, {}).get(s_key)
                if s_mat is None:
                    continue
                sv = s_mat[m_idx]
                q0, q1, q2 = float(sv[0]), float(sv[1]), float(sv[2])
                p_prof = self.pair_tables.get(prof, {})
                for pk in p_keys:
                    p_mat = p_prof.get(pk)
                    if p_mat is not None:
                        pv = p_mat[m_idx]
                        q0 += float(pv[0]) / 3.0
                        q1 += float(pv[1]) / 3.0
                        q2 += float(pv[2]) / 3.0
                val = w0 * q0 + w1 * q1 + w2 * q2
                if val > best_cgpi_a:
                    best_cgpi_a = val

            if best_cgpi_a > best_score:
                best_score = best_cgpi_a
                best_action = a_idx

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if best_action is None or elapsed_ms > self.max_latency_ms:
            # Watchdog fallback ALWAYS strictly obeys EDF safety mask_list
            self.watchdog_fallbacks += 1
            best_safe = max(
                valid_actions,
                key=lambda a: (
                    tel["wait_by_approach"].get(ACTION_SPACE[a][0], 0.0),
                    tel["t_clear_by_approach"].get(ACTION_SPACE[a][0], 0.0),
                    -abs(ACTION_SPACE[a][2] - min_green_for_clear_time(tel["t_clear_by_approach"].get(ACTION_SPACE[a][0], 0.0), self.duration_options)),
                ),
            )
            return int(best_safe)
        return int(best_action)
