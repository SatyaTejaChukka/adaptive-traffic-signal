"""
Pillar 1: Physics-Informed Seepage-Aware Heterogeneous Queue Discharge Model (T_clear)
and Action-Aligned Markov State Encoder for `adaptive-traffic-signal`.

Fixes applied:
  - BUG-06: Per-approach clearance computation; axis T_clear(NS) = max(T_clear(N), T_clear(S))
  - BUG-12: Exact monotone search inversion (`find_min_vehicles_to_reach_clear_time`)
  - BUG-14: Removed dead `is_yellow` dimension; replaced with active `hv_regime` indicator
  - BUG-20/21: Single source of truth imported from `config.py`
  - ADV-02: Finer 4-bucket waiting discretization aligned to W_max = 45s lookahead
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Tuple

import config

# State Tuple: (b_T_self, b_T_cw1, b_T_opp, b_T_ccw3, current_phase, hv_regime, b_W_max_opp, argmax_w_rel)
# Canonical key omits current_phase -> 5 * 4 * 4 * 4 * 2 * 3 * 3 = 5,760 rotation-invariant states
StateTuple = Tuple[int, int, int, int, int, int, int, int]

# Per-Approach Leg State Tuple: (is_curr, b_t, b_w, dom, rel_p)
# FRAP-style phase-invariant approach state -> 2 * 5 * 4 * 3 * 3 = 360 leg states
LegStateTuple = Tuple[int, int, int, int, int]
LEG_CLEAR_TIME_CUTOFFS: Tuple[float, float, float, float] = config.LEG_CLEAR_TIME_CUTOFFS
LEG_WAIT_TIME_CUTOFFS: Tuple[float, float, float] = config.LEG_WAIT_TIME_CUTOFFS


@dataclass(frozen=True)
class SeepageParams:
    """Physical and policy parameters for heterogeneous Indian traffic discharge."""

    pcu_weights: Dict[str, float] = field(default_factory=lambda: dict(config.PCU_WEIGHTS))
    prio_weights: Dict[str, float] = field(default_factory=lambda: dict(config.PRIORITY_WEIGHTS))
    s_burst: float = config.S_BURST
    s_sat: float = config.S_SAT
    alpha_max: float = config.ALPHA_MAX
    tau_seep: float = config.TAU_SEEP
    tau_lag_max: float = config.TAU_LAG_MAX
    lambda_hv: float = config.LAMBDA_HV
    beta_block: float = config.BETA_BLOCK
    clear_time_cutoffs: Tuple[float, float, float, float] = config.CLEAR_TIME_CUTOFFS
    wait_time_cutoffs: Tuple[float, float] = config.WAIT_TIME_CUTOFFS
    leg_clear_time_cutoffs: Tuple[float, float, float, float] = config.LEG_CLEAR_TIME_CUTOFFS
    leg_wait_time_cutoffs: Tuple[float, float, float] = config.LEG_WAIT_TIME_CUTOFFS
    yellow_duration: float = float(config.YELLOW_DURATION)
    all_red_duration: float = float(config.ALL_RED_DURATION)
    w_max: float = config.STARVATION_WAIT_THRESHOLD
    lookahead_margin: float = config.STARVATION_LOOKAHEAD_MARGIN
    switch_overhead: float = config.REWARD_SWITCH_OVERHEAD
    commuter_scale: float = config.REWARD_COMMUTER_SCALE
    queue_pcu_penalty: float = config.REWARD_QUEUE_PCU_PENALTY
    mean_wait_penalty: float = config.REWARD_MEAN_WAIT_PENALTY
    max_wait_penalty: float = config.REWARD_MAX_WAIT_PENALTY
    freight_discharge_scale: float = config.REWARD_FREIGHT_DISCHARGE_SCALE
    freight_wait_penalty: float = config.REWARD_FREIGHT_WAIT_PENALTY
    fairness_baseline: float = config.REWARD_FAIRNESS_BASELINE
    stochastic_jitter: float = config.DEFAULT_STOCHASTIC_JITTER


def compute_seepage_clear_time(
    vehicle_counts: Dict[str, int],
    red_elapsed_sec: float,
    params: SeepageParams = SeepageParams(),
) -> Tuple[float, Dict[str, float]]:
    """
    Computes the three-stage physical clearance time T_clear(d) in seconds for a single approach:
      Stage 1: Front-seeped two-wheeler high-density burst clearing (t_burst)
      Stage 2: Heavy-vehicle startup inertia lag (t_lag)
      Stage 3: Non-seeped 2Ws + main platoon saturation flow (t_platoon)

    Strictly conserves all two-wheelers across all alpha_seep in [0, 1].
    """
    n_bike = max(0, int(vehicle_counts.get("bike", 0)))
    n_rick = max(0, int(vehicle_counts.get("rickshaw", 0)))
    n_car = max(0, int(vehicle_counts.get("car", 0)))
    n_bus = max(0, int(vehicle_counts.get("bus", 0)))
    n_truck = max(0, int(vehicle_counts.get("truck", 0)))

    n_hv = n_bus + n_truck
    n_total = n_bike + n_rick + n_car + n_hv
    if n_total == 0:
        return 0.0, {
            "alpha_seep": 0.0,
            "rho_hv": 0.0,
            "n_seep_front": 0.0,
            "seeped_bikes": 0.0,
            "seeped_ricks": 0.0,
            "t_burst": 0.0,
            "t_lag": 0.0,
            "t_platoon": 0.0,
            "platoon_pcu": 0.0,
        }

    # Heavy vehicles block lateral pore spaces between lanes during red phase
    rho_hv = min(1.0, (n_hv / float(n_total)) * params.beta_block)
    red_factor = 1.0 - math.exp(-max(0.0, float(red_elapsed_sec)) / params.tau_seep)
    alpha_seep = params.alpha_max * red_factor * (1.0 - rho_hv)

    # Rickshaws have half the lateral filtering permeability of motorcycles
    seeped_bikes = alpha_seep * n_bike
    seeped_ricks = 0.5 * alpha_seep * n_rick
    n_seep_front = seeped_bikes + seeped_ricks

    # Stage 1: High-density front-burst clearance time
    t_burst = n_seep_front / params.s_burst

    # Stage 2: Bounded non-linear heavy-vehicle startup lag
    t_lag = params.tau_lag_max * (1.0 - math.exp(-params.lambda_hv * n_hv))

    # Stage 3: Remaining non-seeped 2Ws + cars + buses + trucks at saturation flow
    rem_bikes = (1.0 - alpha_seep) * n_bike
    rem_ricks = (1.0 - 0.5 * alpha_seep) * n_rick
    platoon_pcu = (
        rem_bikes * params.pcu_weights["bike"]
        + rem_ricks * params.pcu_weights["rickshaw"]
        + n_car * params.pcu_weights["car"]
        + n_bus * params.pcu_weights["bus"]
        + n_truck * params.pcu_weights["truck"]
    )
    t_platoon = platoon_pcu / params.s_sat

    t_clear = float(t_burst + t_lag + t_platoon)
    breakdown = {
        "alpha_seep": round(alpha_seep, 4),
        "rho_hv": round(rho_hv, 4),
        "n_seep_front": round(n_seep_front, 3),
        "seeped_bikes": round(seeped_bikes, 3),
        "seeped_ricks": round(seeped_ricks, 3),
        "t_burst": round(t_burst, 3),
        "t_lag": round(t_lag, 3),
        "t_platoon": round(t_platoon, 3),
        "platoon_pcu": round(platoon_pcu, 3),
    }
    return t_clear, breakdown


def discretize_clear_time(
    t_clear_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """
    Maps continuous clearance time T_clear(d) into discrete bucket {0, 1, 2, 3, 4}
    aligned with CLEAR_TIME_CUTOFFS = (0.0, 3.5, 7.5, 12.5).
    """
    c0, c1, c2, c3 = params.clear_time_cutoffs
    if t_clear_sec <= c0:
        return 0
    elif t_clear_sec <= c1:
        return 1
    elif t_clear_sec <= c2:
        return 2
    elif t_clear_sec <= c3:
        return 3
    return 4


def discretize_opp_clear_time(t_clear_sec: float) -> int:
    """
    Maps opposing-approach clearance time into 4 action-aligned buckets {0, 1, 2, 3}:
      0: empty (<= 0s)
      1: 5s green suffices (<= 5.0s)
      2: 10s green suffices (<= 10.0s)
      3: 15s green needed (> 10.0s)
    """
    if t_clear_sec <= 0.0:
        return 0
    if t_clear_sec <= 5.0:
        return 1
    if t_clear_sec <= 10.0:
        return 2
    return 3


def discretize_wait_time(
    max_wait_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """Maps maximum directional waiting time into discrete bucket {0, 1, 2}."""
    w0, w1 = params.wait_time_cutoffs
    if max_wait_sec <= w0:
        return 0
    elif max_wait_sec <= w1:
        return 1
    return 2


def discretize_leg_clear_time(
    t_clear_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """Maps continuous per-leg clearance time into 5 buckets {0, 1, 2, 3, 4}."""
    for idx, cutoff in enumerate(params.leg_clear_time_cutoffs):
        if t_clear_sec <= cutoff:
            return idx
    return len(params.leg_clear_time_cutoffs)


def discretize_leg_wait_time(
    max_wait_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """Maps per-leg maximum wait time into 4 buckets {0, 1, 2, 3}."""
    for idx, cutoff in enumerate(params.leg_wait_time_cutoffs):
        if max_wait_sec <= cutoff:
            return idx
    return len(params.leg_wait_time_cutoffs)


def encode_leg_state(
    app_idx: int,
    curr_phase: int,
    t_clear_by_approach: Dict[str, float],
    wait_by_approach: Dict[str, float],
    approach_counts: Dict[str, Dict[str, int]],
    params: SeepageParams = SeepageParams(),
) -> LegStateTuple:
    """
    Constructs FRAP-style phase-invariant single-leg state tuple:
      (is_curr, b_t, b_w, dom, rel_p) in 2 * 5 * 4 * 3 * 3 = 360 states.
    """
    approaches = config.APPROACH_ORDER
    idx_mod = int(app_idx) % 4
    app = approaches[idx_mod]
    is_curr = 1 if idx_mod == (int(curr_phase) % 4) else 0
    b_t = discretize_leg_clear_time(float(t_clear_by_approach.get(app, 0.0)), params)
    b_w = discretize_leg_wait_time(float(wait_by_approach.get(app, 0.0)), params)

    cnt = approach_counts.get(app, {})
    n_tot = sum(cnt.values())
    n_hv = int(cnt.get("bus", 0) + cnt.get("truck", 0))
    n_2w = int(cnt.get("bike", 0))
    if n_hv >= 1 and (n_hv / max(1, n_tot) >= 0.25 or n_hv >= 2):
        dom = 2
    elif n_2w / max(1, n_tot) >= 0.45:
        dom = 1
    else:
        dom = 0

    pcu_by_app = {
        a: sum(float(approach_counts.get(a, {}).get(k, 0)) * w for k, w in params.pcu_weights.items())
        for a in approaches
    }
    max_pcu = max(pcu_by_app.values()) if pcu_by_app else 0.0
    my_pcu = pcu_by_app.get(app, 0.0)
    if my_pcu <= 0.0 or max_pcu <= 0.0:
        rel_p = 0
    elif my_pcu >= max_pcu - 1e-6:
        rel_p = 2
    elif my_pcu >= 0.5 * max_pcu:
        rel_p = 1
    else:
        rel_p = 0

    return (is_curr, b_t, b_w, dom, rel_p)


def encode_all_leg_states(
    curr_phase: int,
    t_clear_by_approach: Dict[str, float],
    wait_by_approach: Dict[str, float],
    approach_counts: Dict[str, Dict[str, int]],
    params: SeepageParams = SeepageParams(),
) -> Tuple[LegStateTuple, LegStateTuple, LegStateTuple, LegStateTuple]:
    """Encodes phase-invariant leg states for (North, East, South, West)."""
    return tuple(
        encode_leg_state(i, curr_phase, t_clear_by_approach, wait_by_approach, approach_counts, params)
        for i in range(4)
    )  # type: ignore[return-value]


def aggregate_class_counts(vehicles: List[Any]) -> Dict[str, int]:
    """Counts waiting vehicles by class from a list of Vehicle objects or dicts."""
    counts = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}
    for v in vehicles:
        v_cls = v.get("vehicle_class") if isinstance(v, dict) else getattr(v, "vehicle_class", "car")
        if v_cls in counts:
            counts[v_cls] += 1
    return counts


def extract_max_wait(vehicles: List[Any]) -> float:
    """Extracts maximum waiting time (in seconds) from a list of Vehicle objects or dicts."""
    if not vehicles:
        return 0.0
    return float(
        max(
            (v.get("wait_time", 0.0) if isinstance(v, dict) else getattr(v, "wait_time", 0.0))
            for v in vehicles
        )
    )


def aggregate_turn_counts(vehicles: List[Any]) -> Dict[str, int]:
    """Counts waiting vehicles by turning intent ('left', 'straight', 'right')."""
    counts = {"left": 0, "straight": 0, "right": 0}
    for v in vehicles:
        t = v.get("turn") if isinstance(v, dict) else getattr(v, "turn", "straight")
        if t in counts:
            counts[t] += 1
    return counts


def build_seepage_rl_state(
    queues: Dict[str, List[Any]],
    red_elapsed: Dict[str, float],
    current_phase: int,
    is_yellow: int = 0,  # Kept optional for backward caller compatibility; not stored in state
    params: SeepageParams = SeepageParams(),
) -> Tuple[StateTuple, Dict[str, Any]]:
    """
    Constructs the rotation-invariant 8-tuple Markov state for 4-phase single-approach control:
      s_t = (b_T_self, b_T_cw1, b_T_opp, b_T_ccw3, current_phase, hv_regime, b_W_max_opp, argmax_w_rel)
    while returning per-approach T_clear, wait times, vehicle counts, and turn breakdowns.
    """
    del is_yellow
    curr = int(current_phase) % 4
    approaches = config.APPROACH_ORDER

    counts_by_app: Dict[str, Dict[str, int]] = {}
    turn_counts_by_app: Dict[str, Dict[str, int]] = {}
    t_clear_by_app: Dict[str, float] = {}
    info_by_app: Dict[str, Dict[str, float]] = {}
    wait_by_app: Dict[str, float] = {}

    for app in approaches:
        q_app = queues.get(app, [])
        c_app = aggregate_class_counts(q_app)
        counts_by_app[app] = c_app
        turn_counts_by_app[app] = aggregate_turn_counts(q_app)
        t_c, info_c = compute_seepage_clear_time(c_app, float(red_elapsed.get(app, 0.0)), params)
        t_clear_by_app[app] = t_c
        info_by_app[app] = info_c
        wait_by_app[app] = extract_max_wait(q_app)

    self_app = approaches[curr]
    cw1_app = approaches[(curr + 1) % 4]
    opp_app = approaches[(curr + 2) % 4]
    ccw3_app = approaches[(curr + 3) % 4]

    b_t_self = discretize_clear_time(t_clear_by_app[self_app], params)
    b_t_cw1 = discretize_opp_clear_time(t_clear_by_app[cw1_app])
    b_t_opp = discretize_opp_clear_time(t_clear_by_app[opp_app])
    b_t_ccw3 = discretize_opp_clear_time(t_clear_by_app[ccw3_app])

    total_veh = sum(sum(c.values()) for c in counts_by_app.values())
    total_hv = sum(c["bus"] + c["truck"] for c in counts_by_app.values())
    hv_regime = 1 if (total_veh > 0 and (total_hv / float(total_veh)) >= 0.25) else 0

    opp_waits = [(1, wait_by_app[cw1_app]), (2, wait_by_app[opp_app]), (3, wait_by_app[ccw3_app])]
    argmax_w_rel, max_opp_wait = max(opp_waits, key=lambda x: (x[1], -x[0]))
    b_w_max_opp = discretize_wait_time(max_opp_wait, params)

    state: StateTuple = (
        b_t_self,
        b_t_cw1,
        b_t_opp,
        b_t_ccw3,
        curr,
        hv_regime,
        b_w_max_opp,
        argmax_w_rel,
    )
    leg_states = encode_all_leg_states(
        curr, t_clear_by_app, wait_by_app, counts_by_app, params
    )
    telemetry: Dict[str, Any] = {
        "active_approach": self_app,
        "t_clear_by_approach": t_clear_by_app,
        "wait_by_approach": wait_by_app,
        "approach_counts": counts_by_app,
        "approach_breakdowns": info_by_app,
        "turn_counts_by_approach": turn_counts_by_app,
        "hv_regime": hv_regime,
        "max_wait_opp": max_opp_wait,
        "leg_states": {approaches[i]: leg_states[i] for i in range(4)},
        "starved_approach": max(
            approaches,
            key=lambda a: (wait_by_app[a], sum(counts_by_app[a].values())),
        ),
    }
    return state, telemetry


def find_min_vehicles_to_reach_clear_time(
    current_counts: Dict[str, int],
    red_elapsed_sec: float,
    target_t_clear: float,
    vehicle_class: str = "truck",
    params: SeepageParams = SeepageParams(),
    max_add: int = 200,
) -> int:
    """
    Exact monotone search over `compute_seepage_clear_time` to find the minimum
    non-negative integer number of additional `vehicle_class` vehicles needed so
    that T_clear > target_t_clear (BUG-12 exact tipping-point fix).
    """
    t0, _ = compute_seepage_clear_time(current_counts, red_elapsed_sec, params)
    if t0 > target_t_clear:
        return 0

    base = dict(current_counts)
    # Exponential bracketing followed by binary search (exact for monotone classes)
    lo, hi = 1, 1
    while hi < max_add:
        probe = dict(base)
        probe[vehicle_class] = probe.get(vehicle_class, 0) + hi
        t_hi, _ = compute_seepage_clear_time(probe, red_elapsed_sec, params)
        if t_hi > target_t_clear:
            break
        lo = hi + 1
        hi = min(max_add, hi * 2)

    # Check if even max_add does not cross (e.g., bikes with very high burst)
    probe_max = dict(base)
    probe_max[vehicle_class] = probe_max.get(vehicle_class, 0) + hi
    t_max, _ = compute_seepage_clear_time(probe_max, red_elapsed_sec, params)
    if t_max <= target_t_clear:
        return hi

    # Binary search in [lo, hi]
    ans = hi
    while lo <= hi:
        mid = (lo + hi) // 2
        probe = dict(base)
        probe[vehicle_class] = probe.get(vehicle_class, 0) + mid
        t_mid, _ = compute_seepage_clear_time(probe, red_elapsed_sec, params)
        if t_mid > target_t_clear:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return int(ans)


def invert_clear_time_to_vehicles(
    current_t_clear: float,
    target_t_clear: float,
    vehicle_class: str = "truck",
    params: SeepageParams = SeepageParams(),
    current_counts: Dict[str, int] = None,
    red_elapsed_sec: float = 0.0,
) -> int:
    """
    Backward-compatible wrapper: uses exact monotone search when `current_counts`
    is provided, or falls back to direct model evaluation from an empty queue delta.
    """
    if current_counts is not None:
        return find_min_vehicles_to_reach_clear_time(
            current_counts=current_counts,
            red_elapsed_sec=red_elapsed_sec,
            target_t_clear=target_t_clear,
            vehicle_class=vehicle_class,
            params=params,
        )
    delta_t = max(0.0, target_t_clear - current_t_clear)
    if delta_t <= 1e-9:
        return 0
    return find_min_vehicles_to_reach_clear_time(
        current_counts={"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0},
        red_elapsed_sec=0.0,
        target_t_clear=delta_t,
        vehicle_class=vehicle_class,
        params=params,
    )
