"""
Pillar 1: Physics-Informed Seepage-Aware Heterogeneous Queue Discharge Model (T_clear),
FRAP-style Per-Leg & Pairwise Competition State Encoder for `adaptive-traffic-signal`.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import config

# Global State Tuple: (b_T_self, b_T_cw1, b_T_opp, b_T_ccw3, current_phase, hv_regime, b_W_max_opp, argmax_w_rel)
StateTuple = Tuple[int, int, int, int, int, int, int, int]

# Per-Approach Leg State Tuple: (is_curr, b_t, b_w, dom, rel_p)
# Phase-invariant approach state -> 2 * 5 * 4 * 3 * 3 = 360 leg states
LegStateTuple = Tuple[int, int, int, int, int]

# Pairwise Competition FRAP Tuple: (is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q)
# Captures phase competition between candidate leg d and competing leg q -> 2 * 5 * 4 * 3 * 4 = 480 pair states
PairStateTuple = Tuple[int, int, int, int, int]

LEG_CLEAR_TIME_CUTOFFS: Tuple[float, float, float, float] = config.LEG_CLEAR_TIME_CUTOFFS
LEG_WAIT_TIME_CUTOFFS: Tuple[float, float, float] = config.LEG_WAIT_TIME_CUTOFFS


@dataclass(frozen=True)
class SeepageParams:
    """Physical and policy parameters for heterogeneous Indian traffic discharge."""

    pcu_weights: Dict[str, float] = field(default_factory=lambda: dict(config.PCU_WEIGHTS))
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
    pair_opp_clear_cutoffs: Tuple[float, float] = config.PAIR_OPP_CLEAR_CUTOFFS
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
    commuter_baseline: float = config.REWARD_COMMUTER_BASELINE
    fairness_baseline: float = config.REWARD_FAIRNESS_BASELINE
    freight_baseline: float = config.REWARD_FREIGHT_BASELINE
    stochastic_jitter: float = config.DEFAULT_STOCHASTIC_JITTER


def _sanitize_cutoffs_index(val: float, cutoffs: Tuple[float, ...]) -> int:
    v = float(val)
    if math.isnan(v):
        return 0
    for idx, cutoff in enumerate(cutoffs):
        if v <= cutoff:
            return idx
    return len(cutoffs)


def compute_seepage_clear_time(
    vehicle_counts: Dict[str, int],
    red_elapsed_sec: float,
    params: SeepageParams = SeepageParams(),
    in_motion: bool = False,
) -> Tuple[float, Dict[str, float]]:
    """
    Computes the three-stage physical clearance time T_clear(d) in seconds for a single approach:
      Stage 1: Front-seeped two-wheeler high-density burst clearing (t_burst)
      Stage 2: Heavy-vehicle startup inertia lag (t_lag = 0 when platoon is already in motion)
      Stage 3: Non-seeped 2Ws/3Ws + main platoon saturation flow (t_platoon)

    Strictly conserves all two-wheelers and three-wheelers across alpha_seep in [0, 1].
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

    tau_seep = max(1e-6, float(params.tau_seep))
    s_burst = max(1e-6, float(params.s_burst))
    s_sat = max(1e-6, float(params.s_sat))

    # Clamp pore blockage & effective seepage fraction strictly in [0, 1] for conservation
    rho_hv = min(1.0, max(0.0, (n_hv / float(n_total)) * float(params.beta_block)))
    red_factor = 0.0 if in_motion else (1.0 - math.exp(-max(0.0, float(red_elapsed_sec)) / tau_seep))
    alpha_seep = min(1.0, max(0.0, float(params.alpha_max) * red_factor * (1.0 - rho_hv)))

    # Rickshaws have half the lateral filtering permeability of motorcycles
    seeped_bikes = alpha_seep * n_bike
    seeped_ricks = 0.5 * alpha_seep * n_rick
    n_seep_front = seeped_bikes + seeped_ricks

    # Stage 1: High-density front-burst clearance time
    t_burst = n_seep_front / s_burst

    # Stage 2: Bounded heavy-vehicle startup lag (skipped if platoon already moving on same green)
    t_lag = 0.0 if in_motion else (float(params.tau_lag_max) * (1.0 - math.exp(-float(params.lambda_hv) * n_hv)))

    # Stage 3: Remaining non-seeped 2Ws/3Ws + cars + buses + trucks at saturation flow
    rem_bikes = max(0.0, (1.0 - alpha_seep) * n_bike)
    rem_ricks = max(0.0, (1.0 - 0.5 * alpha_seep) * n_rick)
    w_pcu = params.pcu_weights
    platoon_pcu = (
        rem_bikes * w_pcu.get("bike", 0.4)
        + rem_ricks * w_pcu.get("rickshaw", 0.8)
        + n_car * w_pcu.get("car", 1.0)
        + n_bus * w_pcu.get("bus", 2.2)
        + n_truck * w_pcu.get("truck", 2.5)
    )
    t_platoon = platoon_pcu / s_sat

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
    """Maps continuous clearance time into {0, 1, 2, 3, 4} aligned with clear_time_cutoffs."""
    return _sanitize_cutoffs_index(t_clear_sec, params.clear_time_cutoffs)


def discretize_opp_clear_time(
    t_clear_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """
    Maps competing-approach clearance time into action-aligned 4 buckets {0, 1, 2, 3}:
      0: empty (<= 0.0), 1: Quick (<= 6.0), 2: Standard (<= 11.0), 3: Flush (> 11.0).
    """
    cut = (0.0, float(config.GREEN_DURATION_OPTIONS[0]), float(config.GREEN_DURATION_OPTIONS[1]))
    del params
    return _sanitize_cutoffs_index(t_clear_sec, cut)


def discretize_wait_time(
    max_wait_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """Maps maximum directional waiting time into discrete bucket {0, 1, 2}."""
    return _sanitize_cutoffs_index(max_wait_sec, params.wait_time_cutoffs)


def discretize_leg_clear_time(
    t_clear_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """Maps continuous per-leg clearance time into 5 buckets {0, 1, 2, 3, 4}."""
    return _sanitize_cutoffs_index(t_clear_sec, params.leg_clear_time_cutoffs)


def discretize_leg_wait_time(
    max_wait_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """Maps per-leg maximum wait time into 4 buckets {0, 1, 2, 3}."""
    return _sanitize_cutoffs_index(max_wait_sec, params.leg_wait_time_cutoffs)


def discretize_pair_opp_clear_time(
    t_clear_sec: float,
    params: SeepageParams = SeepageParams(),
) -> int:
    """Maps competing leg clearance time into 3 pairwise buckets {0: empty, 1: <=6s, 2: >6s}."""
    return _sanitize_cutoffs_index(t_clear_sec, params.pair_opp_clear_cutoffs)


def _compute_approach_pcu(cnt: Dict[str, int], w_pcu: Dict[str, float]) -> float:
    return (
        cnt.get("bike", 0) * w_pcu["bike"]
        + cnt.get("rickshaw", 0) * w_pcu["rickshaw"]
        + cnt.get("car", 0) * w_pcu["car"]
        + cnt.get("bus", 0) * w_pcu["bus"]
        + cnt.get("truck", 0) * w_pcu["truck"]
    )


def encode_leg_state(
    app_idx: int,
    curr_phase: int,
    t_clear_by_approach: Dict[str, float],
    wait_by_approach: Dict[str, float],
    approach_counts: Dict[str, Dict[str, int]],
    params: SeepageParams = SeepageParams(),
    pcu_totals: Optional[Tuple[float, float, float, float]] = None,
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
    n_bike = cnt.get("bike", 0)
    n_rick = cnt.get("rickshaw", 0)
    n_car = cnt.get("car", 0)
    n_bus = cnt.get("bus", 0)
    n_truck = cnt.get("truck", 0)
    n_tot = n_bike + n_rick + n_car + n_bus + n_truck
    n_hv = int(n_bus + n_truck)
    # Include both bikes and rickshaws as laterally seeping commuter two/three-wheelers
    n_2w = int(n_bike + n_rick)
    if n_hv >= 1 and (n_hv / max(1, n_tot) >= 0.25 or n_hv >= 2):
        dom = 2
    elif n_2w / max(1, n_tot) >= 0.45:
        dom = 1
    else:
        dom = 0

    if pcu_totals is None:
        w_pcu = params.pcu_weights
        pcu_totals = tuple(_compute_approach_pcu(approach_counts.get(a, {}), w_pcu) for a in approaches)  # type: ignore[assignment]
    max_pcu = max(pcu_totals) if pcu_totals else 0.0
    my_pcu = pcu_totals[idx_mod]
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
    w_pcu = params.pcu_weights
    approaches = config.APPROACH_ORDER
    pcu_totals = (
        _compute_approach_pcu(approach_counts.get(approaches[0], {}), w_pcu),
        _compute_approach_pcu(approach_counts.get(approaches[1], {}), w_pcu),
        _compute_approach_pcu(approach_counts.get(approaches[2], {}), w_pcu),
        _compute_approach_pcu(approach_counts.get(approaches[3], {}), w_pcu),
    )
    return tuple(
        encode_leg_state(i, curr_phase, t_clear_by_approach, wait_by_approach, approach_counts, params, pcu_totals=pcu_totals)
        for i in range(4)
    )  # type: ignore[return-value]


def encode_pair_states_for_leg(
    app_idx: int,
    curr_phase: int,
    t_clear_by_approach: Dict[str, float],
    wait_by_approach: Dict[str, float],
    params: SeepageParams = SeepageParams(),
) -> Tuple[PairStateTuple, PairStateTuple, PairStateTuple]:
    """
    Encodes the 3 ordered competition pairs (candidate leg `app_idx` vs each competing leg q != app_idx):
      PairStateTuple = (is_curr_d, b_t_d, b_w_d, opp_b_t_q, opp_b_w_q).
    """
    approaches = config.APPROACH_ORDER
    d_mod = int(app_idx) % 4
    d_app = approaches[d_mod]
    is_curr_d = 1 if d_mod == (int(curr_phase) % 4) else 0
    b_t_d = discretize_leg_clear_time(float(t_clear_by_approach.get(d_app, 0.0)), params)
    b_w_d = discretize_leg_wait_time(float(wait_by_approach.get(d_app, 0.0)), params)

    pairs: List[PairStateTuple] = []
    for offset in (1, 2, 3):
        q_app = approaches[(d_mod + offset) % 4]
        opp_b_t = discretize_pair_opp_clear_time(float(t_clear_by_approach.get(q_app, 0.0)), params)
        opp_b_w = discretize_leg_wait_time(float(wait_by_approach.get(q_app, 0.0)), params)
        pairs.append((is_curr_d, b_t_d, b_w_d, opp_b_t, opp_b_w))
    return (pairs[0], pairs[1], pairs[2])


def aggregate_class_counts(vehicles: List[Any]) -> Dict[str, int]:
    """Counts waiting vehicles by class from a list of Vehicle objects or dicts."""
    counts = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}
    for v in vehicles:
        v_cls = v.get("vehicle_class", "car") if isinstance(v, dict) else getattr(v, "vehicle_class", "car")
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


def build_seepage_rl_state(
    queues: Dict[str, List[Any]],
    red_elapsed: Dict[str, float],
    current_phase: int,
    params: SeepageParams = SeepageParams(),
    active_platoon_in_motion: bool = False,
) -> Tuple[StateTuple, Dict[str, Any]]:
    """
    Computes per-approach physical clearance T_clear(d), wait times, global StateTuple,
    and per-leg FRAP + Pairwise Competition representations from simulation queues.
    """
    approaches = config.APPROACH_ORDER
    curr = int(current_phase) % 4
    curr_app = approaches[curr]

    counts_by_app: Dict[str, Dict[str, int]] = {}
    info_by_app: Dict[str, Dict[str, float]] = {}
    t_clear_by_app: Dict[str, float] = {}
    wait_by_app: Dict[str, float] = {}

    for app in approaches:
        q_app = queues.get(app, [])
        c_app = aggregate_class_counts(q_app)
        in_motion = bool(active_platoon_in_motion and app == curr_app)
        t_c, info_c = compute_seepage_clear_time(
            c_app,
            float(red_elapsed.get(app, 0.0)),
            params,
            in_motion=in_motion,
        )
        counts_by_app[app] = c_app
        info_by_app[app] = info_c
        t_clear_by_app[app] = t_c
        wait_by_app[app] = extract_max_wait(q_app)

    self_app = approaches[curr]
    cw1_app = approaches[(curr + 1) % 4]
    opp_app = approaches[(curr + 2) % 4]
    ccw3_app = approaches[(curr + 3) % 4]

    b_t_self = discretize_clear_time(t_clear_by_app[self_app], params)
    b_t_cw1 = discretize_opp_clear_time(t_clear_by_app[cw1_app], params)
    b_t_opp = discretize_opp_clear_time(t_clear_by_app[opp_app], params)
    b_t_ccw3 = discretize_opp_clear_time(t_clear_by_app[ccw3_app], params)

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
    leg_states = encode_all_leg_states(curr, t_clear_by_app, wait_by_approach=wait_by_app, approach_counts=counts_by_app, params=params)
    pair_states = {
        approaches[i]: encode_pair_states_for_leg(i, curr, t_clear_by_app, wait_by_app, params)
        for i in range(4)
    }
    telemetry: Dict[str, Any] = {
        "t_clear_by_approach": t_clear_by_app,
        "wait_by_approach": wait_by_app,
        "approach_counts": counts_by_app,
        "approach_breakdowns": info_by_app,
        "leg_states": {approaches[i]: leg_states[i] for i in range(4)},
        "pair_states": pair_states,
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
    Exact search over `compute_seepage_clear_time` to find the minimum non-negative
    integer number of additional `vehicle_class` vehicles needed so T_clear > target_t_clear.
    Raises ValueError on invalid class or returns -1 if unreachable within `max_add`.
    """
    if vehicle_class not in params.pcu_weights:
        raise ValueError(f"Unknown vehicle_class '{vehicle_class}'")
    if max_add <= 0:
        return -1

    t0, _ = compute_seepage_clear_time(current_counts, red_elapsed_sec, params)
    if t0 > target_t_clear:
        return 0

    base = dict(current_counts)
    # Check whether default monotone binary search is safe (always true for car/bus/truck;
    # for bikes/rickshaws, pore-dilution in HV queues can be slightly non-monotone at low counts, so scan cleanly).
    if vehicle_class in ("bike", "rickshaw"):
        for add in range(1, max_add + 1):
            probe = dict(base)
            probe[vehicle_class] = probe.get(vehicle_class, 0) + add
            t_p, _ = compute_seepage_clear_time(probe, red_elapsed_sec, params)
            if t_p > target_t_clear:
                return add
        return -1

    lo, hi = 1, 1
    while hi < max_add:
        probe = dict(base)
        probe[vehicle_class] = probe.get(vehicle_class, 0) + hi
        t_hi, _ = compute_seepage_clear_time(probe, red_elapsed_sec, params)
        if t_hi > target_t_clear:
            break
        lo = hi + 1
        hi = min(max_add, hi * 2)

    probe_max = dict(base)
    probe_max[vehicle_class] = probe_max.get(vehicle_class, 0) + hi
    t_max, _ = compute_seepage_clear_time(probe_max, red_elapsed_sec, params)
    if t_max <= target_t_clear:
        return -1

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
