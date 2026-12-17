"""Three-stage seepage, startup-lag, and FIFO platoon discharge dynamics (Phase C1)."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Tuple

from rl_state import SeepageParams, compute_seepage_clear_time
from seepagerl.environment.metrics import QueuedVehicle

DischargeStateMap = Dict[str, Dict[str, float]]


def init_green_discharge_state(
    queues: Mapping[str, List[QueuedVehicle]],
    active_apps: Tuple[str, ...],
    red_before_green: float,
    t_start_int: int,
    params: SeepageParams,
    jitter_schedule: Mapping[int, Tuple[float, float, float]],
    existing_state: DischargeStateMap,
    continuation: bool = False,
) -> DischargeStateMap:
    """Initialize or continue per-approach seepage + platoon discharge state."""
    if continuation and all(app in existing_state for app in active_apps):
        for app in list(existing_state.keys()):
            if app not in active_apps:
                del existing_state[app]
        return existing_state

    new_state: DischargeStateMap = {}
    burst_mult, sat_mult, lag_mult = jitter_schedule.get(t_start_int, (1.0, 1.0, 1.0))

    for app in active_apps:
        queue = queues[app]
        counts = {k: 0 for k in params.pcu_weights}
        for v in queue:
            if v.vehicle_class in counts:
                counts[v.vehicle_class] += 1
        _, bd = compute_seepage_clear_time(counts, red_before_green, params)
        new_state[app] = {
            "seep_bikes_rem": float(int(round(bd["seeped_bikes"]))),
            "seep_ricks_rem": float(int(round(bd["seeped_ricks"]))),
            "burst_credit": 0.0,
            "lag_remaining": float(bd["t_lag"]) * lag_mult,
            "platoon_pcu_credit": 0.0,
            "s_burst_eff": float(params.s_burst) * burst_mult,
            "s_sat_eff": float(params.s_sat) * sat_mult,
        }
    return new_state


def discharge_one_second(
    queues: Dict[str, List[QueuedVehicle]],
    phase_discharge_state: DischargeStateMap,
    active_apps: Tuple[str, ...],
    params: SeepageParams,
    t_now: float,
    warmup_sec: float,
    discharged_step_counts: Dict[str, int],
    on_eval_exit: Callable[[QueuedVehicle, float], None],
    on_green_approach_tick: Callable[[bool], None],
) -> Tuple[int, float]:
    """Execute one second of sequential 3-stage discharge with zero intra-tick double counting.

    Returns ``(total_crossed_now, wasted_green_delta)``.
    """
    in_eval = t_now >= warmup_sec
    eval_cohort_only = warmup_sec > 0.0
    total_crossed_now = 0
    wasted_delta = 0.0

    for app in active_apps:
        st = phase_discharge_state[app]
        s_burst_eff = max(1e-6, float(st.get("s_burst_eff", params.s_burst)))
        s_sat_eff = max(1e-6, float(st.get("s_sat_eff", params.s_sat)))
        queue = queues[app]
        on_green_approach_tick(in_eval)

        crossed_this_app = 0
        rem_sec = 1.0

        # Stage 1: Front-seeped two/three-wheeler burst discharge
        seep_pool = int(st["seep_bikes_rem"] + st["seep_ricks_rem"])
        if seep_pool > 0 and queue:
            prev_credit = st["burst_credit"]
            st["burst_credit"] = prev_credit + s_burst_eff * rem_sec
            possible_burst = min(seep_pool, int(math.floor(st["burst_credit"] + 1e-9)))
            burst_done = 0
            if possible_burst > 0:
                new_q: List[QueuedVehicle] = []
                for v in queue:
                    if burst_done < possible_burst:
                        if v.vehicle_class == "bike" and st["seep_bikes_rem"] > 0:
                            st["seep_bikes_rem"] -= 1.0
                            burst_done += 1
                            crossed_this_app += 1
                            discharged_step_counts["bike"] += 1
                            if in_eval and ((not eval_cohort_only) or v.from_eval_cohort):
                                on_eval_exit(v, t_now + 1.0)
                            continue
                        if v.vehicle_class == "rickshaw" and st["seep_ricks_rem"] > 0:
                            st["seep_ricks_rem"] -= 1.0
                            burst_done += 1
                            crossed_this_app += 1
                            discharged_step_counts["rickshaw"] += 1
                            if in_eval and ((not eval_cohort_only) or v.from_eval_cohort):
                                on_eval_exit(v, t_now + 1.0)
                            continue
                    new_q.append(v)
                queues[app] = new_q
                queue = new_q
                st["burst_credit"] = max(0.0, st["burst_credit"] - burst_done)

            seep_left = int(st["seep_bikes_rem"] + st["seep_ricks_rem"])
            if seep_left > 0 or not queue:
                rem_sec = 0.0
            else:
                needed_units = max(0.0, float(burst_done) - prev_credit)
                used_sec = min(1.0, needed_units / s_burst_eff)
                rem_sec = max(0.0, 1.0 - used_sec)
                st["burst_credit"] = 0.0
        else:
            st["burst_credit"] = 0.0

        # Stage 2: Heavy-vehicle startup inertia lag
        if rem_sec > 0.0 and st["lag_remaining"] > 0.0:
            lag_used = min(rem_sec, st["lag_remaining"])
            st["lag_remaining"] -= lag_used
            rem_sec -= lag_used

        # Stage 3: Strict-FIFO main platoon saturation flow
        if rem_sec > 0.0:
            if queue:
                st["platoon_pcu_credit"] += rem_sec * s_sat_eff
                while queue:
                    head = queue[0]
                    pcu = params.pcu_weights.get(head.vehicle_class, 1.0)
                    if st["platoon_pcu_credit"] + 1e-9 >= pcu:
                        st["platoon_pcu_credit"] -= pcu
                        popped = queue.pop(0)
                        crossed_this_app += 1
                        discharged_step_counts[popped.vehicle_class] += 1
                        if in_eval and ((not eval_cohort_only) or popped.from_eval_cohort):
                            on_eval_exit(popped, t_now + 1.0)
                    else:
                        break
                if not queue:
                    st["platoon_pcu_credit"] = 0.0
            else:
                st["platoon_pcu_credit"] = 0.0

        if in_eval and crossed_this_app == 0 and not queue:
            wasted_delta += 1.0

        total_crossed_now += crossed_this_app

    return total_crossed_now, wasted_delta


def _unused_placeholder() -> Any:  # pragma: no cover - keeps module signature clean
    return None
