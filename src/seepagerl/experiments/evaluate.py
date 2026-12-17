"""Paired evaluation harness reporting efficiency, tail CVaR, shield, and EDF logs (`Phase E2/E3`)."""

from __future__ import annotations

import time
from typing import Any, Dict, Sequence
import numpy as np

from rl_state import SeepageParams
from seepagerl.control.shield import LegalPhaseShield
from seepagerl.environment.simulator import TrafficIntersectionSimulator


def evaluate_controller_on_episode(
    controller: Any,
    model_id: str,
    scenario_id: str,
    seed: int,
    params: SeepageParams = SeepageParams(),
    telemetry_params: SeepageParams | None = None,
    sim_duration_sec: float = 900.0,
    warmup_sec: float = 120.0,
    active_profile: str = "balanced",
    train_seed_offset: int = 0,
    custom_weights: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Evaluate one episode cleanly using strictly boundary :class:`Observation` + :class:`LegalPhaseShield`."""
    if hasattr(controller, "set_active_profile"):
        if custom_weights is not None:
            controller.set_active_profile("custom", custom_weights=custom_weights)
        else:
            controller.set_active_profile(active_profile)
    elif custom_weights is not None and hasattr(controller, "set_weights"):
        controller.set_weights(custom_weights)

    sim = TrafficIntersectionSimulator(
        sim_duration_sec=sim_duration_sec,
        warmup_sec=warmup_sec,
        seed=seed,
        scenario_id=scenario_id,
        params=params,
        telemetry_params=telemetry_params,
        record_timeseries=False,
    )
    shield = LegalPhaseShield()

    t_ctrl_ns = 0
    edf_interventions = 0
    edf_infeasible_relaxations = 0
    shield_blocks = 0
    done = False

    while not done:
        obs = sim.get_observation()
        t0 = time.perf_counter_ns()
        prop = controller.act(obs, training=False)
        t_ctrl_ns += time.perf_counter_ns() - t0

        f_dec = prop.fairness_decision
        if f_dec is not None:
            if prop.action_idx != prop.raw_action_idx and f_dec.edf_active:
                edf_interventions += 1
            if f_dec.infeasible_relaxation:
                edf_infeasible_relaxations += 1

        chk = shield.check_request(prop.action_idx, obs.signal_state, green_budget_override=prop.green_override)
        exec_idx = prop.action_idx
        exec_ovr = prop.green_override
        exec_gap = prop.allow_gap_out
        if not chk.allowed:
            shield_blocks += 1
            legal = shield.legal_action_indices(obs.signal_state)
            exec_idx = legal[0]
            exec_ovr = None
            exec_gap = True

        mask_active = bool(f_dec.edf_active) if f_dec is not None else False
        _, _, done, _ = sim.step(
            exec_idx,
            mask_active=mask_active,
            active_profile=active_profile,
            allow_gap_out=exec_gap,
            green_override=exec_ovr,
        )

    m = sim.get_episode_metrics()
    # Compute CVaR-95 tail delay over uncensored eval cohort
    eval_cohort_only = warmup_sec > 0.0
    uncensored_list = list(sim.completed_vehicle_delays)
    for app in sim.APPROACHES:
        for v in sim.queues[app]:
            if eval_cohort_only and not v.from_eval_cohort:
                continue
            uncensored_list.append(v.wait_time)
    if uncensored_list:
        arr = np.sort(np.asarray(uncensored_list, dtype=np.float64))
        tail_k = max(1, int(np.ceil(0.05 * arr.size)))
        cvar_95 = float(np.mean(arr[-tail_k:]))
    else:
        cvar_95 = 0.0

    return {
        "model_id": model_id,
        "scenario": scenario_id,
        "seed": int(seed),
        "train_seed_offset": int(train_seed_offset),
        "profile": active_profile,
        "throughput": round(m.throughput_veh_per_sec, 4),
        "mean_delay_completed_sec": round(m.mean_delay_sec, 3),
        "mean_delay_uncensored_sec": round(m.mean_delay_uncensored_sec, 3),
        "w_95_sec": round(m.w_95_sec, 2),
        "cvar_95_sec": round(cvar_95, 2),
        "w_max_sec": round(m.w_max_sec, 2),
        "wasted_green_ratio": round(m.wasted_green_ratio, 4),
        "starvation_violations": int(m.starvation_violations),
        "starved_vehicles_count": int(m.starved_vehicles_count),
        "starved_vehicle_share": round(m.starved_vehicle_share, 5),
        "edf_interventions": int(edf_interventions),
        "edf_infeasible_relaxations": int(edf_infeasible_relaxations),
        "shield_blocks": int(shield_blocks),
        "decisions_count": int(m.decisions_count),
        "total_arrived": int(m.total_vehicles_arrived),
        "vehicles_discharged": int(m.total_vehicles_discharged),
        "residual_queue": int(m.residual_queue_count),
        "delay_bike": round(m.class_delay.get("bike", 0.0), 3),
        "delay_rickshaw": round(m.class_delay.get("rickshaw", 0.0), 3),
        "delay_car": round(m.class_delay.get("car", 0.0), 3),
        "delay_bus": round(m.class_delay.get("bus", 0.0), 3),
        "delay_truck": round(m.class_delay.get("truck", 0.0), 3),
        "mean_ctrl_ms": round(float(t_ctrl_ns) / max(1, m.decisions_count) / 1e6, 4),
    }


def evaluate_suite(
    controllers_by_id: Dict[str, Any],
    scenarios: Sequence[str],
    seeds: Sequence[int],
    params: SeepageParams = SeepageParams(),
    telemetry_params: SeepageParams | None = None,
    sim_duration_sec: float = 900.0,
    warmup_sec: float = 120.0,
    active_profile: str = "balanced",
    train_seed_offset: int = 0,
) -> list[Dict[str, Any]]:
    rows = []
    for model_id, ctrl in controllers_by_id.items():
        for scen in scenarios:
            if callable(ctrl):
                c_inst = ctrl(scen)
            else:
                c_inst = ctrl
            for s in seeds:
                rows.append(
                    evaluate_controller_on_episode(
                        controller=c_inst,
                        model_id=model_id,
                        scenario_id=scen,
                        seed=int(s),
                        params=params,
                        telemetry_params=telemetry_params,
                        sim_duration_sec=sim_duration_sec,
                        warmup_sec=warmup_sec,
                        active_profile=active_profile,
                        train_seed_offset=train_seed_offset,
                    )
                )
    return rows
