"""Observation-only training orchestration using unbiased SMDP costs and legal shield (`Phase E2`)."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from rl_state import SeepageParams
from seepagerl.control.baselines import ContinuousDQNPolicy
from seepagerl.control.morl import PairwiseFRAPSMDPController, TabularE0SMDPController
from seepagerl.control.objectives import (
    V6_CANONICAL_PROFILES,
    compute_unbiased_smdp_cost_reward,
)
from seepagerl.control.shield import LegalPhaseShield
from seepagerl.environment.simulator import TrafficIntersectionSimulator
from seepagerl.environment.types import RequestedAction
from seepagerl.experiments.protocol import ExperimentProtocolConfig


def _compute_tick_cost_reward(sim: TrafficIntersectionSimulator, action_idx: int, prev_phase: int, dt_before: Dict[str, float]) -> np.ndarray:
    """Compute unbiased SMDP cost vector from step outcome deltas."""
    del action_idx, prev_phase, dt_before
    # Helper placeholder not needed because simulator.step already returns outcome metrics;
    # for strict D2 unbiased cost, run step_with_cost directly on simulator transitions!
    raise NotImplementedError


def step_unbiased_cost(
    sim: TrafficIntersectionSimulator,
    action_idx: int,
    mask_active: bool,
    active_profile: str,
    allow_gap_out: bool = True,
    green_override: int | None = None,
) -> tuple:
    """Advance ``sim`` by one decision and return ``(next_obs, unbiased_reward_vec, done, dt)``."""
    prev_phase = sim.current_phase
    t0 = sim.current_time
    wasted_before = sim.metrics.wasted_green_approach_sec
    # Track exact vehicle-seconds accumulated over step intervals
    wait_start = sum(v.wait_time for a in sim.APPROACHES for v in sim.queues[a])

    # Snapshot cumulative counts before step on queue populations via accumulator hook
    cum_comm_wait = 0.0
    cum_wait = 0.0
    cum_hv_wait = 0.0
    max_wait_step = 0.0

    orig_age = sim.metrics.age_and_measure_tick

    def _tracked_age(queues, t_now, warmup_sec):
        nonlocal cum_comm_wait, cum_wait, cum_hv_wait, max_wait_step
        res = orig_age(queues, t_now, warmup_sec)
        # Tuple layout: (cum_q_pcu, cum_wait, cum_hv_wait, cum_comm_wait, ..., max_wait_now)
        cum_wait += res[1]
        cum_hv_wait += res[2]
        cum_comm_wait += res[3]
        max_wait_step = max(max_wait_step, res[7])
        return res

    sim.metrics.age_and_measure_tick = _tracked_age  # type: ignore[method-assign]
    try:
        _, _, done, _ = sim.step(
            action_idx=action_idx,
            mask_active=mask_active,
            active_profile=active_profile,
            allow_gap_out=allow_gap_out,
            green_override=green_override,
        )
    finally:
        sim.metrics.age_and_measure_tick = orig_age  # type: ignore[method-assign]

    _ = wait_start
    dt = float(sim.last_step_dt)
    wasted_delta = max(0.0, sim.metrics.wasted_green_approach_sec - wasted_before)
    switched = (action_idx // 3) != prev_phase
    _ = t0
    r_cost = compute_unbiased_smdp_cost_reward(
        cumulative_commuter_wait_sec=cum_comm_wait,
        cumulative_wait_sec=cum_wait,
        cumulative_hv_wait_sec=cum_hv_wait,
        wasted_green_sec=wasted_delta,
        phase_switched=switched,
        max_wait_sec=max_wait_step,
        elapsed_dt_sec=dt,
    )
    return sim.get_observation(), r_cost, done, dt


def train_controller(
    controller: Any,
    protocol: ExperimentProtocolConfig,
    train_seed_offset: int,
    params: SeepageParams = SeepageParams(),
    multi_profile: bool = False,
    log_every: int = 200,
) -> List[Dict[str, Any]]:
    """Train any E0 / PairwiseFRAP / ContinuousDQN controller strictly on ``TRAIN_SEEDS``."""
    shield = LegalPhaseShield()
    scenarios = protocol.train_scenarios
    profiles = tuple(V6_CANONICAL_PROFILES.keys()) if multi_profile else (getattr(controller, "active_profile", getattr(controller, "profile_name", "balanced")),)
    rows: List[Dict[str, Any]] = []

    for ep in range(1, protocol.num_train_episodes + 1):
        scen = scenarios[((ep - 1) // len(profiles)) % len(scenarios)]
        prof = profiles[(ep - 1) % len(profiles)]
        if hasattr(controller, "set_active_profile"):
            controller.set_active_profile(prof)

        seed_idx = ((ep - 1) * 13 + train_seed_offset * 197) % len(protocol.train_seeds)
        seed = protocol.train_seeds[seed_idx]
        sim = TrafficIntersectionSimulator(
            sim_duration_sec=protocol.train_sim_duration_sec,
            warmup_sec=0.0,
            seed=seed,
            scenario_id=scen,
            params=params,
        )
        obs = sim.get_observation()
        done = False
        td_norms: List[float] = []
        r_sum = np.zeros(3, dtype=np.float64)

        while not done:
            prop = controller.act(obs, training=True)
            req = RequestedAction(
                action_idx=prop.action_idx,
                target_approach="",
                phase_idx=prop.action_idx // 3,
                max_green_sec=16,
                active_weights=(0.3, 0.5, 0.2),
            )
            chk = shield.check_request(req, obs.signal_state, green_budget_override=prop.green_override)
            if not chk.allowed:
                raise RuntimeError(f"Controller proposed illegal action during training: {chk.blocked_reason}")

            mask_act = bool(prop.fairness_decision.edf_active) if prop.fairness_decision is not None else False
            next_obs, r_vec, done, dt = step_unbiased_cost(
                sim,
                action_idx=prop.action_idx,
                mask_active=mask_act,
                active_profile=prof,
                allow_gap_out=prop.allow_gap_out,
                green_override=prop.green_override,
            )
            r_sum += r_vec

            if isinstance(controller, (TabularE0SMDPController, PairwiseFRAPSMDPController)):
                td = controller.update(obs, prop.action_idx, r_vec, next_obs, elapsed_dt=dt, done=done)
                td_norms.append(td)
            elif isinstance(controller, ContinuousDQNPolicy):
                td = controller.observe_transition(obs, prop.action_idx, r_vec, next_obs, elapsed_dt=dt, done=done)
                td_norms.append(td)

            obs = next_obs

        if hasattr(controller, "decay_epsilon"):
            controller.decay_epsilon()

        m = sim.get_episode_metrics()
        rows.append({
            "controller_id": controller.controller_id,
            "train_seed_offset": train_seed_offset,
            "episode": ep,
            "scenario": scen,
            "profile": prof,
            "mean_td": round(float(np.mean(td_norms)) if td_norms else 0.0, 4),
            "mean_delay_uncensored": round(m.mean_delay_uncensored_sec, 3),
            "throughput": round(m.throughput_veh_per_sec, 4),
            "cost_total": round(float(-np.sum(r_sum)), 3),
        })

        if log_every > 0 and (ep % log_every == 0 or ep == protocol.num_train_episodes):
            print(
                f"[{controller.controller_id} seed_off={train_seed_offset}] "
                f"ep {ep:4d}/{protocol.num_train_episodes} delay={m.mean_delay_uncensored_sec:5.2f}s "
                f"td={rows[-1]['mean_td']:.4f}",
                flush=True,
            )

    return rows
