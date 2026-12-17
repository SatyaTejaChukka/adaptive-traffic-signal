"""Modular Phase C1 simulator, RNG isolation, conservation, and replay tests."""

from rl_state import SeepageParams
from seepagerl.environment import (
    QueuedVehicle,
    TrafficIntersectionSimulator,
    build_arrival_and_jitter_schedules,
    discharge_one_second,
    init_green_discharge_state,
)


def test_rng_stream_isolation_arrivals_unaffected_by_jitter_or_agent_draws():
    sim_nom = TrafficIntersectionSimulator(
        sim_duration_sec=120.0,
        seed=42,
        scenario_id="S2_BALANCED",
        params=SeepageParams(stochastic_jitter=0.0),
    )
    sim_jit = TrafficIntersectionSimulator(
        sim_duration_sec=120.0,
        seed=42,
        scenario_id="S2_BALANCED",
        params=SeepageParams(stochastic_jitter=0.25),
    )
    assert sim_nom.arrival_schedule == sim_jit.arrival_schedule
    assert not sim_nom.jitter_schedule
    assert len(sim_jit.jitter_schedule) == 120

    # Drawing from agent or observation RNG streams never mutates future scheduled arrivals
    _ = sim_nom.agent_rng.random()
    _ = sim_nom.observation_rng.random()
    sim_nom.reset()
    assert sim_nom.arrival_schedule == sim_jit.arrival_schedule


def test_deterministic_replay_and_idempotent_nonmutating_metrics():
    actions = (0, 3, 7, 1, 10, 4)
    sim_a = TrafficIntersectionSimulator(sim_duration_sec=150.0, warmup_sec=30.0, seed=11, record_timeseries=True)
    sim_b = TrafficIntersectionSimulator(sim_duration_sec=150.0, warmup_sec=30.0, seed=11, record_timeseries=True)

    for act in actions:
        sa, ra, da, _ = sim_a.step(act, active_profile="balanced")
        sb, rb, db, _ = sim_b.step(act, active_profile="balanced")
        assert sa == sb
        assert da == db
        assert tuple(round(float(x), 8) for x in ra) == tuple(round(float(x), 8) for x in rb)

        # Idempotent metrics call must not change internal queues or counts
        m1 = sim_a.get_episode_metrics()
        m2 = sim_a.get_episode_metrics()
        assert m1 == m2
        assert m1.total_vehicles_discharged + m1.residual_queue_count == m1.total_vehicles_arrived

    assert sim_a.timeseries == sim_b.timeseries
    assert sim_a.get_episode_metrics() == sim_b.get_episode_metrics()


def test_no_double_counting_between_seepage_and_platoon_stages():
    params = SeepageParams(stochastic_jitter=0.0)
    queues = {
        "North": [
            QueuedVehicle("bike", 0.0, veh_id=1),
            QueuedVehicle("bike", 0.0, veh_id=2),
            QueuedVehicle("car", 0.0, veh_id=3),
            QueuedVehicle("truck", 0.0, veh_id=4),
        ],
        "East": [],
        "South": [],
        "West": [],
    }
    state_map = init_green_discharge_state(
        queues=queues,
        active_apps=("North",),
        red_before_green=15.0,
        t_start_int=0,
        params=params,
        jitter_schedule={},
        existing_state={},
        continuation=False,
    )
    step_counts = {k: 0 for k in params.pcu_weights}
    exited_ids = []
    for tick in range(12):
        crossed, _ = discharge_one_second(
            queues=queues,
            phase_discharge_state=state_map,
            active_apps=("North",),
            params=params,
            t_now=float(tick),
            warmup_sec=0.0,
            discharged_step_counts=step_counts,
            on_eval_exit=lambda v, t: exited_ids.append(v.veh_id),
            on_green_approach_tick=lambda _: None,
        )
        assert crossed >= 0

    assert sum(step_counts.values()) + len(queues["North"]) == 4
    assert len(exited_ids) == len(set(exited_ids)) == sum(step_counts.values())


def test_horizon_boundary_step_is_noop_and_observation_hides_truth():
    sim = TrafficIntersectionSimulator(sim_duration_sec=20.0, seed=5)
    while True:
        _, _, done, _ = sim.step(3)
        if done:
            break

    sig_at_horizon = sim._signal_automaton.state
    dec_count = sim.decisions_count
    _, r_after, done_after, _ = sim.step(6)
    assert done_after is True
    assert sim.last_step_dt == 0.0
    assert float(r_after.sum()) == 0.0
    assert sim.decisions_count == dec_count
    assert sim._signal_automaton.state == sig_at_horizon

    obs = sim.get_observation()
    for secret in ("arrival_schedule", "jitter_schedule", "dynamics_rng", "from_eval_cohort"):
        assert not hasattr(obs, secret)
    assert build_arrival_and_jitter_schedules is not None
