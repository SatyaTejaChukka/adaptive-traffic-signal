import pytest
import numpy as np

from seepagerl import SignalAutomaton, SignalTimingConfig
from headless_runner import HeadlessTrafficEnv, QueuedVehicle
from rl_agent import compute_smdp_vector_reward


def test_phase_switch_runs_yellow_then_all_red_before_target_green():
    signal = SignalAutomaton()

    state = signal.request(3)  # East quick mode
    assert state.color == "YELLOW"
    assert state.yellow_rem_sec == 3
    assert signal.active_approaches == ()
    assert signal.legal_action_indices() == ()

    with pytest.raises(ValueError):
        signal.request(6)

    for _ in range(3):
        state = signal.tick()
    assert state.color == "ALL_RED"
    assert state.all_red_rem_sec == 2
    assert signal.active_approaches == ()

    for _ in range(2):
        state = signal.tick()
    assert state.color == "GREEN"
    assert state.current_approach == "East"
    assert state.phase_idx == 1
    assert state.green_rem_sec == 6
    assert state.green_min_sec == 3
    assert signal.active_approaches == ("East",)
    assert signal.legal_action_indices() == ()


def test_minimum_green_and_gap_out_are_enforced_at_decision_boundary():
    signal = SignalAutomaton()
    signal.request(2)  # North flush: min 5s, max 16s

    for _ in range(4):
        signal.tick()
    assert signal.state.green_elapsed_sec == 4
    assert signal.gap_out() is False
    assert signal.legal_action_indices() == ()

    signal.tick()
    assert signal.gap_out() is True
    assert signal.state.green_rem_sec == 0
    assert signal.state.green_elapsed_sec == 5
    assert signal.legal_action_indices() == tuple(range(12))


def test_same_phase_continuation_has_no_intergreen_and_restarts_green_budget():
    signal = SignalAutomaton()
    signal.request(0)
    for _ in range(6):
        signal.tick()
    assert signal.state.green_rem_sec == 0

    state = signal.request(1)  # North standard mode
    assert state.color == "GREEN"
    assert state.yellow_rem_sec == 0
    assert state.all_red_rem_sec == 0
    assert state.green_rem_sec == 11
    assert state.green_min_sec == 4
    assert signal.active_approaches == ("North",)


def test_invalid_action_and_invalid_mode_configuration_do_not_start_transition():
    signal = SignalAutomaton()
    original = signal.state
    with pytest.raises(ValueError, match="Unknown signal action"):
        signal.request(99)
    assert signal.state == original

    bad_timing = SignalTimingConfig(
        green_mode_specs=((3, 5, True, "quick"), (4, 11, True, "standard"), (5, 16, True, "flush"))
    )
    with pytest.raises(ValueError, match="disagrees"):
        SignalAutomaton(timing=bad_timing)


def test_macro_and_live_execution_have_identical_signal_and_traffic_traces():
    macro = HeadlessTrafficEnv(sim_duration_sec=90, seed=17, record_timeseries=True)
    live = HeadlessTrafficEnv(sim_duration_sec=90, seed=17, record_timeseries=True)
    macro.arrival_schedule = {}
    live.arrival_schedule = {}

    for env in (macro, live):
        env.queues["East"] = [
            QueuedVehicle("bike", 0.0),
            QueuedVehicle("car", 0.0),
            QueuedVehicle("truck", 0.0),
        ]

    macro.step(3, active_profile="balanced")
    live.begin_macro_action(3)
    while not live.needs_decision():
        live.tick_one_second(active_profile="balanced")

    assert macro.current_time == live.current_time
    assert macro._signal_automaton.state == live._signal_automaton.state
    assert macro.timeseries == live.timeseries
    assert {
        cls: macro.class_discharged_counts[cls] for cls in macro.class_discharged_counts
    } == {
        cls: live.class_discharged_counts[cls] for cls in live.class_discharged_counts
    }


def test_zero_intergreen_switch_still_receives_switch_cost_in_macro_reward():
    env = HeadlessTrafficEnv(
        sim_duration_sec=60,
        seed=1,
        yellow_duration=0,
        all_red_duration=0,
    )
    env.arrival_schedule = {}
    _, reward, _, _ = env.step(3)  # Switch North -> East without clearance seconds.

    expected = compute_smdp_vector_reward(
        discharged_counts_by_class={key: 0 for key in env.params.pcu_weights},
        cumulative_queue_pcu_sec=0.0,
        cumulative_wait_sec=0.0,
        elapsed_dt=3.0,
        phase_switched=True,
        params=env.params,
        cumulative_queue_veh_sec=0.0,
        wasted_green_sec=3.0,
    )
    assert env.current_phase == 1
    assert np.allclose(reward, expected)


@pytest.mark.parametrize("action_seq", [(0, 0, 0), (1, 4, 1), (2, 5, 8)])
def test_macro_and_live_parity_across_modes_extensions_and_gap_out(action_seq):
    macro = HeadlessTrafficEnv(sim_duration_sec=120, seed=21, record_timeseries=True)
    live = HeadlessTrafficEnv(sim_duration_sec=120, seed=21, record_timeseries=True)
    macro.arrival_schedule = {}
    live.arrival_schedule = {}

    for env in (macro, live):
        env.queues["North"] = [QueuedVehicle("bike", 0.0), QueuedVehicle("car", 0.0)]
        env.queues["East"] = [QueuedVehicle("bus", 0.0), QueuedVehicle("truck", 0.0)]
        env.queues["South"] = [QueuedVehicle("rickshaw", 0.0), QueuedVehicle("car", 0.0)]

    for act in action_seq:
        _, _, m_done, _ = macro.step(act, active_profile="balanced")
        live.begin_macro_action(act)
        while not live.needs_decision() and live.current_time < live.sim_duration_sec:
            live.tick_one_second(active_profile="balanced")
        assert macro.current_time == live.current_time
        assert macro._signal_automaton.state == live._signal_automaton.state
        if m_done:
            break

    assert macro.timeseries == live.timeseries
    assert macro.get_episode_metrics() == live.get_episode_metrics()


@pytest.mark.parametrize(
    "yellow,all_red,sim_dur,act,allow_gap_out,expect_hit_horizon",
    [
        (3, 2, 2.0, 3, True, True),   # Truncated mid-yellow
        (3, 2, 4.0, 3, True, True),   # Truncated mid-all-red
        (3, 2, 8.0, 4, True, True),   # Truncated mid-green
        (0, 0, 12.0, 3, True, False), # Zero-intergreen with quick gap-out
        (0, 0, 4.0, 3, False, True),  # Zero-intergreen truncated mid-green
    ],
)
def test_macro_and_live_parity_for_horizon_truncation_and_zero_intergreen(
    yellow: int, all_red: int, sim_dur: float, act: int, allow_gap_out: bool, expect_hit_horizon: bool
):
    macro = HeadlessTrafficEnv(
        sim_duration_sec=sim_dur,
        seed=9,
        yellow_duration=yellow,
        all_red_duration=all_red,
        record_timeseries=True,
    )
    live = HeadlessTrafficEnv(
        sim_duration_sec=sim_dur,
        seed=9,
        yellow_duration=yellow,
        all_red_duration=all_red,
        record_timeseries=True,
    )
    macro.step(act, allow_gap_out=allow_gap_out)
    live.begin_macro_action(act, allow_gap_out=allow_gap_out)
    while live.current_time < live.sim_duration_sec and not live.needs_decision():
        live.tick_one_second()

    assert macro.current_time == live.current_time
    if expect_hit_horizon:
        assert macro.current_time == sim_dur
    else:
        assert 3.0 <= macro.current_time <= 6.0
    assert macro._signal_automaton.state == live._signal_automaton.state
    assert macro.timeseries == live.timeseries


def test_allow_gap_out_false_locks_early_gap_out_and_webster_works_across_all_scenarios():
    signal = SignalAutomaton()
    signal.request(1, allow_gap_out=False)
    for _ in range(5):
        signal.tick()
    assert signal.gap_out() is False
    assert signal.state.green_min_sec == 11

    from run_experiments import BaselineWebsterController, evaluate_controller_episode

    for scen in ("S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT", "S5_OVERLOAD_STRESS"):
        ctrl = BaselineWebsterController(scen)
        row, _ = evaluate_controller_episode(
            "WEBSTER",
            ctrl,
            scen,
            seed=1,
            sim_duration_sec=90.0,
            warmup_sec=0.0,
        )
        assert row["decisions_count"] >= 1
        assert row["vehicles_discharged"] >= 0
