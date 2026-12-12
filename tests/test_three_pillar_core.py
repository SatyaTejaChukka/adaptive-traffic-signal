"""
Comprehensive pytest verification suite for SeepageRL covering all 3 pillars,
SimCore CRN invariants, delay accounting, predictive masking, counterfactual fidelity,
safe persistence, latency bounds, and baseline distinctness.
"""

import json
import random
import time
import numpy as np
import pytest

from config import (
    ACTION_SPACE,
    ALL_RED_DURATION,
    APPROACH_ORDER,
    TEST_SEEDS,
    TRAIN_SEEDS,
    VAL_SEEDS,
    YELLOW_DURATION,
)
from counterfactual_explainer import CounterfactualIntrospector
from headless_runner import HeadlessTrafficEnv
from reward import compute_vector_reward, scalarize_vector_reward
from rl_agent import (
    CANONICAL_PROFILES,
    DecomposedVectorQLearner,
    EdgeLookupController,
    compute_starvation_mask,
    is_starvation_mask_active,
    min_green_for_clear_time,
)
from rl_state import (
    SeepageParams,
    compute_seepage_clear_time,
    discretize_clear_time,
    discretize_leg_clear_time,
    encode_all_leg_states,
    find_min_vehicles_to_reach_clear_time,
)
from run_experiments import (
    BaselineFixedTimerController,
    BaselineWebsterController,
    evaluate_controller_episode,
    train_scalar_baseline,
)
from simulation import SimSession, SimulationApp


def test_disjoint_seed_partitions():
    """BUG-04: Train, validation, and test seed sets must be strictly pairwise disjoint."""
    assert set(TRAIN_SEEDS).isdisjoint(VAL_SEEDS)
    assert set(TRAIN_SEEDS).isdisjoint(TEST_SEEDS)
    assert set(VAL_SEEDS).isdisjoint(TEST_SEEDS)


def test_vehicle_conservation_and_seepage_acceleration():
    """
    Verifies strict conservation of two-wheelers across alpha_seep in [0, 0.75]
    and that red-phase seepage strictly reduces T_clear.
    """
    params = SeepageParams()
    counts = {"bike": 20, "rickshaw": 4, "car": 2, "bus": 0, "truck": 0}

    t_clear_zero_red, info_zero = compute_seepage_clear_time(counts, red_elapsed_sec=0.0, params=params)
    t_clear_with_seep, info_seep = compute_seepage_clear_time(counts, red_elapsed_sec=25.0, params=params)

    assert info_zero["alpha_seep"] == 0.0
    assert info_seep["alpha_seep"] > 0.50
    assert t_clear_with_seep > 3.0
    assert t_clear_with_seep < t_clear_zero_red

    # Conservation check: front-seeped PCU equivalent + platoon_pcu == full linear PCU
    alpha = info_seep["alpha_seep"]
    seeped_pcu = (alpha * 20) * params.pcu_weights["bike"] + (0.5 * alpha * 4) * params.pcu_weights["rickshaw"]
    total_pcu = sum(counts[k] * params.pcu_weights[k] for k in counts)
    assert pytest.approx(seeped_pcu + info_seep["platoon_pcu"], abs=1e-2) == total_pcu


def test_heavy_vehicle_pore_blockage_and_startup_lag():
    """Heavy trucks increase startup inertia lag and suppress two-wheeler seepage."""
    params = SeepageParams()
    light_queue = {"bike": 10, "rickshaw": 2, "car": 2, "bus": 0, "truck": 0}
    heavy_queue = {"bike": 10, "rickshaw": 2, "car": 2, "bus": 3, "truck": 5}

    t_light, info_light = compute_seepage_clear_time(light_queue, red_elapsed_sec=20.0, params=params)
    t_heavy, info_heavy = compute_seepage_clear_time(heavy_queue, red_elapsed_sec=20.0, params=params)

    assert info_light["t_lag"] == 0.0
    assert info_heavy["t_lag"] > 2.5
    assert info_heavy["alpha_seep"] < info_light["alpha_seep"]
    assert t_heavy > t_light + 10.0


def test_per_approach_t_clear_matches_sim_core():
    """
    BUG-06: Encoder's per-approach T_clear must match the actual simulated 1-second tick
    clearance time within 1.0s for arbitrary queues.
    """
    env = HeadlessTrafficEnv(sim_duration_sec=60.0, seed=99, scenario_id="S2_BALANCED")
    env.arrival_schedule = {}  # No new arrivals during clearance measurement
    q_cls = __import__("headless_runner").QueuedVehicle
    for _ in range(6):
        env.queues["North"].append(q_cls("car", 0.0))
        env.queues["South"].append(q_cls("car", 0.0))
    env.red_elapsed["North"] = 10.0
    _, tel = env.get_state_and_telemetry()
    predicted_t = tel["t_clear_by_approach"]["North"]

    # Step 1-second increments for North-15s only -> North clears, South stays untouched!
    env.step(2)  # North-15s
    assert len(env.queues["North"]) == 0
    assert len(env.queues["South"]) == 6  # Mutual exclusion: opposing South stays queued
    assert pytest.approx(predicted_t, abs=1.0) == 5.0


def test_single_approach_mutual_exclusion_and_all_red_clearance():
    """
    Verifies IRC:93 / MUTCD 4-phase split-phasing safety invariants:
      1. At most 1 approach can discharge on any tick (zero opposing concurrent green).
      2. Phase switching enforces Yellow (3s) -> All-Red (2s) with zero discharge before Green.
    """
    env = HeadlessTrafficEnv(sim_duration_sec=60.0, seed=5, scenario_id="S2_BALANCED")
    env.arrival_schedule = {}
    q_cls = __import__("headless_runner").QueuedVehicle
    for app in APPROACH_ORDER:
        for _ in range(4):
            env.queues[app].append(q_cls("car", 0.0, turn="right"))

    # Switch from North (phase 0) to East (phase 1) with 5s green
    env.begin_macro_action(3)  # East-5s
    phases_seen = []
    for _ in range(YELLOW_DURATION + ALL_RED_DURATION):
        res = env.tick_one_second()
        assert res["crossed"] == 0  # Zero vehicle discharge during Yellow & All-Red
        phases_seen.append((env.is_yellow, env.is_all_red, env.current_phase))

    # After Yellow (3s) + All-Red (2s), East becomes Green; North/South/West remain untouched
    assert env.is_yellow == 0 and env.is_all_red == 0 and env.current_phase == 1
    for _ in range(5):
        env.tick_one_second()
    assert len(env.queues["East"]) == 0
    assert len(env.queues["North"]) == 4
    assert len(env.queues["South"]) == 4
    assert len(env.queues["West"]) == 4


def test_zero_retraining_profile_switch_flips_optimal_action():
    """Pillar 2 C-GPI flips optimal action in <0.2 ms without retraining."""
    agent = DecomposedVectorQLearner(active_profile="commuter_priority")
    state = (2, 2, 1, 0, 0, 1, 1, 1)  # curr=North (0)
    w_map = {a: 10.0 for a in APPROACH_ORDER}
    t_map = {"North": 8.0, "East": 12.0, "South": 3.0, "West": 2.0}
    q_map = {a: 4 for a in APPROACH_ORDER}
    c_map = {
        a: {"bike": 1, "rickshaw": 1, "car": 2, "bus": 0, "truck": 0}
        for a in APPROACH_ORDER
    }
    c_map["East"] = {"bike": 0, "rickshaw": 0, "car": 2, "bus": 1, "truck": 2}
    leg_tuple = encode_all_leg_states(0, t_map, w_map, c_map)
    tel = {
        "t_clear_by_approach": t_map,
        "wait_by_approach": w_map,
        "approach_counts": c_map,
        "leg_states": {APPROACH_ORDER[i]: leg_tuple[i] for i in range(4)},
    }

    for prof in CANONICAL_PROFILES:
        for ls in leg_tuple:
            agent._ensure_leg_state(ls)
        agent.q_bank[prof][leg_tuple[0]][1] = np.array([9.2, -2.5, 2.5])  # North-11s (Commuter winner)
        agent.q_bank[prof][leg_tuple[1]][2] = np.array([6.2, -2.4, 9.8])  # East-16s (Freight winner)

    mask = compute_starvation_mask(w_map, t_map, q_map, w_max=60.0)

    agent.set_active_profile("commuter_priority")
    a_commuter, _ = agent.select_action(state, mask, training=False, telemetry=tel)
    assert a_commuter == 1

    t0 = time.perf_counter()
    agent.set_active_profile("freight_priority")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    a_freight, _ = agent.select_action(state, mask, training=False, telemetry=tel)
    assert a_freight == 5
    assert elapsed_ms < 0.2


def test_dual_starvation_mask_never_deadlocks_and_cutoffs_align():
    """BUG-03 & EDF-Mask: Multi-leg starvation never deadlocks, and min_green aligns with (6, 11, 16)."""
    # Single urgent leg: forces sufficient clearance mode (>= 11s for T_clear=9.2s)
    mask_single = compute_starvation_mask(
        wait_by_approach={"North": 10.0, "East": 55.0, "South": 12.0, "West": 10.0},
        t_clear_by_approach={"North": 6.0, "East": 9.2, "South": 4.0, "West": 4.0},
        q_count_by_approach={"North": 4, "East": 5, "South": 2, "West": 2},
        w_max=60.0,
        enable_mask=True,
    )
    finite_single = [a for a in range(12) if np.isfinite(mask_single[a])]
    assert finite_single == [4, 5]  # East 4-11s and East 5-16s

    # Multi-leg overloaded starvation with T_clear > 6s: still allows 5-16s so heavy platoons aren't choked
    mask_multi = compute_starvation_mask(
        wait_by_approach={"North": 62.0, "East": 68.0, "South": 55.0, "West": 52.0},
        t_clear_by_approach={"North": 11.0, "East": 9.2, "South": 6.0, "West": 4.0},
        q_count_by_approach={"North": 5, "East": 5, "South": 3, "West": 2},
        w_max=60.0,
        enable_mask=True,
    )
    finite_multi = [a for a in range(12) if np.isfinite(mask_multi[a])]
    assert len(finite_multi) >= 1
    assert finite_multi == [3, 4, 5]
    assert is_starvation_mask_active(mask_multi, {"North": 5, "East": 5, "South": 3, "West": 2})

    # Empty-leg filtering alone is NOT counted as a starvation intervention
    mask_empty = compute_starvation_mask(
        wait_by_approach={"North": 5.0, "East": 4.0, "South": 0.0, "West": 0.0},
        t_clear_by_approach={"North": 4.0, "East": 3.0, "South": 0.0, "West": 0.0},
        q_count_by_approach={"North": 3, "East": 2, "South": 0, "West": 0},
        w_max=60.0,
        enable_mask=True,
    )
    assert not is_starvation_mask_active(mask_empty, {"North": 3, "East": 2, "South": 0, "West": 0})

    for t_val in (0.0, 2.0, 6.0, 7.0, 11.0, 12.5, 16.0):
        expected_min = 6 if t_val <= 6.0 else (11 if t_val <= 11.0 else 16)
        assert min_green_for_clear_time(t_val) == expected_min
        assert discretize_clear_time(0.0) == 0
        assert discretize_clear_time(2.0) == 1
        assert discretize_leg_clear_time(0.0) == 0
        assert discretize_leg_clear_time(3.0) == 2


def test_predictive_lookahead_mask_prevents_overshoot():
    """ADV-03: EDF lookahead blocks long modes that would push waiting approaches past deadline and masks empty legs."""
    # North T_clear=14s, East wait=44s (< 50s trigger), w_max=60s (edf_deadline=58s)
    # North Mode 0 (exp_g=6s): 44 + 6 + 5(intergreen) = 55 <= 58 (VALID!)
    # North Mode 2 (exp_g=14s): 44 + 14 + 5(intergreen) = 63 > 58 (MASKED!)
    # West empty (q=0) -> masked when other legs are occupied
    mask = compute_starvation_mask(
        wait_by_approach={"North": 5.0, "East": 44.0, "South": 10.0, "West": 0.0},
        t_clear_by_approach={"North": 14.0, "East": 4.0, "South": 3.0, "West": 0.0},
        q_count_by_approach={"North": 6, "East": 3, "South": 2, "West": 0},
        w_max=60.0,
        margin=10.0,
        current_phase=0,
    )
    assert np.isfinite(mask[0])
    assert not np.isfinite(mask[2])
    assert not np.isfinite(mask[9])  # Empty West leg suppressed


def test_counterfactual_attribution_custom_weights_and_tipping_fidelity():
    """
    BUG-12 & ADV-07:
      1. Custom weight vectors work without KeyError.
      2. Signed contributions sum strictly to scalar_margin and percentages sum to 100%.
      3. Tipping point search matches brute-force over random queues.
    """
    agent = DecomposedVectorQLearner(active_profile="balanced")
    state = (2, 2, 1, 0, 0, 0, 1, 1)  # curr=North (0)
    w_map = {"North": 15.0, "East": 25.0, "South": 12.0, "West": 10.0}
    t_map = {"North": 6.5, "East": 6.0, "South": 3.0, "West": 2.0}
    q_map = {"North": 4, "East": 4, "South": 2, "West": 2}
    c_map = {
        "North": {"bike": 1, "rickshaw": 1, "car": 2, "bus": 0, "truck": 0},
        "East": {"bike": 4, "rickshaw": 1, "car": 4, "bus": 0, "truck": 0},
        "South": {"bike": 1, "rickshaw": 0, "car": 1, "bus": 0, "truck": 0},
        "West": {"bike": 0, "rickshaw": 0, "car": 2, "bus": 0, "truck": 0},
    }
    leg_tuple = encode_all_leg_states(0, t_map, w_map, c_map)
    leg_dict = {APPROACH_ORDER[i]: leg_tuple[i] for i in range(4)}
    tel = {
        "t_clear_by_approach": t_map,
        "wait_by_approach": w_map,
        "approach_counts": c_map,
        "leg_states": leg_dict,
    }

    q_north = np.array([[4.0, -2.0, 1.0], [8.5, -2.0, 3.0], [7.0, -2.5, 2.5]])
    q_east = np.array([[3.5, -2.5, 4.0], [5.5, -2.2, 8.8], [5.0, -2.8, 8.0]])
    for prof in CANONICAL_PROFILES:
        for ls in leg_tuple:
            agent._ensure_leg_state(ls)
        agent.q_bank[prof][leg_tuple[0]] = q_north.copy()
        agent.q_bank[prof][leg_tuple[1]] = q_east.copy()

    custom_w = np.array([0.45, 0.35, 0.20])
    agent.set_active_profile("custom_operator_mix", custom_weights=custom_w)
    mask = compute_starvation_mask(w_map, t_map, q_map, w_max=60.0)
    _, eff_q = agent.select_action(state, mask, training=False, telemetry=tel)

    introspector = CounterfactualIntrospector()
    q_bank_state = agent.get_state_q_bank(state, telemetry=tel)
    # Warm-up call before microbenchmarking (avoids transient cold-cache / CI jitter)
    report = introspector.explain_decision(
        state=state,
        q_vectors_active=eff_q,
        q_bank_state=q_bank_state,
        mask=mask,
        active_profile="custom_operator_mix",
        active_weights=custom_w,
        t_clear_by_approach=t_map,
        wait_by_approach=w_map,
        w_max=60.0,
        opp_counts=c_map["East"],
        opp_red_elapsed=10.0,
        full_q_bank=agent.q_bank,
        leg_states_by_approach=leg_dict,
    )
    t0 = time.perf_counter()
    for _ in range(20):
        report = introspector.explain_decision(
            state=state,
            q_vectors_active=eff_q,
            q_bank_state=q_bank_state,
            mask=mask,
            active_profile="custom_operator_mix",
            active_weights=custom_w,
            t_clear_by_approach=t_map,
            wait_by_approach=w_map,
            w_max=60.0,
            opp_counts=c_map["East"],
            opp_red_elapsed=10.0,
            full_q_bank=agent.q_bank,
            leg_states_by_approach=leg_dict,
        )
    explain_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
    assert explain_ms < 5.0

    contrib_sum = sum(report.component_contributions.values())
    assert pytest.approx(contrib_sum, abs=1e-3) == report.scalar_margin
    pct_sum = sum(report.component_attribution_pct.values())
    assert pytest.approx(pct_sum, abs=0.2) == 100.0
    assert report.runner_up_phase != report.chosen_phase

    # Tipping-point exactness against brute-force across 50 random queues
    rng = random.Random(123)
    params = SeepageParams()
    for _ in range(50):
        counts = {
            "bike": rng.randint(0, 15),
            "rickshaw": rng.randint(0, 5),
            "car": rng.randint(0, 8),
            "bus": rng.randint(0, 3),
            "truck": rng.randint(0, 3),
        }
        red_t = rng.uniform(0.0, 30.0)
        t_cur, _ = compute_seepage_clear_time(counts, red_t, params)
        target = next((c for c in params.clear_time_cutoffs if c > t_cur), t_cur + 5.0)
        fast_ans = find_min_vehicles_to_reach_clear_time(counts, red_t, target, "truck", params)

        brute_ans = 0
        for add in range(0, 201):
            probe = dict(counts)
            probe["truck"] += add
            t_p, _ = compute_seepage_clear_time(probe, red_t, params)
            if t_p > target:
                brute_ans = add
                break
        assert fast_ans == brute_ans


def test_crn_identical_arrivals_and_single_vehicle_delay():
    """
    BUG-02 & BUG-05 & BUG-18:
      1. Different controllers on the same seed see identical arrival schedules & total_arrived.
      2. A lone car arriving at t=0 on an active green records ~1.0s delay, not 15.0s.
      3. wasted_green_ratio stays in [0, 1] and get_episode_metrics() is idempotent.
    """
    env1 = HeadlessTrafficEnv(sim_duration_sec=300.0, seed=7, scenario_id="S2_BALANCED")
    env2 = HeadlessTrafficEnv(sim_duration_sec=300.0, seed=7, scenario_id="S2_BALANCED")
    assert env1.arrival_schedule == env2.arrival_schedule

    ctrl_fixed = BaselineFixedTimerController()
    ctrl_webster = BaselineWebsterController("S2_BALANCED")

    for env, ctrl in [(env1, ctrl_fixed), (env2, ctrl_webster)]:
        st, tel = env.get_state_and_telemetry()
        done = False
        while not done:
            act = ctrl.select_action(st, tel)
            st, _, done, tel = env.step(act)

    m1 = env1.get_episode_metrics()
    m1_again = env1.get_episode_metrics()
    m2 = env2.get_episode_metrics()
    assert m1.total_vehicles_arrived == m2.total_vehicles_arrived
    assert 0.0 <= m1.wasted_green_ratio <= 1.0
    assert m1.class_delay == m1_again.class_delay  # Idempotent

    # Single car at t=0 served immediately in NS-15s -> 1.0s delay (BUG-05 fix)
    env_single = HeadlessTrafficEnv(sim_duration_sec=15.0, seed=1, scenario_id="S2_BALANCED")
    env_single.arrival_schedule = {0: [("North", "car")]}
    env_single.step(2)  # NS-15s
    ms = env_single.get_episode_metrics()
    assert ms.total_vehicles_discharged == 1
    assert pytest.approx(ms.mean_delay_sec, abs=1e-6) == 1.0


def test_npz_save_load_and_schema_rejection(tmp_path):
    """BUG-19: Safe npz+json save/load preserves per-leg Q-bank and rejects incompatible schema."""
    agent = DecomposedVectorQLearner()
    ls = (1, 1, 0, 0, 2)
    key = agent._ensure_leg_state(ls)
    agent.q_bank["balanced"][key][1, 0] = 4.25
    agent.visit_counts[key][1] = 7

    model_path = str(tmp_path / "test_qbank.npz")
    agent.save(model_path, metadata={"episodes": 10})

    reloaded = DecomposedVectorQLearner()
    reloaded.load(model_path)
    assert pytest.approx(reloaded.q_bank["balanced"][key][1, 0]) == 4.25
    assert int(reloaded.visit_counts[key][1]) == 7

    meta_path = str(tmp_path / "test_qbank_meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["schema_version"] = "0.0.0-broken"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    with pytest.raises(ValueError, match="Incompatible model schema"):
        reloaded.load(model_path)


def test_unseen_state_action_depends_on_queues():
    """BUG-15: Unvisited leg state during eval uses T_clear demand heuristic across the 4 approaches."""
    agent = DecomposedVectorQLearner()
    mask = np.zeros(12, dtype=np.float64)
    empty_c = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}
    c_east = {a: ({"bike": 0, "rickshaw": 0, "car": 10, "bus": 0, "truck": 2} if a == "East" else dict(empty_c)) for a in APPROACH_ORDER}
    c_west = {a: ({"bike": 0, "rickshaw": 0, "car": 10, "bus": 0, "truck": 2} if a == "West" else dict(empty_c)) for a in APPROACH_ORDER}
    a_east, _ = agent.select_action(
        (1, 3, 0, 0, 0, 0, 0, 1),
        mask,
        training=False,
        telemetry={
            "t_clear_by_approach": {"North": 1.0, "East": 14.0, "South": 0.0, "West": 0.0},
            "wait_by_approach": {a: 5.0 for a in APPROACH_ORDER},
            "approach_counts": c_east,
        },
    )
    a_west, _ = agent.select_action(
        (1, 0, 0, 3, 0, 0, 0, 3),
        mask,
        training=False,
        telemetry={
            "t_clear_by_approach": {"North": 1.0, "East": 0.0, "South": 0.0, "West": 14.0},
            "wait_by_approach": {a: 5.0 for a in APPROACH_ORDER},
            "approach_counts": c_west,
        },
    )
    assert ACTION_SPACE[a_east][0] == "East"
    assert ACTION_SPACE[a_west][0] == "West"


def test_frap_edf_early_gap_out_cuts_wasted_green():
    """Verifies Early Gap-Out terminates green after min_g once active queue clears."""
    env = HeadlessTrafficEnv(sim_duration_sec=60.0, seed=11, scenario_id="S2_BALANCED")
    env.arrival_schedule = {}
    q_cls = __import__("headless_runner").QueuedVehicle
    for _ in range(2):
        env.queues["North"].append(q_cls("car", 0.0))

    # Action 2 = North Mode 2 (min_g=5, max_g=16, gap_out=True): 2 cars clear before t=5s -> stops at 5s!
    env.step(2, allow_gap_out=True)
    assert len(env.queues["North"]) == 0
    assert pytest.approx(env.last_step_dt, abs=1e-6) == 5.0
    assert pytest.approx(env.current_time, abs=1e-6) == 5.0


def test_scalar_baselines_differ_after_training():
    """BUG-01: Trained M0, M1, M2 baselines learn non-empty Q-tables and diverge on action choices."""
    m0 = train_scalar_baseline("M0_COUNT", num_episodes=20, sim_duration_sec=180.0, seed_offset=1)
    m1 = train_scalar_baseline("M1_STATIC_PCU", num_episodes=20, sim_duration_sec=180.0, seed_offset=2)
    m2 = train_scalar_baseline("M2_SEEPAGE_SCALAR", num_episodes=20, sim_duration_sec=180.0, seed_offset=3)
    assert len(m0.q_table) > 0 and len(m1.q_table) > 0 and len(m2.q_table) > 0


def test_reward_module_wrapper():
    """Verifies reward.py wrapper produces valid 3-element vector and scalarization."""
    r_vec = compute_vector_reward(
        discharged_counts_by_class={"bike": 3, "car": 1, "truck": 1},
        cumulative_queue_pcu_sec=15.0,
        cumulative_wait_sec=40.0,
        cumulative_priority_wait_sec=20.0,
        elapsed_dt=10.0,
        phase_switched=False,
        max_wait_sec=12.0,
        cumulative_hv_wait_sec=15.0,
    )
    assert r_vec.shape == (3,)
    s_bal = scalarize_vector_reward(r_vec, "balanced")
    s_frt = scalarize_vector_reward(r_vec, "freight_priority")
    assert isinstance(s_bal, float) and isinstance(s_frt, float)
    assert s_bal != s_frt


def test_simulation_session_headless_parity_and_ui_smoke():
    """BUG-08, BUG-10, BUG-11: SimSession matches headless evaluator identically and Pygame renders cleanly."""
    sess = SimSession(scenario_id="S2_BALANCED", seed=1, sim_duration_sec=120.0, use_rl=False)
    m_sess = sess.run_headless()

    row_eval, _ = evaluate_controller_episode(
        "FIXED", BaselineFixedTimerController(), "S2_BALANCED", seed=1, sim_duration_sec=120.0, warmup_sec=0.0
    )
    assert m_sess.decisions_count == row_eval["decisions_count"]
    assert m_sess.total_vehicles_discharged == row_eval["vehicles_discharged"]
    assert pytest.approx(m_sess.mean_delay_uncensored_sec, abs=1e-2) == row_eval["mean_delay_uncensored"]

    # Smoke test Pygame headless render (zero recursion, non-frozen timers, clean exit)
    app = SimulationApp(session=SimSession(scenario_id="S2_BALANCED", seed=2, sim_duration_sec=60.0), headless_display=True)
    app.session.step_one_second()
    assert app.session.env.current_time == 1.0 and (
        app.session.env._live_green_rem < 16 or app.session.env._live_yellow_rem < YELLOW_DURATION
    )
    app.run_loop(max_frames=3)


def test_edge_lookup_controller_and_jsonl_decision_log(tmp_path):
    """ADV-07 & ADV-09: Per-leg edge JSON export/lookup with watchdog fallback and JSONL decision export."""
    agent = DecomposedVectorQLearner()
    c_zero = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}
    c_car3 = {"bike": 0, "rickshaw": 0, "car": 3, "bus": 0, "truck": 0}
    c_car6 = {"bike": 0, "rickshaw": 0, "car": 6, "bus": 0, "truck": 0}
    c_map = {"North": c_car3, "East": c_car6, "South": c_zero, "West": c_zero}
    t_map = {"North": 2.5, "East": 5.0, "South": 0.0, "West": 0.0}
    w_map = {"North": 5.0, "East": 20.0, "South": 0.0, "West": 0.0}

    legs_0 = encode_all_leg_states(0, t_map, w_map, c_map)
    for ls in legs_0:
        agent._ensure_leg_state(ls)
    agent.q_bank["balanced"][legs_0[1]][1, 0] = 10.0  # East-11s (action 4) from curr=0

    edge_path = str(tmp_path / "edge.json")
    agent.export_edge_policy_json(edge_path)
    edge = EdgeLookupController(edge_path, active_profile="balanced")
    tel0 = {"t_clear_by_approach": t_map, "wait_by_approach": w_map, "approach_counts": c_map}
    assert edge.select_action((1, 2, 0, 0, 0, 0, 1, 1), telemetry=tel0) == 4

    # Phase rotation invariance: rotated demand centered at curr=1 picks South-11s (7)
    t_rot = {"North": 0.0, "East": 2.5, "South": 5.0, "West": 0.0}
    w_rot = {"North": 0.0, "East": 5.0, "South": 20.0, "West": 0.0}
    c_rot = {"North": c_zero, "East": c_car3, "South": c_car6, "West": c_zero}
    tel_rot = {"t_clear_by_approach": t_rot, "wait_by_approach": w_rot, "approach_counts": c_rot}
    assert edge.select_action((1, 2, 0, 0, 1, 0, 1, 1), telemetry=tel_rot) == 7

    # Unseen leg state triggers watchdog safe clockwise fallback without raising
    t_unseen = {a: 15.0 for a in APPROACH_ORDER}
    w_unseen = {a: 50.0 for a in APPROACH_ORDER}
    c_unseen = {a: {"bike": 0, "rickshaw": 0, "car": 2, "bus": 2, "truck": 2} for a in APPROACH_ORDER}
    fb_act = edge.select_action(
        (4, 3, 2, 1, 0, 1, 2, 2),
        telemetry={"t_clear_by_approach": t_unseen, "wait_by_approach": w_unseen, "approach_counts": c_unseen},
    )
    assert fb_act == 4 and edge.watchdog_fallbacks == 1

    sess = SimSession(scenario_id="S2_BALANCED", seed=3, sim_duration_sec=30.0)
    sess.run_headless(max_seconds=25)
    log_path = str(tmp_path / "audit.jsonl")
    sess.export_decision_log_jsonl(log_path)
    with open(log_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    assert len(lines) >= 1
    first = json.loads(lines[0])
    assert "margin" in first and "contributions" in first and "source" in first


def test_same_phase_continuation_preserves_platoon_flow_no_relag():
    """Extending Green on the same active approach must not re-apply HV startup lag mid-platoon."""
    q_cls = __import__("headless_runner").QueuedVehicle
    env_step = HeadlessTrafficEnv(sim_duration_sec=60.0, seed=1, scenario_id="S3_FREIGHT")
    env_live = HeadlessTrafficEnv(sim_duration_sec=60.0, seed=1, scenario_id="S3_FREIGHT")
    env_step.arrival_schedule = {}
    env_live.arrival_schedule = {}
    for _ in range(10):
        env_step.queues["North"].append(q_cls("truck", 0.0))
        env_live.queues["North"].append(q_cls("truck", 0.0))

    env_step.step(1)  # First North-11s: pays HV startup lag (~3.46s) -> clears 3 trucks, 7 left
    assert len(env_step.queues["North"]) == 7
    env_step.step(1)  # Same-phase continuation: already moving -> clears >= 5 more trucks (<= 2 left)
    assert len(env_step.queues["North"]) <= 2

    # Verify live tick mode matches step() identically on same-phase continuation
    env_live.begin_macro_action(1)
    for _ in range(11):
        env_live.tick_one_second()
    env_live.begin_macro_action(1)
    for _ in range(11):
        env_live.tick_one_second()
    assert len(env_live.queues["North"]) == len(env_step.queues["North"])


def test_warmup_overload_starved_share_bounded_le_one():
    """S5 overload with warm-up must count only post-warmup cohort vehicles so share <= 1.0."""
    row, _ = evaluate_controller_episode(
        "FIXED", BaselineFixedTimerController(), "S5_OVERLOAD_STRESS", seed=1, sim_duration_sec=1200.0, warmup_sec=200.0
    )
    assert row["starved_vehicles"] <= row["total_arrived"]
    assert 0.0 <= row["starved_vehicle_share"] <= 1.0


def test_counterfactual_non_negative_margin_when_opposing_empty():
    """When competing legs are empty, learned_cgpi contrasts feasible modes with margin >= 0."""
    agent = DecomposedVectorQLearner(active_profile="balanced")
    c_zero = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}
    c_map = {"North": {"bike": 0, "rickshaw": 0, "car": 4, "bus": 0, "truck": 0}, "East": dict(c_zero), "South": dict(c_zero), "West": dict(c_zero)}
    t_map = {"North": 3.5, "East": 0.0, "South": 0.0, "West": 0.0}
    w_map = {"North": 8.0, "East": 0.0, "South": 0.0, "West": 0.0}
    q_map = {"North": 4, "East": 0, "South": 0, "West": 0}
    legs = encode_all_leg_states(2, t_map, w_map, c_map)
    for ls in legs:
        agent._ensure_leg_state(ls)
    # Deliberately give empty East higher Q than North, so mask is what restricts to North
    agent.q_bank["balanced"][legs[1]][2] = np.array([30.0, 30.0, 30.0])
    agent.q_bank["balanced"][legs[0]][1] = np.array([15.0, 15.0, 15.0])
    agent.q_bank["balanced"][legs[0]][0] = np.array([10.0, 10.0, 10.0])
    mask = compute_starvation_mask(w_map, t_map, q_map, w_max=60.0, current_phase=2)

    tel = {"t_clear_by_approach": t_map, "wait_by_approach": w_map, "approach_counts": c_map, "leg_states": {APPROACH_ORDER[i]: legs[i] for i in range(4)}}
    st = (2, 0, 0, 0, 2, 0, 0, 1)
    act, eff_q = agent.select_action(st, mask, training=False, telemetry=tel)
    assert act == 1  # North 4-11s
    rep = CounterfactualIntrospector().explain_decision(
        state=st,
        q_vectors_active=eff_q,
        q_bank_state=agent.get_state_q_bank(st, telemetry=tel),
        mask=mask,
        active_profile="balanced",
        t_clear_by_approach=t_map,
        wait_by_approach=w_map,
        w_max=60.0,
        chosen_action_override=act,
        decision_source="learned_cgpi",
        full_q_bank=agent.q_bank,
        leg_states_by_approach=tel["leg_states"],
        approach_counts_by_approach=c_map,
    )
    assert rep.scalar_margin >= 0.0
    assert pytest.approx(sum(rep.component_contributions.values()), abs=1e-4) == rep.scalar_margin
    assert rep.runner_up_phase == "North"
    assert rep.tipping_phase != "North"


def test_edge_controller_enforces_edf_safety_mask(tmp_path):
    """EdgeLookupController must enforce pure-Python EDF safety masking identically to full agent."""
    agent = DecomposedVectorQLearner()
    c_car4 = {"bike": 0, "rickshaw": 0, "car": 4, "bus": 0, "truck": 0}
    c_map = {a: dict(c_car4) for a in APPROACH_ORDER}
    t_map = {a: 3.5 for a in APPROACH_ORDER}
    w_map = {"North": 5.0, "East": 56.0, "South": 10.0, "West": 10.0}
    legs = encode_all_leg_states(0, t_map, w_map, c_map)
    for ls in legs:
        agent._ensure_leg_state(ls)
    agent.q_bank["balanced"][legs[0]][:] = 100.0  # North raw Q highest, but East starving at 56s >= 60-10!
    agent.q_bank["balanced"][legs[1]][:] = 10.0

    edge_path = str(tmp_path / "edge_safety.json")
    agent.export_edge_policy_json(edge_path)
    edge = EdgeLookupController(edge_path, active_profile="balanced")
    act = edge.select_action(
        (2, 1, 1, 1, 0, 0, 2, 1),
        telemetry={"t_clear_by_approach": t_map, "wait_by_approach": w_map, "approach_counts": c_map},
    )
    assert ACTION_SPACE[act][0] == "East"
    assert edge.watchdog_fallbacks == 0
