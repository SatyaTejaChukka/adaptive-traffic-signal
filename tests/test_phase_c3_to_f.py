"""Unit and integration verification across Phases C3, D, E, and F."""

from dataclasses import replace
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from rl_state import SeepageParams
from seepagerl.analysis.counterfactual import explain_morl_decision
from seepagerl.analysis.figures import generate_run_figures
from seepagerl.analysis.statistics import summarize_paired_comparison
from seepagerl.control.baselines import (
    ContinuousDQNPolicy,
    FixedTimePolicy,
    LongestQueueProxyPolicy,
    WebsterFixedPolicy,
)
from seepagerl.control.fairness import HeuristicEDFScheduler
from seepagerl.control.features import E0CountPCUEncoder, E1PairwiseFRAPEncoder, E2ContinuousEncoder
from seepagerl.control.morl import PairwiseFRAPSMDPController, TabularE0SMDPController, V6EdgePolicyController
from seepagerl.control.objectives import (
    compute_unbiased_smdp_cost_reward,
    effective_smdp_discount,
    resolve_profile_name,
)
from seepagerl.environment.simulator import TrafficIntersectionSimulator
from seepagerl.experiments.evaluate import evaluate_controller_on_episode
from seepagerl.experiments.manifest import create_run_dir, write_run_manifest
from seepagerl.experiments.protocol import ExperimentProtocolConfig
from seepagerl.experiments.train import step_unbiased_cost
from seepagerl.model.calibration import CalibrationSample, fit_seepage_parameters
from seepagerl.model.seepage import SeepageClearancePredictor, compute_seepage_clear_time


def _has_sumo_stack() -> bool:
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        sumo_bin = shutil.which("sumo")
        if sumo_bin:
            sumo_home = str(Path(sumo_bin).resolve().parent.parent)
    if sumo_home:
        tools_dir = str(Path(sumo_home).expanduser() / "tools")
        if Path(tools_dir).is_dir() and tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)

    try:
        has_tools = (
            importlib.util.find_spec("sumolib") is not None
            and importlib.util.find_spec("traci") is not None
        )
        if not has_tools:
            return False
        return bool(shutil.which("sumo") or importlib.util.find_spec("sumo") is not None)
    except ValueError:
        return False


def test_c3_predictor_distribution_and_parameter_calibration():
    true_params = replace(
        SeepageParams(),
        s_burst=2.6,
        s_sat=1.45,
        alpha_max=0.55,
        tau_lag_max=2.2,
        beta_block=1.1,
    )
    samples = []
    mixes = [
        {"bike": 8, "rickshaw": 2, "car": 2, "bus": 0, "truck": 0},
        {"bike": 3, "rickshaw": 1, "car": 4, "bus": 1, "truck": 1},
        {"bike": 1, "rickshaw": 0, "car": 3, "bus": 2, "truck": 1},
        {"bike": 6, "rickshaw": 1, "car": 1, "bus": 0, "truck": 1},
    ]
    for idx in range(20):
        cnt = mixes[idx % len(mixes)]
        red_s = float(10 + (idx % 3) * 7)
        t_obs, _ = compute_seepage_clear_time(cnt, red_s, params=true_params)
        split = "train" if idx < 14 else "val"
        samples.append(CalibrationSample(f"s_{idx}", split, "mix", cnt, red_s, t_obs))

    res = fit_seepage_parameters(samples, init_params=SeepageParams())
    assert res.converged
    assert res.val_fit.rmse_sec < 0.05
    assert res.val_fit.r2 > 0.99

    pred = SeepageClearancePredictor(params=true_params)
    dist = pred.predict_distribution({"bike": 6, "car": 3, "truck": 1}, red_elapsed_sec=15.0, seed=9)
    assert dist.p10_sec <= dist.p50_sec <= dist.p90_sec


def test_d1_d2_d4_encoders_unbiased_objectives_and_fairness_decoupling():
    # D1: Encoders rely exclusively on Observation (blind to hidden arrival/jitter mutations)
    s1 = TrafficIntersectionSimulator(sim_duration_sec=90.0, seed=3)
    s2 = TrafficIntersectionSimulator(sim_duration_sec=90.0, seed=3)
    s2.arrival_schedule = {t: [("North", "truck", "straight")] for t in range(1, 90)}
    o1, o2 = s1.get_observation(), s2.get_observation()
    e0, e1, e2 = E0CountPCUEncoder(), E1PairwiseFRAPEncoder(), E2ContinuousEncoder()
    assert e0.encode(o1) == e0.encode(o2)
    assert e1.encode(o1) == e1.encode(o2)
    assert np.allclose(e2.encode(o1), e2.encode(o2))

    # D2: Extending idle green cannot gain positive reward; SMDP discount matches exact power law
    r_short = compute_unbiased_smdp_cost_reward(0.0, 0.0, 0.0, 0.0, False, 0.0, elapsed_dt_sec=6.0)
    r_long = compute_unbiased_smdp_cost_reward(0.0, 0.0, 0.0, 0.0, False, 0.0, elapsed_dt_sec=16.0)
    assert np.allclose(r_short, 0.0) and np.allclose(r_long, 0.0)
    r_congested = compute_unbiased_smdp_cost_reward(30.0, 40.0, 20.0, 0.0, True, 25.0, elapsed_dt_sec=10.0)
    assert np.all(r_congested < 0.0)
    assert math.isclose(effective_smdp_discount(10.0, gamma=0.90, dt_ref_sec=5.0), 0.81, rel_tol=1e-9)

    # Profile rename Decision 5 check
    assert resolve_profile_name("emergency_corridor") == ("heavy_freight_priority", True)
    assert resolve_profile_name("heavy_freight_priority") == ("heavy_freight_priority", False)

    # D4: EDF scheduler logs explicit case_a override and infeasible Case C relaxation
    s_starved = TrafficIntersectionSimulator(sim_duration_sec=90.0, seed=1)
    s_starved.inject_vehicles("North", "car", count=1)
    s_starved.inject_vehicles("West", "car", count=2)
    s_starved.queues["West"][0].wait_time = 52.0
    sched = HeuristicEDFScheduler()
    dec = sched.evaluate(s_starved.get_observation())
    assert dec.edf_active is True
    assert dec.reason == "case_a_deadline_critical"
    assert all(a // 3 == 3 for a in dec.feasible_action_indices)

    s_infeasible = TrafficIntersectionSimulator(sim_duration_sec=90.0, seed=1)
    for app in ("East", "South", "West"):
        s_infeasible.inject_vehicles(app, "truck", count=4)
        s_infeasible.queues[app][0].wait_time = 45.0
    dec_inf = sched.evaluate(s_infeasible.get_observation())
    assert dec_inf.infeasible_relaxation is True
    assert dec_inf.reason == "case_c_infeasible_relaxation"


def test_e_baselines_morl_manifest_counterfactual_and_figures(tmp_path: Path):
    # Test every Phase D/E controller executes cleanly against step_unbiased_cost & evaluate_controller_on_episode
    sim = TrafficIntersectionSimulator(sim_duration_sec=60.0, seed=7)
    o = sim.get_observation()
    e0_ctrl = TabularE0SMDPController(seed=1)
    frap_ctrl = PairwiseFRAPSMDPController(seed=1)
    dqn_ctrl = ContinuousDQNPolicy(seed=1)

    for ctrl in (FixedTimePolicy(), WebsterFixedPolicy("S1_2W_SURGE"), LongestQueueProxyPolicy(), e0_ctrl, frap_ctrl, dqn_ctrl):
        prop = ctrl.act(o, training=False)
        assert 0 <= prop.action_idx < 12

    next_obs, r_vec, done, dt = step_unbiased_cost(sim, 0, False, "balanced")
    assert dt > 0.0 and np.all(r_vec <= 0.0)
    frap_ctrl.update(o, 0, r_vec, next_obs, dt, done)
    e0_ctrl.update(o, 0, r_vec, next_obs, dt, done)
    dqn_ctrl.observe_transition(o, 0, r_vec, next_obs, dt, done)

    # F1 Explanation identity: sum(contributions) == value_margin
    exp = explain_morl_decision(frap_ctrl, sim.get_observation())
    assert math.isclose(sum(exp.head_contributions.values()), exp.value_margin, abs_tol=1e-5)
    p10, p50, p90 = exp.conditional_clear_sec_p10_p50_p90
    assert p10 <= p50 <= p90

    # Manifest, stats & run-verified plotting in immutable temp dir
    proto = ExperimentProtocolConfig(run_id="test_run", num_train_episodes=4, train_seed_offsets=(0,))
    rdir = create_run_dir("test_run", base_dir=tmp_path)
    r_frap = evaluate_controller_on_episode(frap_ctrl, "PAIRWISE_FRAP_MORL", "S2_BALANCED", seed=1, sim_duration_sec=180.0, warmup_sec=30.0)
    r_fix = evaluate_controller_on_episode(FixedTimePolicy(), "FIXED", "S2_BALANCED", seed=1, sim_duration_sec=180.0, warmup_sec=30.0)
    df_b = pd.DataFrame([r_frap, r_fix])
    df_b.to_csv(rdir / "test_benchmark_results.csv", index=False)
    df_st = summarize_paired_comparison(df_b, reference_model="PAIRWISE_FRAP_MORL")
    df_st.to_csv(rdir / "paired_statistics.csv", index=False)
    m_path = write_run_manifest(rdir, proto, "pytest", {"test_benchmark_results": "test_benchmark_results.csv"})
    assert m_path.exists()
    figs = generate_run_figures(rdir)
    assert "fig_e_test_ablation" in figs and figs["fig_e_test_ablation"].exists()

    # F2: Edge V6 export/import parity + fail-closed corruption handling
    edge_file = rdir / "edge_v6.json"
    frap_ctrl.export_edge_policy_v6(str(edge_file))
    edge_ctrl = V6EdgePolicyController(str(edge_file))
    assert not edge_ctrl.failed_closed
    assert edge_ctrl.act(sim.get_observation()).action_idx == frap_ctrl.act(sim.get_observation()).action_idx
    bad_edge = rdir / "bad_edge.json"
    bad_edge.write_text('{"schema_version": "0.1"}', encoding="utf-8")
    fail_ctrl = V6EdgePolicyController(str(bad_edge))
    assert fail_ctrl.failed_closed
    assert "edge_fail_closed" in fail_ctrl.act(sim.get_observation()).policy_source


@pytest.mark.skipif(not _has_sumo_stack(), reason="Optional Eclipse SUMO / TraCI stack not installed")
def test_sumo_sublane_single_discharge_trial_executes():
    from seepagerl.model.validation import collect_sumo_discharge_trials

    samples = collect_sumo_discharge_trials(
        [{"sample_id": "unit_0", "split": "train", "regime": "2w_heavy", "counts": {"bike": 4, "rickshaw": 1, "car": 1, "bus": 0, "truck": 0}, "red_elapsed_sec": 12.0}],
        seed=55,
    )
    assert len(samples) == 1
    assert sum(samples[0].vehicle_counts.values()) == 6
    assert 1.0 <= samples[0].observed_clear_sec < 60.0
