"""
Phase B2 package contract and schema validation tests (`src/seepagerl`).
"""

import pytest

from config import APPROACH_ORDER, MODEL_PATH
from headless_runner import HeadlessTrafficEnv
from rl_agent import DecomposedVectorQLearner
from seepagerl import (
    ApproachConflictConfig,
    HeadlessEnvContractAdapter,
    PreferenceWeightConfig,
    ScenarioConfig,
    SeedPartitionConfig,
    SeepagePhysicsConfig,
    SignalTimingConfig,
    VectorPolicyAdapter,
    validate_runtime_config,
)


def test_runtime_config_passes_schema_validation():
    validated = validate_runtime_config()
    assert validated["physics"].s_burst_veh_per_sec > 0.0
    assert validated["timing"].w_target_sec == 60.0
    assert len(validated["scenarios"]) == 5
    assert len(validated["profiles"]) == 4


def test_config_schemas_reject_invalid_inputs():
    with pytest.raises(ValueError):
        SeepagePhysicsConfig(s_burst_veh_per_sec=-1.0)
    with pytest.raises(ValueError):
        SeepagePhysicsConfig(alpha_max=1.25)
    with pytest.raises(ValueError):
        SeepagePhysicsConfig(pcu_weights={"car": 0.0})

    with pytest.raises(ValueError):
        SignalTimingConfig(green_mode_specs=((10, 6, True, "bad"),))
    with pytest.raises(ValueError):
        SignalTimingConfig(yellow_duration_sec=-1)
    with pytest.raises(ValueError):
        SignalTimingConfig(lookahead_margin_sec=70.0, w_target_sec=60.0)

    with pytest.raises(ValueError):
        ApproachConflictConfig(phase_active_map=(("North", "South"),))

    with pytest.raises(ValueError):
        ScenarioConfig(
            scenario_id="BAD",
            arrival_prob_ns_per_sec=0.1,
            arrival_prob_ew_per_sec=0.1,
            class_probs={"bike": 0.8, "car": 0.5},
        )
    with pytest.raises(ValueError):
        ScenarioConfig(
            scenario_id="BAD2",
            arrival_prob_ns_per_sec=1.5,
            arrival_prob_ew_per_sec=0.1,
            class_probs={"car": 1.0},
        )

    with pytest.raises(ValueError):
        SeedPartitionConfig(train_seeds=(1, 2), val_seeds=(2, 3), test_seeds=(4, 5))

    with pytest.raises(ValueError):
        PreferenceWeightConfig(profile_name="zero", weights=(0.0, 0.0, 0.0))


def test_contract_adapter_hides_truth_and_matches_headless():
    agent = DecomposedVectorQLearner()
    try:
        agent.load(MODEL_PATH)
    except FileNotFoundError:
        pass

    env_a = HeadlessTrafficEnv(sim_duration_sec=90.0, seed=5, scenario_id="S2_BALANCED")
    env_b = HeadlessTrafficEnv(sim_duration_sec=90.0, seed=5, scenario_id="S2_BALANCED")
    # Mutate future arrival schedule strictly > t=0 in env_b; policy obs at t=0 must be identical
    env_b.arrival_schedule = {t: [("North", "truck", "straight")] * 3 for t in range(1, 90)}

    adapter_a = HeadlessEnvContractAdapter(env_a)
    adapter_b = HeadlessEnvContractAdapter(env_b)
    ctrl = VectorPolicyAdapter(agent)

    obs_a = adapter_a.observe()
    obs_b = adapter_b.observe()
    assert obs_a == obs_b
    for secret_attr in ("arrival_schedule", "_jitter_schedule", "from_eval_cohort"):
        assert not hasattr(obs_a, secret_attr)

    done = False
    while not done:
        req = ctrl.propose_action(obs_a)
        unmasked = ctrl.propose_unmasked(obs_a)
        assert req.target_approach in APPROACH_ORDER
        executed, step_res = adapter_a.step_contract(req, unmasked_action_idx=unmasked.action_idx)
        assert executed.phase_idx in (0, 1, 2, 3)
        obs_a = step_res.observation
        done = step_res.done

    summary = adapter_a.summarize_episode()
    assert summary.total_vehicles_discharged + summary.residual_queue_count == summary.total_vehicles_arrived


def test_edge_lookup_controller_adapter_parity(tmp_path):
    """EdgeLookupController also conforms to VectorPolicyAdapter with deterministic decisions."""
    from rl_agent import EdgeLookupController

    agent = DecomposedVectorQLearner()
    try:
        agent.load(MODEL_PATH)
    except FileNotFoundError:
        pytest.skip("Trained model weights not present for parity fixture")

    edge_path = str(tmp_path / "edge_b2.json")
    agent.export_edge_policy_json(edge_path)
    edge_ctrl = EdgeLookupController(edge_path, active_profile="balanced")

    env = HeadlessTrafficEnv(sim_duration_sec=60.0, seed=3, scenario_id="S2_BALANCED")
    adapter = HeadlessEnvContractAdapter(env)
    pol_full = VectorPolicyAdapter(agent)
    pol_edge = VectorPolicyAdapter(edge_ctrl)

    obs = adapter.observe()
    r_full = pol_full.propose_action(obs)
    r_edge = pol_edge.propose_action(obs)
    assert r_full.action_idx == r_edge.action_idx
    assert r_full.policy_source == r_edge.policy_source
