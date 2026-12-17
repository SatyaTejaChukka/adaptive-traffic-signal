"""
Typed controller protocol and lightweight compatibility adapters bridging
`HeadlessTrafficEnv`, `DecomposedVectorQLearner`, and `EdgeLookupController` to Phase B2 schemas
without modifying existing evaluation benchmarks or duplicated physics.
"""

from typing import Any, Dict, Optional, Protocol, Tuple
import numpy as np

from config import ACTION_SPACE, APPROACH_ORDER, ENABLE_STARVATION_MASK, MAX_GREEN_DURATION, PCU_WEIGHTS, STARVATION_WAIT_THRESHOLD
from rl_agent import DecomposedVectorQLearner, EdgeLookupController, compute_starvation_mask, is_starvation_mask_active
from seepagerl.control.shield import LegalPhaseShield
from seepagerl.environment.types import (
    EpisodeOutcomeSummary,
    ExecutedAction,
    Observation,
    RequestedAction,
    SignalState,
    StepOutcome,
    StepResult,
)


class SignalController(Protocol):
    """Contract all signal control policies satisfy over boundary `Observation` inputs."""

    def propose_action(self, obs: Observation) -> RequestedAction:
        ...


class VectorPolicyAdapter:
    """Wraps `DecomposedVectorQLearner` or `EdgeLookupController` behind `SignalController`."""

    def __init__(self, policy: Any, enable_edf_mask: bool = ENABLE_STARVATION_MASK) -> None:
        if not isinstance(policy, (DecomposedVectorQLearner, EdgeLookupController)):
            raise TypeError(f"Unsupported policy type: {type(policy)!r}")
        self.policy = policy
        self.enable_edf_mask = bool(enable_edf_mask)

    def _obs_to_telemetry(self, obs: Observation) -> Dict[str, Any]:
        return {
            "t_clear_by_approach": dict(obs.clearance_sec_by_approach),
            "wait_by_approach": dict(obs.max_wait_sec_by_approach),
            "approach_counts": {k: dict(v) for k, v in obs.queue_counts_by_approach.items()},
            "leg_states": dict(obs.leg_states),
            "pair_states": dict(obs.pair_states),
        }

    def propose_unmasked(self, obs: Observation) -> RequestedAction:
        """Evaluates raw policy preference prior to the heuristic EDF mask."""
        tel = self._obs_to_telemetry(obs)
        st = obs.global_state_tuple
        if isinstance(self.policy, DecomposedVectorQLearner):
            act, _ = self.policy.select_action(st, np.zeros(len(ACTION_SPACE)), training=False, telemetry=tel)
            weights = tuple(float(v) for v in self.policy.active_weights)
        else:
            prev_flag = self.policy.enable_starvation_mask
            self.policy.enable_starvation_mask = False
            try:
                act = self.policy.select_action(st, telemetry=tel)
            finally:
                self.policy.enable_starvation_mask = prev_flag
            weights = tuple(float(v) for v in self.policy.active_weights)

        app, phase_i, green_s = ACTION_SPACE[int(act)]
        return RequestedAction(
            action_idx=int(act),
            target_approach=app,
            phase_idx=int(phase_i),
            max_green_sec=int(green_s),
            active_weights=weights,  # type: ignore[arg-type]
            policy_source="learned_cgpi",
        )

    def propose_action(self, obs: Observation) -> RequestedAction:
        """Evaluates the EDF-constrained policy decision using strictly `Observation` fields."""
        tel = self._obs_to_telemetry(obs)
        st = obs.global_state_tuple
        q_counts = {a: sum(obs.queue_counts_by_approach[a].values()) for a in APPROACH_ORDER}
        mask = compute_starvation_mask(
            wait_by_approach=tel["wait_by_approach"],
            t_clear_by_approach=tel["t_clear_by_approach"],
            q_count_by_approach=q_counts,
            w_max=STARVATION_WAIT_THRESHOLD,
            enable_mask=self.enable_edf_mask,
            current_phase=st[4],
        )
        mask_active = is_starvation_mask_active(mask, q_counts)

        if isinstance(self.policy, DecomposedVectorQLearner):
            act, _ = self.policy.select_action(st, mask, training=False, telemetry=tel)
            weights = tuple(float(v) for v in self.policy.active_weights)
        else:
            prev_flag = self.policy.enable_starvation_mask
            self.policy.enable_starvation_mask = self.enable_edf_mask
            try:
                act = self.policy.select_action(st, telemetry=tel)
            finally:
                self.policy.enable_starvation_mask = prev_flag
            weights = tuple(float(v) for v in self.policy.active_weights)

        app, phase_i, green_s = ACTION_SPACE[int(act)]
        return RequestedAction(
            action_idx=int(act),
            target_approach=app,
            phase_idx=int(phase_i),
            max_green_sec=int(green_s),
            active_weights=weights,  # type: ignore[arg-type]
            policy_source="edf_heuristic_override" if mask_active else "learned_cgpi",
        )


class HeadlessEnvContractAdapter:
    """
    Wraps an existing `HeadlessTrafficEnv` behind strict `Observation` / `StepResult`
    boundary objects so simulator truth remains hidden from policies.
    """

    def __init__(self, env: Any, shield: Optional[LegalPhaseShield] = None) -> None:
        self.env = env
        self.shield = shield or LegalPhaseShield(
            timing=getattr(getattr(env, "_signal_automaton", None), "timing", None),
            conflicts=getattr(getattr(env, "_signal_automaton", None), "conflicts", None),
        )
        self._last_obs: Optional[Observation] = None

    def _build_observation(self, state: Tuple[int, ...], telemetry: Dict[str, Any]) -> Observation:
        env = self.env
        sig_obj = getattr(env, "_signal_automaton", None)
        if sig_obj is not None:
            sig = sig_obj.state
        else:
            color = "YELLOW" if env.is_yellow else ("ALL_RED" if getattr(env, "is_all_red", 0) else "GREEN")
            sig = SignalState(
                current_approach=APPROACH_ORDER[env.current_phase],
                phase_idx=int(env.current_phase),
                color=color,  # type: ignore[arg-type]
                yellow_rem_sec=int(env._live_yellow_rem),
                all_red_rem_sec=int(env._live_all_red_rem),
                green_rem_sec=int(env._live_green_rem),
                green_elapsed_sec=int(env._live_green_elapsed),
                max_green_sec=MAX_GREEN_DURATION,
                green_min_sec=int(getattr(env, "_live_min_green", 0)),
            )
        counts = {a: dict(c) for a, c in telemetry["approach_counts"].items()}
        pcu = {
            a: round(sum(cnt.get(k, 0) * PCU_WEIGHTS[k] for k in PCU_WEIGHTS), 4)
            for a, cnt in counts.items()
        }
        return Observation(
            sim_time_sec=float(env.current_time),
            signal_state=sig,
            global_state_tuple=state,  # type: ignore[arg-type]
            queue_counts_by_approach=counts,
            estimated_pcu_by_approach=pcu,
            max_wait_sec_by_approach=dict(telemetry["wait_by_approach"]),
            clearance_sec_by_approach=dict(telemetry["t_clear_by_approach"]),
            leg_states=dict(telemetry.get("leg_states", {})),
            pair_states=dict(telemetry.get("pair_states", {})),
            observation_confidence=1.0,
        )

    def observe(self) -> Observation:
        state, telemetry = self.env.get_state_and_telemetry()
        self._last_obs = self._build_observation(state, telemetry)
        return self._last_obs

    def step_contract(
        self,
        requested: RequestedAction,
        unmasked_action_idx: Optional[int] = None,
        active_profile: str = "balanced",
    ) -> Tuple[ExecutedAction, StepResult]:
        obs_now = self._last_obs if self._last_obs is not None else self.observe()
        shield_check = self.shield.check_request(requested, obs_now.signal_state)
        if not shield_check.allowed:
            raise ValueError(f"LegalPhaseShield blocked action {requested.action_idx}: {shield_check.blocked_reason}")
        prev_phase = obs_now.signal_state.phase_idx
        app, target_p, green_s = ACTION_SPACE[requested.action_idx]
        switched = target_p != prev_phase
        intergreen = float(self.env.yellow_duration + self.env.all_red_duration) if switched else 0.0

        req_raw = int(unmasked_action_idx if unmasked_action_idx is not None else requested.action_idx)
        overridden = req_raw != requested.action_idx
        reason = requested.policy_source if overridden else ""

        executed = ExecutedAction(
            action_idx=int(requested.action_idx),
            target_approach=app,
            phase_idx=int(target_p),
            requested_action_idx=req_raw,
            green_budget_sec=int(green_s),
            intergreen_sec=intergreen,
            overridden=overridden,
            override_reason=reason,
        )

        wasted_before = float(self.env.wasted_green_approach_sec)
        discharged_before = dict(self.env.class_discharged_counts)
        next_st, r_vec, done, next_tel = self.env.step(
            executed.action_idx,
            mask_active=(requested.policy_source == "edf_heuristic_override"),
            active_profile=active_profile,
        )
        discharged_delta = {
            k: int(self.env.class_discharged_counts.get(k, 0) - discharged_before.get(k, 0))
            for k in self.env.params.pcu_weights
        }
        wasted_delta = max(0.0, float(self.env.wasted_green_approach_sec) - wasted_before)
        next_obs = self._build_observation(next_st, next_tel)
        self._last_obs = next_obs

        res = StepResult(
            observation=next_obs,
            outcome=StepOutcome(
                elapsed_dt_sec=float(self.env.last_step_dt),
                discharged_counts=discharged_delta,
                wasted_green_sec=wasted_delta,
                phase_switched=switched,
            ),
            vector_reward=(float(r_vec[0]), float(r_vec[1]), float(r_vec[2])),
            done=bool(done),
            terminal_reason="horizon" if done else "running",
        )
        return executed, res

    def summarize_episode(self) -> EpisodeOutcomeSummary:
        m = self.env.get_episode_metrics()
        return EpisodeOutcomeSummary(
            total_vehicles_arrived=m.total_vehicles_arrived,
            total_vehicles_discharged=m.total_vehicles_discharged,
            residual_queue_count=m.residual_queue_count,
            mean_delay_sec=m.mean_delay_sec,
            mean_delay_uncensored_sec=m.mean_delay_uncensored_sec,
            w_95_sec=m.w_95_sec,
            w_max_sec=m.w_max_sec,
            throughput_veh_per_sec=m.throughput_veh_per_sec,
            wasted_green_ratio=m.wasted_green_ratio,
            starvation_violations=m.starvation_violations,
            starved_vehicles_count=m.starved_vehicles_count,
            starved_vehicle_share=m.starved_vehicle_share,
            decisions_count=m.decisions_count,
            mask_activations=m.mask_activations,
        )
