"""Discrete one-second traffic intersection simulator with isolated RNG streams (Phase C1)."""

from __future__ import annotations

from dataclasses import replace
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    ACTION_SPACE,
    ALL_RED_DURATION,
    APPROACH_ORDER,
    GREEN_MODE_SPECS,
    TURN_PROBABILITIES,
    YELLOW_DURATION,
)
from rl_agent import compute_smdp_vector_reward
from rl_state import SeepageParams, StateTuple
from seepagerl.config.schema import SignalTimingConfig
from seepagerl.environment.arrivals import (
    ArrivalEvent,
    JitterMultiplier,
    build_arrival_and_jitter_schedules,
    sample_scenario_config,
)
from seepagerl.environment.discharge import (
    DischargeStateMap,
    discharge_one_second,
    init_green_discharge_state,
)
from seepagerl.environment.metrics import EpisodeMetrics, MetricsTracker, QueuedVehicle
from seepagerl.environment.observation import ObservationBuilder
from seepagerl.environment.signal import SignalAutomaton
from seepagerl.environment.types import Observation


class TrafficIntersectionSimulator:
    """Modular 1-second-tick intersection simulator with separated RNG streams and SignalAutomaton."""

    APPROACHES = APPROACH_ORDER

    def __init__(
        self,
        sim_duration_sec: float = 300.0,
        warmup_sec: float = 0.0,
        yellow_duration: float = float(YELLOW_DURATION),
        all_red_duration: float = float(ALL_RED_DURATION),
        seed: int = 1,
        scenario_id: str = "S2_BALANCED",
        params: SeepageParams = SeepageParams(),
        telemetry_params: Optional[SeepageParams] = None,
        record_timeseries: bool = False,
    ) -> None:
        self.sim_duration_sec = float(sim_duration_sec)
        self.warmup_sec = float(warmup_sec)
        self.yellow_duration = int(round(yellow_duration))
        self.all_red_duration = int(round(all_red_duration))
        self.seed = int(seed)
        self.scenario_id = scenario_id
        self.params = params
        self.telemetry_params = telemetry_params if telemetry_params is not None else params
        self.record_timeseries = record_timeseries

        self.arrival_rng = random.Random(self.seed)
        self.agent_rng = random.Random(self.seed + 10000)
        self.dynamics_rng = random.Random(self.seed + 20000)
        self.observation_rng = random.Random(self.seed + 30000)
        self._next_veh_id = 1

        self.metrics = MetricsTracker(params=self.params, approaches=self.APPROACHES)
        self.observation_builder = ObservationBuilder(
            telemetry_params=self.telemetry_params,
            observation_rng=self.observation_rng,
        )
        self.reset()

    @property
    def completed_vehicle_delays(self) -> List[float]:
        return self.metrics.completed_vehicle_delays

    @property
    def class_delays(self) -> Dict[str, List[float]]:
        return self.metrics.class_delays

    @property
    def class_discharged_counts(self) -> Dict[str, int]:
        return self.metrics.class_discharged_counts

    @property
    def total_arrived(self) -> int:
        return self.metrics.total_arrived

    @property
    def eval_arrived_vehicles(self) -> int:
        return self.metrics.eval_arrived_vehicles

    @property
    def wasted_green_approach_sec(self) -> float:
        return self.metrics.wasted_green_approach_sec

    @property
    def total_green_approach_sec(self) -> float:
        return self.metrics.total_green_approach_sec

    @property
    def starvation_events(self) -> int:
        return self.metrics.starvation_events

    @property
    def starved_vehicles_count(self) -> int:
        return self.metrics.starved_vehicles_count

    @property
    def queue_length_samples(self) -> List[int]:
        return self.metrics.queue_length_samples

    @property
    def mask_activations(self) -> int:
        return self.metrics.mask_activations

    @property
    def decisions_count(self) -> int:
        return self.metrics.decisions_count

    @decisions_count.setter
    def decisions_count(self, value: int) -> None:
        self.metrics.decisions_count = int(value)

    @property
    def timeseries(self) -> List[Dict[str, Any]]:
        return self.metrics.timeseries

    def _sample_scenario_config(self, t_sec: float) -> Dict[str, Any]:
        return sample_scenario_config(
            scenario_id=self.scenario_id,
            t_sec=t_sec,
            warmup_sec=self.warmup_sec,
            sim_duration_sec=self.sim_duration_sec,
        )

    def _build_arrival_and_jitter_schedules(
        self,
    ) -> Tuple[Dict[int, List[ArrivalEvent]], Dict[int, JitterMultiplier]]:
        return build_arrival_and_jitter_schedules(
            arrival_rng=self.arrival_rng,
            dynamics_rng=self.dynamics_rng,
            scenario_id=self.scenario_id,
            sim_duration_sec=self.sim_duration_sec,
            warmup_sec=self.warmup_sec,
            stochastic_jitter=self.params.stochastic_jitter,
        )

    def reset(self, new_seed: Optional[int] = None) -> None:
        if new_seed is not None:
            self.seed = int(new_seed)
        self.arrival_rng = random.Random(self.seed)
        self.agent_rng = random.Random(self.seed + 10000)
        self.dynamics_rng = random.Random(self.seed + 20000)
        self.observation_rng = random.Random(self.seed + 30000)
        self.observation_builder.observation_rng = self.observation_rng
        self._next_veh_id = 1

        self.current_time = 0.0
        self.current_phase = 0
        self.is_yellow = 0
        self.is_all_red = 0
        self.red_elapsed: Dict[str, float] = {app: 0.0 for app in self.APPROACHES}

        self.queues: Dict[str, List[QueuedVehicle]] = {app: [] for app in self.APPROACHES}
        self.arrival_schedule, self.jitter_schedule = self._build_arrival_and_jitter_schedules()
        self.metrics.reset()

        self._phase_discharge_state: DischargeStateMap = {}
        self._active_platoon_in_motion: bool = False
        self.last_step_dt: float = 0.0
        self._live_yellow_rem: int = 0
        self._live_all_red_rem: int = 0
        self._live_green_rem: int = 0
        self._live_min_green: int = 0
        self._live_green_elapsed: int = 0
        self._live_gap_out: bool = False
        self._live_target_phase: int = 0
        self._live_phase_switched: bool = True
        self._live_green_initialized: bool = False
        self._reset_signal_automaton()

    def _reset_signal_automaton(self) -> None:
        self._signal_automaton = SignalAutomaton(
            timing=replace(
                SignalTimingConfig(),
                yellow_duration_sec=int(self.yellow_duration),
                all_red_duration_sec=int(self.all_red_duration),
            )
        )
        self._sync_signal_automaton_to_legacy_fields()

    def _ensure_signal_automaton_timing(self) -> None:
        expected = (int(self.yellow_duration), int(self.all_red_duration))
        actual = (
            int(self._signal_automaton.timing.yellow_duration_sec),
            int(self._signal_automaton.timing.all_red_duration_sec),
        )
        if expected == actual:
            return
        if self.current_time != 0.0 or self.metrics.decisions_count != 0:
            raise RuntimeError("Signal clearance timing cannot change after an episode has started")
        self._reset_signal_automaton()

    def _sync_signal_automaton_to_legacy_fields(self) -> None:
        sig = self._signal_automaton.state
        self.current_phase = int(sig.phase_idx)
        self.is_yellow = int(sig.color == "YELLOW")
        self.is_all_red = int(sig.color == "ALL_RED")
        self._live_yellow_rem = int(sig.yellow_rem_sec)
        self._live_all_red_rem = int(sig.all_red_rem_sec)
        self._live_green_rem = int(sig.green_rem_sec)
        self._live_green_elapsed = int(sig.green_elapsed_sec)

    def inject_vehicles(
        self,
        approach: str,
        vehicle_class: str,
        count: int = 1,
        turn: Optional[str] = None,
    ) -> None:
        if approach not in self.queues:
            return
        in_eval = (self.warmup_sec <= 0.0) or (self.current_time >= self.warmup_sec)
        turn_choices = list(TURN_PROBABILITIES.keys())
        turn_weights = list(TURN_PROBABILITIES.values())
        for _ in range(count):
            chosen_turn = (
                turn if turn in TURN_PROBABILITIES
                else self.agent_rng.choices(turn_choices, weights=turn_weights, k=1)[0]
            )
            vid = self._next_veh_id
            self._next_veh_id += 1
            self.queues[approach].append(
                QueuedVehicle(
                    vehicle_class=vehicle_class,
                    arrival_time=self.current_time,
                    turn=chosen_turn,
                    from_eval_cohort=in_eval,
                    veh_id=vid,
                )
            )
            self.metrics.record_arrival(in_eval)

    def _spawn_scheduled_at(self, t_int: int) -> None:
        events = self.arrival_schedule.get(t_int)
        if not events:
            return
        in_eval = (self.warmup_sec <= 0.0) or (float(t_int) >= self.warmup_sec)
        for ev in events:
            if len(ev) == 3:
                app, v_cls, turn = ev
            else:
                app, v_cls = ev  # type: ignore[misc]
                turn = "straight"
            vid = self._next_veh_id
            self._next_veh_id += 1
            self.queues[app].append(
                QueuedVehicle(
                    vehicle_class=v_cls,
                    arrival_time=float(t_int),
                    turn=turn,
                    from_eval_cohort=in_eval,
                    veh_id=vid,
                )
            )
            self.metrics.record_arrival(in_eval)

    def _init_green_discharge_state(
        self,
        active_apps: Tuple[str, ...],
        red_before_green: float,
        t_start_int: int,
        continuation: bool = False,
    ) -> None:
        self._phase_discharge_state = init_green_discharge_state(
            queues=self.queues,
            active_apps=active_apps,
            red_before_green=red_before_green,
            t_start_int=t_start_int,
            params=self.params,
            jitter_schedule=self.jitter_schedule,
            existing_state=self._phase_discharge_state,
            continuation=continuation,
        )

    def _on_green_approach_tick(self, in_eval: bool) -> None:
        if in_eval:
            self.metrics.total_green_approach_sec += 1.0

    def _discharge_one_second(
        self,
        active_apps: Tuple[str, ...],
        t_now: float,
        discharged_step_counts: Dict[str, int],
    ) -> int:
        crossed, wasted_delta = discharge_one_second(
            queues=self.queues,
            phase_discharge_state=self._phase_discharge_state,
            active_apps=active_apps,
            params=self.params,
            t_now=t_now,
            warmup_sec=self.warmup_sec,
            discharged_step_counts=discharged_step_counts,
            on_eval_exit=self.metrics.record_vehicle_exit,
            on_green_approach_tick=self._on_green_approach_tick,
        )
        self.metrics.wasted_green_approach_sec += wasted_delta
        return crossed

    def _age_and_measure_tick(self, t_now: float) -> Tuple[float, float, float, float, float, float, float, float]:
        return self.metrics.age_and_measure_tick(
            queues=self.queues,
            t_now=t_now,
            warmup_sec=self.warmup_sec,
        )

    def _log_timeseries_tick(self, t_now: float, crossed_now: int, active_profile: str) -> None:
        if not self.record_timeseries:
            return
        self.metrics.log_timeseries_tick(
            queues=self.queues,
            t_now=t_now,
            current_phase=self.current_phase,
            is_yellow=self.is_yellow,
            is_all_red=self.is_all_red,
            crossed_now=crossed_now,
            active_profile=active_profile,
        )

    def get_state_and_telemetry(self) -> Tuple[StateTuple, Dict[str, Any]]:
        return self.observation_builder.build_state_and_telemetry(
            queues=self.queues,
            red_elapsed=self.red_elapsed,
            current_phase=self.current_phase,
            active_platoon_in_motion=self._active_platoon_in_motion,
        )

    def get_observation(self) -> Observation:
        state, telemetry = self.get_state_and_telemetry()
        return self.observation_builder.build_observation(
            sim_time_sec=self.current_time,
            signal_state=self._signal_automaton.state,
            state=state,
            telemetry=telemetry,
        )

    def step(
        self,
        action_idx: int,
        mask_active: bool = False,
        active_profile: str = "balanced",
        allow_gap_out: bool = True,
        green_override: Optional[int] = None,
    ) -> Tuple[StateTuple, np.ndarray, bool, Dict[str, Any]]:
        self._ensure_signal_automaton_timing()
        rem_episode_ticks = max(0, int(round(self.sim_duration_sec - self.current_time)))
        if rem_episode_ticks <= 0:
            self.last_step_dt = 0.0
            state_now, tel_now = self.get_state_and_telemetry()
            return state_now, np.zeros(3, dtype=np.float64), True, tel_now

        _, target_phase_int, action_green_dur = ACTION_SPACE[action_idx]
        min_g, _, mode_gap_out, _ = GREEN_MODE_SPECS[action_idx % 3]
        green_duration = int(green_override) if green_override is not None else int(action_green_dur)
        gap_out_enabled = bool(allow_gap_out and mode_gap_out)
        min_green_ticks = min(int(min_g), green_duration) if gap_out_enabled else green_duration
        phase_switched = target_phase_int != self.current_phase

        self._signal_automaton.request(
            action_idx,
            green_budget_override=green_override,
            allow_gap_out=gap_out_enabled,
        )
        self._sync_signal_automaton_to_legacy_fields()

        self.metrics.decisions_count += 1
        if mask_active:
            self.metrics.mask_activations += 1

        if phase_switched:
            self._active_platoon_in_motion = False

        yellow_req = self.yellow_duration if phase_switched else 0
        all_red_req = self.all_red_duration if phase_switched else 0
        yellow_ticks = min(yellow_req, rem_episode_ticks)
        all_red_ticks = min(all_red_req, max(0, rem_episode_ticks - yellow_ticks))
        green_ticks = min(green_duration, max(0, rem_episode_ticks - yellow_ticks - all_red_ticks))

        cum_q_pcu = 0.0
        cum_wait = 0.0
        cum_hv_wait = 0.0
        cum_comm_wait = 0.0
        cum_q_veh = 0.0
        cum_hv_veh = 0.0
        cum_comm_veh = 0.0
        max_wait_step = 0.0
        step_wasted_green = 0.0
        discharged_counts = {k: 0 for k in self.params.pcu_weights}

        def _acc(t_res: Tuple[float, float, float, float, float, float, float, float]) -> None:
            nonlocal cum_q_pcu, cum_wait, cum_hv_wait, cum_comm_wait
            nonlocal cum_q_veh, cum_hv_veh, cum_comm_veh, max_wait_step
            cum_q_pcu += t_res[0]
            cum_wait += t_res[1]
            cum_hv_wait += t_res[2]
            cum_comm_wait += t_res[3]
            cum_q_veh += t_res[4]
            cum_hv_veh += t_res[5]
            cum_comm_veh += t_res[6]
            max_wait_step = max(max_wait_step, t_res[7])

        # 1. Yellow change interval
        if phase_switched and yellow_ticks > 0:
            for _ in range(yellow_ticks):
                t_int = int(round(self.current_time))
                self._spawn_scheduled_at(t_int)
                _acc(self._age_and_measure_tick(float(t_int)))
                for app in self.APPROACHES:
                    self.red_elapsed[app] += 1.0
                self._log_timeseries_tick(float(t_int), 0, active_profile)
                self.current_time += 1.0
                self._signal_automaton.tick()
                self._sync_signal_automaton_to_legacy_fields()

        # 2. All-Red clearance interval
        if phase_switched and all_red_ticks > 0:
            for _ in range(all_red_ticks):
                t_int = int(round(self.current_time))
                self._spawn_scheduled_at(t_int)
                _acc(self._age_and_measure_tick(float(t_int)))
                for app in self.APPROACHES:
                    self.red_elapsed[app] += 1.0
                self._log_timeseries_tick(float(t_int), 0, active_profile)
                self.current_time += 1.0
                self._signal_automaton.tick()
                self._sync_signal_automaton_to_legacy_fields()

        # 3. Protected single-approach Green ticks with Early Gap-Out
        active_app = self.APPROACHES[self.current_phase]
        active_apps: Tuple[str, ...] = (active_app,)
        actual_green_ticks = 0

        if green_ticks > 0:
            red_before_green = self.red_elapsed[active_app]
            self.red_elapsed[active_app] = 0.0
            continuation = (not phase_switched) and (active_app in self._phase_discharge_state)
            self._init_green_discharge_state(
                active_apps,
                red_before_green,
                t_start_int=int(round(self.current_time)),
                continuation=continuation,
            )

            for _ in range(green_ticks):
                t_int = int(round(self.current_time))
                self._spawn_scheduled_at(t_int)
                wasted_before = self.metrics.wasted_green_approach_sec
                crossed_now = self._discharge_one_second(active_apps, float(t_int), discharged_counts)
                step_wasted_green += max(0.0, self.metrics.wasted_green_approach_sec - wasted_before)
                _acc(self._age_and_measure_tick(float(t_int)))
                for app in self.APPROACHES:
                    if app != active_app:
                        self.red_elapsed[app] += 1.0
                self._log_timeseries_tick(float(t_int), crossed_now, active_profile)
                self.current_time += 1.0
                actual_green_ticks += 1
                self._active_platoon_in_motion = len(self.queues[active_app]) > 0
                self._signal_automaton.tick()
                self._sync_signal_automaton_to_legacy_fields()
                if (
                    gap_out_enabled
                    and actual_green_ticks >= min_green_ticks
                    and len(self.queues[active_app]) == 0
                ):
                    self._signal_automaton.gap_out()
                    self._sync_signal_automaton_to_legacy_fields()
                    break

        actual_dt = float(yellow_ticks + all_red_ticks + actual_green_ticks)
        self.last_step_dt = actual_dt

        reward_vec = compute_smdp_vector_reward(
            discharged_counts_by_class=discharged_counts,
            cumulative_queue_pcu_sec=cum_q_pcu,
            cumulative_wait_sec=cum_wait,
            elapsed_dt=actual_dt,
            phase_switched=phase_switched,
            params=self.params,
            max_wait_sec=max_wait_step,
            cumulative_hv_wait_sec=cum_hv_wait,
            cumulative_commuter_wait_sec=cum_comm_wait,
            cumulative_queue_veh_sec=cum_q_veh,
            cumulative_hv_veh_sec=cum_hv_veh,
            cumulative_commuter_veh_sec=cum_comm_veh,
            wasted_green_sec=step_wasted_green,
        )

        done = self.current_time >= self.sim_duration_sec - 1e-9
        next_state, telemetry = self.get_state_and_telemetry()
        return next_state, reward_vec, done, telemetry

    def begin_macro_action(
        self,
        action_idx: int,
        mask_active: bool = False,
        allow_gap_out: bool = True,
        green_override: Optional[int] = None,
    ) -> None:
        self._ensure_signal_automaton_timing()
        _, target_phase_int, action_green_dur = ACTION_SPACE[action_idx]
        min_g, _, mode_gap_out, _ = GREEN_MODE_SPECS[action_idx % 3]
        green_duration = int(green_override) if green_override is not None else int(action_green_dur)
        gap_out_enabled = bool(allow_gap_out and mode_gap_out)
        phase_switched = target_phase_int != self.current_phase

        self._signal_automaton.request(
            action_idx,
            green_budget_override=green_override,
            allow_gap_out=gap_out_enabled,
        )
        self._sync_signal_automaton_to_legacy_fields()

        self.metrics.decisions_count += 1
        if mask_active:
            self.metrics.mask_activations += 1

        if phase_switched:
            self._active_platoon_in_motion = False

        self._live_target_phase = target_phase_int
        self._live_phase_switched = phase_switched
        self._live_min_green = min(int(min_g), green_duration) if gap_out_enabled else green_duration
        self._live_gap_out = gap_out_enabled
        self._live_green_initialized = False
        self._sync_signal_automaton_to_legacy_fields()

    def needs_decision(self) -> bool:
        return bool(self._signal_automaton.legal_action_indices())

    def tick_one_second(self, active_profile: str = "balanced") -> Dict[str, Any]:
        t_int = int(round(self.current_time))
        discharged = {k: 0 for k in self.params.pcu_weights}

        if self._live_yellow_rem > 0:
            self._spawn_scheduled_at(t_int)
            self._age_and_measure_tick(float(t_int))
            for app in self.APPROACHES:
                self.red_elapsed[app] += 1.0
            self._log_timeseries_tick(float(t_int), 0, active_profile)
            self.current_time += 1.0
            self._signal_automaton.tick()
            self._sync_signal_automaton_to_legacy_fields()
            return {"crossed": 0, "discharged": discharged}

        if self._live_all_red_rem > 0:
            self._spawn_scheduled_at(t_int)
            self._age_and_measure_tick(float(t_int))
            for app in self.APPROACHES:
                self.red_elapsed[app] += 1.0
            self._log_timeseries_tick(float(t_int), 0, active_profile)
            self.current_time += 1.0
            self._signal_automaton.tick()
            self._sync_signal_automaton_to_legacy_fields()
            return {"crossed": 0, "discharged": discharged}

        if self._live_green_rem > 0:
            active_app = self.APPROACHES[self.current_phase]
            active_apps: Tuple[str, ...] = (active_app,)

            if not self._live_green_initialized:
                red_before_green = self.red_elapsed[active_app]
                self.red_elapsed[active_app] = 0.0
                continuation = (not self._live_phase_switched) and (active_app in self._phase_discharge_state)
                self._init_green_discharge_state(
                    active_apps,
                    red_before_green,
                    t_start_int=t_int,
                    continuation=continuation,
                )
                self._live_green_initialized = True

            self._spawn_scheduled_at(t_int)
            crossed_now = self._discharge_one_second(active_apps, float(t_int), discharged)
            self._age_and_measure_tick(float(t_int))
            for app in self.APPROACHES:
                if app != active_app:
                    self.red_elapsed[app] += 1.0
            self._log_timeseries_tick(float(t_int), crossed_now, active_profile)
            self.current_time += 1.0
            self._active_platoon_in_motion = len(self.queues[active_app]) > 0
            self._signal_automaton.tick()
            self._sync_signal_automaton_to_legacy_fields()
            if (
                self._live_gap_out
                and self._live_green_elapsed >= self._live_min_green
                and len(self.queues[active_app]) == 0
            ):
                self._signal_automaton.gap_out()
                self._sync_signal_automaton_to_legacy_fields()
            return {"crossed": crossed_now, "discharged": discharged}

        return {"crossed": 0, "discharged": discharged}

    def get_episode_metrics(self) -> EpisodeMetrics:
        return self.metrics.summarize(
            queues=self.queues,
            current_time=self.current_time,
            warmup_sec=self.warmup_sec,
        )
