"""
High-Performance Unified Traffic Intersection Simulation Core (`SimCore` / `HeadlessTrafficEnv`)
and Training Engine for SeepageRL (`Seepage-Pairwise-FRAP-EDF`).

Fixes applied:
  - Conservation-exact Stage 1 -> Stage 2/3 transition in `_discharge_one_second` (zero time-leak)
  - Strict post-warmup cohort isolation (`from_eval_cohort`) across discharged, residual & wait metrics
  - Pre-scheduled CRN jitter on `arrival_rng` (controller-independent perturbation noise)
  - Exact SMDP continuation sync (`active_platoon_in_motion`) & terminal `done` transition gating
  - Normalized linear mean-wait reward accumulators + balanced `(scenario, profile)` coprime training
"""

from dataclasses import dataclass, field
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config import (
    ACTION_SPACE,
    ALL_RED_DURATION,
    ALPHA_INIT,
    ALPHA_MIN,
    APPROACH_ORDER,
    CANONICAL_PROFILES,
    ENABLE_STARVATION_MASK,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    GAMMA,
    GREEN_MODE_SPECS,
    MODEL_PATH,
    SCENARIO_CONFIGS,
    STARVATION_WAIT_THRESHOLD,
    TRAIN_SEEDS,
    TURN_PROBABILITIES,
    YELLOW_DURATION,
)
from rl_state import (
    SeepageParams,
    StateTuple,
    build_seepage_rl_state,
    compute_seepage_clear_time,
)
from rl_agent import (
    DecomposedVectorQLearner,
    compute_smdp_vector_reward,
    compute_starvation_mask,
    is_starvation_mask_active,
)


@dataclass
class QueuedVehicle:
    vehicle_class: str
    arrival_time: float
    turn: str = "straight"  # "left" | "straight" | "right"
    wait_time: float = 0.0
    starved_counted: bool = False
    from_eval_cohort: bool = True
    veh_id: int = 0


@dataclass
class EpisodeMetrics:
    total_vehicles_arrived: int = 0
    total_vehicles_discharged: int = 0
    residual_queue_count: int = 0
    total_delay_sec: float = 0.0
    mean_delay_sec: float = 0.0
    mean_delay_uncensored_sec: float = 0.0
    w_95_sec: float = 0.0
    w_max_sec: float = 0.0
    throughput_veh_per_sec: float = 0.0
    wasted_green_sec: float = 0.0
    wasted_green_ratio: float = 0.0
    starvation_violations: int = 0
    starved_vehicles_count: int = 0
    starved_vehicle_share: float = 0.0
    mean_queue_length: float = 0.0
    decisions_count: int = 0
    mask_activations: int = 0
    class_delay: Dict[str, float] = field(default_factory=dict)
    class_discharged: Dict[str, int] = field(default_factory=dict)


class HeadlessTrafficEnv:
    """
    Unified 1-second-tick discrete-time simulation core for a 4-way heterogeneous intersection
    using protected 4-phase split phasing with Yellow + All-Red clearance intervals.
    """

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
        # Allow blind robustness tests: physics uses `params`, agent perceives via `telemetry_params`
        self.telemetry_params = telemetry_params if telemetry_params is not None else params
        self.record_timeseries = record_timeseries

        self.arrival_rng = random.Random(self.seed)
        self.agent_rng = random.Random(self.seed + 10000)
        self._next_veh_id = 1

        self.reset()

    def _sample_scenario_config(self, t_sec: float) -> Dict[str, Any]:
        if self.scenario_id == "S4_REGIME_SHIFT":
            cfg_s4 = SCENARIO_CONFIGS["S4_REGIME_SHIFT"]
            frac = float(cfg_s4.get("shift_fraction", 0.5))
            shift_t = self.warmup_sec + frac * max(1.0, self.sim_duration_sec - self.warmup_sec)
            pre_id = str(cfg_s4.get("pre_regime", "S1_2W_SURGE"))
            post_id = str(cfg_s4.get("post_regime", "S3_FREIGHT"))
            return SCENARIO_CONFIGS[pre_id] if t_sec < shift_t else SCENARIO_CONFIGS[post_id]
        return SCENARIO_CONFIGS.get(self.scenario_id, SCENARIO_CONFIGS["S2_BALANCED"])

    def _build_arrival_and_jitter_schedules(
        self,
    ) -> Tuple[Dict[int, List[Tuple[str, str, str]]], Dict[int, Tuple[float, float, float]]]:
        """
        Pre-generates the entire episode arrival stream and stochastic discharge jitter multipliers
        from `self.arrival_rng` so CRN parity holds even under jitter perturbations.
        """
        rng = self.arrival_rng
        total_ticks = int(math.ceil(self.sim_duration_sec))
        turn_choices = list(TURN_PROBABILITIES.keys())
        turn_weights = list(TURN_PROBABILITIES.values())
        schedule: Dict[int, List[Tuple[str, str, str]]] = {}
        jitter_sched: Dict[int, Tuple[float, float, float]] = {}

        j = min(0.5, max(0.0, float(self.params.stochastic_jitter)))

        for t in range(total_ticks):
            cfg = self._sample_scenario_config(float(t))
            prob_ns = cfg["arrival_prob_ns"]
            prob_ew = cfg["arrival_prob_ew"]
            classes = list(cfg["class_probs"].keys())
            weights = list(cfg["class_probs"].values())
            events: List[Tuple[str, str, str]] = []

            for app in ("North", "South"):
                if rng.random() < prob_ns:
                    v_cls = rng.choices(classes, weights=weights, k=1)[0]
                    turn = rng.choices(turn_choices, weights=turn_weights, k=1)[0]
                    events.append((app, v_cls, turn))

            for app in ("East", "West"):
                if rng.random() < prob_ew:
                    v_cls = rng.choices(classes, weights=weights, k=1)[0]
                    turn = rng.choices(turn_choices, weights=turn_weights, k=1)[0]
                    events.append((app, v_cls, turn))

            if events:
                schedule[t] = events
            if j > 0.0:
                jitter_sched[t] = (
                    rng.uniform(1.0 - j, 1.0 + j),
                    rng.uniform(1.0 - j, 1.0 + j),
                    rng.uniform(1.0 - j, 1.0 + j),
                )

        return schedule, jitter_sched

    def reset(self, new_seed: Optional[int] = None) -> None:
        if new_seed is not None:
            self.seed = int(new_seed)
        self.arrival_rng = random.Random(self.seed)
        self.agent_rng = random.Random(self.seed + 10000)
        self._next_veh_id = 1

        self.current_time = 0.0
        self.current_phase = 0  # 0=North, 1=East, 2=South, 3=West
        self.is_yellow = 0
        self.is_all_red = 0
        self.red_elapsed = {app: 0.0 for app in self.APPROACHES}

        self.queues: Dict[str, List[QueuedVehicle]] = {app: [] for app in self.APPROACHES}
        self.arrival_schedule, self.jitter_schedule = self._build_arrival_and_jitter_schedules()

        # Evaluation metrics strictly gated by eval cohort when warmup_sec > 0
        self.completed_vehicle_delays: List[float] = []
        self.class_delays: Dict[str, List[float]] = {k: [] for k in self.params.pcu_weights}
        self.class_discharged_counts: Dict[str, int] = {k: 0 for k in self.params.pcu_weights}
        self.total_arrived = 0
        self.wasted_green_approach_sec = 0.0
        self.total_green_approach_sec = 0.0
        self.starvation_events = 0
        self.starved_vehicles_count = 0
        self.eval_arrived_vehicles = 0
        self.queue_length_samples: List[int] = []
        self.mask_activations = 0
        self.decisions_count = 0
        self.timeseries: List[Dict[str, Any]] = []

        # Per-green-phase discharge state (used identically by step() and live tick mode)
        self._phase_discharge_state: Dict[str, Dict[str, float]] = {}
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
        """Create the one-second signal state machine using this environment's timings."""
        from dataclasses import replace

        from seepagerl.config.schema import SignalTimingConfig
        from seepagerl.environment.signal import SignalAutomaton

        self._signal_automaton = SignalAutomaton(
            timing=replace(
                SignalTimingConfig(),
                yellow_duration_sec=int(self.yellow_duration),
                all_red_duration_sec=int(self.all_red_duration),
            )
        )
        self._sync_signal_automaton_to_legacy_fields()

    def _ensure_signal_automaton_timing(self) -> None:
        """Apply pre-episode timing overrides, rejecting unsafe mid-episode changes."""
        expected = (int(self.yellow_duration), int(self.all_red_duration))
        actual = (
            int(self._signal_automaton.timing.yellow_duration_sec),
            int(self._signal_automaton.timing.all_red_duration_sec),
        )
        if expected == actual:
            return
        if self.current_time != 0.0 or self.decisions_count != 0:
            raise RuntimeError("Signal clearance timing cannot change after an episode has started")
        self._reset_signal_automaton()

    def _sync_signal_automaton_to_legacy_fields(self) -> None:
        """Keep the existing renderer/API fields as a view of the automaton state."""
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
            self.total_arrived += 1
            if in_eval:
                self.eval_arrived_vehicles += 1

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
            self.total_arrived += 1
            if in_eval:
                self.eval_arrived_vehicles += 1

    def _init_green_discharge_state(
        self,
        active_apps: Tuple[str, ...],
        red_before_green: float,
        t_start_int: int,
        continuation: bool = False,
    ) -> None:
        if continuation and all(app in self._phase_discharge_state for app in active_apps):
            for app in list(self._phase_discharge_state.keys()):
                if app not in active_apps:
                    del self._phase_discharge_state[app]
            return

        self._phase_discharge_state = {}
        burst_mult, sat_mult, lag_mult = self.jitter_schedule.get(t_start_int, (1.0, 1.0, 1.0))

        for app in active_apps:
            queue = self.queues[app]
            counts = {k: 0 for k in self.params.pcu_weights}
            for v in queue:
                if v.vehicle_class in counts:
                    counts[v.vehicle_class] += 1
            _, bd = compute_seepage_clear_time(counts, red_before_green, self.params)
            self._phase_discharge_state[app] = {
                "seep_bikes_rem": float(int(round(bd["seeped_bikes"]))),
                "seep_ricks_rem": float(int(round(bd["seeped_ricks"]))),
                "burst_credit": 0.0,
                "lag_remaining": float(bd["t_lag"]) * lag_mult,
                "platoon_pcu_credit": 0.0,
                "s_burst_eff": float(self.params.s_burst) * burst_mult,
                "s_sat_eff": float(self.params.s_sat) * sat_mult,
            }

    def _discharge_one_second(
        self,
        active_apps: Tuple[str, ...],
        t_now: float,
        discharged_step_counts: Dict[str, int],
    ) -> int:
        """
        Executes 1 second of exact sequential 3-stage seepage + lag + strict-FIFO platoon discharge.
        Stage 2/3 never unlock until Stage 1 seep pool clears, and remaining intra-second
        time is computed exactly without credit double-counting.
        """
        in_eval = t_now >= self.warmup_sec
        eval_cohort_only = self.warmup_sec > 0.0
        total_crossed_now = 0

        for app in active_apps:
            st = self._phase_discharge_state[app]
            s_burst_eff = max(1e-6, float(st.get("s_burst_eff", self.params.s_burst)))
            s_sat_eff = max(1e-6, float(st.get("s_sat_eff", self.params.s_sat)))
            queue = self.queues[app]
            if in_eval:
                self.total_green_approach_sec += 1.0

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
                                    self._record_vehicle_exit(v, t_now + 1.0)
                                continue
                            if v.vehicle_class == "rickshaw" and st["seep_ricks_rem"] > 0:
                                st["seep_ricks_rem"] -= 1.0
                                burst_done += 1
                                crossed_this_app += 1
                                discharged_step_counts["rickshaw"] += 1
                                if in_eval and ((not eval_cohort_only) or v.from_eval_cohort):
                                    self._record_vehicle_exit(v, t_now + 1.0)
                                continue
                        new_q.append(v)
                    self.queues[app] = new_q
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
                        pcu = self.params.pcu_weights.get(head.vehicle_class, 1.0)
                        if st["platoon_pcu_credit"] + 1e-9 >= pcu:
                            st["platoon_pcu_credit"] -= pcu
                            popped = queue.pop(0)
                            crossed_this_app += 1
                            discharged_step_counts[popped.vehicle_class] += 1
                            if in_eval and ((not eval_cohort_only) or popped.from_eval_cohort):
                                self._record_vehicle_exit(popped, t_now + 1.0)
                        else:
                            break
                    if not queue:
                        st["platoon_pcu_credit"] = 0.0
                else:
                    st["platoon_pcu_credit"] = 0.0

            if in_eval and crossed_this_app == 0 and not queue:
                self.wasted_green_approach_sec += 1.0

            total_crossed_now += crossed_this_app

        return total_crossed_now

    def _record_vehicle_exit(self, v: QueuedVehicle, exit_time: float) -> None:
        delay = max(0.0, exit_time - v.arrival_time)
        self.completed_vehicle_delays.append(delay)
        if v.vehicle_class in self.class_delays:
            self.class_delays[v.vehicle_class].append(delay)
            self.class_discharged_counts[v.vehicle_class] += 1

    def _age_and_measure_tick(self, t_now: float) -> Tuple[float, float, float, float, float, float, float, float]:
        """Ages queued vehicles by 1s and returns reward accumulators."""
        in_eval = t_now >= self.warmup_sec
        eval_cohort_only = self.warmup_sec > 0.0
        cum_q_pcu = 0.0
        cum_wait = 0.0
        cum_hv_wait = 0.0
        cum_comm_wait = 0.0
        cum_q_veh = 0.0
        cum_hv_veh = 0.0
        cum_comm_veh = 0.0
        max_wait_now = 0.0
        max_eval_wait_now = 0.0
        total_q = 0

        for app in self.APPROACHES:
            for v in self.queues[app]:
                v.wait_time += 1.0
                total_q += 1
                cum_q_veh += 1.0
                pcu = self.params.pcu_weights.get(v.vehicle_class, 1.0)
                cum_q_pcu += pcu
                cum_wait += v.wait_time
                if v.vehicle_class in ("bus", "truck"):
                    cum_hv_wait += v.wait_time
                    cum_hv_veh += 1.0
                elif v.vehicle_class in ("bike", "rickshaw", "car"):
                    cum_comm_wait += v.wait_time
                    cum_comm_veh += 1.0
                if v.wait_time > max_wait_now:
                    max_wait_now = v.wait_time
                if ((not eval_cohort_only) or v.from_eval_cohort) and v.wait_time > max_eval_wait_now:
                    max_eval_wait_now = v.wait_time

                if in_eval and ((not eval_cohort_only) or v.from_eval_cohort):
                    if v.wait_time > self.params.w_max and not v.starved_counted:
                        v.starved_counted = True
                        self.starved_vehicles_count += 1

        if in_eval:
            self.queue_length_samples.append(total_q)
            if max_eval_wait_now > self.params.w_max:
                self.starvation_events += 1

        return (
            cum_q_pcu,
            cum_wait,
            cum_hv_wait,
            cum_comm_wait,
            cum_q_veh,
            cum_hv_veh,
            cum_comm_veh,
            max_wait_now,
        )

    def _log_timeseries_tick(self, t_now: float, crossed_now: int, active_profile: str) -> None:
        if not self.record_timeseries:
            return
        waits = {
            app: max([0.0] + [v.wait_time for v in self.queues[app]])
            for app in self.APPROACHES
        }
        wait_ns = max(waits["North"], waits["South"])
        wait_ew = max(waits["East"], waits["West"])
        delays_2w = [
            v.wait_time
            for app in self.APPROACHES
            for v in self.queues[app]
            if v.vehicle_class in ("bike", "rickshaw")
        ]
        delays_hv = [
            v.wait_time
            for app in self.APPROACHES
            for v in self.queues[app]
            if v.vehicle_class in ("bus", "truck")
        ]
        self.timeseries.append({
            "t": int(t_now),
            "active_phase": APPROACH_ORDER[self.current_phase],
            "is_yellow": self.is_yellow,
            "is_all_red": self.is_all_red,
            "active_profile": active_profile,
            "wait_N": round(waits["North"], 2),
            "wait_E": round(waits["East"], 2),
            "wait_S": round(waits["South"], 2),
            "wait_W": round(waits["West"], 2),
            "wait_ns": round(wait_ns, 2),
            "wait_ew": round(wait_ew, 2),
            "wait_max": round(max(waits.values()), 2),
            "queue_total": sum(len(self.queues[a]) for a in self.APPROACHES),
            "queue_2w_wait_mean": round(float(np.mean(delays_2w)) if delays_2w else 0.0, 2),
            "queue_hv_wait_mean": round(float(np.mean(delays_hv)) if delays_hv else 0.0, 2),
            "crossed_tick": crossed_now,
        })

    def get_state_and_telemetry(self) -> Tuple[StateTuple, Dict[str, Any]]:
        return build_seepage_rl_state(
            queues=self.queues,
            red_elapsed=self.red_elapsed,
            current_phase=self.current_phase,
            params=self.telemetry_params,
            active_platoon_in_motion=self._active_platoon_in_motion,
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
        _, target_phase_int, action_green_dur = ACTION_SPACE[action_idx]
        min_g, _, mode_gap_out, _ = GREEN_MODE_SPECS[action_idx % 3]
        green_duration = int(green_override) if green_override is not None else int(action_green_dur)
        gap_out_enabled = bool(allow_gap_out and mode_gap_out)
        min_green_ticks = min(int(min_g), green_duration) if gap_out_enabled else green_duration
        # Capture before request: a zero-clearance transition activates the target immediately.
        phase_switched = target_phase_int != self.current_phase

        self._signal_automaton.request(action_idx, green_budget_override=green_override)
        self._sync_signal_automaton_to_legacy_fields()

        self.decisions_count += 1
        if mask_active:
            self.mask_activations += 1

        if phase_switched:
            self._active_platoon_in_motion = False

        yellow_req = self.yellow_duration if phase_switched else 0
        all_red_req = self.all_red_duration if phase_switched else 0
        rem_episode_ticks = max(0, int(round(self.sim_duration_sec - self.current_time)))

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
            self.is_yellow = 1
            self.is_all_red = 0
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
            self.is_yellow = 0

        # 2. All-Red clearance interval
        if phase_switched and all_red_ticks > 0:
            self.is_all_red = 1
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
            self.is_all_red = 0

        if not phase_switched:
            self.current_phase = target_phase_int

        # 3. Protected single-approach Green phase ticks with Adaptive Early Gap-Out
        active_app = APPROACH_ORDER[self.current_phase]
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
                wasted_before = self.wasted_green_approach_sec
                crossed_now = self._discharge_one_second(active_apps, float(t_int), discharged_counts)
                step_wasted_green += max(0.0, self.wasted_green_approach_sec - wasted_before)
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

        # 4. Balanced Positive-Q SMDP Vector Reward (returns 0 on zero-duration terminal edge)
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

        self._signal_automaton.request(action_idx, green_budget_override=green_override)
        self._sync_signal_automaton_to_legacy_fields()

        self.decisions_count += 1
        if mask_active:
            self.mask_activations += 1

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
            self.is_yellow = 1
            self.is_all_red = 0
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
            self.is_yellow = 0
            self.is_all_red = 1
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
            self.is_yellow = 0
            self.is_all_red = 0
            active_app = APPROACH_ORDER[self.current_phase]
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
        """
        Computes served and uncensored evaluation metrics strictly over the evaluation cohort
        without mutating queue state (idempotent conservation: discharged + eval_residual == eval_arrived).
        """
        eval_cohort_only = self.warmup_sec > 0.0
        served_delays = list(self.completed_vehicle_delays)
        uncensored_delays = list(served_delays)

        class_delays_local: Dict[str, List[float]] = {k: list(v) for k, v in self.class_delays.items()}
        residual_count = 0
        for app in self.APPROACHES:
            for v in self.queues[app]:
                if eval_cohort_only and not v.from_eval_cohort:
                    continue
                residual_count += 1
                uncensored_delays.append(v.wait_time)
                if v.vehicle_class in class_delays_local:
                    class_delays_local[v.vehicle_class].append(v.wait_time)

        total_discharged = sum(self.class_discharged_counts.values())
        eval_duration = max(1.0, self.current_time - self.warmup_sec)

        mean_served = float(np.mean(served_delays)) if served_delays else 0.0
        mean_uncensored = float(np.mean(uncensored_delays)) if uncensored_delays else 0.0
        w_95 = float(np.percentile(uncensored_delays, 95)) if uncensored_delays else 0.0
        w_max = float(np.max(uncensored_delays)) if uncensored_delays else 0.0
        tp = float(total_discharged) / eval_duration
        wasted_ratio = float(self.wasted_green_approach_sec) / max(self.total_green_approach_sec, 1.0)
        mean_q = float(np.mean(self.queue_length_samples)) if self.queue_length_samples else 0.0

        denom_arrived = max(1, self.eval_arrived_vehicles if eval_cohort_only else self.total_arrived)
        starved_share = float(self.starved_vehicles_count) / float(denom_arrived)

        class_mean_delay = {
            cls_name: float(np.mean(delays)) if delays else 0.0
            for cls_name, delays in class_delays_local.items()
        }

        return EpisodeMetrics(
            total_vehicles_arrived=self.eval_arrived_vehicles if eval_cohort_only else self.total_arrived,
            total_vehicles_discharged=total_discharged,
            residual_queue_count=residual_count,
            total_delay_sec=float(np.sum(uncensored_delays)) if uncensored_delays else 0.0,
            mean_delay_sec=mean_served,
            mean_delay_uncensored_sec=mean_uncensored,
            w_95_sec=w_95,
            w_max_sec=w_max,
            throughput_veh_per_sec=tp,
            wasted_green_sec=self.wasted_green_approach_sec,
            wasted_green_ratio=min(1.0, wasted_ratio),
            starvation_violations=self.starvation_events,
            starved_vehicles_count=self.starved_vehicles_count,
            starved_vehicle_share=min(1.0, starved_share),
            mean_queue_length=mean_q,
            decisions_count=self.decisions_count,
            mask_activations=self.mask_activations,
            class_delay=class_mean_delay,
            class_discharged=dict(self.class_discharged_counts),
        )


def train_seepage_vector_agent(
    num_episodes: int = 2500,
    sim_duration_sec: float = 900.0,
    save_path: str = MODEL_PATH,
    train_seed_offset: int = 0,
    enable_mask: bool = ENABLE_STARVATION_MASK,
    convergence_log_path: Optional[str] = None,
    verbose: bool = True,
) -> DecomposedVectorQLearner:
    """
    Trains the 4-profile Pairwise-FRAP DecomposedVectorQLearner uniformly across
    ALL 16 (scenario x canonical profile) pairs using disjoint TRAIN_SEEDS with
    coprime indexing so every profile (including emergency_corridor) receives equal experience.
    """
    agent = DecomposedVectorQLearner(
        active_profile="balanced",
        alpha=ALPHA_INIT,
        alpha_min=ALPHA_MIN,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        agent_seed=10042 + train_seed_offset,
    )
    scenarios = ["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"]
    profiles = list(CANONICAL_PROFILES.keys())
    convergence_rows: List[Dict[str, Any]] = []

    start_time = time.time()
    for ep in range(1, num_episodes + 1):
        # Enumerate all 4x4 (scenario, profile) pairs without aliasing!
        scen = scenarios[((ep - 1) // len(profiles)) % len(scenarios)]
        prof_name = profiles[(ep - 1) % len(profiles)]
        agent.set_active_profile(prof_name)

        # Coprime seed stride inside strictly disjoint TRAIN_SEEDS
        seed_idx = ((ep - 1) * 13 + train_seed_offset * 197) % len(TRAIN_SEEDS)
        seed = TRAIN_SEEDS[seed_idx]
        env = HeadlessTrafficEnv(
            sim_duration_sec=sim_duration_sec,
            warmup_sec=0.0,
            seed=seed,
            scenario_id=scen,
        )
        state, telemetry = env.get_state_and_telemetry()
        done = False
        ep_td_norms: List[float] = []
        ep_reward_sum = np.zeros(3, dtype=np.float64)

        while not done:
            mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach={a: sum(c.values()) for a, c in telemetry["approach_counts"].items()},
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=enable_mask,
                current_phase=state[4],
            )
            action, _ = agent.select_action(state, mask, training=True, telemetry=telemetry)
            prev_phase = state[4]
            q_counts_now = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
            next_state, reward_vec, done, next_telemetry = env.step(
                action,
                mask_active=is_starvation_mask_active(mask, q_counts_now),
                active_profile=agent.active_profile,
            )
            ep_reward_sum += reward_vec

            next_mask = compute_starvation_mask(
                wait_by_approach=next_telemetry["wait_by_approach"],
                t_clear_by_approach=next_telemetry["t_clear_by_approach"],
                q_count_by_approach={a: sum(c.values()) for a, c in next_telemetry["approach_counts"].items()},
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=enable_mask,
                current_phase=next_state[4],
            )

            elapsed_dt = env.last_step_dt if env.last_step_dt > 0.0 else (
                float(ACTION_SPACE[action][2])
                + (float(YELLOW_DURATION + ALL_RED_DURATION) if ACTION_SPACE[action][1] != prev_phase else 0.0)
            )
            td_norms = agent.update(
                state,
                action,
                reward_vec,
                next_state,
                next_mask,
                elapsed_dt,
                telemetry=telemetry,
                next_telemetry=next_telemetry,
                done=done,
            )
            ep_td_norms.append(float(np.mean(list(td_norms.values()))))
            state, telemetry = next_state, next_telemetry

        if agent.epsilon > EPSILON_MIN:
            agent.epsilon = max(EPSILON_MIN, agent.epsilon * EPSILON_DECAY)

        metrics = env.get_episode_metrics()
        convergence_rows.append({
            "episode": ep,
            "scenario": scen,
            "profile": prof_name,
            "mean_td_norm": round(float(np.mean(ep_td_norms)) if ep_td_norms else 0.0, 4),
            "mean_delay": round(metrics.mean_delay_uncensored_sec, 3),
            "throughput": round(metrics.throughput_veh_per_sec, 4),
            "states_visited": len(agent.q_bank["balanced"]),
            "epsilon": round(agent.epsilon, 4),
            "reward_commuter": round(float(ep_reward_sum[0]), 2),
            "reward_fairness": round(float(ep_reward_sum[1]), 2),
            "reward_freight": round(float(ep_reward_sum[2]), 2),
        })

        if verbose and (ep % 250 == 0 or ep == num_episodes):
            elapsed = time.time() - start_time
            print(
                f"Episode {ep:4d}/{num_episodes} | Eps={agent.epsilon:.3f} | "
                f"Legs={len(agent.q_bank['balanced'])} Pairs={len(agent.pair_bank['balanced'])} | "
                f"TD={convergence_rows[-1]['mean_td_norm']:.3f} | Time={elapsed:.1f}s"
            )

    metadata = {
        "num_episodes": num_episodes,
        "sim_duration_sec": sim_duration_sec,
        "train_seed_range": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
        "train_seed_offset": train_seed_offset,
        "enable_mask": enable_mask,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    agent.save(save_path, metadata=metadata)
    if verbose:
        print(f"Saved 4-profile Pairwise-FRAP vector Q-bank to {save_path}")

    if convergence_log_path is not None:
        import pandas as pd
        os.makedirs(os.path.dirname(os.path.abspath(convergence_log_path)), exist_ok=True)
        pd.DataFrame(convergence_rows).to_csv(convergence_log_path, index=False)

    return agent


if __name__ == "__main__":
    train_seepage_vector_agent(
        num_episodes=2500,
        convergence_log_path="experiments/training_convergence.csv",
        verbose=True,
    )
