"""
High-Performance Unified Traffic Intersection Simulation Core (`SimCore` / `HeadlessTrafficEnv`)
and Training Engine for SeepageRL.

Fixes applied:
  - BUG-02: Pre-generated action-independent CRN arrival schedule + exact T termination
  - BUG-04: Disjoint TRAIN_SEEDS used for training
  - BUG-05: True 1-second tick ageing & exact (discharge_time - arrival_time) delay accounting
  - BUG-06: Per-approach 3-stage seepage discharge matching `rl_state.py` physics
  - BUG-07: Warm-up window gating & V/C-calibrated scenarios imported from `config.py`
  - BUG-16: Strict FIFO main platoon discharge after front-seeped 2W burst
  - BUG-18: Direct wasted-green measurement per approach-second strictly in [0, 1]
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
    using 4-phase single-approach split phasing with Yellow + All-Red clearance intervals.
    Shared as the single physics truth by training, benchmarking, and the Pygame visualizer.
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
        record_timeseries: bool = False,
    ) -> None:
        self.sim_duration_sec = float(sim_duration_sec)
        self.warmup_sec = float(warmup_sec)
        self.yellow_duration = int(round(yellow_duration))
        self.all_red_duration = int(round(all_red_duration))
        self.seed = int(seed)
        self.scenario_id = scenario_id
        self.params = params
        self.record_timeseries = record_timeseries

        self.arrival_rng = random.Random(self.seed)
        self.agent_rng = random.Random(self.seed + 10000)

        self.reset()

    def _sample_scenario_config(self, t_sec: float) -> Dict[str, Any]:
        if self.scenario_id == "S4_REGIME_SHIFT":
            frac = SCENARIO_CONFIGS["S4_REGIME_SHIFT"].get("shift_fraction", 0.5)
            shift_t = self.warmup_sec + frac * max(1.0, self.sim_duration_sec - self.warmup_sec)
            return SCENARIO_CONFIGS["S1_2W_SURGE"] if t_sec < shift_t else SCENARIO_CONFIGS["S3_FREIGHT"]
        return SCENARIO_CONFIGS.get(self.scenario_id, SCENARIO_CONFIGS["S2_BALANCED"])

    def _build_arrival_schedule(self) -> Dict[int, List[Tuple[str, str, str]]]:
        """
        Pre-generates the entire episode arrival stream from `self.arrival_rng` (BUG-02 fix).
        Completely independent of controller actions so CRN guarantees identical arrivals
        and turning intents across controllers.
        """
        rng = self.arrival_rng
        total_ticks = int(math.ceil(self.sim_duration_sec))
        turn_choices = list(TURN_PROBABILITIES.keys())
        turn_weights = list(TURN_PROBABILITIES.values())
        schedule: Dict[int, List[Tuple[str, str, str]]] = {}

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
        return schedule

    def reset(self, new_seed: Optional[int] = None) -> None:
        if new_seed is not None:
            self.seed = int(new_seed)
        self.arrival_rng = random.Random(self.seed)
        self.agent_rng = random.Random(self.seed + 10000)

        self.current_time = 0.0
        self.current_phase = 0  # 0=North, 1=East, 2=South, 3=West
        self.is_yellow = 0
        self.is_all_red = 0
        self.red_elapsed = {app: 0.0 for app in self.APPROACHES}

        self.queues: Dict[str, List[QueuedVehicle]] = {app: [] for app in self.APPROACHES}
        self.arrival_schedule = self._build_arrival_schedule()

        # Evaluation metrics (gated by warmup_sec)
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

        # Per-green-phase discharge state (used by both step() and live tick mode)
        self._phase_discharge_state: Dict[str, Dict[str, float]] = {}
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

    def inject_vehicles(
        self,
        approach: str,
        vehicle_class: str,
        count: int = 1,
        turn: Optional[str] = None,
    ) -> None:
        """Manually injects vehicles (used by Pygame operator surge hotkeys)."""
        if approach not in self.queues:
            return
        in_eval = self.current_time >= self.warmup_sec
        turn_choices = list(TURN_PROBABILITIES.keys())
        turn_weights = list(TURN_PROBABILITIES.values())
        for _ in range(count):
            chosen_turn = turn if turn in TURN_PROBABILITIES else self.agent_rng.choices(
                turn_choices, weights=turn_weights, k=1
            )[0]
            self.queues[approach].append(
                QueuedVehicle(
                    vehicle_class=vehicle_class,
                    arrival_time=self.current_time,
                    turn=chosen_turn,
                    from_eval_cohort=in_eval,
                )
            )
            self.total_arrived += 1
            if in_eval:
                self.eval_arrived_vehicles += 1

    def _spawn_scheduled_at(self, t_int: int) -> None:
        events = self.arrival_schedule.get(t_int)
        if not events:
            return
        in_eval = float(t_int) >= self.warmup_sec
        for ev in events:
            if len(ev) == 3:
                app, v_cls, turn = ev
            else:
                app, v_cls = ev  # type: ignore[misc]
                turn = "straight"
            self.queues[app].append(
                QueuedVehicle(
                    vehicle_class=v_cls,
                    arrival_time=float(t_int),
                    turn=turn,
                    from_eval_cohort=in_eval,
                )
            )
            self.total_arrived += 1
            if in_eval:
                self.eval_arrived_vehicles += 1

    def _init_green_discharge_state(
        self,
        active_apps: Tuple[str, ...],
        red_before_green: float,
        continuation: bool = False,
    ) -> None:
        if continuation and all(app in self._phase_discharge_state for app in active_apps):
            # Already-moving platoon on continuing green: do not re-apply startup lag
            for app in list(self._phase_discharge_state.keys()):
                if app not in active_apps:
                    del self._phase_discharge_state[app]
            return

        self._phase_discharge_state = {}
        j = min(0.5, max(0.0, float(self.params.stochastic_jitter)))
        for app in active_apps:
            queue = self.queues[app]
            counts = {k: 0 for k in self.params.pcu_weights}
            for v in queue:
                if v.vehicle_class in counts:
                    counts[v.vehicle_class] += 1
            _, bd = compute_seepage_clear_time(counts, red_before_green, self.params)
            if j > 0.0:
                burst_mult = self.agent_rng.uniform(1.0 - j, 1.0 + j)
                sat_mult = self.agent_rng.uniform(1.0 - j, 1.0 + j)
                lag_mult = self.agent_rng.uniform(1.0 - j, 1.0 + j)
            else:
                burst_mult = 1.0
                sat_mult = 1.0
                lag_mult = 1.0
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
        """Executes 1 second of 3-stage seepage + lag + strict-FIFO platoon discharge."""
        in_eval = t_now >= self.warmup_sec
        total_crossed_now = 0

        for app in active_apps:
            st = self._phase_discharge_state[app]
            s_burst_eff = st.get("s_burst_eff", self.params.s_burst)
            s_sat_eff = st.get("s_sat_eff", self.params.s_sat)
            queue = self.queues[app]
            if in_eval:
                self.total_green_approach_sec += 1.0

            crossed_this_app = 0
            rem_sec = 1.0

            # Stage 1: Front-seeped two-wheeler burst discharge
            seep_pool = int(st["seep_bikes_rem"] + st["seep_ricks_rem"])
            if seep_pool > 0 and queue:
                st["burst_credit"] += s_burst_eff * rem_sec
                possible_burst = min(seep_pool, int(math.floor(st["burst_credit"] + 1e-9)))
                if possible_burst > 0:
                    new_q: List[QueuedVehicle] = []
                    burst_done = 0
                    for v in queue:
                        if burst_done < possible_burst:
                            if v.vehicle_class == "bike" and st["seep_bikes_rem"] > 0:
                                st["seep_bikes_rem"] -= 1.0
                                burst_done += 1
                                crossed_this_app += 1
                                discharged_step_counts["bike"] += 1
                                if in_eval:
                                    self._record_vehicle_exit(v, t_now + 1.0)
                                continue
                            if v.vehicle_class == "rickshaw" and st["seep_ricks_rem"] > 0:
                                st["seep_ricks_rem"] -= 1.0
                                burst_done += 1
                                crossed_this_app += 1
                                discharged_step_counts["rickshaw"] += 1
                                if in_eval:
                                    self._record_vehicle_exit(v, t_now + 1.0)
                                continue
                        new_q.append(v)
                    self.queues[app] = new_q
                    queue = new_q
                    used_burst_sec = burst_done / max(1e-6, s_burst_eff)
                    st["burst_credit"] = max(0.0, st["burst_credit"] - burst_done)
                    rem_sec = max(0.0, rem_sec - used_burst_sec)
            else:
                st["burst_credit"] = 0.0

            # Stage 2: Heavy-vehicle startup inertia lag
            if rem_sec > 0.0 and st["lag_remaining"] > 0.0:
                lag_used = min(rem_sec, st["lag_remaining"])
                st["lag_remaining"] -= lag_used
                rem_sec -= lag_used

            # Stage 3: Strict-FIFO main platoon saturation flow (BUG-16 fix)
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
                            if in_eval:
                                self._record_vehicle_exit(popped, t_now + 1.0)
                        else:
                            break
                    if not queue:
                        st["platoon_pcu_credit"] = 0.0
                else:
                    st["platoon_pcu_credit"] = 0.0

            # Direct wasted-green tracking (BUG-18 fix): green second with idle empty queue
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

    def _age_and_measure_tick(self, t_now: float) -> Tuple[float, float, float, float]:
        """Ages remaining queued vehicles by 1 second and returns step reward accumulators."""
        in_eval = t_now >= self.warmup_sec
        cum_q_pcu = 0.0
        cum_wait = 0.0
        cum_hv_wait = 0.0
        max_wait_now = 0.0
        total_q = 0

        for app in self.APPROACHES:
            for v in self.queues[app]:
                v.wait_time += 1.0
                total_q += 1
                pcu = self.params.pcu_weights.get(v.vehicle_class, 1.0)
                cum_q_pcu += pcu
                cum_wait += v.wait_time
                if v.vehicle_class in ("bus", "truck"):
                    cum_hv_wait += v.wait_time
                if v.wait_time > max_wait_now:
                    max_wait_now = v.wait_time

                if in_eval and v.from_eval_cohort and v.wait_time > self.params.w_max and not v.starved_counted:
                    v.starved_counted = True
                    self.starved_vehicles_count += 1

        if in_eval:
            self.queue_length_samples.append(total_q)
            if max_wait_now > self.params.w_max:
                self.starvation_events += 1

        return cum_q_pcu, cum_wait, cum_hv_wait, max_wait_now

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
            is_yellow=self.is_yellow,
            params=self.params,
        )

    def step(
        self,
        action_idx: int,
        mask_active: bool = False,
        active_profile: str = "balanced",
        allow_gap_out: bool = True,
        green_override: Optional[int] = None,
    ) -> Tuple[StateTuple, np.ndarray, bool, Dict[str, Any]]:
        """
        Executes a macro single-approach phase-duration action using 1-second micro-ticks,
        enforcing Yellow + All-Red clearance intervals on every phase switch, Early Gap-Out
        (after `min_g` once the active approach queue clears), and clamping cleanly to
        `sim_duration_sec` for exact CRN endpoint parity.
        """
        _, target_phase_int, action_green_dur = ACTION_SPACE[action_idx]
        min_g, _, mode_gap_out, _ = GREEN_MODE_SPECS[action_idx % 3]
        green_duration = int(green_override) if green_override is not None else int(action_green_dur)
        gap_out_enabled = bool(allow_gap_out and mode_gap_out)
        min_green_ticks = min(int(min_g), green_duration) if gap_out_enabled else green_duration

        self.decisions_count += 1
        if mask_active:
            self.mask_activations += 1

        phase_switched = target_phase_int != self.current_phase
        yellow_req = self.yellow_duration if phase_switched else 0
        all_red_req = self.all_red_duration if phase_switched else 0
        rem_episode_ticks = max(0, int(round(self.sim_duration_sec - self.current_time)))

        yellow_ticks = min(yellow_req, rem_episode_ticks)
        all_red_ticks = min(all_red_req, max(0, rem_episode_ticks - yellow_ticks))
        green_ticks = min(green_duration, max(0, rem_episode_ticks - yellow_ticks - all_red_ticks))
        actual_dt = float(yellow_ticks + all_red_ticks + green_ticks)

        cum_q_pcu = 0.0
        cum_wait = 0.0
        cum_hv_wait = 0.0
        max_wait_step = 0.0
        step_wasted_green = 0.0
        discharged_counts = {k: 0 for k in self.params.pcu_weights}

        # 1. Yellow change interval
        if phase_switched and yellow_ticks > 0:
            self.is_yellow = 1
            self.is_all_red = 0
            for _ in range(yellow_ticks):
                t_int = int(round(self.current_time))
                self._spawn_scheduled_at(t_int)
                q_p, w_s, hv_w, m_w = self._age_and_measure_tick(float(t_int))
                cum_q_pcu += q_p
                cum_wait += w_s
                cum_hv_wait += hv_w
                max_wait_step = max(max_wait_step, m_w)
                for app in self.APPROACHES:
                    self.red_elapsed[app] += 1.0
                self._log_timeseries_tick(float(t_int), 0, active_profile)
                self.current_time += 1.0
            self.is_yellow = 0

        # 2. All-Red clearance interval (ensures intersection empties before next road turns Green)
        if phase_switched and all_red_ticks > 0:
            self.is_all_red = 1
            for _ in range(all_red_ticks):
                t_int = int(round(self.current_time))
                self._spawn_scheduled_at(t_int)
                q_p, w_s, hv_w, m_w = self._age_and_measure_tick(float(t_int))
                cum_q_pcu += q_p
                cum_wait += w_s
                cum_hv_wait += hv_w
                max_wait_step = max(max_wait_step, m_w)
                for app in self.APPROACHES:
                    self.red_elapsed[app] += 1.0
                self._log_timeseries_tick(float(t_int), 0, active_profile)
                self.current_time += 1.0
            self.is_all_red = 0

        if phase_switched and (
            self.current_time < self.sim_duration_sec
            or (yellow_ticks + all_red_ticks) == (yellow_req + all_red_req)
        ):
            self.current_phase = target_phase_int

        # 3. Single-approach green phase ticks (with Early Gap-Out once min_g reached & queue empty)
        active_app = APPROACH_ORDER[self.current_phase]
        active_apps: Tuple[str, ...] = (active_app,)
        actual_green_ticks = 0

        if green_ticks > 0:
            red_before_green = self.red_elapsed[active_app]
            self.red_elapsed[active_app] = 0.0
            continuation = (not phase_switched) and (active_app in self._phase_discharge_state)
            self._init_green_discharge_state(active_apps, red_before_green, continuation=continuation)

            for _ in range(green_ticks):
                t_int = int(round(self.current_time))
                self._spawn_scheduled_at(t_int)
                wasted_before = self.wasted_green_approach_sec
                crossed_now = self._discharge_one_second(active_apps, float(t_int), discharged_counts)
                step_wasted_green += max(0.0, self.wasted_green_approach_sec - wasted_before)
                q_p, w_s, hv_w, m_w = self._age_and_measure_tick(float(t_int))
                cum_q_pcu += q_p
                cum_wait += w_s
                cum_hv_wait += hv_w
                max_wait_step = max(max_wait_step, m_w)
                for app in self.APPROACHES:
                    if app != active_app:
                        self.red_elapsed[app] += 1.0
                self._log_timeseries_tick(float(t_int), crossed_now, active_profile)
                self.current_time += 1.0
                actual_green_ticks += 1
                if (
                    gap_out_enabled
                    and actual_green_ticks >= min_green_ticks
                    and len(self.queues[active_app]) == 0
                ):
                    break

        actual_dt = float(yellow_ticks + all_red_ticks + actual_green_ticks)
        self.last_step_dt = actual_dt

        # 4. SMDP Vector Reward
        reward_vec = compute_smdp_vector_reward(
            discharged_counts_by_class=discharged_counts,
            cumulative_queue_pcu_sec=cum_q_pcu,
            cumulative_wait_sec=cum_wait,
            cumulative_priority_wait_sec=cum_hv_wait,
            elapsed_dt=max(actual_dt, 1.0),
            phase_switched=phase_switched,
            params=self.params,
            max_wait_sec=max_wait_step,
            cumulative_hv_wait_sec=cum_hv_wait,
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
        """Initializes live tick-by-tick execution of a single-approach macro action."""
        _, target_phase_int, action_green_dur = ACTION_SPACE[action_idx]
        min_g, _, mode_gap_out, _ = GREEN_MODE_SPECS[action_idx % 3]
        green_duration = int(green_override) if green_override is not None else int(action_green_dur)
        gap_out_enabled = bool(allow_gap_out and mode_gap_out)

        self.decisions_count += 1
        if mask_active:
            self.mask_activations += 1

        phase_switched = target_phase_int != self.current_phase
        self._live_target_phase = target_phase_int
        self._live_phase_switched = phase_switched
        self._live_yellow_rem = self.yellow_duration if phase_switched else 0
        self._live_all_red_rem = self.all_red_duration if phase_switched else 0
        self._live_green_rem = green_duration
        self._live_min_green = min(int(min_g), green_duration) if gap_out_enabled else green_duration
        self._live_green_elapsed = 0
        self._live_gap_out = gap_out_enabled
        self._live_green_initialized = False
        self.is_yellow = 1 if self._live_yellow_rem > 0 else 0
        self.is_all_red = 1 if (self._live_yellow_rem == 0 and self._live_all_red_rem > 0) else 0

    def needs_decision(self) -> bool:
        return (
            self._live_yellow_rem <= 0
            and self._live_all_red_rem <= 0
            and self._live_green_rem <= 0
        )

    def tick_one_second(self, active_profile: str = "balanced") -> Dict[str, Any]:
        """Advances the core physics by exactly 1 second in live UI / tick mode."""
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
            self._live_yellow_rem -= 1
            if self._live_yellow_rem == 0:
                self.is_yellow = 0
                if self._live_all_red_rem > 0:
                    self.is_all_red = 1
                else:
                    self.current_phase = self._live_target_phase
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
            self._live_all_red_rem -= 1
            if self._live_all_red_rem == 0:
                self.is_all_red = 0
                self.current_phase = self._live_target_phase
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
                self._init_green_discharge_state(active_apps, red_before_green, continuation=continuation)
                self._live_green_initialized = True

            self._spawn_scheduled_at(t_int)
            crossed_now = self._discharge_one_second(active_apps, float(t_int), discharged)
            self._age_and_measure_tick(float(t_int))
            for app in self.APPROACHES:
                if app != active_app:
                    self.red_elapsed[app] += 1.0
            self._log_timeseries_tick(float(t_int), crossed_now, active_profile)
            self.current_time += 1.0
            self._live_green_rem -= 1
            self._live_green_elapsed += 1
            if (
                self._live_gap_out
                and self._live_green_elapsed >= self._live_min_green
                and len(self.queues[active_app]) == 0
            ):
                self._live_green_rem = 0
            return {"crossed": crossed_now, "discharged": discharged}

        return {"crossed": 0, "discharged": discharged}

    def get_episode_metrics(self) -> EpisodeMetrics:
        """
        Computes both served-vehicle delay and uncensored delay (including residual queue
        at T_max) without mutating internal state (idempotent!).
        """
        served_delays = list(self.completed_vehicle_delays)
        uncensored_delays = list(served_delays)

        class_delays_local: Dict[str, List[float]] = {
            k: list(v) for k, v in self.class_delays.items()
        }
        residual_count = 0
        for app in self.APPROACHES:
            for v in self.queues[app]:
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

        denom_arrived = max(1, self.eval_arrived_vehicles if self.warmup_sec > 0 else self.total_arrived)
        starved_share = float(self.starved_vehicles_count) / float(denom_arrived)

        class_mean_delay = {
            cls_name: float(np.mean(delays)) if delays else 0.0
            for cls_name, delays in class_delays_local.items()
        }

        return EpisodeMetrics(
            total_vehicles_arrived=self.eval_arrived_vehicles if self.warmup_sec > 0 else self.total_arrived,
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
            starved_vehicle_share=starved_share,
            mean_queue_length=mean_q,
            decisions_count=self.decisions_count,
            mask_activations=self.mask_activations,
            class_delay=class_mean_delay,
            class_discharged=dict(self.class_discharged_counts),
        )


def train_seepage_vector_agent(
    num_episodes: int = 1000,
    sim_duration_sec: float = 900.0,
    save_path: str = MODEL_PATH,
    train_seed_offset: int = 0,
    enable_mask: bool = ENABLE_STARVATION_MASK,
    convergence_log_path: Optional[str] = None,
    verbose: bool = True,
) -> DecomposedVectorQLearner:
    """
    Trains the 4-profile DecomposedVectorQLearner across S1-S4 using disjoint TRAIN_SEEDS,
    logs convergence diagnostics, and persists `.npz` + `_meta.json`.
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
        scen = scenarios[(ep - 1) % len(scenarios)]
        prof_name = profiles[(ep - 1) % len(profiles)]
        agent.set_active_profile(prof_name)

        seed = TRAIN_SEEDS[(ep - 1 + train_seed_offset * 1000) % len(TRAIN_SEEDS)] + train_seed_offset * 10000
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
            if scen == "S4_REGIME_SHIFT":
                agent.set_active_profile(
                    "commuter_priority" if env.current_time < sim_duration_sec * 0.5 else "freight_priority"
                )

            mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach={
                    a: sum(c.values()) for a, c in telemetry["approach_counts"].items()
                },
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=enable_mask,
                current_phase=state[4],
            )
            action, _ = agent.select_action(state, mask, training=True, telemetry=telemetry)
            prev_phase = state[4]
            q_counts_now = {
                a: sum(c.values()) for a, c in telemetry["approach_counts"].items()
            }
            next_state, reward_vec, done, next_telemetry = env.step(
                action,
                mask_active=is_starvation_mask_active(mask, q_counts_now),
                active_profile=agent.active_profile,
            )
            ep_reward_sum += reward_vec

            next_mask = compute_starvation_mask(
                wait_by_approach=next_telemetry["wait_by_approach"],
                t_clear_by_approach=next_telemetry["t_clear_by_approach"],
                q_count_by_approach={
                    a: sum(c.values()) for a, c in next_telemetry["approach_counts"].items()
                },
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
            )
            ep_td_norms.append(float(np.mean(list(td_norms.values()))))

            state = next_state
            telemetry = next_telemetry

        if agent.epsilon > EPSILON_MIN:
            agent.epsilon = max(EPSILON_MIN, agent.epsilon * EPSILON_DECAY)

        metrics = env.get_episode_metrics()
        convergence_rows.append({
            "episode": ep,
            "scenario": scen,
            "mean_td_norm": round(float(np.mean(ep_td_norms)) if ep_td_norms else 0.0, 4),
            "mean_delay": round(metrics.mean_delay_uncensored_sec, 3),
            "throughput": round(metrics.throughput_veh_per_sec, 4),
            "states_visited": len(agent.q_bank["balanced"]),
            "epsilon": round(agent.epsilon, 4),
            "reward_commuter": round(float(ep_reward_sum[0]), 2),
            "reward_fairness": round(float(ep_reward_sum[1]), 2),
            "reward_freight": round(float(ep_reward_sum[2]), 2),
        })

        if verbose and (ep % 200 == 0 or ep == num_episodes):
            elapsed = time.time() - start_time
            print(
                f"Episode {ep:4d}/{num_episodes} | Eps={agent.epsilon:.3f} | "
                f"States={len(agent.q_bank['balanced'])} | "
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
        print(f"Saved 4-profile vector Q-bank to {save_path}")

    if convergence_log_path is not None:
        import pandas as pd
        os.makedirs(os.path.dirname(os.path.abspath(convergence_log_path)), exist_ok=True)
        pd.DataFrame(convergence_rows).to_csv(convergence_log_path, index=False)

    return agent


if __name__ == "__main__":
    train_seepage_vector_agent(
        num_episodes=1000,
        convergence_log_path="experiments/training_convergence.csv",
        verbose=True,
    )
