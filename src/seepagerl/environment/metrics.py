"""Cohort-isolated queue aging, censoring accounting, and episode metrics (Phase C1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

from config import APPROACH_ORDER
from rl_state import SeepageParams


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


class MetricsTracker:
    """Maintains cohort-isolated arrival/exit counts, delays, and timeseries logs."""

    def __init__(self, params: SeepageParams, approaches: Tuple[str, ...] = APPROACH_ORDER) -> None:
        self.params = params
        self.approaches = approaches
        self.reset()

    def reset(self) -> None:
        self.completed_vehicle_delays: List[float] = []
        self.class_delays: Dict[str, List[float]] = {k: [] for k in self.params.pcu_weights}
        self.class_discharged_counts: Dict[str, int] = {k: 0 for k in self.params.pcu_weights}
        self.total_arrived: int = 0
        self.eval_arrived_vehicles: int = 0
        self.wasted_green_approach_sec: float = 0.0
        self.total_green_approach_sec: float = 0.0
        self.starvation_events: int = 0
        self.starved_vehicles_count: int = 0
        self.queue_length_samples: List[int] = []
        self.mask_activations: int = 0
        self.decisions_count: int = 0
        self.timeseries: List[Dict[str, Any]] = []

    def record_arrival(self, in_eval: bool) -> None:
        self.total_arrived += 1
        if in_eval:
            self.eval_arrived_vehicles += 1

    def record_vehicle_exit(self, vehicle: QueuedVehicle, exit_time: float) -> None:
        delay = max(0.0, float(exit_time) - float(vehicle.arrival_time))
        self.completed_vehicle_delays.append(delay)
        if vehicle.vehicle_class in self.class_delays:
            self.class_delays[vehicle.vehicle_class].append(delay)
            self.class_discharged_counts[vehicle.vehicle_class] += 1

    def age_and_measure_tick(
        self,
        queues: Mapping[str, List[QueuedVehicle]],
        t_now: float,
        warmup_sec: float,
    ) -> Tuple[float, float, float, float, float, float, float, float]:
        """Age all waiting vehicles by 1.0s and return scalar/class delay accumulators."""
        in_eval = t_now >= warmup_sec
        eval_cohort_only = warmup_sec > 0.0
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

        for app in self.approaches:
            for v in queues[app]:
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

    def log_timeseries_tick(
        self,
        queues: Mapping[str, List[QueuedVehicle]],
        t_now: float,
        current_phase: int,
        is_yellow: int,
        is_all_red: int,
        crossed_now: int,
        active_profile: str,
    ) -> None:
        waits = {
            app: max([0.0] + [v.wait_time for v in queues[app]])
            for app in self.approaches
        }
        wait_ns = max(waits["North"], waits["South"])
        wait_ew = max(waits["East"], waits["West"])
        delays_2w = [
            v.wait_time
            for app in self.approaches
            for v in queues[app]
            if v.vehicle_class in ("bike", "rickshaw")
        ]
        delays_hv = [
            v.wait_time
            for app in self.approaches
            for v in queues[app]
            if v.vehicle_class in ("bus", "truck")
        ]
        self.timeseries.append({
            "t": int(t_now),
            "active_phase": self.approaches[current_phase],
            "is_yellow": is_yellow,
            "is_all_red": is_all_red,
            "active_profile": active_profile,
            "wait_N": round(waits["North"], 2),
            "wait_E": round(waits["East"], 2),
            "wait_S": round(waits["South"], 2),
            "wait_W": round(waits["West"], 2),
            "wait_ns": round(wait_ns, 2),
            "wait_ew": round(wait_ew, 2),
            "wait_max": round(max(waits.values()), 2),
            "queue_total": sum(len(queues[a]) for a in self.approaches),
            "queue_2w_wait_mean": round(float(np.mean(delays_2w)) if delays_2w else 0.0, 2),
            "queue_hv_wait_mean": round(float(np.mean(delays_hv)) if delays_hv else 0.0, 2),
            "crossed_tick": crossed_now,
        })

    def summarize(
        self,
        queues: Mapping[str, List[QueuedVehicle]],
        current_time: float,
        warmup_sec: float,
    ) -> EpisodeMetrics:
        """Compute non-mutating cohort metrics with explicit completed vs uncensored delays."""
        eval_cohort_only = warmup_sec > 0.0
        served_delays = list(self.completed_vehicle_delays)
        uncensored_delays = list(served_delays)

        class_delays_local: Dict[str, List[float]] = {k: list(v) for k, v in self.class_delays.items()}
        residual_count = 0
        for app in self.approaches:
            for v in queues[app]:
                if eval_cohort_only and not v.from_eval_cohort:
                    continue
                residual_count += 1
                uncensored_delays.append(v.wait_time)
                if v.vehicle_class in class_delays_local:
                    class_delays_local[v.vehicle_class].append(v.wait_time)

        total_discharged = sum(self.class_discharged_counts.values())
        eval_duration = max(1.0, float(current_time) - float(warmup_sec))

        mean_served = float(np.mean(served_delays)) if served_delays else 0.0
        mean_uncensored = float(np.mean(uncensored_delays)) if uncensored_delays else 0.0
        w_95 = float(np.percentile(uncensored_delays, 95)) if uncensored_delays else 0.0
        w_max = float(np.max(uncensored_delays)) if uncensored_delays else 0.0
        tp = float(total_discharged) / eval_duration
        wasted_ratio = float(self.wasted_green_approach_sec) / max(self.total_green_approach_sec, 1.0)
        mean_q = float(np.mean(self.queue_length_samples)) if self.queue_length_samples else 0.0

        arrived_cohort = self.eval_arrived_vehicles if eval_cohort_only else self.total_arrived
        denom_arrived = max(1, arrived_cohort)
        starved_share = float(self.starved_vehicles_count) / float(denom_arrived)

        class_mean_delay = {
            cls_name: float(np.mean(delays)) if delays else 0.0
            for cls_name, delays in class_delays_local.items()
        }

        return EpisodeMetrics(
            total_vehicles_arrived=arrived_cohort,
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
