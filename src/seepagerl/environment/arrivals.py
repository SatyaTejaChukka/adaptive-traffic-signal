"""Controller-independent exogenous arrival and discharge-jitter stream builders (Phase C1)."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Tuple

from config import SCENARIO_CONFIGS, TURN_PROBABILITIES

ArrivalEvent = Tuple[str, str, str]
JitterMultiplier = Tuple[float, float, float]


def sample_scenario_config(
    scenario_id: str,
    t_sec: float,
    warmup_sec: float = 0.0,
    sim_duration_sec: float = 300.0,
    scenario_configs: Mapping[str, Dict[str, Any]] = SCENARIO_CONFIGS,
) -> Dict[str, Any]:
    """Return active demand configuration at simulation time ``t_sec``."""
    if scenario_id == "S4_REGIME_SHIFT" and "S4_REGIME_SHIFT" in scenario_configs:
        cfg_s4 = scenario_configs["S4_REGIME_SHIFT"]
        frac = float(cfg_s4.get("shift_fraction", 0.5))
        shift_t = float(warmup_sec) + frac * max(1.0, float(sim_duration_sec) - float(warmup_sec))
        pre_id = str(cfg_s4.get("pre_regime", "S1_2W_SURGE"))
        post_id = str(cfg_s4.get("post_regime", "S3_FREIGHT"))
        return scenario_configs[pre_id] if t_sec < shift_t else scenario_configs[post_id]
    if scenario_id in scenario_configs:
        return scenario_configs[scenario_id]
    return scenario_configs["S2_BALANCED"]


def build_arrival_schedule(
    arrival_rng: random.Random,
    scenario_id: str,
    sim_duration_sec: float,
    warmup_sec: float = 0.0,
    scenario_configs: Mapping[str, Dict[str, Any]] = SCENARIO_CONFIGS,
    turn_probabilities: Mapping[str, float] = TURN_PROBABILITIES,
) -> Dict[int, List[ArrivalEvent]]:
    """Build deterministic time-indexed exogenous arrival events using only ``arrival_rng``."""
    total_ticks = int(math.ceil(sim_duration_sec))
    turn_choices = list(turn_probabilities.keys())
    turn_weights = list(turn_probabilities.values())
    schedule: Dict[int, List[ArrivalEvent]] = {}

    for t in range(total_ticks):
        cfg = sample_scenario_config(
            scenario_id=scenario_id,
            t_sec=float(t),
            warmup_sec=warmup_sec,
            sim_duration_sec=sim_duration_sec,
            scenario_configs=scenario_configs,
        )
        prob_ns = cfg["arrival_prob_ns"]
        prob_ew = cfg["arrival_prob_ew"]
        classes = list(cfg["class_probs"].keys())
        weights = list(cfg["class_probs"].values())
        events: List[ArrivalEvent] = []

        for app in ("North", "South"):
            if arrival_rng.random() < prob_ns:
                v_cls = arrival_rng.choices(classes, weights=weights, k=1)[0]
                turn = arrival_rng.choices(turn_choices, weights=turn_weights, k=1)[0]
                events.append((app, v_cls, turn))

        for app in ("East", "West"):
            if arrival_rng.random() < prob_ew:
                v_cls = arrival_rng.choices(classes, weights=weights, k=1)[0]
                turn = arrival_rng.choices(turn_choices, weights=turn_weights, k=1)[0]
                events.append((app, v_cls, turn))

        if events:
            schedule[t] = events

    return schedule


def build_jitter_schedule(
    dynamics_rng: random.Random,
    sim_duration_sec: float,
    stochastic_jitter: float,
) -> Dict[int, JitterMultiplier]:
    """Build per-second stochastic discharge multipliers using isolated ``dynamics_rng``."""
    j = min(0.5, max(0.0, float(stochastic_jitter)))
    if j <= 0.0:
        return {}
    total_ticks = int(math.ceil(sim_duration_sec))
    return {
        t: (
            dynamics_rng.uniform(1.0 - j, 1.0 + j),
            dynamics_rng.uniform(1.0 - j, 1.0 + j),
            dynamics_rng.uniform(1.0 - j, 1.0 + j),
        )
        for t in range(total_ticks)
    }


def build_arrival_and_jitter_schedules(
    arrival_rng: random.Random,
    dynamics_rng: random.Random,
    scenario_id: str,
    sim_duration_sec: float,
    warmup_sec: float = 0.0,
    stochastic_jitter: float = 0.0,
) -> Tuple[Dict[int, List[ArrivalEvent]], Dict[int, JitterMultiplier]]:
    """Build controller-independent arrival and discharge jitter streams."""
    arrivals = build_arrival_schedule(
        arrival_rng=arrival_rng,
        scenario_id=scenario_id,
        sim_duration_sec=sim_duration_sec,
        warmup_sec=warmup_sec,
    )
    jitter = build_jitter_schedule(
        dynamics_rng=dynamics_rng,
        sim_duration_sec=sim_duration_sec,
        stochastic_jitter=stochastic_jitter,
    )
    return arrivals, jitter
