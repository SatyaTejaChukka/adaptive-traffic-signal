"""Modular Phase C1 simulation engine, boundary schemas, and signal timing automaton."""

from seepagerl.environment.arrivals import (
    ArrivalEvent,
    JitterMultiplier,
    build_arrival_and_jitter_schedules,
    build_arrival_schedule,
    build_jitter_schedule,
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
from seepagerl.environment.simulator import TrafficIntersectionSimulator
from seepagerl.environment.types import (
    DecisionRecord,
    EpisodeOutcomeSummary,
    ExecutedAction,
    Observation,
    RequestedAction,
    SignalPhaseColor,
    SignalState,
    StepOutcome,
    StepResult,
)

__all__ = [
    "ArrivalEvent",
    "DecisionRecord",
    "DischargeStateMap",
    "EpisodeMetrics",
    "EpisodeOutcomeSummary",
    "ExecutedAction",
    "JitterMultiplier",
    "MetricsTracker",
    "Observation",
    "ObservationBuilder",
    "QueuedVehicle",
    "RequestedAction",
    "SignalAutomaton",
    "SignalPhaseColor",
    "SignalState",
    "StepOutcome",
    "StepResult",
    "TrafficIntersectionSimulator",
    "build_arrival_and_jitter_schedules",
    "build_arrival_schedule",
    "build_jitter_schedule",
    "discharge_one_second",
    "init_green_discharge_state",
    "sample_scenario_config",
]
