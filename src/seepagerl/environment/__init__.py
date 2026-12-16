"""Typed boundary schemas separating observations, signals, actions, and outcomes (`Phase B2`)."""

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
from seepagerl.environment.signal import SignalAutomaton

__all__ = [
    "DecisionRecord",
    "EpisodeOutcomeSummary",
    "ExecutedAction",
    "Observation",
    "RequestedAction",
    "SignalPhaseColor",
    "SignalState",
    "StepOutcome",
    "StepResult",
    "SignalAutomaton",
]
