"""
Explicit boundary dataclasses separating simulator truth, observable detector fields,
signal automaton state, controller requests, executed actions, and outcome summaries.
"""

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

SignalPhaseColor = Literal["GREEN", "YELLOW", "ALL_RED"]


@dataclass(frozen=True)
class SignalState:
    """Observable signal hardware state at a decision boundary."""

    current_approach: str
    phase_idx: int
    color: SignalPhaseColor
    yellow_rem_sec: int
    all_red_rem_sec: int
    green_rem_sec: int
    green_elapsed_sec: int
    max_green_sec: int
    green_min_sec: int = 0


@dataclass(frozen=True)
class Observation:
    """
    Detector/estimator-visible intersection observation.
    Intentionally excludes simulator truth (`arrival_schedule`, future jitter,
    individual vehicle ages/cohorts, and internal fractional discharge credits).
    """

    sim_time_sec: float
    signal_state: SignalState
    global_state_tuple: Tuple[int, int, int, int, int, int, int, int]
    queue_counts_by_approach: Dict[str, Dict[str, int]]
    estimated_pcu_by_approach: Dict[str, float]
    max_wait_sec_by_approach: Dict[str, float]
    clearance_sec_by_approach: Dict[str, float]
    leg_states: Dict[str, Tuple[int, int, int, int, int]]
    pair_states: Dict[str, Tuple[Tuple[int, int, int, int, int], ...]]
    observation_confidence: float = 1.0


@dataclass(frozen=True)
class RequestedAction:
    """Policy action proposal prior to any legality shield or fairness override."""

    action_idx: int
    target_approach: str
    phase_idx: int
    max_green_sec: int
    active_weights: Tuple[float, float, float]
    policy_source: str = "policy"


@dataclass(frozen=True)
class ExecutedAction:
    """Executed action post-mask/automaton reconciliation."""

    action_idx: int
    target_approach: str
    phase_idx: int
    requested_action_idx: int
    green_budget_sec: int
    intergreen_sec: float
    overridden: bool = False
    override_reason: str = ""


@dataclass(frozen=True)
class StepOutcome:
    """Physical traffic counts and elapsed durations observed over one macro-step."""

    elapsed_dt_sec: float
    discharged_counts: Dict[str, int]
    wasted_green_sec: float
    phase_switched: bool


@dataclass(frozen=True)
class StepResult:
    """Full typed return object from stepping the boundary environment adapter."""

    observation: Observation
    outcome: StepOutcome
    vector_reward: Tuple[float, float, float]
    done: bool
    terminal_reason: str = "running"


@dataclass(frozen=True)
class DecisionRecord:
    """Auditable per-decision record linking requested, executed, and diagnostic telemetry."""

    sim_time_sec: float
    requested_action: RequestedAction
    executed_action: ExecutedAction
    decision_source: str
    scalar_margin: float
    contributions: Dict[str, float]
    truck_tipping_add: int


@dataclass(frozen=True)
class EpisodeOutcomeSummary:
    """Immutable episode outcome summary compatible with `EpisodeMetrics`."""

    total_vehicles_arrived: int
    total_vehicles_discharged: int
    residual_queue_count: int
    mean_delay_sec: float
    mean_delay_uncensored_sec: float
    w_95_sec: float
    w_max_sec: float
    throughput_veh_per_sec: float
    wasted_green_ratio: float
    starvation_violations: int
    starved_vehicles_count: int
    starved_vehicle_share: float
    decisions_count: int
    mask_activations: int
