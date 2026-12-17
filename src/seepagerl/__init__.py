"""
SeepageRL (`seepagerl`) package boundary and typed research contracts (`Phase B2`).

Provides validated schemas (`seepagerl.config`), boundary observation/signal/action
types (`seepagerl.environment`), and controller/environment adapters (`seepagerl.control`)
while maintaining full compatibility with existing root modules (`config`, `rl_state`,
`rl_agent`, `headless_runner`, `simulation`, and `reproduce`).
"""

from seepagerl.config.schema import (
    ApproachConflictConfig,
    PreferenceWeightConfig,
    ScenarioConfig,
    SeedPartitionConfig,
    SeepagePhysicsConfig,
    SignalTimingConfig,
    validate_runtime_config,
)
from seepagerl.control.interfaces import (
    HeadlessEnvContractAdapter,
    SignalController,
    VectorPolicyAdapter,
)
from seepagerl.control.shield import LegalPhaseShield, ShieldDecision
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
from seepagerl.environment.metrics import EpisodeMetrics, QueuedVehicle
from seepagerl.environment.signal import SignalAutomaton
from seepagerl.environment.simulator import TrafficIntersectionSimulator

__version__ = "5.0.0"

__all__ = [
    "__version__",
    "ApproachConflictConfig",
    "PreferenceWeightConfig",
    "ScenarioConfig",
    "SeedPartitionConfig",
    "SeepagePhysicsConfig",
    "SignalTimingConfig",
    "validate_runtime_config",
    "DecisionRecord",
    "EpisodeOutcomeSummary",
    "ExecutedAction",
    "Observation",
    "RequestedAction",
    "SignalPhaseColor",
    "SignalState",
    "StepOutcome",
    "StepResult",
    "EpisodeMetrics",
    "QueuedVehicle",
    "SignalAutomaton",
    "TrafficIntersectionSimulator",
    "HeadlessEnvContractAdapter",
    "LegalPhaseShield",
    "ShieldDecision",
    "SignalController",
    "VectorPolicyAdapter",
]
