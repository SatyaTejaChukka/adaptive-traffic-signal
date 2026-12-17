"""Control contracts and compatibility adapters for SeepageRL controllers (`Phase B2`)."""

from seepagerl.control.baselines import (
    ControllerProposal,
    ContinuousDQNPolicy,
    FixedTimePolicy,
    LongestQueueProxyPolicy,
    ObservationController,
    WebsterFixedPolicy,
)
from seepagerl.control.fairness import HeuristicEDFScheduler, ServiceFairnessDecision
from seepagerl.control.features import (
    E0CountPCUEncoder,
    E1PairwiseFRAPEncoder,
    E2ContinuousEncoder,
    ObservationEncoder,
    PairwiseFRAPEncodedState,
    SimpleCountPCUState,
)
from seepagerl.control.interfaces import (
    HeadlessEnvContractAdapter,
    SignalController,
    VectorPolicyAdapter,
)
from seepagerl.control.morl import PairwiseFRAPSMDPController, TabularE0SMDPController, V6EdgePolicyController
from seepagerl.control.objectives import (
    V6_CANONICAL_PROFILES,
    CostObjectiveSpec,
    compute_unbiased_smdp_cost_reward,
    effective_smdp_discount,
    get_profile_weights,
    resolve_profile_name,
    scalarize_cost_reward,
)
from seepagerl.control.shield import LegalPhaseShield, ShieldDecision

__all__ = [
    "ContinuousDQNPolicy",
    "ControllerProposal",
    "CostObjectiveSpec",
    "E0CountPCUEncoder",
    "E1PairwiseFRAPEncoder",
    "E2ContinuousEncoder",
    "FixedTimePolicy",
    "HeadlessEnvContractAdapter",
    "HeuristicEDFScheduler",
    "LegalPhaseShield",
    "LongestQueueProxyPolicy",
    "ObservationController",
    "ObservationEncoder",
    "PairwiseFRAPEncodedState",
    "PairwiseFRAPSMDPController",
    "ServiceFairnessDecision",
    "ShieldDecision",
    "SignalController",
    "SimpleCountPCUState",
    "TabularE0SMDPController",
    "V6_CANONICAL_PROFILES",
    "V6EdgePolicyController",
    "VectorPolicyAdapter",
    "WebsterFixedPolicy",
    "compute_unbiased_smdp_cost_reward",
    "effective_smdp_discount",
    "get_profile_weights",
    "resolve_profile_name",
    "scalarize_cost_reward",
]
