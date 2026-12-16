"""
Reward computation module for SeepageRL.
Routes balanced, positive-Q SMDP vector rewards across Commuter Clearance, Fairness/Delay,
and Heavy-Freight Progression heads, with validated profile scalarization.
"""

from typing import Dict, Optional
import numpy as np

from rl_state import SeepageParams
from rl_agent import CANONICAL_PROFILES, compute_smdp_vector_reward


def compute_vector_reward(
    discharged_counts_by_class: Dict[str, int],
    cumulative_queue_pcu_sec: float,
    cumulative_wait_sec: float,
    elapsed_dt: float,
    phase_switched: bool,
    params: SeepageParams = SeepageParams(),
    max_wait_sec: float = 0.0,
    cumulative_hv_wait_sec: float = 0.0,
    cumulative_commuter_wait_sec: float = 0.0,
    cumulative_queue_veh_sec: float = 0.0,
    cumulative_hv_veh_sec: float = 0.0,
    cumulative_commuter_veh_sec: float = 0.0,
    wasted_green_sec: float = 0.0,
) -> np.ndarray:
    """Computes the 3-component balanced positive-Q SMDP vector reward."""
    return compute_smdp_vector_reward(
        discharged_counts_by_class=discharged_counts_by_class,
        cumulative_queue_pcu_sec=cumulative_queue_pcu_sec,
        cumulative_wait_sec=cumulative_wait_sec,
        elapsed_dt=elapsed_dt,
        phase_switched=phase_switched,
        params=params,
        max_wait_sec=max_wait_sec,
        cumulative_hv_wait_sec=cumulative_hv_wait_sec,
        cumulative_commuter_wait_sec=cumulative_commuter_wait_sec,
        cumulative_queue_veh_sec=cumulative_queue_veh_sec,
        cumulative_hv_veh_sec=cumulative_hv_veh_sec,
        cumulative_commuter_veh_sec=cumulative_commuter_veh_sec,
        wasted_green_sec=wasted_green_sec,
    )


def scalarize_vector_reward(
    reward_vec: np.ndarray,
    profile_name: str = "balanced",
    weights: Optional[np.ndarray] = None,
) -> float:
    """Scalarizes a 3-component reward vector using validated canonical profiles or Simplex^3 weights."""
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (3,) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights must be a non-negative 3-element vector with sum > 0.")
        w = w / float(np.sum(w))
    elif profile_name in CANONICAL_PROFILES:
        w = CANONICAL_PROFILES[profile_name]
    else:
        raise ValueError(f"Unknown canonical profile: '{profile_name}'")
    return float(np.dot(reward_vec, w))
