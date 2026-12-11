"""
Reward computation module for SeepageRL.
Routes duration-normalized SMDP vector rewards across Commuter Clearance, Fairness/Delay,
and Heavy-Freight Progression heads, with scalarization support for baselines.
"""

from typing import Dict, Optional
import numpy as np

from rl_state import SeepageParams
from rl_agent import CANONICAL_PROFILES, compute_smdp_vector_reward


def compute_vector_reward(
    discharged_counts_by_class: Dict[str, int],
    cumulative_queue_pcu_sec: float,
    cumulative_wait_sec: float,
    cumulative_priority_wait_sec: float,
    elapsed_dt: float,
    phase_switched: bool,
    params: SeepageParams = SeepageParams(),
    max_wait_sec: float = 0.0,
    cumulative_hv_wait_sec: Optional[float] = None,
    wasted_green_sec: float = 0.0,
) -> np.ndarray:
    """Computes the 3-component duration-normalized SMDP reward vector."""
    return compute_smdp_vector_reward(
        discharged_counts_by_class=discharged_counts_by_class,
        cumulative_queue_pcu_sec=cumulative_queue_pcu_sec,
        cumulative_wait_sec=cumulative_wait_sec,
        cumulative_priority_wait_sec=cumulative_priority_wait_sec,
        elapsed_dt=elapsed_dt,
        phase_switched=phase_switched,
        params=params,
        max_wait_sec=max_wait_sec,
        cumulative_hv_wait_sec=cumulative_hv_wait_sec,
        wasted_green_sec=wasted_green_sec,
    )


def scalarize_vector_reward(
    reward_vec: np.ndarray,
    profile_name: str = "balanced",
    weights: Optional[np.ndarray] = None,
) -> float:
    """Scalarizes a 3-component reward vector using profile weights or custom vector."""
    w = weights if weights is not None else CANONICAL_PROFILES.get(profile_name, CANONICAL_PROFILES["balanced"])
    return float(np.dot(reward_vec, w))
