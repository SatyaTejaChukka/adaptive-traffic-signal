"""Documented multi-objective costs, canonical preference naming, and unbiased SMDP returns (`Phase D2`).

Eliminates positive reward baselines so extending a green duration with zero
traffic benefit can never earn spurious positive reward under variable-duration
SMDP transitions. Retains read-only alias resolution for legacy ``emergency_corridor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


V6_CANONICAL_PROFILES: Dict[str, Tuple[float, float, float]] = {
    "balanced": (0.30, 0.50, 0.20),
    "commuter_priority": (0.70, 0.25, 0.05),
    "freight_priority": (0.05, 0.25, 0.70),
    "heavy_freight_priority": (0.05, 0.10, 0.85),
}

LEGACY_PROFILE_ALIASES: Dict[str, str] = {
    "emergency_corridor": "heavy_freight_priority",
}


def resolve_profile_name(profile_name: str) -> Tuple[str, bool]:
    """Resolve canonical profile key, flagging legacy ``emergency_corridor`` reads cleanly."""
    if profile_name in V6_CANONICAL_PROFILES:
        return profile_name, False
    if profile_name in LEGACY_PROFILE_ALIASES:
        return LEGACY_PROFILE_ALIASES[profile_name], True
    raise ValueError(f"Unknown preference profile: {profile_name!r}")


def get_profile_weights(profile_name: str) -> np.ndarray:
    """Return normalized 3-element preference weights for a canonical or aliased profile."""
    resolved, _ = resolve_profile_name(profile_name)
    vec = np.asarray(V6_CANONICAL_PROFILES[resolved], dtype=np.float64)
    return vec / float(np.sum(vec))


def effective_smdp_discount(elapsed_dt_sec: float, gamma: float = 0.90, dt_ref_sec: float = 5.0) -> float:
    """Continuous-time SMDP Bellman discount factor ``gamma ** (elapsed_dt / dt_ref)``."""
    dt = max(0.0, float(elapsed_dt_sec))
    if dt <= 0.0:
        return 1.0
    return float(gamma ** (dt / max(1e-6, float(dt_ref_sec))))


@dataclass(frozen=True)
class CostObjectiveSpec:
    """Physical cost normalization constants and units (no positive reward baselines)."""

    commuter_wait_scale_sec: float = 60.0
    total_wait_scale_sec: float = 80.0
    freight_wait_scale_sec: float = 40.0
    wasted_green_penalty_per_sec: float = 0.12
    switch_penalty: float = 0.15
    tail_wait_excess_scale_sec: float = 40.0
    w_target_sec: float = 60.0


def compute_unbiased_smdp_cost_reward(
    cumulative_commuter_wait_sec: float,
    cumulative_wait_sec: float,
    cumulative_hv_wait_sec: float,
    wasted_green_sec: float,
    phase_switched: bool,
    max_wait_sec: float = 0.0,
    elapsed_dt_sec: float = 0.0,
    spec: CostObjectiveSpec = CostObjectiveSpec(),
) -> np.ndarray:
    """Compute strictly non-positive SMDP vector reward ``r = -cost <= 0``.

    Heads:
      [0] Commuter delay + wasted-green inefficiency cost (veh-s scaled)
      [1] System total wait + intergreen switch penalty + tail excess above W_target
      [2] Heavy-vehicle (bus + truck) delay cost (veh-s scaled)

    All three terms vanish when queues and wasted green are zero and `phase_switched`
    is False, guaranteeing that extending an empty/idle duration cannot gain reward.
    """
    if elapsed_dt_sec <= 0.0:
        return np.zeros(3, dtype=np.float64)

    c_comm = (
        max(0.0, float(cumulative_commuter_wait_sec)) / max(1e-6, spec.commuter_wait_scale_sec)
        + max(0.0, float(wasted_green_sec)) * float(spec.wasted_green_penalty_per_sec)
    )
    tail_excess = max(0.0, float(max_wait_sec) - float(spec.w_target_sec))
    c_fair = (
        max(0.0, float(cumulative_wait_sec)) / max(1e-6, spec.total_wait_scale_sec)
        + (float(spec.switch_penalty) if phase_switched else 0.0)
        + tail_excess / max(1e-6, spec.tail_wait_excess_scale_sec)
    )
    c_freight = max(0.0, float(cumulative_hv_wait_sec)) / max(1e-6, spec.freight_wait_scale_sec)
    return -np.array([c_comm, c_fair, c_freight], dtype=np.float64)


def scalarize_cost_reward(
    reward_vec: np.ndarray,
    profile_name: str = "balanced",
    weights: Optional[np.ndarray] = None,
) -> float:
    """Scalarize 3-head reward vector using Simplex^3 weights."""
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (3,) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights must be a finite non-negative 3-vector with sum > 0")
        w = w / float(np.sum(w))
    else:
        w = get_profile_weights(profile_name)
    return float(np.dot(reward_vec, w))
