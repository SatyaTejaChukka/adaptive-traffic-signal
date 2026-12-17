"""Counterfactual value attribution and model-conditional what-if analysis (`Phase F1`).

Separates:
  (i) Exact linear arithmetic over stored Q-tables + uncertainty spread,
  (ii) Exact 2D Simplex^3 weight-space decision boundary clipping, and
  (iii) Explicit conditional what-if predictions evaluated under predictor [p10, p50, p90].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple
import numpy as np

from config import ACTION_SPACE, APPROACH_ORDER
from rl_agent import NUM_ACTIONS, NUM_MODES
from counterfactual_explainer import _min_cgpi_simplex_distance
from rl_state import SeepageParams
from seepagerl.control.fairness import HeuristicEDFScheduler
from seepagerl.control.morl import PairwiseFRAPSMDPController
from seepagerl.environment.types import Observation
from seepagerl.model.seepage import SeepageClearancePredictor


@dataclass(frozen=True)
class ModelRelativeExplanation:
    """Explicit separation between Q-table arithmetic and model-dependent what-if bounds."""

    chosen_action_idx: int
    runner_up_action_idx: int
    policy_source: str
    value_margin: float
    head_contributions: Dict[str, float]
    simplex_distance_to_flip: Optional[float]
    unseen_state_flag: bool
    q_spread_across_profiles: float
    conditional_what_if_note: str
    conditional_clear_sec_p10_p50_p90: Tuple[float, float, float]


def explain_morl_decision(
    controller: PairwiseFRAPSMDPController,
    obs: Observation,
    scheduler: Optional[HeuristicEDFScheduler] = None,
    predictor: Optional[SeepageClearancePredictor] = None,
) -> ModelRelativeExplanation:
    """Produce a scoped explanation strictly relative to stored Q estimates and predictor."""
    sched = scheduler or controller.scheduler
    f_dec = sched.evaluate(obs)
    feasible = set(f_dec.feasible_action_indices if f_dec.feasible_action_indices else range(NUM_ACTIONS))
    enc = controller.encoder.encode(obs)
    w = controller.active_weights
    unseen = not controller._has_visited(obs)

    # Assemble scalarized GPI winners across profiles
    q_by_prof: Dict[str, np.ndarray] = {
        p: controller._assemble_q(p, enc.leg_states, enc.pair_states)
        for p in controller.profiles
    }
    gpi_scores, spread = controller.compute_gpi_scores(obs)

    prop = controller.act(obs, training=False)
    a1 = prop.action_idx
    visited_p1 = [p for p in controller.profiles if controller._is_action_visited(p, enc.leg_states, a1)]
    p1_pool = visited_p1 if visited_p1 else controller.profiles
    a1_prof = max(p1_pool, key=lambda p: float(q_by_prof[p][a1] @ w))

    # Best feasible runner-up under different approach if possible
    a1_app = a1 // NUM_MODES
    rivals = [a for a in feasible if a != a1 and (a // NUM_MODES) != a1_app]
    if not rivals:
        rivals = [a for a in feasible if a != a1]
    visited_rivals = [a for a in rivals if math.isfinite(gpi_scores[a])]
    r_pool = visited_rivals if visited_rivals else rivals
    a2 = max(r_pool, key=lambda a: float(gpi_scores[a])) if r_pool else a1
    visited_p2 = [p for p in controller.profiles if controller._is_action_visited(p, enc.leg_states, a2)]
    p2_pool = visited_p2 if visited_p2 else controller.profiles
    a2_prof = max(p2_pool, key=lambda p: float(q_by_prof[p][a2] @ w))

    q1_vec = q_by_prof[a1_prof][a1]
    q2_vec = q_by_prof[a2_prof][a2]
    diff = q1_vec - q2_vec
    contribs = {
        "commuter": round(float(w[0] * diff[0]), 6),
        "fairness": round(float(w[1] * diff[1]), 6),
        "freight": round(float(w[2] * diff[2]), 6),
    }
    margin = round(float(sum(contribs.values())), 6)

    q_a1_heads = [q_by_prof[p][a1] for p in controller.profiles]
    q_a2_heads = [q_by_prof[p][a2] for p in controller.profiles] if a2 != a1 else []
    min_simplex = _min_cgpi_simplex_distance(w, q_a1_heads, q_a2_heads) if q_a2_heads else None

    target_app = ACTION_SPACE[a1][0]
    opp_apps = [a for a in APPROACH_ORDER if a != target_app]
    strongest_opp = max(opp_apps, key=lambda a: obs.clearance_sec_by_approach[a])
    pred = predictor or SeepageClearancePredictor(params=SeepageParams())
    c_pred = pred.predict_distribution(
        dict(obs.queue_counts_by_approach[strongest_opp]),
        red_elapsed_sec=obs.max_wait_sec_by_approach[strongest_opp],
        n_samples=64,
        seed=int(obs.sim_time_sec) + 17,
    )

    return ModelRelativeExplanation(
        chosen_action_idx=int(a1),
        runner_up_action_idx=int(a2),
        policy_source=prop.policy_source,
        value_margin=margin,
        head_contributions=contribs,
        simplex_distance_to_flip=round(float(min_simplex), 6) if min_simplex is not None else None,
        unseen_state_flag=bool(unseen),
        q_spread_across_profiles=round(float(spread), 6),
        conditional_what_if_note=(
            f"Conditional on fitted predictor ({pred.model_name}) & stored tabular Q estimates; "
            f"opposing {strongest_opp} clearance interval is model-predicted, not physical ground truth."
        ),
        conditional_clear_sec_p10_p50_p90=(
            round(c_pred.p10_sec, 3),
            round(c_pred.p50_sec, 3),
            round(c_pred.p90_sec, 3),
        ),
    )
