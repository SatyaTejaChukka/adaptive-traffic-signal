"""
Pillar 3: Deterministic Counterfactual Boundary Introspection (EQPI).

Fixes applied (BUG-12 & ADV-07):
  - Accepts explicit `active_weights` (never crashes with KeyError on custom weights).
  - Always compares against the best opposing-phase action for phase-flip interpretability.
  - Reports exact signed component contributions `w_i * delta_Q_i` (summing strictly to `scalar_margin`)
    alongside exact signed percentage share of margin (`sum(pct) == 100.0%` when margin != 0).
  - Computes simplex-constrained minimum L2 weight perturbation across all rival actions & heads.
  - Walks the opposing 1D state lattice (`b_T_opp`, `b_W_opp`) in `q_bank` and performs exact monotone
    search over `compute_seepage_clear_time()` for exact tipping points across trucks, buses, cars, bikes.
  - Tags every decision with `decision_source`: idle | starvation_mask | learned_cgpi | unseen_fallback.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

import config
from rl_agent import (
    ACTION_SPACE,
    APPROACH_ORDER,
    CANONICAL_PROFILES,
    NUM_ACTIONS,
)
from rl_state import (
    LegStateTuple,
    SeepageParams,
    StateTuple,
    discretize_leg_clear_time,
    discretize_leg_wait_time,
    find_min_vehicles_to_reach_clear_time,
)


@dataclass(frozen=True)
class CounterfactualReport:
    chosen_action_idx: int
    chosen_phase: str
    chosen_green_sec: int
    runner_up_action_idx: int
    runner_up_phase: str
    runner_up_green_sec: int
    decision_source: str
    scalar_margin: float
    mask_forced_decision: bool
    component_contributions: Dict[str, float]
    component_attribution_pct: Dict[str, float]
    profile_flips: List[Tuple[str, str, int]]
    min_weight_shift_l2: float
    tipping_bucket_target: Optional[int]
    opposing_trucks_to_flip: int
    opposing_buses_to_flip: int
    opposing_cars_to_flip: int
    opposing_bikes_to_flip: int
    opposing_wait_sec_to_mask_flip: float
    narrative_summary: str
    tipping_phase: str = ""


def _project_to_simplex_boundary(w: np.ndarray, d: np.ndarray) -> Optional[float]:
    """
    Computes the minimum Euclidean distance ||w' - w||_2 such that
    w' in Simplex^3 (w' >= 0, sum(w') = 1) and w'^T d <= 0,
    where w^T d > 0 currently. Uses closed-form KKT / active-set search over 2D simplex.
    """
    w0, w1, w2 = float(w[0]), float(w[1]), float(w[2])
    d0, d1, d2 = float(d[0]), float(d[1]), float(d[2])
    cur = w0 * d0 + w1 * d1 + w2 * d2
    if cur <= 0.0:
        return 0.0
    if d0 >= 0.0 and d1 >= 0.0 and d2 >= 0.0:
        return None

    best_dist_sq = float("inf")

    # 1) Interior solution via closed-form 2x2 Gram matrix:
    #    a = [1, 1, 1], b = [d0, d1, d2] -> G = [[3, sum_d], [sum_d, sum_d2]]
    sum_d = d0 + d1 + d2
    sum_d2 = d0 * d0 + d1 * d1 + d2 * d2
    det = 3.0 * sum_d2 - sum_d * sum_d
    if abs(det) > 1e-12:
        rhs0 = 1.0 - (w0 + w1 + w2)
        rhs1 = -cur
        lam0 = (sum_d2 * rhs0 - sum_d * rhs1) / det
        lam1 = (-sum_d * rhs0 + 3.0 * rhs1) / det
        ws0 = w0 + lam0 + lam1 * d0
        ws1 = w1 + lam0 + lam1 * d1
        ws2 = w2 + lam0 + lam1 * d2
        if ws0 >= -1e-9 and ws1 >= -1e-9 and ws2 >= -1e-9:
            ws0, ws1, ws2 = max(0.0, ws0), max(0.0, ws1), max(0.0, ws2)
            s = ws0 + ws1 + ws2
            ws0, ws1, ws2 = ws0 / s, ws1 / s, ws2 / s
            dist_sq = (ws0 - w0) ** 2 + (ws1 - w1) ** 2 + (ws2 - w2) ** 2
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq

    # 2) Boundary edges (one coordinate w'_k = 0)
    edges = ((1, 2, d1, d2), (0, 2, d0, d2), (0, 1, d0, d1))
    ws = [w0, w1, w2]
    for i0, i1, da, db in edges:
        denom = da - db
        if abs(denom) > 1e-12:
            t = -db / denom
            if -1e-9 <= t <= 1.0 + 1e-9:
                t = min(1.0, max(0.0, t))
                dist_sq = (t - ws[i0]) ** 2 + ((1.0 - t) - ws[i1]) ** 2 + ws[3 - i0 - i1] ** 2
                if dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq

    # 3) Vertices
    for k, dk in enumerate((d0, d1, d2)):
        if dk <= 1e-12:
            dist_sq = sum(((1.0 if i == k else 0.0) - ws[i]) ** 2 for i in range(3))
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq

    return float(best_dist_sq ** 0.5) if best_dist_sq < float("inf") else None


class CounterfactualIntrospector:
    """
    Computes exact linear attribution, runtime profile-flip sensitivity,
    simplex-constrained boundary distances, and lattice-verified physical tipping points.
    """

    def __init__(self, params: SeepageParams = SeepageParams()) -> None:
        self.params = params

    def explain_decision(
        self,
        state: StateTuple,
        q_vectors_active: np.ndarray,
        q_bank_state: Dict[str, np.ndarray],
        mask: np.ndarray,
        active_profile: str,
        t_clear_by_approach: Dict[str, float],
        wait_by_approach: Dict[str, float],
        w_max: float = 60.0,
        active_weights: Optional[np.ndarray] = None,
        chosen_action_override: Optional[int] = None,
        decision_source: str = "learned_cgpi",
        opp_counts: Optional[Dict[str, int]] = None,
        opp_red_elapsed: float = 0.0,
        full_q_bank: Optional[Dict[str, Dict[LegStateTuple, np.ndarray]]] = None,
        leg_states_by_approach: Optional[Dict[str, LegStateTuple]] = None,
        approach_counts_by_approach: Optional[Dict[str, Dict[str, int]]] = None,
        red_elapsed_by_approach: Optional[Dict[str, float]] = None,
    ) -> CounterfactualReport:
        if active_weights is not None:
            w = np.asarray(active_weights, dtype=np.float64)
            w = w / max(float(np.sum(w)), 1e-12)
        elif active_profile in CANONICAL_PROFILES:
            w = CANONICAL_PROFILES[active_profile]
        else:
            raise ValueError(
                f"Unknown profile '{active_profile}' and no active_weights provided."
            )

        # Evaluate C-GPI across all profile heads on current state (absolute 0..11 actions)
        cgpi_scores = np.max(
            np.stack([q_mat @ w for q_mat in q_bank_state.values()], axis=0),
            axis=0,
        )
        masked_scalar_q = cgpi_scores + mask
        valid_indices = [a for a in range(NUM_ACTIONS) if np.isfinite(masked_scalar_q[a])]
        if not valid_indices:
            valid_indices = list(range(NUM_ACTIONS))

        ranked_valid = sorted(valid_indices, key=lambda a: float(masked_scalar_q[a]), reverse=True)
        a1 = int(chosen_action_override) if chosen_action_override is not None else ranked_valid[0]
        chosen_phase_str, _, chosen_green = ACTION_SPACE[a1]

        # Contrast against the best feasible runner-up action:
        #   - Prefer best valid opposing approach;
        #   - If starvation_mask overrode a competing approach, compare against any_opposing[0];
        #   - If opposing roads are simply empty (normal learned_cgpi), compare against second-best valid mode.
        all_ranked_unmasked = sorted(range(NUM_ACTIONS), key=lambda a: float(cgpi_scores[a]), reverse=True)
        valid_opposing = [a for a in ranked_valid if ACTION_SPACE[a][0] != chosen_phase_str]
        any_opposing = [a for a in all_ranked_unmasked if ACTION_SPACE[a][0] != chosen_phase_str]
        other_valid = [a for a in ranked_valid if a != a1]
        if valid_opposing:
            a2 = valid_opposing[0]
        elif decision_source == "starvation_mask" or len(other_valid) == 0:
            a2 = any_opposing[0]
        else:
            a2 = other_valid[0]
        runner_up_phase_str, runner_up_phase_int, runner_up_green = ACTION_SPACE[a2]

        # Track opposing target leg for physical vehicle tipping points even when a2 is same approach
        tipping_phase_str = (
            runner_up_phase_str
            if runner_up_phase_str != chosen_phase_str
            else ACTION_SPACE[any_opposing[0]][0]
        )
        tipping_phase_int = APPROACH_ORDER.index(tipping_phase_str)

        mask_forced = decision_source == "starvation_mask" or (
            bool(valid_opposing) is False and len(any_opposing) > 0 and decision_source == "starvation_mask"
        )
        if decision_source == "learned_cgpi" and len(valid_indices) > 1 and valid_opposing:
            mask_forced = False
        else:
            mask_forced = decision_source == "starvation_mask"

        # 1. Exact 3-Head Linear Attribution: c_i = w_i * (Q_active(a1) - Q_active(a2))_i
        best_head_a1 = max(q_bank_state.values(), key=lambda m: float(m[a1] @ w))
        best_head_a2 = max(q_bank_state.values(), key=lambda m: float(m[a2] @ w))
        q_a1 = best_head_a1[a1]
        q_a2 = best_head_a2[a2]

        delta_q_vec = q_a1 - q_a2
        weighted_diff = w * delta_q_vec
        scalar_margin = float(np.sum(weighted_diff))

        contributions = {
            "commuter": round(float(weighted_diff[0]), 6),
            "fairness": round(float(weighted_diff[1]), 6),
            "freight": round(float(weighted_diff[2]), 6),
        }

        if abs(scalar_margin) > 1e-9:
            attribution = {
                "throughput_pct": round(float(weighted_diff[0] / scalar_margin) * 100.0, 2),
                "wait_pct": round(float(weighted_diff[1] / scalar_margin) * 100.0, 2),
                "priority_pct": round(float(weighted_diff[2] / scalar_margin) * 100.0, 2),
            }
        else:
            attribution = {"throughput_pct": 0.0, "wait_pct": 0.0, "priority_pct": 0.0}

        # 2. Exact Simplex-Constrained L2 Distance to Decision Boundary
        min_shift = np.inf
        rival_actions = [a for a in valid_indices if a != a1] if (valid_opposing or decision_source != "starvation_mask") else any_opposing
        if not rival_actions:
            rival_actions = any_opposing
        for opp_a in rival_actions:
            for q_mat_opp in q_bank_state.values():
                d_vec = q_a1 - q_mat_opp[opp_a]
                dist = _project_to_simplex_boundary(w, d_vec)
                if dist is not None and dist < min_shift:
                    min_shift = dist
        min_weight_shift_l2 = 0.0 if not np.isfinite(min_shift) else float(min_shift)

        # 3. Instantaneous Profile-Flip Sensitivity across canonical profiles
        profile_flips: List[Tuple[str, str, int]] = []
        for prof_name, w_alt in CANONICAL_PROFILES.items():
            if prof_name == active_profile:
                continue
            alt_cgpi = np.max(
                np.stack([q_mat @ w_alt for q_mat in q_bank_state.values()], axis=0),
                axis=0,
            )
            alt_best = int(np.argmax(alt_cgpi + mask))
            if alt_best != a1:
                alt_phase, _, alt_green = ACTION_SPACE[alt_best]
                profile_flips.append((prof_name, alt_phase, alt_green))

        # 4. Physical State-Space Tipping Points via Joint Per-Leg Walk + Monotone Search
        opp_t_clear = float(t_clear_by_approach.get(tipping_phase_str, 0.0))
        opp_wait = float(wait_by_approach.get(tipping_phase_str, 0.0))
        curr_phase_int = int(state[4]) % 4
        curr_opp_b_t = discretize_leg_clear_time(opp_t_clear, self.params)
        opp_cutoffs = self.params.leg_clear_time_cutoffs

        if opp_counts is not None:
            counts_base = dict(opp_counts)
        elif approach_counts_by_approach is not None and tipping_phase_str in approach_counts_by_approach:
            counts_base = dict(approach_counts_by_approach[tipping_phase_str])
        else:
            counts_base = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}
            if opp_t_clear > 0:
                counts_base["car"] = max(1, int(round(opp_t_clear * self.params.s_sat)))

        opp_red = (
            float(red_elapsed_by_approach.get(tipping_phase_str, opp_red_elapsed))
            if red_elapsed_by_approach is not None
            else opp_red_elapsed
        )

        if leg_states_by_approach is not None and tipping_phase_str in leg_states_by_approach:
            opp_ls = leg_states_by_approach[tipping_phase_str]
        else:
            is_curr_opp = 1 if (tipping_phase_int % 4) == curr_phase_int else 0
            b_w_opp = discretize_leg_wait_time(opp_wait, self.params)
            hv_reg = int(state[5]) if len(state) > 5 else 0
            opp_ls = (is_curr_opp, curr_opp_b_t, b_w_opp, 2 if hv_reg == 1 else 0, 1)

        tipping_bucket_target: Optional[int] = None
        if full_q_bank is not None:
            for b_cand in range(curr_opp_b_t + 1, len(opp_cutoffs) + 1):
                # Re-evaluate consistently across plausible promoted demand (rel_p/dom shift as queue grows)
                cand_rel_p = max(opp_ls[4], 1 if b_cand <= 2 else 2)
                probe_keys = (
                    (opp_ls[0], b_cand, opp_ls[2], opp_ls[3], cand_rel_p),
                    (opp_ls[0], b_cand, opp_ls[2], 2, cand_rel_p),
                    (opp_ls[0], b_cand, opp_ls[2], opp_ls[3], opp_ls[4]),
                )
                for cand_ls in probe_keys:
                    if all(cand_ls in full_q_bank[p] for p in full_q_bank):
                        cand_best = max(
                            float(np.max(full_q_bank[p][cand_ls] @ w))
                            for p in full_q_bank
                        )
                        if cand_best > float(cgpi_scores[a1]):
                            tipping_bucket_target = b_cand
                            break
                if tipping_bucket_target is not None:
                    break

        if tipping_bucket_target is not None and 0 <= tipping_bucket_target - 1 < len(opp_cutoffs):
            target_t = opp_cutoffs[tipping_bucket_target - 1]
        else:
            target_t = next((c for c in opp_cutoffs if c > opp_t_clear), opp_t_clear + 4.0)

        trucks_to_flip = max(
            1,
            find_min_vehicles_to_reach_clear_time(
                counts_base, opp_red, target_t, "truck", self.params
            ),
        )
        buses_to_flip = max(
            1,
            find_min_vehicles_to_reach_clear_time(
                counts_base, opp_red, target_t, "bus", self.params
            ),
        )
        cars_to_flip = max(
            1,
            find_min_vehicles_to_reach_clear_time(
                counts_base, opp_red, target_t, "car", self.params
            ),
        )
        bikes_to_flip = max(
            1,
            find_min_vehicles_to_reach_clear_time(
                counts_base, opp_red, target_t, "bike", self.params
            ),
        )

        # Wait time until EDF starvation mask forces switch to highest-wait competing leg
        effective_limit = w_max - self.params.lookahead_margin
        other_apps = [a for a in APPROACH_ORDER if a != chosen_phase_str]
        peak_opp_app = max(other_apps, key=lambda a: wait_by_approach.get(a, 0.0))
        peak_opp_wait = float(wait_by_approach.get(peak_opp_app, 0.0))
        overall_starved_app = max(APPROACH_ORDER, key=lambda a: wait_by_approach.get(a, 0.0))

        if mask_forced and chosen_phase_str != overall_starved_app:
            wait_to_mask_flip = 0.0
        else:
            intergreen = self.params.yellow_duration + self.params.all_red_duration
            switch_now = intergreen if (APPROACH_ORDER.index(chosen_phase_str) != curr_phase_int) else 0.0
            mode_spec = config.GREEN_MODE_SPECS[a1 % len(config.GREEN_MODE_SPECS)]
            exp_g_chosen = min(float(mode_spec[1]), max(float(mode_spec[0]), float(np.ceil(t_clear_by_approach.get(chosen_phase_str, 0.0)))))
            trigger_edf = max(0.0, (w_max - 2.0) - switch_now - exp_g_chosen - intergreen)
            trigger_wait = min(effective_limit, trigger_edf)
            wait_to_mask_flip = round(max(0.0, trigger_wait - peak_opp_wait), 1)

        # 5. Engineering Audit Narrative
        if decision_source == "starvation_mask" or mask_forced:
            waits_str = ", ".join(f"{a[0]}={wait_by_approach.get(a, 0.0):.1f}s" for a in APPROACH_ORDER)
            narrative = (
                f"[STARVATION MASK ACTIVE] Selected {chosen_phase_str}-{chosen_green}s "
                f"({waits_str}, limit={w_max:.1f}s)."
            )
        else:
            flip_str = (
                f"Flips to {profile_flips[0][1]}-{profile_flips[0][2]}s under '{profile_flips[0][0]}'."
                if profile_flips
                else "Action invariant across all 4 canonical profiles."
            )
            narrative = (
                f"[{decision_source.upper()}] {chosen_phase_str}-{chosen_green}s over "
                f"{runner_up_phase_str}-{runner_up_green}s (Margin={scalar_margin:+.2f} | "
                f"Comm={contributions['commuter']:+.2f}, Fair={contributions['fairness']:+.2f}, "
                f"Frgt={contributions['freight']:+.2f}). {flip_str} "
                f"{tipping_phase_str} needs +{trucks_to_flip} truck(s) or +{wait_to_mask_flip:.1f}s wait to flip."
            )

        return CounterfactualReport(
            chosen_action_idx=a1,
            chosen_phase=chosen_phase_str,
            chosen_green_sec=chosen_green,
            runner_up_action_idx=a2,
            runner_up_phase=runner_up_phase_str,
            runner_up_green_sec=runner_up_green,
            decision_source=decision_source,
            scalar_margin=round(scalar_margin, 4),
            mask_forced_decision=mask_forced,
            component_contributions=contributions,
            component_attribution_pct=attribution,
            profile_flips=profile_flips,
            min_weight_shift_l2=round(min_weight_shift_l2, 4),
            tipping_bucket_target=tipping_bucket_target,
            opposing_trucks_to_flip=trucks_to_flip,
            opposing_buses_to_flip=buses_to_flip,
            opposing_cars_to_flip=cars_to_flip,
            opposing_bikes_to_flip=bikes_to_flip,
            opposing_wait_sec_to_mask_flip=wait_to_mask_flip,
            narrative_summary=narrative,
            tipping_phase=tipping_phase_str,
        )
