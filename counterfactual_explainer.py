"""
Pillar 3: Deterministic Counterfactual Boundary Introspection (EQPI).

Implements:
  - Exact signed 3-head component contributions (`sum(c_i) == scalar_margin`)
  - Exact 2D Simplex^3 convex polygon clipping for C-GPI multi-head boundary L2 distances
  - Exact tie-safe profile-flip sensitivity across canonical weights
  - Joint 4-leg physical counterfactual search over full Pairwise-FRAP + EDF evaluation
    to locate true vehicle and wait-time decision-flipping tipping points.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

import config
from rl_agent import (
    ACTION_SPACE,
    APPROACH_ORDER,
    CANONICAL_PROFILES,
    NUM_ACTIONS,
    NUM_MODES,
    _compute_edf_mask_list,
    min_green_for_clear_time,
)
from rl_state import (
    LegStateTuple,
    PairStateTuple,
    SeepageParams,
    StateTuple,
    compute_seepage_clear_time,
    discretize_leg_clear_time,
    encode_all_leg_states,
    encode_pair_states_for_leg,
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
    wait_mask_target_phase: str = ""


def _clip_polygon_halfplane(
    poly: List[np.ndarray],
    d: np.ndarray,
) -> List[np.ndarray]:
    """Clips convex polygon `poly` in R^3 (lying on Delta^2) by halfspace v . d <= 0."""
    if not poly:
        return []
    out: List[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        da = float(np.dot(a, d))
        db = float(np.dot(b, d))
        a_in = da <= 1e-12
        b_in = db <= 1e-12
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            denom = da - db
            t = da / denom if abs(denom) > 1e-15 else 0.0
            t = min(1.0, max(0.0, t))
            out.append(a + t * (b - a))
        elif (not a_in) and b_in:
            denom = da - db
            t = da / denom if abs(denom) > 1e-15 else 0.0
            t = min(1.0, max(0.0, t))
            out.append(a + t * (b - a))
            out.append(b)
    return out


def _min_dist_to_convex_polygon(w: np.ndarray, poly: List[np.ndarray]) -> Optional[float]:
    if not poly:
        return None
    best_sq = float("inf")
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        ab_sq = float(np.dot(ab, ab))
        if ab_sq <= 1e-18:
            d_sq = float(np.sum((w - a) ** 2))
        else:
            t = min(1.0, max(0.0, float(np.dot(w - a, ab)) / ab_sq))
            proj = a + t * ab
            d_sq = float(np.sum((w - proj) ** 2))
        if d_sq < best_sq:
            best_sq = d_sq
    return float(math.sqrt(max(0.0, best_sq)))


def _project_to_simplex_boundary(w: np.ndarray, d: np.ndarray) -> Optional[float]:
    """
    Exact minimum Euclidean distance ||w' - w||_2 over w' in Simplex^3 (sum=1, w'>=0)
    satisfying w'^T d <= 0.
    """
    d_arr = np.asarray(d, dtype=np.float64)
    if float(np.dot(w, d_arr)) <= 0.0:
        return 0.0
    if float(d_arr[0]) > 1e-12 and float(d_arr[1]) > 1e-12 and float(d_arr[2]) > 1e-12:
        return None
    poly = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]
    clipped = _clip_polygon_halfplane(poly, d_arr)
    return _min_dist_to_convex_polygon(np.asarray(w, dtype=np.float64), clipped)


def _min_cgpi_simplex_distance(
    w: np.ndarray,
    q_a1_by_head: List[np.ndarray],
    q_opp_by_head: List[np.ndarray],
) -> Optional[float]:
    """
    Exact minimum ||w' - w||_2 over w' in Simplex^3 such that max_k (w'^T q_opp_k) >= max_m (w'^T q_a1_m),
    i.e., taking the minimum distance over all rival heads k to the convex polygon:
      Delta^2 intersect { w' . (q_a1_m - q_opp_k) <= 0  for all m in M }.
    """
    uniq_a1: List[np.ndarray] = []
    seen_a1 = set()
    for arr in q_a1_by_head:
        k = (round(float(arr[0]), 9), round(float(arr[1]), 9), round(float(arr[2]), 9))
        if k not in seen_a1:
            seen_a1.add(k)
            uniq_a1.append(arr)

    uniq_opp: List[np.ndarray] = []
    seen_opp = set()
    for arr in q_opp_by_head:
        k = (round(float(arr[0]), 9), round(float(arr[1]), 9), round(float(arr[2]), 9))
        if k not in seen_opp:
            seen_opp.add(k)
            uniq_opp.append(arr)

    base_tri = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]
    best: Optional[float] = None
    for q_ok in uniq_opp:
        # Strict elementwise dominance by any a1 head means q_ok loses at all Simplex corners
        dominated = False
        for q_am in uniq_a1:
            d = q_am - q_ok
            if d[0] > 1e-12 and d[1] > 1e-12 and d[2] > 1e-12:
                dominated = True
                break
        if dominated:
            continue
        poly = list(base_tri)
        for q_am in uniq_a1:
            poly = _clip_polygon_halfplane(poly, q_am - q_ok)
            if not poly:
                break
        if poly:
            dist = _min_dist_to_convex_polygon(w, poly)
            if dist is not None and (best is None or dist < best):
                best = dist
    return best


class CounterfactualIntrospector:
    """
    Computes exact signed 3-head linear attribution, exact multi-head C-GPI Simplex^3
    boundary distances, tie-consistent profile sensitivity, and true joint-state
    physical vehicle/wait tipping points.
    """

    def __init__(self, params: SeepageParams = SeepageParams()) -> None:
        self.params = params

    def _eval_joint_policy(
        self,
        curr_phase: int,
        w: np.ndarray,
        t_map: Dict[str, float],
        w_map: Dict[str, float],
        c_map: Dict[str, Dict[str, int]],
        full_q_bank: Dict[str, Dict[LegStateTuple, np.ndarray]],
        full_pair_bank: Optional[Dict[str, Dict[PairStateTuple, np.ndarray]]],
        enable_mask: bool = True,
        w_max: float = config.STARVATION_WAIT_THRESHOLD,
        legs_override: Optional[Tuple[LegStateTuple, ...]] = None,
        pairs_override: Optional[Tuple[Tuple[PairStateTuple, ...], ...]] = None,
    ) -> Tuple[int, np.ndarray, np.ndarray]:
        """Pure read-only joint evaluation matching DecomposedVectorQLearner + EDF mask."""
        legs = (
            legs_override
            if legs_override is not None
            else encode_all_leg_states(curr_phase, t_map, w_map, c_map, self.params)
        )
        pairs = (
            pairs_override
            if pairs_override is not None
            else tuple(encode_pair_states_for_leg(i, curr_phase, t_map, w_map, self.params) for i in range(4))
        )
        w0, w1, w2 = float(w[0]), float(w[1]), float(w[2])
        cgpi_list = [-math.inf] * NUM_ACTIONS

        for prof in CANONICAL_PROFILES:
            s_bank = full_q_bank.get(prof, {})
            p_bank = full_pair_bank.get(prof, {}) if full_pair_bank is not None else {}
            for leg_i in range(4):
                s_mat = s_bank.get(legs[leg_i])
                p_mats = [p_bank.get(ps) for ps in pairs[leg_i]] if p_bank else []
                for m_idx in range(NUM_MODES):
                    if s_mat is not None:
                        sv = s_mat[m_idx]
                        q0, q1, q2 = float(sv[0]), float(sv[1]), float(sv[2])
                    else:
                        q0 = q1 = q2 = 0.0
                    for pm in p_mats:
                        if pm is not None:
                            pv = pm[m_idx]
                            q0 += float(pv[0]) / 3.0
                            q1 += float(pv[1]) / 3.0
                            q2 += float(pv[2]) / 3.0
                    val = w0 * q0 + w1 * q1 + w2 * q2
                    a_idx = leg_i * NUM_MODES + m_idx
                    if val > cgpi_list[a_idx]:
                        cgpi_list[a_idx] = val

        q_counts = {a: sum(c_map.get(a, {}).values()) for a in APPROACH_ORDER}
        mask_list = _compute_edf_mask_list(
            wait_by_approach=w_map,
            t_clear_by_approach=t_map,
            q_count_by_approach=q_counts,
            w_max=w_max,
            enable_mask=enable_mask,
            current_phase=curr_phase,
            yellow_sec=self.params.yellow_duration,
            all_red_sec=self.params.all_red_duration,
            margin=self.params.lookahead_margin,
        )
        valid = [a for a in range(NUM_ACTIONS) if math.isfinite(mask_list[a])]
        if not valid:
            valid = list(range(NUM_ACTIONS))
        best = max(valid, key=lambda a: cgpi_list[a] + mask_list[a])
        return best, np.asarray(cgpi_list, dtype=np.float64), np.asarray(mask_list, dtype=np.float64)

    def _find_joint_vehicle_flip(
        self,
        curr_phase: int,
        chosen_phase_str: str,
        target_app: str,
        vehicle_class: str,
        w: np.ndarray,
        t_map: Dict[str, float],
        w_map: Dict[str, float],
        c_map: Dict[str, Dict[str, int]],
        red_map: Dict[str, float],
        full_q_bank: Dict[str, Dict[LegStateTuple, np.ndarray]],
        full_pair_bank: Optional[Dict[str, Dict[PairStateTuple, np.ndarray]]],
        w_max: float,
        max_add: int = 40,
        eval_cache: Optional[Dict[Tuple, int]] = None,
    ) -> int:
        """
        Finds minimum additional vehicles on `target_app` that cause the full joint policy
        (re-encoding all 4 legs' rel_p, dom, b_t, pair states, and EDF mask) to switch
        selected approach away from `chosen_phase_str`. Returns -1 if invariant in [1..max_add].
        """
        t_idx = APPROACH_ORDER.index(target_app)
        base_counts = dict(c_map[target_app])
        red_t = float(red_map.get(target_app, 0.0))
        base_pairs = tuple(encode_pair_states_for_leg(i, curr_phase, t_map, w_map, self.params) for i in range(4))
        c_upd = dict(c_map)
        t_upd = dict(t_map)
        max_g_top = float(config.GREEN_DURATION_OPTIONS[-1])
        has_pairs = full_pair_bank is not None and len(full_pair_bank.get("balanced", {})) > 0
        expected_dom = 1 if vehicle_class in ("bike", "rickshaw") else (0 if vehicle_class == "car" else 2)
        prev_b_t = -1
        pairs_all = base_pairs

        for add in range(1, max_add + 1):
            probe = dict(base_counts)
            probe[vehicle_class] = probe.get(vehicle_class, 0) + add
            c_upd[target_app] = probe
            new_t, _ = compute_seepage_clear_time(probe, red_t, self.params)
            t_upd[target_app] = new_t

            legs_key = encode_all_leg_states(curr_phase, t_upd, w_map, c_upd, self.params)
            leg_target = legs_key[t_idx]
            b_t = leg_target[1]
            if has_pairs and b_t != prev_b_t:
                pairs_all = tuple(
                    encode_pair_states_for_leg(i, curr_phase, t_upd, w_map, self.params)
                    for i in range(4)
                )
                prev_b_t = b_t

            req_dur_target = min_green_for_clear_time(new_t)
            ceil_target = min(int(max_g_top), int(math.ceil(new_t))) if new_t > 0.0 else 0
            cache_key = (target_app, legs_key, pairs_all if has_pairs else (), req_dur_target, ceil_target)

            if eval_cache is not None and cache_key in eval_cache:
                act_cand = eval_cache[cache_key]
            else:
                act_cand, _, _ = self._eval_joint_policy(
                    curr_phase=curr_phase,
                    w=w,
                    t_map=t_upd,
                    w_map=w_map,
                    c_map=c_upd,
                    full_q_bank=full_q_bank,
                    full_pair_bank=full_pair_bank,
                    enable_mask=True,
                    w_max=w_max,
                    legs_override=legs_key,
                    pairs_override=pairs_all,
                )
                if eval_cache is not None:
                    eval_cache[cache_key] = act_cand

            if ACTION_SPACE[act_cand][0] != chosen_phase_str:
                return add

            # Monotonic saturation: once dom (idx 3), rel_p (idx 4), b_t (idx 1),
            # and EDF clear ceiling > max_green are saturated, further additions cannot change any bin.
            if (
                vehicle_class in ("truck", "bus", "car")
                and ceil_target >= int(max_g_top)
                and b_t == 4
                and leg_target[3] == expected_dom
                and leg_target[4] == 2
            ):
                return -1
        return -1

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
        full_pair_bank: Optional[Dict[str, Dict[PairStateTuple, np.ndarray]]] = None,
        leg_states_by_approach: Optional[Dict[str, LegStateTuple]] = None,
        approach_counts_by_approach: Optional[Dict[str, Dict[str, int]]] = None,
        red_elapsed_by_approach: Optional[Dict[str, float]] = None,
    ) -> CounterfactualReport:
        del q_vectors_active, leg_states_by_approach  # Derived cleanly from q_bank_state / counts

        if active_weights is not None:
            w = np.asarray(active_weights, dtype=np.float64)
            w = w / max(float(np.sum(w)), 1e-12)
        elif active_profile in CANONICAL_PROFILES:
            w = CANONICAL_PROFILES[active_profile]
        else:
            raise ValueError(f"Unknown profile '{active_profile}' and no active_weights provided.")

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
        runner_up_phase_str, _, runner_up_green = ACTION_SPACE[a2]

        tipping_phase_str = (
            runner_up_phase_str
            if runner_up_phase_str != chosen_phase_str
            else ACTION_SPACE[any_opposing[0]][0]
        )
        mask_forced = decision_source == "starvation_mask"

        # 1. Exact 3-Head Linear Attribution: c_i = w_i * (Q_active(a1) - Q_active(a2))_i
        best_head_a1 = max(q_bank_state.values(), key=lambda m: float(m[a1] @ w))
        best_head_a2 = max(q_bank_state.values(), key=lambda m: float(m[a2] @ w))
        delta_q_vec = best_head_a1[a1] - best_head_a2[a2]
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

        # 2. Exact C-GPI Multi-Head Simplex^3 Polytope Distance
        q_a1_heads = [q_mat[a1] for q_mat in q_bank_state.values()]
        rival_actions = (
            valid_opposing
            if valid_opposing
            else (other_valid if decision_source != "starvation_mask" else any_opposing)
        )
        if not rival_actions:
            rival_actions = any_opposing

        min_shift = math.inf
        for opp_a in rival_actions:
            q_opp_heads = [q_mat[opp_a] for q_mat in q_bank_state.values()]
            dist = _min_cgpi_simplex_distance(w, q_a1_heads, q_opp_heads)
            if dist is not None and dist < min_shift:
                min_shift = dist
        min_weight_shift_l2 = 0.0 if not math.isfinite(min_shift) else float(min_shift)

        # 3. Tie-consistent Profile-Flip Sensitivity across canonical profiles
        profile_flips: List[Tuple[str, str, int]] = []
        for prof_name, w_alt in CANONICAL_PROFILES.items():
            if np.allclose(w_alt, w, atol=1e-9):
                continue
            alt_cgpi = np.max(
                np.stack([q_mat @ w_alt for q_mat in q_bank_state.values()], axis=0),
                axis=0,
            )
            alt_masked = alt_cgpi + mask
            alt_valid = [a for a in range(NUM_ACTIONS) if np.isfinite(alt_masked[a])]
            if not alt_valid:
                alt_valid = list(range(NUM_ACTIONS))
            alt_max = max(float(alt_masked[a]) for a in alt_valid)
            # Only record strict flip when chosen action `a1` is strictly beaten
            if float(alt_masked[a1]) < alt_max - 1e-12:
                alt_best = max(alt_valid, key=lambda a: float(alt_masked[a]))
                alt_phase, _, alt_green = ACTION_SPACE[alt_best]
                profile_flips.append((prof_name, alt_phase, alt_green))

        # 4. Joint-State Physical Vehicle Tipping Points on `tipping_phase_str`
        curr_phase_int = int(state[4]) % 4
        if approach_counts_by_approach is not None:
            c_map = {a: dict(approach_counts_by_approach.get(a, {})) for a in APPROACH_ORDER}
        else:
            c_map = {}
            for a in APPROACH_ORDER:
                if a == tipping_phase_str and opp_counts is not None:
                    c_map[a] = dict(opp_counts)
                else:
                    tc_a = float(t_clear_by_approach.get(a, 0.0))
                    n_c = max(1, int(round(tc_a * self.params.s_sat))) if tc_a > 0.0 else 0
                    c_map[a] = {"bike": 0, "rickshaw": 0, "car": n_c, "bus": 0, "truck": 0}

        if red_elapsed_by_approach is not None:
            red_map = {a: float(red_elapsed_by_approach.get(a, 0.0)) for a in APPROACH_ORDER}
        else:
            red_map = {a: (float(opp_red_elapsed) if a == tipping_phase_str else 0.0) for a in APPROACH_ORDER}

        tipping_bucket_target: Optional[int] = None
        if full_q_bank is not None and len(full_q_bank.get("balanced", {})) > 0:
            eval_cache: Dict[Tuple, int] = {}
            trucks_to_flip = self._find_joint_vehicle_flip(
                curr_phase_int, chosen_phase_str, tipping_phase_str, "truck",
                w, t_clear_by_approach, wait_by_approach, c_map, red_map,
                full_q_bank, full_pair_bank, w_max=w_max, eval_cache=eval_cache,
            )
            buses_to_flip = self._find_joint_vehicle_flip(
                curr_phase_int, chosen_phase_str, tipping_phase_str, "bus",
                w, t_clear_by_approach, wait_by_approach, c_map, red_map,
                full_q_bank, full_pair_bank, w_max=w_max, eval_cache=eval_cache,
            )
            cars_to_flip = self._find_joint_vehicle_flip(
                curr_phase_int, chosen_phase_str, tipping_phase_str, "car",
                w, t_clear_by_approach, wait_by_approach, c_map, red_map,
                full_q_bank, full_pair_bank, w_max=w_max, eval_cache=eval_cache,
            )
            bikes_to_flip = self._find_joint_vehicle_flip(
                curr_phase_int, chosen_phase_str, tipping_phase_str, "bike",
                w, t_clear_by_approach, wait_by_approach, c_map, red_map,
                full_q_bank, full_pair_bank, w_max=w_max, eval_cache=eval_cache,
            )
            if trucks_to_flip > 0:
                probe_t = dict(c_map[tipping_phase_str])
                probe_t["truck"] = probe_t.get("truck", 0) + trucks_to_flip
                new_t, _ = compute_seepage_clear_time(probe_t, red_map[tipping_phase_str], self.params)
                tipping_bucket_target = discretize_leg_clear_time(new_t, self.params)
        else:
            trucks_to_flip = -1
            buses_to_flip = -1
            cars_to_flip = -1
            bikes_to_flip = -1

        # 5. Wait Time until EDF Starvation Mask Forces Switch (occupied competing legs only)
        occ_apps = [a for a in APPROACH_ORDER if sum(c_map[a].values()) > 0]
        occ_other = [a for a in occ_apps if a != chosen_phase_str]
        if occ_other:
            peak_opp_app = max(occ_other, key=lambda a: wait_by_approach.get(a, 0.0))
            peak_opp_wait = float(wait_by_approach.get(peak_opp_app, 0.0))
        else:
            peak_opp_app = tipping_phase_str
            peak_opp_wait = 0.0

        effective_limit = w_max - self.params.lookahead_margin
        overall_starved_app = max(occ_apps, key=lambda a: wait_by_approach.get(a, 0.0)) if occ_apps else chosen_phase_str

        if not occ_other:
            wait_to_mask_flip = max(0.0, effective_limit)
        elif mask_forced and chosen_phase_str == overall_starved_app:
            wait_to_mask_flip = 0.0
        else:
            intergreen = self.params.yellow_duration + self.params.all_red_duration
            switch_now = intergreen if (APPROACH_ORDER.index(chosen_phase_str) != curr_phase_int) else 0.0
            mode_spec = config.GREEN_MODE_SPECS[a1 % len(config.GREEN_MODE_SPECS)]
            exp_g_chosen = (
                min(float(mode_spec[1]), max(float(mode_spec[0]), float(math.ceil(t_clear_by_approach.get(chosen_phase_str, 0.0)))))
                if mode_spec[2]
                else float(mode_spec[1])
            )
            trigger_edf = max(0.0, (w_max - 2.0) - switch_now - exp_g_chosen - intergreen)
            trigger_wait = min(effective_limit, trigger_edf)
            wait_to_mask_flip = round(max(0.0, trigger_wait - peak_opp_wait), 1)

        # 6. Exact Engineering Narrative
        if mask_forced:
            waits_str = ", ".join(f"{a[0]}={wait_by_approach.get(a, 0.0):.1f}s" for a in APPROACH_ORDER)
            narrative = (
                f"[STARVATION MASK ACTIVE] Selected {chosen_phase_str}-{chosen_green}s "
                f"({waits_str}, target={w_max:.1f}s)."
            )
        else:
            flip_str = (
                f"Flips to {profile_flips[0][1]}-{profile_flips[0][2]}s under '{profile_flips[0][0]}'."
                if profile_flips
                else "Action invariant across all 4 canonical profiles."
            )
            veh_str = (
                f"{tipping_phase_str} needs +{trucks_to_flip} truck(s)"
                if trucks_to_flip > 0
                else f"No vehicle flip within +40 trucks on {tipping_phase_str}"
            )
            wait_str = (
                f"+{wait_to_mask_flip:.1f}s wait on {peak_opp_app} to trigger EDF"
                if occ_other
                else "other legs empty"
            )
            narrative = (
                f"[{decision_source.upper()}] {chosen_phase_str}-{chosen_green}s over "
                f"{runner_up_phase_str}-{runner_up_green}s (Margin={scalar_margin:+.2f} | "
                f"Comm={contributions['commuter']:+.2f}, Fair={contributions['fairness']:+.2f}, "
                f"Frgt={contributions['freight']:+.2f}). {flip_str} {veh_str} ({wait_str})."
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
            wait_mask_target_phase=peak_opp_app,
        )
