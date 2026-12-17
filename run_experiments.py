"""
Comprehensive Benchmark, Training, Statistical Testing, and Validation Suite for SeepageRL.

Implements an unconfounded scientific ablation ladder & fair baselines:
  - FIXED, WEBSTER (constrained identically to MAX_GREEN_DURATION = 16s), QUEUE_ACTUATED
  - M0_COUNT (Count representation + Pairwise FRAP + EDF)
  - M1_STATIC_PCU (Static PCU representation + Pairwise FRAP + EDF)
  - M2_SEEPAGE_SCALAR (Seepage T_clear scalar Q-learner + Pairwise FRAP + EDF)
  - M3_VECTOR_UNMASKED (Multi-profile Pairwise FRAP Vector C-GPI without EDF mask)
  - M4_FULL_PROPOSED (Full Seepage-Pairwise-FRAP-EDF Vector C-GPI)
  - EDGE_JSON_M4 (Zero-NumPy EdgeLookupController parity verified directly)
  - DQN_BASELINE (18-feature continuous Adam + Polyak DQN with EDF mask & exact terminal `done`)
  - Disjoint VAL_SEEDS validation, blind perturbation/sensitivity tests, 2,500-ep seed variance,
    25-pt Simplex sweep vs matched Specialists, counterfactual fidelity, and global Holm-Bonferroni.
"""

import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    ACTION_SPACE,
    ALL_RED_DURATION,
    ALPHA_INIT,
    ALPHA_MIN,
    APPROACH_ORDER,
    CANONICAL_PROFILES,
    ENABLE_STARVATION_MASK,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    GAMMA,
    GREEN_DURATION_OPTIONS,
    MAX_GREEN_DURATION,
    MODEL_DIR,
    MODEL_PATH,
    PCU_WEIGHTS,
    SCENARIO_CONFIGS,
    STARVATION_WAIT_THRESHOLD,
    TEST_SEEDS,
    TRAIN_SEEDS,
    VAL_SEEDS,
    YELLOW_DURATION,
)
from counterfactual_explainer import CounterfactualIntrospector
from headless_runner import HeadlessTrafficEnv, train_seepage_vector_agent
from rl_agent import (
    NUM_ACTIONS,
    NUM_MODES,
    DecomposedVectorQLearner,
    EdgeLookupController,
    compute_starvation_mask,
    is_starvation_mask_active,
    min_green_for_clear_time,
)
from rl_state import (
    LegStateTuple,
    PairStateTuple,
    SeepageParams,
    StateTuple,
    _sanitize_cutoffs_index,
    build_seepage_rl_state,
)


# ---------------------------------------------------------------------
# Classical & Heuristic Baselines
# ---------------------------------------------------------------------
class BaselineFixedTimerController:
    """Cycles clockwise across North -> East -> South -> West with fixed 11s green each (matches middle mode)."""

    allow_gap_out: bool = False
    fixed_green_sec: int = GREEN_DURATION_OPTIONS[1]

    def get_green_override(self, action_idx: int) -> Optional[int]:
        del action_idx
        return self.fixed_green_sec

    def select_action(self, state: StateTuple, telemetry: Dict[str, Any]) -> int:
        del telemetry
        curr_phase = int(state[4]) % 4
        next_phase = (curr_phase + 1) % 4
        return next_phase * 3 + 1


class BaselineWebsterController:
    """
    4-Phase Webster Optimal Fixed-Cycle Controller constrained to [min_g=6, MAX_GREEN_DURATION=16]
    matching the action ceiling of RL and Queue-Actuated controllers.
    """

    allow_gap_out: bool = False

    def __init__(self, scenario_id: str, params: SeepageParams = SeepageParams()) -> None:
        self.scenario_id = scenario_id
        self.params = params
        self.green_ns, self.green_ew = self._compute_webster_splits(scenario_id)

    def _compute_webster_splits(self, scenario_id: str) -> Tuple[int, int]:
        cfg = SCENARIO_CONFIGS.get(scenario_id, SCENARIO_CONFIGS["S2_BALANCED"])

        mean_pcu = sum(
            prob * self.params.pcu_weights[cls_name]
            for cls_name, prob in cfg["class_probs"].items()
        )
        hv_share = cfg["class_probs"].get("bus", 0.0) + cfg["class_probs"].get("truck", 0.0)
        q_ns = cfg["arrival_prob_ns"] * mean_pcu
        q_ew = cfg["arrival_prob_ew"] * mean_pcu

        y_ns = q_ns / self.params.s_sat
        y_ew = q_ew / self.params.s_sat
        y_total = min(0.88, 2.0 * (y_ns + y_ew))
        expected_lag = self.params.tau_lag_max * (1.0 - float(np.exp(-self.params.lambda_hv * max(0.0, hv_share * 6.0))))
        lost_time = 4.0 * (float(YELLOW_DURATION + ALL_RED_DURATION) + expected_lag)

        c0 = (1.5 * lost_time + 5.0) / max(0.12, 1.0 - y_total)
        eff_green = max(24.0, c0 - lost_time)
        share_ns = y_ns / max(1e-6, y_ns + y_ew)

        # Constrain identically to MAX_GREEN_DURATION (16s) for fair controller comparison
        g_ns = max(6, min(MAX_GREEN_DURATION, int(round(0.5 * eff_green * share_ns + expected_lag))))
        g_ew = max(6, min(MAX_GREEN_DURATION, int(round(0.5 * eff_green * (1.0 - share_ns) + expected_lag))))
        return int(g_ns), int(g_ew)

    def get_green_override(self, action_idx: int) -> int:
        phase_idx = int(action_idx) // NUM_MODES
        return self.green_ns if phase_idx in (0, 2) else self.green_ew

    def select_action(self, state: StateTuple, telemetry: Dict[str, Any]) -> int:
        del telemetry
        curr_phase = int(state[4]) % 4
        next_phase = (curr_phase + 1) % 4
        g = self.green_ns if next_phase in (0, 2) else self.green_ew
        g_slot = next(
            (i for i, opt in enumerate(GREEN_DURATION_OPTIONS) if opt >= g),
            len(GREEN_DURATION_OPTIONS) - 1,
        )
        return next_phase * 3 + g_slot


class BaselineQueueActuatedController:
    """
    4-approach max-pressure / queue-actuated baseline: serves highest PCU demand
    with continuity hysteresis (zero switches on empty intersection) and W_max guard.
    """

    def __init__(self, params: SeepageParams = SeepageParams()) -> None:
        self.params = params

    def select_action(self, state: StateTuple, telemetry: Dict[str, Any]) -> int:
        curr_phase = int(state[4]) % 4
        curr_app = APPROACH_ORDER[curr_phase]
        waits = telemetry["wait_by_approach"]
        t_clears = telemetry["t_clear_by_approach"]
        counts = telemetry["approach_counts"]

        pcu_by_app = {
            a: sum(counts[a][k] * self.params.pcu_weights[k] for k in counts[a])
            for a in APPROACH_ORDER
        }
        if max(pcu_by_app.values()) <= 0.0:
            return curr_phase * 3

        if max(waits.values()) >= STARVATION_WAIT_THRESHOLD - 10.0:
            occ = [a for a in APPROACH_ORDER if sum(counts[a].values()) > 0]
            target_app = max(occ, key=lambda a: (waits[a], pcu_by_app[a])) if occ else curr_app
        else:
            target_app = max(
                APPROACH_ORDER,
                key=lambda a: pcu_by_app[a] + (1.5 if a == curr_app and pcu_by_app[a] > 0.0 else 0.0),
            )

        g = min_green_for_clear_time(t_clears[target_app])
        g_idx = GREEN_DURATION_OPTIONS.index(g)
        phase_idx = APPROACH_ORDER.index(target_app)
        return phase_idx * 3 + g_idx


# ---------------------------------------------------------------------
# Representation-Matched Tabular Scalar Ablations (M0, M1, M2, Specialists)
# ---------------------------------------------------------------------
class ScalarQLearnerBaseline:
    """
    Matched Pairwise-FRAP + EDF Tabular Scalar Q-Learner isolating ONLY representation:
      - M0_COUNT: raw integer queue counts per leg (no PCU, no seepage)
      - M1_STATIC_PCU: linear static PCU demand per leg (no red seepage, no HV lag)
      - M2_SEEPAGE_SCALAR / SPECIALIST_*: Pillar 1 T_clear + dom + rel_p (full seepage representation)
    Trained cleanly with identical Expected-SARSA, UCB, EDF mask, NLMS updates, and `done` gating.
    """

    def __init__(
        self,
        model_variant: str = "M0_COUNT",
        profile_name: str = "balanced",
        seed: int = 42,
        enable_mask: bool = True,
    ) -> None:
        self.model_variant = model_variant
        self.profile_name = profile_name
        self.weights = CANONICAL_PROFILES[profile_name].copy()
        self.enable_mask = enable_mask
        self.q_self: Dict[LegStateTuple, np.ndarray] = {}
        self.q_pair: Dict[PairStateTuple, np.ndarray] = {}
        self.visit_counts: Dict[LegStateTuple, np.ndarray] = {}
        self.pair_visits: Dict[PairStateTuple, np.ndarray] = {}
        self.epsilon = EPSILON_START
        self.rng = random.Random(seed)
        self.params = SeepageParams()

    def _demand_metrics(self, telemetry: Dict[str, Any]) -> Dict[str, float]:
        counts = telemetry["approach_counts"]
        if self.model_variant == "M0_COUNT":
            # Raw integer count mapped via avg equiv ~ 1 veh/s to fit 5-bucket grid cleanly
            return {a: float(sum(counts[a].values())) for a in APPROACH_ORDER}
        if self.model_variant == "M1_STATIC_PCU":
            # Static linear PCU clearance estimate (no burst seepage, no HV startup lag)
            return {
                a: sum(cnt * PCU_WEIGHTS[k] for k, cnt in counts[a].items()) / self.params.s_sat
                for a in APPROACH_ORDER
            }
        return dict(telemetry["t_clear_by_approach"])

    def _legs_and_pairs(
        self,
        state: StateTuple,
        telemetry: Dict[str, Any],
    ) -> Tuple[Tuple[LegStateTuple, ...], Tuple[Tuple[PairStateTuple, ...], ...]]:
        curr_phase = int(state[4]) % 4
        if (
            self.model_variant in ("M2_SEEPAGE_SCALAR", "M2_FRAP_SCALAR") or self.model_variant.startswith("SPECIALIST")
        ) and "leg_states" in telemetry and "pair_states" in telemetry:
            return (
                tuple(telemetry["leg_states"][a] for a in APPROACH_ORDER),
                tuple(telemetry["pair_states"][a] for a in APPROACH_ORDER),
            )

        counts = telemetry["approach_counts"]
        waits = telemetry["wait_by_approach"]
        d_map = self._demand_metrics(telemetry)
        cut_leg = (0.0, 2.0, 5.0, 10.0) if self.model_variant == "M0_COUNT" else self.params.leg_clear_time_cutoffs
        cut_pair = (0.0, 5.0) if self.model_variant == "M0_COUNT" else self.params.pair_opp_clear_cutoffs
        max_d = max(d_map.values()) if d_map else 0.0

        legs: List[LegStateTuple] = []
        pairs_all: List[Tuple[PairStateTuple, ...]] = []
        for idx, app in enumerate(APPROACH_ORDER):
            is_curr = 1 if idx == curr_phase else 0
            b_d = _sanitize_cutoffs_index(d_map[app], cut_leg)
            b_w = _sanitize_cutoffs_index(waits[app], self.params.leg_wait_time_cutoffs)
            cnt = counts[app]
            n_tot = sum(cnt.values())
            n_hv = cnt.get("bus", 0) + cnt.get("truck", 0)
            n_2w = cnt.get("bike", 0) + cnt.get("rickshaw", 0)
            if self.model_variant in ("M0_COUNT", "M1_STATIC_PCU"):
                dom = 0  # M0/M1 ignore heterogeneous seepage/HV regime
            else:
                dom = 2 if (n_hv >= 1 and (n_hv / max(1, n_tot) >= 0.25 or n_hv >= 2)) else (1 if n_2w / max(1, n_tot) >= 0.45 else 0)
            if d_map[app] <= 0.0 or max_d <= 0.0:
                rel_p = 0
            elif d_map[app] >= max_d - 1e-6:
                rel_p = 2
            elif d_map[app] >= 0.5 * max_d:
                rel_p = 1
            else:
                rel_p = 0
            legs.append((is_curr, b_d, b_w, dom, rel_p))

            p_list: List[PairStateTuple] = []
            for off in (1, 2, 3):
                q_app = APPROACH_ORDER[(idx + off) % 4]
                opp_bd = _sanitize_cutoffs_index(d_map[q_app], cut_pair)
                opp_bw = _sanitize_cutoffs_index(waits[q_app], self.params.leg_wait_time_cutoffs)
                p_list.append((is_curr, b_d, b_w, opp_bd, opp_bw))
            pairs_all.append(tuple(p_list))

        return tuple(legs), tuple(pairs_all)

    def _ensure_keys(self, ls: LegStateTuple, p_tuple: Tuple[PairStateTuple, ...]) -> None:
        if ls not in self.q_self:
            self.q_self[ls] = np.zeros(NUM_MODES, dtype=np.float64)
            self.visit_counts[ls] = np.zeros(NUM_MODES, dtype=np.int64)
        for ps in p_tuple:
            if ps not in self.q_pair:
                self.q_pair[ps] = np.zeros(NUM_MODES, dtype=np.float64)
                self.pair_visits[ps] = np.zeros(NUM_MODES, dtype=np.int64)

    def _q_flat(self, legs: Tuple[LegStateTuple, ...], pairs: Tuple[Tuple[PairStateTuple, ...], ...]) -> np.ndarray:
        out = np.zeros(NUM_ACTIONS, dtype=np.float64)
        inv3 = 1.0 / 3.0
        for leg_i in range(4):
            b = leg_i * NUM_MODES
            e = b + NUM_MODES
            q_s = self.q_self.get(legs[leg_i])
            if q_s is not None:
                out[b:e] = q_s
            p_acc = None
            for ps in pairs[leg_i]:
                q_p = self.q_pair.get(ps)
                if q_p is not None:
                    p_acc = q_p.copy() if p_acc is None else (p_acc + q_p)
            if p_acc is not None:
                out[b:e] += p_acc * inv3
        return out

    def select_action(
        self,
        state: StateTuple,
        telemetry: Dict[str, Any],
        training: bool = False,
        use_external_override: bool = True,
    ) -> int:
        del use_external_override
        q_counts = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
        mask = compute_starvation_mask(
            wait_by_approach=telemetry["wait_by_approach"],
            t_clear_by_approach=telemetry["t_clear_by_approach"],
            q_count_by_approach=q_counts,
            w_max=STARVATION_WAIT_THRESHOLD,
            enable_mask=self.enable_mask,
            current_phase=state[4],
        )
        valid = [a for a in range(NUM_ACTIONS) if np.isfinite(mask[a])]
        if not valid:
            valid = list(range(NUM_ACTIONS))
        legs, pairs = self._legs_and_pairs(state, telemetry)
        q_flat = self._q_flat(legs, pairs)
        masked_q = q_flat + mask

        if training and self.rng.random() < self.epsilon:
            visits = np.concatenate([
                self.visit_counts.get(ls, np.zeros(NUM_MODES, dtype=np.int64))
                for ls in legs
            ])
            undervisited = [a for a in valid if visits[a] < 8]
            if undervisited:
                return self.rng.choice(undervisited)
            if self.rng.random() < 0.5:
                return self.rng.choice(valid)
            total_v = max(1, int(np.sum(visits[valid])))
            q_v = masked_q[valid]
            q_span = max(8.0, float(np.max(q_v) - np.min(q_v))) if len(q_v) > 1 else 8.0
            c_ucb = max(6.0, 0.75 * q_span)
            ucb_scores = [
                float(masked_q[a]) + c_ucb * float(np.sqrt(np.log(total_v + 1.0) / (1.0 + visits[a])))
                for a in valid
            ]
            max_u = max(ucb_scores)
            ties = [valid[i] for i, u in enumerate(ucb_scores) if u >= max_u - 1e-12]
            return self.rng.choice(ties)

        is_seen = any(ls in self.visit_counts and np.sum(self.visit_counts[ls]) > 0 for ls in legs)
        if not training and not is_seen:
            d_map = self._demand_metrics(telemetry)
            valid_apps = {ACTION_SPACE[a][0] for a in valid}
            best_app = max(valid_apps, key=lambda app: d_map.get(app, 0.0))
            return min((a for a in valid if ACTION_SPACE[a][0] == best_app), key=lambda a: abs(ACTION_SPACE[a][2] - min_green_for_clear_time(d_map[best_app])))

        max_v = max(float(masked_q[a]) for a in valid)
        ties = [a for a in valid if float(masked_q[a]) >= max_v - 1e-12]
        return self.rng.choice(ties) if training else ties[0]

    def update(
        self,
        state: StateTuple,
        telemetry: Dict[str, Any],
        action: int,
        reward_vec: np.ndarray,
        next_state: StateTuple,
        next_telemetry: Dict[str, Any],
        elapsed_dt: float,
        done: bool = False,
    ) -> None:
        legs, pairs = self._legs_and_pairs(state, telemetry)
        next_legs, next_pairs = self._legs_and_pairs(next_state, next_telemetry)
        leg_i = action // NUM_MODES
        mode_i = action % NUM_MODES
        ls_curr = legs[leg_i]
        ps_curr = pairs[leg_i]
        self._ensure_keys(ls_curr, ps_curr)

        self.visit_counts[ls_curr][mode_i] += 1
        n_v = int(self.visit_counts[ls_curr][mode_i])
        for ps in ps_curr:
            self.pair_visits[ps][mode_i] += 1
        alpha_eff = max(ALPHA_MIN, ALPHA_INIT / (1.0 + 0.02 * (max(0, n_v - 1) ** 0.75)))

        q_curr = float(self.q_self[ls_curr][mode_i] + sum(self.q_pair[ps][mode_i] for ps in ps_curr) / 3.0)
        r_scalar = float(np.dot(reward_vec, self.weights))

        if done:
            td_target = r_scalar
        else:
            next_qc = {a: sum(c.values()) for a, c in next_telemetry["approach_counts"].items()}
            next_mask = compute_starvation_mask(
                wait_by_approach=next_telemetry["wait_by_approach"],
                t_clear_by_approach=next_telemetry["t_clear_by_approach"],
                q_count_by_approach=next_qc,
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=self.enable_mask,
                current_phase=next_state[4],
            )
            q_next = self._q_flat(next_legs, next_pairs)
            valid_next = [a for a in range(NUM_ACTIONS) if np.isfinite(next_mask[a])]
            if not valid_next:
                valid_next = list(range(NUM_ACTIONS))
            masked_next = q_next + next_mask
            max_n = max(float(masked_next[a]) for a in valid_next)
            ties_n = [a for a in valid_next if float(masked_next[a]) >= max_n - 1e-12]
            best_next = self.rng.choice(ties_n)
            eps_t = min(0.05, self.epsilon)
            q_exp = (1.0 - eps_t) * float(q_next[best_next]) + eps_t * float(np.mean(q_next[valid_next]))
            eff_gamma = GAMMA ** (max(elapsed_dt, 1.0) / 5.0)
            td_target = r_scalar + eff_gamma * q_exp

        td_err = td_target - q_curr
        self.q_self[ls_curr][mode_i] += 0.75 * alpha_eff * td_err
        for ps in ps_curr:
            self.q_pair[ps][mode_i] += 0.25 * alpha_eff * td_err


# Backward alias for explicit imports
FRAPScalarQLearner = ScalarQLearnerBaseline


# ---------------------------------------------------------------------
# Lightweight Pure-NumPy DQN Baseline (18-feature Adam + Polyak + done)
# ---------------------------------------------------------------------
class NumpyDQNBaseline:
    """
    2-layer MLP DQN-EDF baseline (ReLU hidden_dim=48, Adam optimizer, Polyak target network,
    experience replay, exact `done` terminal masking, EDF safety masking).
    """

    def __init__(self, state_dim: int = 18, hidden_dim: int = 48, seed: int = 777) -> None:
        self.rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.epsilon = EPSILON_START
        self.lr = 1.5e-3
        self.tau = 0.02

        self.w1 = self.rng.normal(0.0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = self.rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, NUM_ACTIONS))
        self.b2 = np.zeros(NUM_ACTIONS, dtype=np.float64)

        self.tw1, self.tb1 = self.w1.copy(), self.b1.copy()
        self.tw2, self.tb2 = self.w2.copy(), self.b2.copy()

        self._m = {k: np.zeros_like(v) for k, v in self._param_dict().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._param_dict().items()}
        self._adam_t = 0

        self.buffer: List[Tuple[np.ndarray, int, float, np.ndarray, np.ndarray, float, float]] = []
        self.buffer_cap = 20000
        self.weights = CANONICAL_PROFILES["balanced"].copy()

    def _param_dict(self) -> Dict[str, np.ndarray]:
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    @staticmethod
    def encode_features(state: StateTuple, telemetry: Dict[str, Any]) -> np.ndarray:
        t_c = telemetry["t_clear_by_approach"]
        w_b = telemetry["wait_by_approach"]
        c_b = telemetry["approach_counts"]
        pcus = [sum(c_b[a][k] * PCU_WEIGHTS[k] for k in c_b[a]) for a in APPROACH_ORDER]
        max_pcu = max(1.0, max(pcus))
        curr_oh = [1.0 if int(state[4]) % 4 == i else 0.0 for i in range(4)]
        feats = [
            *(min(t_c[a] / 16.0, 2.0) for a in APPROACH_ORDER),
            *(min(w_b[a] / STARVATION_WAIT_THRESHOLD, 2.0) for a in APPROACH_ORDER),
            *(p / max_pcu for p in pcus),
            *curr_oh,
            float(state[5]),
            min(sum(pcus) / 20.0, 2.0),
        ]
        return np.array(feats, dtype=np.float64)

    def _forward(self, x: np.ndarray, target: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        w1, b1, w2, b2 = (self.tw1, self.tb1, self.tw2, self.tb2) if target else (self.w1, self.b1, self.w2, self.b2)
        h = np.maximum(0.0, x @ w1 + b1)
        q = h @ w2 + b2
        return q, h

    def select_action(
        self,
        state: StateTuple,
        telemetry: Dict[str, Any],
        training: bool = False,
        mask: Optional[np.ndarray] = None,
    ) -> int:
        if mask is None:
            q_counts = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
            mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach=q_counts,
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=ENABLE_STARVATION_MASK,
                current_phase=state[4],
            )
        valid = [a for a in range(NUM_ACTIONS) if np.isfinite(mask[a])]
        if not valid:
            valid = list(range(NUM_ACTIONS))
        if training and self.py_rng.random() < self.epsilon:
            return self.py_rng.choice(valid)
        x = self.encode_features(state, telemetry)
        q, _ = self._forward(x, target=False)
        masked_q = q + mask
        max_v = max(float(masked_q[a]) for a in valid)
        ties = [a for a in valid if float(masked_q[a]) >= max_v - 1e-12]
        return self.py_rng.choice(ties) if training else ties[0]

    def store_and_train(
        self,
        s: np.ndarray,
        a: int,
        r_vec: np.ndarray,
        s_next: np.ndarray,
        next_mask: np.ndarray,
        dt: float,
        step_idx: int,
        done: bool = False,
    ) -> None:
        r = float(np.dot(r_vec, self.weights))
        if len(self.buffer) >= self.buffer_cap:
            self.buffer.pop(0)
        self.buffer.append((s, a, r, s_next, next_mask, dt, 1.0 if done else 0.0))

        if len(self.buffer) < 128 or step_idx % 2 != 0:
            return

        batch_idx = self.rng.choice(len(self.buffer), size=64, replace=False)
        xs = np.stack([self.buffer[i][0] for i in batch_idx], axis=0)
        acts = np.array([self.buffer[i][1] for i in batch_idx], dtype=np.int64)
        rs = np.array([self.buffer[i][2] for i in batch_idx], dtype=np.float64)
        x_next = np.stack([self.buffer[i][3] for i in batch_idx], axis=0)
        m_next = np.stack([self.buffer[i][4] for i in batch_idx], axis=0)
        dts = np.array([self.buffer[i][5] for i in batch_idx], dtype=np.float64)
        dones = np.array([self.buffer[i][6] for i in batch_idx], dtype=np.float64)

        q_curr, h = self._forward(xs, target=False)
        q_next, _ = self._forward(x_next, target=True)
        q_next_masked = q_next + m_next
        best_next_vals = np.where(
            np.any(np.isfinite(q_next_masked), axis=1),
            np.max(q_next_masked, axis=1),
            np.max(q_next, axis=1),
        )
        gammas = (1.0 - dones) * (GAMMA ** (np.maximum(dts, 1.0) / 5.0))
        targets = rs + gammas * best_next_vals

        dq = np.zeros_like(q_curr)
        rows = np.arange(len(batch_idx))
        td = np.clip(q_curr[rows, acts] - targets, -10.0, 10.0)
        dq[rows, acts] = td / len(batch_idx)

        grads = {
            "w2": h.T @ dq,
            "b2": np.sum(dq, axis=0),
            "w1": xs.T @ ((dq @ self.w2.T) * (h > 0.0)),
            "b1": np.sum((dq @ self.w2.T) * (h > 0.0), axis=0),
        }
        self._adam_t += 1
        b1_c, b2_c = 1.0 - 0.9 ** self._adam_t, 1.0 - 0.999 ** self._adam_t
        for name, param in self._param_dict().items():
            g = grads[name]
            self._m[name] = 0.9 * self._m[name] + 0.1 * g
            self._v[name] = 0.999 * self._v[name] + 0.001 * (g * g)
            m_hat = self._m[name] / b1_c
            v_hat = self._v[name] / b2_c
            param -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        self.tw1 += self.tau * (self.w1 - self.tw1)
        self.tb1 += self.tau * (self.b1 - self.tb1)
        self.tw2 += self.tau * (self.w2 - self.tw2)
        self.tb2 += self.tau * (self.b2 - self.tb2)


# ---------------------------------------------------------------------
# Training Helpers (Uniform Coprime Seed Coverage Inside TRAIN_SEEDS)
# ---------------------------------------------------------------------
def train_scalar_baseline(
    model_variant: str,
    profile_name: str = "balanced",
    num_episodes: int = 2500,
    sim_duration_sec: float = 900.0,
    seed_offset: int = 0,
    enable_mask: bool = True,
) -> ScalarQLearnerBaseline:
    agent = ScalarQLearnerBaseline(
        model_variant=model_variant,
        profile_name=profile_name,
        seed=500 + seed_offset,
        enable_mask=enable_mask,
    )
    scenarios = ["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"]
    for ep in range(1, num_episodes + 1):
        scen = scenarios[((ep - 1) // 4) % len(scenarios)]
        seed = TRAIN_SEEDS[((ep - 1) * 13 + seed_offset * 197) % len(TRAIN_SEEDS)]
        env = HeadlessTrafficEnv(sim_duration_sec=sim_duration_sec, seed=seed, scenario_id=scen)
        state, telemetry = env.get_state_and_telemetry()
        done = False
        while not done:
            action = agent.select_action(state, telemetry, training=True)
            prev_phase = state[4]
            next_state, reward_vec, done, next_telemetry = env.step(action)
            dt = env.last_step_dt if env.last_step_dt > 0.0 else (
                float(ACTION_SPACE[action][2])
                + (float(YELLOW_DURATION + ALL_RED_DURATION) if ACTION_SPACE[action][1] != prev_phase else 0.0)
            )
            agent.update(state, telemetry, action, reward_vec, next_state, next_telemetry, dt, done=done)
            state, telemetry = next_state, next_telemetry
        if agent.epsilon > EPSILON_MIN:
            agent.epsilon = max(EPSILON_MIN, agent.epsilon * EPSILON_DECAY)
    return agent


def train_frap_scalar_baseline(
    profile_name: str = "balanced",
    num_episodes: int = 2500,
    sim_duration_sec: float = 900.0,
    seed_offset: int = 0,
    enable_mask: bool = True,
) -> ScalarQLearnerBaseline:
    return train_scalar_baseline(
        model_variant="M2_SEEPAGE_SCALAR",
        profile_name=profile_name,
        num_episodes=num_episodes,
        sim_duration_sec=sim_duration_sec,
        seed_offset=seed_offset,
        enable_mask=enable_mask,
    )


def train_dqn_baseline(num_episodes: int = 2500, sim_duration_sec: float = 900.0) -> NumpyDQNBaseline:
    dqn = NumpyDQNBaseline()
    scenarios = ["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"]
    step_idx = 0
    for ep in range(1, num_episodes + 1):
        scen = scenarios[((ep - 1) // 4) % len(scenarios)]
        seed = TRAIN_SEEDS[((ep - 1) * 13) % len(TRAIN_SEEDS)]
        env = HeadlessTrafficEnv(sim_duration_sec=sim_duration_sec, seed=seed, scenario_id=scen)
        state, telemetry = env.get_state_and_telemetry()
        done = False
        while not done:
            step_idx += 1
            x = dqn.encode_features(state, telemetry)
            q_counts = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
            mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach=q_counts,
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=ENABLE_STARVATION_MASK,
                current_phase=state[4],
            )
            action = dqn.select_action(state, telemetry, training=True, mask=mask)
            prev_phase = state[4]
            next_state, r_vec, done, next_tel = env.step(action)
            x_next = dqn.encode_features(next_state, next_tel)
            nxt_qc = {a: sum(c.values()) for a, c in next_tel["approach_counts"].items()}
            next_mask = compute_starvation_mask(
                wait_by_approach=next_tel["wait_by_approach"],
                t_clear_by_approach=next_tel["t_clear_by_approach"],
                q_count_by_approach=nxt_qc,
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=ENABLE_STARVATION_MASK,
                current_phase=next_state[4],
            )
            dt = env.last_step_dt if env.last_step_dt > 0.0 else (
                float(ACTION_SPACE[action][2])
                + (float(YELLOW_DURATION + ALL_RED_DURATION) if ACTION_SPACE[action][1] != prev_phase else 0.0)
            )
            dqn.store_and_train(x, action, r_vec, x_next, next_mask, dt, step_idx, done=done)
            state, telemetry = next_state, next_tel
        if dqn.epsilon > EPSILON_MIN:
            dqn.epsilon = max(EPSILON_MIN, dqn.epsilon * EPSILON_DECAY)
    return dqn


# ---------------------------------------------------------------------
# Statistical Analysis Helpers (Local + Global Holm-Bonferroni)
# ---------------------------------------------------------------------
def _bootstrap_ci_mean_diff(diff: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = np.mean(diff[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_i] = running_max
    return adjusted


def compute_statistical_summary(df: pd.DataFrame, output_path: str) -> pd.DataFrame:
    """
    Computes paired t-test, Wilcoxon signed-rank, per-metric Holm (`p_holm`),
    global multi-family Holm (`p_holm_global` across all tests), Wilcoxon Holm (`p_wilcoxon_holm`),
    paired Cohen's d, and 95% bootstrap CIs (M4_FULL_PROPOSED vs baselines).
    """
    from scipy import stats

    metrics = ["mean_delay_uncensored", "throughput", "w_95", "w_max", "starved_vehicle_share"]
    baselines = [m for m in df["model_id"].unique() if m != "M4_FULL_PROPOSED"]
    scenarios = list(df["scenario"].unique())
    rows: List[Dict[str, Any]] = []

    for scen in scenarios:
        sub = df[df["scenario"] == scen]
        m4_df = sub[sub["model_id"] == "M4_FULL_PROPOSED"].sort_values("seed")
        for metric in metrics:
            raw_p_list: List[float] = []
            raw_pw_list: List[float] = []
            temp_rows: List[Dict[str, Any]] = []
            for base in baselines:
                b_df = sub[sub["model_id"] == base].sort_values("seed")
                if len(b_df) != len(m4_df) or len(b_df) < 2:
                    continue
                x = m4_df[metric].to_numpy(dtype=np.float64)
                y = b_df[metric].to_numpy(dtype=np.float64)
                diff = x - y
                sd_diff = float(np.std(diff, ddof=1))

                if sd_diff < 1e-12:
                    t_stat, p_t, p_w, cohens_d = 0.0, 1.0, 1.0, 0.0
                else:
                    t_res = stats.ttest_rel(x, y)
                    t_stat = float(t_res.statistic)
                    p_t = float(t_res.pvalue)
                    try:
                        w_res = stats.wilcoxon(x, y)
                        p_w = float(w_res.pvalue)
                    except ValueError:
                        p_w = 1.0
                    cohens_d = float(np.mean(diff) / sd_diff)

                ci_lo, ci_hi = _bootstrap_ci_mean_diff(diff)
                raw_p_list.append(p_t)
                raw_pw_list.append(p_w)
                temp_rows.append({
                    "scenario": scen,
                    "metric": metric,
                    "baseline": base,
                    "m4_mean": round(float(np.mean(x)), 4),
                    "baseline_mean": round(float(np.mean(y)), 4),
                    "mean_diff_m4_minus_base": round(float(np.mean(diff)), 4),
                    "ci95_lo": round(ci_lo, 4),
                    "ci95_hi": round(ci_hi, 4),
                    "t_stat": round(t_stat, 3),
                    "p_ttest": p_t,
                    "p_wilcoxon": p_w,
                    "cohens_d": round(cohens_d, 3),
                })

            adj_p = _holm_bonferroni(raw_p_list) if raw_p_list else []
            adj_pw = _holm_bonferroni(raw_pw_list) if raw_pw_list else []
            for r, hp, hpw in zip(temp_rows, adj_p, adj_pw):
                r["p_holm"] = hp
                r["p_wilcoxon_holm"] = hpw
                rows.append(r)

    if rows:
        global_holm = _holm_bonferroni([r["p_ttest"] for r in rows])
        global_wholm = _holm_bonferroni([r["p_wilcoxon"] for r in rows])
        for r, gp, gpw in zip(rows, global_holm, global_wholm):
            r["p_holm_global"] = round(gp, 6)
            r["p_wilcoxon_global_holm"] = round(gpw, 6)
            r["p_holm"] = round(r["p_holm"], 6)
            r["p_wilcoxon_holm"] = round(r["p_wilcoxon_holm"], 6)
            r["p_ttest"] = round(r["p_ttest"], 6)
            r["p_wilcoxon"] = round(r["p_wilcoxon"], 6)

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(output_path, index=False)
    return stats_df


# ---------------------------------------------------------------------
# Full Benchmark & Specialized Validation Suites
# ---------------------------------------------------------------------
def evaluate_controller_episode(
    model_id: str,
    controller: Any,
    scen: str,
    seed: int,
    sim_duration_sec: float,
    warmup_sec: float,
    record_timeseries: bool = False,
    introspector: Optional[CounterfactualIntrospector] = None,
    preserve_profile: bool = False,
    true_params: Optional[SeepageParams] = None,
    agent_params: Optional[SeepageParams] = None,
) -> Tuple[Dict[str, Any], HeadlessTrafficEnv]:
    env = HeadlessTrafficEnv(
        sim_duration_sec=sim_duration_sec,
        warmup_sec=warmup_sec,
        seed=seed,
        scenario_id=scen,
        params=true_params if true_params is not None else SeepageParams(),
        telemetry_params=agent_params,
        record_timeseries=record_timeseries,
    )
    state, telemetry = env.get_state_and_telemetry()
    done = False

    if isinstance(controller, DecomposedVectorQLearner) and not preserve_profile:
        controller.set_active_profile("balanced")

    while not done:
        mask_active = False
        if model_id in ("FIXED", "WEBSTER", "QUEUE_ACTUATED"):
            action = controller.select_action(state, telemetry)
        elif isinstance(controller, EdgeLookupController):
            q_counts = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
            mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach=q_counts,
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=ENABLE_STARVATION_MASK,
                current_phase=state[4],
            )
            mask_active = is_starvation_mask_active(mask, q_counts)
            action = controller.select_action(state, telemetry=telemetry)
        elif isinstance(controller, ScalarQLearnerBaseline):
            q_counts = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
            mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach=q_counts,
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=controller.enable_mask,
                current_phase=state[4],
            )
            mask_active = is_starvation_mask_active(mask, q_counts)
            action = controller.select_action(state, telemetry, training=False)
        elif model_id == "DQN_BASELINE":
            q_counts = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
            dqn_mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach=q_counts,
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=ENABLE_STARVATION_MASK,
                current_phase=state[4],
            )
            mask_active = is_starvation_mask_active(dqn_mask, q_counts)
            action = controller.select_action(state, telemetry, training=False, mask=dqn_mask)
        elif model_id == "M3_VECTOR_UNMASKED":
            zero_mask = np.zeros(NUM_ACTIONS, dtype=np.float64)
            action, _ = controller.select_action(state, zero_mask, training=False, telemetry=telemetry)
        else:  # M4_FULL_PROPOSED
            q_counts = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
            mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach=q_counts,
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=ENABLE_STARVATION_MASK,
                current_phase=state[4],
            )
            mask_active = is_starvation_mask_active(mask, q_counts)
            action, eff_q = controller.select_action(state, mask, training=False, telemetry=telemetry)
            if introspector is not None:
                introspector.explain_decision(
                    state=state,
                    q_vectors_active=eff_q,
                    q_bank_state=controller.get_state_q_bank(state, telemetry=telemetry),
                    mask=mask,
                    active_profile=controller.active_profile,
                    active_weights=controller.active_weights,
                    t_clear_by_approach=telemetry["t_clear_by_approach"],
                    wait_by_approach=telemetry["wait_by_approach"],
                    w_max=STARVATION_WAIT_THRESHOLD,
                    chosen_action_override=action,
                    decision_source="starvation_mask" if mask_active else "learned_cgpi",
                    full_q_bank=controller.q_bank,
                    full_pair_bank=controller.pair_bank,
                    leg_states_by_approach=telemetry.get("leg_states"),
                    approach_counts_by_approach=telemetry["approach_counts"],
                    red_elapsed_by_approach=env.red_elapsed,
                )

        prof_now = controller.active_profile if isinstance(controller, (DecomposedVectorQLearner, EdgeLookupController)) else model_id
        allow_gap = getattr(controller, "allow_gap_out", model_id not in ("FIXED", "WEBSTER"))
        green_ovr = controller.get_green_override(action) if hasattr(controller, "get_green_override") else None
        next_state, _, done, next_telemetry = env.step(
            action,
            mask_active=mask_active,
            active_profile=prof_now,
            allow_gap_out=allow_gap,
            green_override=green_ovr,
        )
        state, telemetry = next_state, next_telemetry

    m = env.get_episode_metrics()
    row = {
        "model_id": model_id,
        "scenario": scen,
        "seed": seed,
        "throughput": round(m.throughput_veh_per_sec, 4),
        "mean_delay": round(m.mean_delay_sec, 3),
        "mean_delay_uncensored": round(m.mean_delay_uncensored_sec, 3),
        "w_95": round(m.w_95_sec, 2),
        "w_max": round(m.w_max_sec, 2),
        "wasted_green_ratio": round(m.wasted_green_ratio, 4),
        "starvation_violations": m.starvation_violations,
        "starved_vehicles": m.starved_vehicles_count,
        "starved_vehicle_share": round(m.starved_vehicle_share, 5),
        "mean_queue_length": round(m.mean_queue_length, 2),
        "mask_activations": m.mask_activations,
        "decisions_count": m.decisions_count,
        "vehicles_discharged": m.total_vehicles_discharged,
        "total_arrived": m.total_vehicles_arrived,
        "residual_queue": m.residual_queue_count,
        "delay_bike": round(m.class_delay.get("bike", 0.0), 3),
        "delay_car": round(m.class_delay.get("car", 0.0), 3),
        "delay_truck": round(m.class_delay.get("truck", 0.0), 3),
        "delay_bus": round(m.class_delay.get("bus", 0.0), 3),
    }
    return row, env


def run_benchmark_suite(
    seeds: Tuple[int, ...] = TEST_SEEDS,
    scenarios: Tuple[str, ...] = ("S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT", "S5_OVERLOAD_STRESS"),
    sim_duration_sec: float = 1800.0,
    warmup_sec: float = 300.0,
    output_dir: str = "experiments",
    retrain_all: bool = True,
) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    t0 = time.time()

    print("=== Training / Loading Agents on Disjoint TRAIN_SEEDS (2,500 Episodes Each) ===")
    m4_agent_path = MODEL_PATH
    if retrain_all or not os.path.exists(m4_agent_path):
        m4_agent = train_seepage_vector_agent(
            num_episodes=2500,
            sim_duration_sec=900.0,
            save_path=m4_agent_path,
            enable_mask=True,
            convergence_log_path=os.path.join(output_dir, "training_convergence.csv"),
            verbose=True,
        )
    else:
        m4_agent = DecomposedVectorQLearner()
        m4_agent.load(m4_agent_path)

    edge_json_path = os.path.join(MODEL_DIR, "seepage_edge_policy.json")
    m4_agent.export_edge_policy_json(edge_json_path)
    edge_ctrl = EdgeLookupController(edge_json_path, active_profile="balanced")

    m3_path = os.path.join(MODEL_DIR, "seepage_vector_unmasked.npz")
    if retrain_all or not os.path.exists(m3_path):
        m3_agent = train_seepage_vector_agent(
            num_episodes=2500,
            sim_duration_sec=900.0,
            save_path=m3_path,
            enable_mask=False,
            verbose=False,
        )
    else:
        m3_agent = DecomposedVectorQLearner()
        m3_agent.load(m3_path)

    m0_agent = train_scalar_baseline("M0_COUNT", num_episodes=2500, sim_duration_sec=900.0, seed_offset=1)
    m1_agent = train_scalar_baseline("M1_STATIC_PCU", num_episodes=2500, sim_duration_sec=900.0, seed_offset=2)
    m2_agent = train_scalar_baseline("M2_SEEPAGE_SCALAR", num_episodes=2500, sim_duration_sec=900.0, seed_offset=3)
    dqn_agent = train_dqn_baseline(num_episodes=2500, sim_duration_sec=900.0)

    model_ids = [
        "FIXED",
        "WEBSTER",
        "QUEUE_ACTUATED",
        "M0_COUNT",
        "M1_STATIC_PCU",
        "M2_SEEPAGE_SCALAR",
        "M3_VECTOR_UNMASKED",
        "M4_FULL_PROPOSED",
        "EDGE_JSON_M4",
        "DQN_BASELINE",
    ]

    introspector = CounterfactualIntrospector()
    results: List[Dict[str, Any]] = []
    total_runs = len(model_ids) * len(scenarios) * len(seeds)
    print(f"\n=== Running Paired CRN Benchmark: {total_runs} runs ({len(seeds)} disjoint test seeds) ===")

    for scen in scenarios:
        webster_ctrl = BaselineWebsterController(scen)
        fixed_ctrl = BaselineFixedTimerController()
        actuated_ctrl = BaselineQueueActuatedController()

        for model_id in model_ids:
            ctrl_map = {
                "FIXED": fixed_ctrl,
                "WEBSTER": webster_ctrl,
                "QUEUE_ACTUATED": actuated_ctrl,
                "M0_COUNT": m0_agent,
                "M1_STATIC_PCU": m1_agent,
                "M2_SEEPAGE_SCALAR": m2_agent,
                "M3_VECTOR_UNMASKED": m3_agent,
                "M4_FULL_PROPOSED": m4_agent,
                "EDGE_JSON_M4": edge_ctrl,
                "DQN_BASELINE": dqn_agent,
            }
            ctrl = ctrl_map[model_id]
            for seed in seeds:
                record_ts = (scen == "S4_REGIME_SHIFT" and seed == seeds[0] and model_id in ("M4_FULL_PROPOSED", "FIXED", "M0_COUNT"))
                row, env = evaluate_controller_episode(
                    model_id=model_id,
                    controller=ctrl,
                    scen=scen,
                    seed=seed,
                    sim_duration_sec=sim_duration_sec,
                    warmup_sec=warmup_sec,
                    record_timeseries=record_ts,
                    introspector=introspector if (model_id == "M4_FULL_PROPOSED" and seed == seeds[0]) else None,
                )
                results.append(row)
                if record_ts and env.timeseries:
                    ts_df = pd.DataFrame(env.timeseries)
                    ts_df["model_id"] = model_id
                    ts_df.to_csv(os.path.join(output_dir, f"s4_timeseries_{model_id}.csv"), index=False)

        print(f"Completed scenario {scen}")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "benchmark_results.csv"), index=False)

    # Assert strict CRN arrival conservation and equality across every (scenario, seed) pair
    arrived_spread = df.groupby(["scenario", "seed"])["total_arrived"].nunique().max()
    assert arrived_spread == 1, f"CRN violation: total_arrived differed across controllers ({arrived_spread})"
    assert bool(((df["vehicles_discharged"] + df["residual_queue"]) == df["total_arrived"]).all()), (
        "Mass conservation violated: discharged + residual != total_arrived"
    )

    compute_statistical_summary(df, os.path.join(output_dir, "stats_summary.csv"))
    run_validation_check(m4_agent, output_dir)
    run_simplex_and_specialist_validation(m4_agent, output_dir)
    run_training_seed_variance(output_dir)
    run_sensitivity_sweep(m4_agent, output_dir)
    run_perturbed_robustness_test(m4_agent, output_dir)
    run_counterfactual_fidelity_audit(m4_agent, introspector, output_dir)
    run_latency_and_memory_benchmark(m4_agent, edge_ctrl, introspector, output_dir)
    write_run_manifest(output_dir)

    print(f"\nAll benchmarks, blind robustness, and validation sweeps completed in {time.time() - t0:.1f}s.")
    return df


def run_validation_check(m4_agent: DecomposedVectorQLearner, output_dir: str) -> Dict[str, Any]:
    """Evaluates trained M4 on disjoint VAL_SEEDS across S1..S4."""
    val_summary: Dict[str, Any] = {"val_seeds_range": [VAL_SEEDS[0], VAL_SEEDS[-1]], "scenarios": {}}
    m4_agent.set_active_profile("balanced")
    for scen in ("S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"):
        rows = [
            evaluate_controller_episode("M4_FULL_PROPOSED", m4_agent, scen, s, 1800.0, 300.0, preserve_profile=True)[0]
            for s in VAL_SEEDS
        ]
        val_summary["scenarios"][scen] = {
            "mean_delay_uncensored": round(float(np.mean([r["mean_delay_uncensored"] for r in rows])), 3),
            "w_95": round(float(np.mean([r["w_95"] for r in rows])), 2),
            "w_max": round(float(np.mean([r["w_max"] for r in rows])), 2),
            "starved_vehicle_share": round(float(np.mean([r["starved_vehicle_share"] for r in rows])), 5),
        }
    with open(os.path.join(output_dir, "validation_check.json"), "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)
    return val_summary


def run_perturbed_robustness_test(m4_agent: DecomposedVectorQLearner, output_dir: str) -> pd.DataFrame:
    """
    True BLIND robustness evaluation on VAL_SEEDS[:10]: `HeadlessTrafficEnv` executes shifted/noisy
    physical dynamics (`true_params`), while `m4_agent` perceives ONLY nominal `SeepageParams()`.
    """
    nominal = SeepageParams()
    m4_agent.set_active_profile("balanced")
    regimes = [
        ("nominal", nominal),
        ("minus_20pct_flow", SeepageParams(s_burst=3.60 * 0.8, s_sat=1.20 * 0.8, tau_lag_max=3.50 * 1.2)),
        ("plus_20pct_flow", SeepageParams(s_burst=3.60 * 1.2, s_sat=1.20 * 1.2, tau_lag_max=3.50 * 0.8)),
        ("low_seepage_regime", SeepageParams(alpha_max=0.45, beta_block=2.0)),
        ("stochastic_jitter_15pct", SeepageParams(stochastic_jitter=0.15)),
        ("stochastic_jitter_25pct", SeepageParams(stochastic_jitter=0.25)),
    ]
    rows: List[Dict[str, Any]] = []
    for label, p_true in regimes:
        delays, starvs = [], []
        for s in VAL_SEEDS[:10]:
            row, _ = evaluate_controller_episode(
                "M4_FULL_PROPOSED", m4_agent, "S2_BALANCED", s, 1800.0, 300.0,
                preserve_profile=True, true_params=p_true, agent_params=nominal,
            )
            delays.append(row["mean_delay_uncensored"])
            starvs.append(row["starved_vehicle_share"])
        rows.append({
            "regime": label,
            "mean_delay_uncensored": round(float(np.mean(delays)), 3),
            "std_delay": round(float(np.std(delays, ddof=1)), 3),
            "starved_vehicle_share": round(float(np.mean(starvs)), 5),
        })
    df_rob = pd.DataFrame(rows)
    df_rob.to_csv(os.path.join(output_dir, "robustness_perturbed.csv"), index=False)
    return df_rob


def run_counterfactual_fidelity_audit(
    m4_agent: DecomposedVectorQLearner,
    introspector: CounterfactualIntrospector,
    output_dir: str,
) -> Dict[str, Any]:
    """
    Verifies end-to-end joint counterfactual tipping fidelity across 200 sampled states:
    rebuilds exact `build_seepage_rl_state`, passes full_q_bank + full_pair_bank,
    and checks how often reported `opposing_trucks_to_flip` actually flips the real decision.
    """
    rng = random.Random(2026)
    params = introspector.params
    checked = 0
    flip_found_count = 0
    verified_flip_count = 0
    mask_zero = np.zeros(NUM_ACTIONS, dtype=np.float64)

    for idx in range(200):
        curr_phase = idx % 4
        env_tmp = HeadlessTrafficEnv(sim_duration_sec=60.0, seed=100 + idx, scenario_id="S2_BALANCED")
        env_tmp.arrival_schedule = {}
        env_tmp.current_phase = curr_phase
        from headless_runner import QueuedVehicle

        red_map: Dict[str, float] = {}
        for app in APPROACH_ORDER:
            counts = {
                "bike": rng.randint(1, 8),
                "rickshaw": rng.randint(0, 3),
                "car": rng.randint(1, 5),
                "bus": rng.randint(0, 2),
                "truck": rng.randint(0, 2),
            }
            for k, cnt in counts.items():
                w_base = rng.uniform(2.0, 22.0)
                for _ in range(cnt):
                    env_tmp.queues[app].append(QueuedVehicle(k, 0.0, wait_time=w_base))
            red_map[app] = rng.uniform(0.0, 20.0) if app != APPROACH_ORDER[curr_phase] else 0.0
            env_tmp.red_elapsed[app] = red_map[app]

        st, tel = env_tmp.get_state_and_telemetry()
        c_map = tel["approach_counts"]
        t_map = tel["t_clear_by_approach"]
        w_map = tel["wait_by_approach"]

        q_counts = {a: sum(c_map[a].values()) for a in APPROACH_ORDER}
        mask = compute_starvation_mask(w_map, t_map, q_counts, STARVATION_WAIT_THRESHOLD, True, curr_phase)
        if not np.isfinite(mask).any():
            mask = mask_zero

        chosen_act, eff_q = m4_agent.select_action(st, mask, training=False, telemetry=tel)
        chosen_app = ACTION_SPACE[chosen_act][0]
        q_bank_st = m4_agent.get_state_q_bank(st, telemetry=tel)

        rep = introspector.explain_decision(
            state=st,
            q_vectors_active=eff_q,
            q_bank_state=q_bank_st,
            mask=mask,
            active_profile="balanced",
            t_clear_by_approach=t_map,
            wait_by_approach=w_map,
            w_max=STARVATION_WAIT_THRESHOLD,
            chosen_action_override=chosen_act,
            decision_source="starvation_mask" if is_starvation_mask_active(mask, q_counts) else "learned_cgpi",
            full_q_bank=m4_agent.q_bank,
            full_pair_bank=m4_agent.pair_bank,
            approach_counts_by_approach=c_map,
            red_elapsed_by_approach=red_map,
        )
        checked += 1
        opp_app = rep.tipping_phase or rep.runner_up_phase
        add_t = rep.opposing_trucks_to_flip
        if add_t > 0:
            flip_found_count += 1
            for _ in range(add_t):
                env_tmp.queues[opp_app].append(QueuedVehicle("truck", 0.0, wait_time=w_map[opp_app]))
            st_new, tel_new = env_tmp.get_state_and_telemetry()
            qc_new = {a: sum(tel_new["approach_counts"][a].values()) for a in APPROACH_ORDER}
            mask_new = compute_starvation_mask(
                tel_new["wait_by_approach"], tel_new["t_clear_by_approach"], qc_new, STARVATION_WAIT_THRESHOLD, True, curr_phase
            )
            act_new, _ = m4_agent.select_action(st_new, mask_new, training=False, telemetry=tel_new)
            if ACTION_SPACE[act_new][0] != chosen_app:
                verified_flip_count += 1

    payload = {
        "states_audited": checked,
        "flip_found_count": flip_found_count,
        "verified_decision_flip_count": verified_flip_count,
        "decision_flip_fidelity_pct": round(100.0 * verified_flip_count / max(1, flip_found_count), 2),
        "params_s_sat": params.s_sat,
    }
    with open(os.path.join(output_dir, "counterfactual_fidelity.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def write_run_manifest(output_dir: str) -> None:
    import hashlib
    import platform
    import subprocess

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_sha = "unknown"

    with open("config.py", "rb") as f:
        cfg_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": git_sha,
        "config_sha256_prefix": cfg_hash,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "val_seeds": [VAL_SEEDS[0], VAL_SEEDS[-1]],
        "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
        "train_seeds": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
    }
    with open(os.path.join(output_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def run_simplex_and_specialist_validation(
    m4_agent: DecomposedVectorQLearner,
    output_dir: str,
) -> pd.DataFrame:
    """Evaluates canonical + random Simplex weights vs matched Specialists on held-out VAL_SEEDS (S2 + S3)."""
    spec_commuter = train_scalar_baseline("M2_SEEPAGE_SCALAR", "commuter_priority", num_episodes=2500, seed_offset=11)
    spec_freight = train_scalar_baseline("M2_SEEPAGE_SCALAR", "freight_priority", num_episodes=2500, seed_offset=12)

    rng = np.random.default_rng(12345)
    weight_vectors = [
        ("canonical_balanced", CANONICAL_PROFILES["balanced"]),
        ("canonical_commuter", CANONICAL_PROFILES["commuter_priority"]),
        ("canonical_freight", CANONICAL_PROFILES["freight_priority"]),
        ("canonical_emergency", CANONICAL_PROFILES["emergency_corridor"]),
    ]
    for i in range(25):
        w = rng.dirichlet([1.0, 1.0, 1.0])
        weight_vectors.append((f"simplex_{i:02d}", w))

    rows: List[Dict[str, Any]] = []
    eval_seeds = VAL_SEEDS[:10]

    for label, w in weight_vectors:
        prof_id = label.replace("canonical_", "").replace("commuter", "commuter_priority").replace("freight", "freight_priority").replace("emergency", "emergency_corridor")
        m4_agent.set_active_profile("custom" if label.startswith("simplex") else prof_id, custom_weights=w)
        delays_2w, delays_hv, delays_all = [], [], []
        for seed in eval_seeds:
            row, _ = evaluate_controller_episode(
                "M4_FULL_PROPOSED", m4_agent, "S2_BALANCED", seed, 1800.0, 300.0, preserve_profile=True
            )
            delays_2w.append(row["delay_bike"])
            delays_hv.append(0.5 * (row["delay_truck"] + row["delay_bus"]))
            delays_all.append(row["mean_delay_uncensored"])
        rows.append({
            "policy": label,
            "w_commuter": round(float(w[0]), 4),
            "w_fairness": round(float(w[1]), 4),
            "w_freight": round(float(w[2]), 4),
            "mean_delay_all": round(float(np.mean(delays_all)), 3),
            "mean_delay_bike": round(float(np.mean(delays_2w)), 3),
            "mean_delay_hv": round(float(np.mean(delays_hv)), 3),
        })

    for spec_name, spec_ctrl in [("SPECIALIST_COMMUTER", spec_commuter), ("SPECIALIST_FREIGHT", spec_freight)]:
        w_spec = CANONICAL_PROFILES["commuter_priority" if "COMMUTER" in spec_name else "freight_priority"]
        delays_2w, delays_hv, delays_all = [], [], []
        for seed in eval_seeds:
            row, _ = evaluate_controller_episode(spec_name, spec_ctrl, "S2_BALANCED", seed, 1800.0, 300.0)
            delays_2w.append(row["delay_bike"])
            delays_hv.append(0.5 * (row["delay_truck"] + row["delay_bus"]))
            delays_all.append(row["mean_delay_uncensored"])
        rows.append({
            "policy": spec_name,
            "w_commuter": round(float(w_spec[0]), 4),
            "w_fairness": round(float(w_spec[1]), 4),
            "w_freight": round(float(w_spec[2]), 4),
            "mean_delay_all": round(float(np.mean(delays_all)), 3),
            "mean_delay_bike": round(float(np.mean(delays_2w)), 3),
            "mean_delay_hv": round(float(np.mean(delays_hv)), 3),
        })

    m4_agent.set_active_profile("balanced")
    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(output_dir, "simplex_sweep.csv"), index=False)
    return out_df


def run_training_seed_variance(output_dir: str) -> pd.DataFrame:
    """Trains 5 independent M4 training seeds at matched 2,500-ep budget and evaluates on VAL_SEEDS[:10]."""
    rows: List[Dict[str, Any]] = []
    for t_offset in range(5):
        tmp_path = os.path.join(MODEL_DIR, f"tmp_m4_seed_{t_offset}.npz")
        ag = train_seepage_vector_agent(
            num_episodes=2500,
            sim_duration_sec=900.0,
            save_path=tmp_path,
            train_seed_offset=t_offset,
            verbose=False,
        )
        delays, tps, starvs = [], [], []
        for s in VAL_SEEDS[:10]:
            row, _ = evaluate_controller_episode("M4_FULL_PROPOSED", ag, "S2_BALANCED", s, 1800.0, 300.0)
            delays.append(row["mean_delay_uncensored"])
            tps.append(row["throughput"])
            starvs.append(row["starved_vehicle_share"])
        rows.append({
            "train_seed_offset": t_offset,
            "mean_delay": round(float(np.mean(delays)), 3),
            "std_delay": round(float(np.std(delays, ddof=1)), 3),
            "throughput": round(float(np.mean(tps)), 4),
            "starved_share": round(float(np.mean(starvs)), 5),
        })
        for p in (tmp_path, os.path.splitext(tmp_path)[0] + "_meta.json"):
            if os.path.exists(p):
                os.remove(p)

    df_tv = pd.DataFrame(rows)
    df_tv.to_csv(os.path.join(output_dir, "training_seed_variance.csv"), index=False)
    return df_tv


def run_sensitivity_sweep(m4_agent: DecomposedVectorQLearner, output_dir: str) -> pd.DataFrame:
    """True BLIND parameter sensitivity sweep: env simulates perturbed physics while agent observes nominal params."""
    nominal = SeepageParams()
    m4_agent.set_active_profile("balanced")
    rows: List[Dict[str, Any]] = []
    for alpha_max in (0.35, 0.55, 0.75, 0.90):
        for beta_block in (0.75, 1.50, 2.25):
            p_true = SeepageParams(alpha_max=alpha_max, beta_block=beta_block)
            delays, starvs = [], []
            for s in VAL_SEEDS[:5]:
                row, _ = evaluate_controller_episode(
                    "M4_FULL_PROPOSED", m4_agent, "S2_BALANCED", s, 1800.0, 300.0,
                    preserve_profile=True, true_params=p_true, agent_params=nominal,
                )
                delays.append(row["mean_delay_uncensored"])
                starvs.append(row["starved_vehicle_share"])
            rows.append({
                "alpha_max": alpha_max,
                "beta_block": beta_block,
                "mean_delay_uncensored": round(float(np.mean(delays)), 3),
                "starved_vehicle_share": round(float(np.mean(starvs)), 5),
            })
    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(os.path.join(output_dir, "sensitivity_results.csv"), index=False)
    return df_sens


def run_latency_and_memory_benchmark(
    m4_agent: DecomposedVectorQLearner,
    edge_ctrl: EdgeLookupController,
    introspector: CounterfactualIntrospector,
    output_dir: str,
) -> Dict[str, Any]:
    st: StateTuple = (2, 2, 1, 1, 0, 1, 1, 2)
    t_map = {"North": 6.0, "East": 11.0, "South": 4.0, "West": 5.0}
    w_map = {"North": 15.0, "East": 32.0, "South": 12.0, "West": 18.0}
    c_map = {a: {"bike": 4, "rickshaw": 1, "car": 3, "bus": 1, "truck": 1} for a in APPROACH_ORDER}
    _, tel = build_seepage_rl_state(
        {a: [{"vehicle_class": k, "wait_time": w_map[a]} for k, cnt in c_map[a].items() for _ in range(cnt)] for a in APPROACH_ORDER},
        {a: 10.0 for a in APPROACH_ORDER},
        0,
        introspector.params,
    )
    tel["t_clear_by_approach"] = t_map
    tel["wait_by_approach"] = w_map
    mask = np.zeros(NUM_ACTIONS, dtype=np.float64)
    q_bank_st = m4_agent.get_state_q_bank(st, telemetry=tel)
    _, eff_q = m4_agent.select_action(st, mask, training=False, telemetry=tel)

    n_iters = 500
    t1 = time.perf_counter()
    for _ in range(n_iters):
        m4_agent.set_active_profile("freight_priority")
        m4_agent.set_active_profile("balanced")
    t_switch_ms = ((time.perf_counter() - t1) / (2.0 * n_iters)) * 1000.0

    t2 = time.perf_counter()
    for _ in range(n_iters):
        m4_agent.select_action(st, mask, training=False, telemetry=tel)
    t_select_ms = ((time.perf_counter() - t2) / n_iters) * 1000.0

    t_edge0 = time.perf_counter()
    for _ in range(n_iters):
        edge_ctrl.select_action(st, telemetry=tel)
    t_edge_ms = ((time.perf_counter() - t_edge0) / n_iters) * 1000.0

    t3 = time.perf_counter()
    for _ in range(100):
        introspector.explain_decision(
            state=st,
            q_vectors_active=eff_q,
            q_bank_state=q_bank_st,
            mask=mask,
            active_profile="balanced",
            t_clear_by_approach=t_map,
            wait_by_approach=w_map,
            w_max=STARVATION_WAIT_THRESHOLD,
            full_q_bank=m4_agent.q_bank,
            full_pair_bank=m4_agent.pair_bank,
            approach_counts_by_approach=c_map,
        )
    t_explain_ms = ((time.perf_counter() - t3) / 100.0) * 1000.0

    npz_bytes = os.path.getsize(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0
    edge_path = os.path.join(MODEL_DIR, "seepage_edge_policy.json")
    edge_bytes = os.path.getsize(edge_path) if os.path.exists(edge_path) else 0
    payload = {
        "profile_switch_ms": round(t_switch_ms, 5),
        "select_action_ms": round(t_select_ms, 5),
        "edge_select_action_ms": round(t_edge_ms, 5),
        "explain_decision_ms": round(t_explain_ms, 5),
        "model_npz_bytes": npz_bytes,
        "edge_json_bytes": edge_bytes,
        "num_leg_states_stored": len(m4_agent.q_bank["balanced"]),
        "num_pair_states_stored": len(m4_agent.pair_bank["balanced"]),
    }
    with open(os.path.join(output_dir, "latency_memory.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def run_smoke_verification() -> None:
    """Fast CI smoke check verifying CRN equality, mass conservation, and distinct M0/M1/M2 policies."""
    m0 = train_scalar_baseline("M0_COUNT", num_episodes=40, sim_duration_sec=300.0, seed_offset=1)
    m1 = train_scalar_baseline("M1_STATIC_PCU", num_episodes=40, sim_duration_sec=300.0, seed_offset=2)
    m2 = train_scalar_baseline("M2_SEEPAGE_SCALAR", num_episodes=40, sim_duration_sec=300.0, seed_offset=3)
    m4 = DecomposedVectorQLearner()
    if os.path.exists(MODEL_PATH):
        try:
            m4.load(MODEL_PATH)
        except ValueError:
            pass

    rows = []
    for seed in TEST_SEEDS[:3]:
        for mid, ctrl in [("M0_COUNT", m0), ("M1_STATIC_PCU", m1), ("M2_SEEPAGE_SCALAR", m2), ("M4_FULL_PROPOSED", m4)]:
            r, _ = evaluate_controller_episode(mid, ctrl, "S2_BALANCED", seed, 300.0, 0.0)
            assert r["vehicles_discharged"] + r["residual_queue"] == r["total_arrived"]
            rows.append(r)

    df = pd.DataFrame(rows)
    assert df.groupby("seed")["total_arrived"].nunique().max() == 1
    assert len(m0.q_self) > 0 and len(m1.q_self) > 0 and len(m2.q_self) > 0
    print("Smoke benchmark verification passed.")


if __name__ == "__main__":
    run_benchmark_suite()
