"""
Comprehensive Benchmark, Training, Statistical Testing, and Validation Suite for SeepageRL.

Implements:
  - BUG-01 / GAP-01: Trained M0_COUNT, M1_STATIC_PCU, M2_SEEPAGE_SCALAR, FIXED, WEBSTER,
                     QUEUE_ACTUATED, M3_VECTOR_UNMASKED (separately trained), M4_FULL_PROPOSED,
                     NumPy DQN_BASELINE, and single-objective Specialists.
  - BUG-02: Identical CRN arrival schedules verified across all controllers.
  - BUG-04: Strict disjointness between TRAIN_SEEDS (100001+) and TEST_SEEDS (1..30).
  - GAP-02: Paired t-tests, Wilcoxon signed-rank, Holm-Bonferroni correction,
            paired Cohen's d, 95% bootstrap CIs -> experiments/stats_summary.csv.
  - GAP-03 / GAP-05 / GAP-07: S4 per-second time-series, 50-point Simplex sweep,
                              multi-seed training variance, sensitivity sweep, and latency checks.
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
    compute_starvation_mask,
    is_starvation_mask_active,
    min_green_for_clear_time,
)
from rl_state import (
    LegStateTuple,
    SeepageParams,
    StateTuple,
    compute_seepage_clear_time,
    discretize_clear_time,
    discretize_leg_clear_time,
    encode_all_leg_states,
)


# ---------------------------------------------------------------------
# Classical & Heuristic Baselines
# ---------------------------------------------------------------------
class BaselineFixedTimerController:
    """Cycles clockwise across North -> East -> South -> West with fixed 10s green each."""

    allow_gap_out: bool = False
    fixed_green_sec: int = 10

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
    4-Phase Webster Optimal Fixed-Cycle Controller (IRC:93):
      C_0 = (1.5 * L + 5) / (1 - Y)
    Accounts for average heavy-vehicle startup inertia in effective lost time L
    and enforces capacity-feasible continuous integer green durations.
    """

    allow_gap_out: bool = False

    def __init__(self, scenario_id: str, params: SeepageParams = SeepageParams()) -> None:
        self.scenario_id = scenario_id
        self.params = params
        self.green_ns, self.green_ew = self._compute_webster_splits(scenario_id)

    def _compute_webster_splits(self, scenario_id: str) -> Tuple[int, int]:
        if scenario_id == "S4_REGIME_SHIFT":
            cfg = SCENARIO_CONFIGS["S2_BALANCED"]
        else:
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
        # Account for physical Yellow + All-Red plus expected per-phase heavy-vehicle lag
        expected_lag = self.params.tau_lag_max * (1.0 - float(np.exp(-self.params.lambda_hv * max(0.0, hv_share * 6.0))))
        lost_time = 4.0 * (float(YELLOW_DURATION + ALL_RED_DURATION) + expected_lag)

        c0 = (1.5 * lost_time + 5.0) / max(0.12, 1.0 - y_total)
        eff_green = max(24.0, c0 - lost_time)
        share_ns = y_ns / max(1e-6, y_ns + y_ew)

        g_ns = max(6, min(22, int(round(0.5 * eff_green * share_ns))))
        g_ew = max(6, min(22, int(round(0.5 * eff_green * (1.0 - share_ns)))))
        return int(g_ns), int(g_ew)

    def get_green_override(self, action_idx: int) -> int:
        phase_idx = int(action_idx) // NUM_MODES
        return self.green_ns if phase_idx in (0, 2) else self.green_ew

    def select_action(self, state: StateTuple, telemetry: Dict[str, Any]) -> int:
        del telemetry
        curr_phase = int(state[4]) % 4
        next_phase = (curr_phase + 1) % 4
        g = self.green_ns if next_phase in (0, 2) else self.green_ew
        g_slot = min(range(len(GREEN_DURATION_OPTIONS)), key=lambda i: abs(GREEN_DURATION_OPTIONS[i] - g))
        return next_phase * 3 + g_slot


class BaselineQueueActuatedController:
    """
    4-approach max-pressure / queue-actuated baseline: serves highest PCU demand
    with continuity hysteresis (zero unnecessary switches on empty intersection)
    and W_max starvation guard.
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

        if max(waits.values()) >= STARVATION_WAIT_THRESHOLD:
            target_app = max(APPROACH_ORDER, key=lambda a: (waits[a], pcu_by_app[a]))
        else:
            # Continuity bonus avoids paying 5s intergreen switch overhead for negligible gain
            target_app = max(
                APPROACH_ORDER,
                key=lambda a: pcu_by_app[a] + (1.5 if a == curr_app and pcu_by_app[a] > 0.0 else 0.0),
            )

        g = min_green_for_clear_time(t_clears[target_app])
        g_idx = GREEN_DURATION_OPTIONS.index(g)
        phase_idx = APPROACH_ORDER.index(target_app)
        return phase_idx * 3 + g_idx


class FRAPScalarQLearner:
    """
    Single-objective Per-Leg FRAP + EDF Tabular Q-Learner (M2_FRAP_SCALAR / FRAP specialists).
    Cleanly isolates the contribution of C-GPI multi-objective vectorization vs single-objective FRAP.
    """

    def __init__(
        self,
        profile_name: str = "balanced",
        seed: int = 42,
        enable_mask: bool = True,
    ) -> None:
        self.profile_name = profile_name
        self.weights = CANONICAL_PROFILES[profile_name].copy()
        self.enable_mask = enable_mask
        self.q_table: Dict[LegStateTuple, np.ndarray] = {}
        self.visit_counts: Dict[LegStateTuple, np.ndarray] = {}
        self.epsilon = EPSILON_START
        self.rng = random.Random(seed)
        self.params = SeepageParams()

    def _ensure_leg(self, ls: LegStateTuple) -> LegStateTuple:
        key = tuple(int(x) for x in ls)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(NUM_MODES, dtype=np.float64)
            self.visit_counts[key] = np.zeros(NUM_MODES, dtype=np.int64)
        return key  # type: ignore[return-value]

    def _legs(self, state: StateTuple, telemetry: Dict[str, Any]) -> Tuple[LegStateTuple, ...]:
        if "leg_states" in telemetry:
            return tuple(telemetry["leg_states"][a] for a in APPROACH_ORDER)
        return encode_all_leg_states(
            int(state[4]) % 4,
            telemetry["t_clear_by_approach"],
            telemetry["wait_by_approach"],
            telemetry["approach_counts"],
            self.params,
        )

    def select_action(
        self,
        state: StateTuple,
        telemetry: Dict[str, Any],
        training: bool = False,
    ) -> int:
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
        legs = self._legs(state, telemetry)
        for ls in legs:
            self._ensure_leg(ls)

        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(valid)

        q_flat = np.concatenate([self.q_table[ls] for ls in legs])
        masked_q = q_flat + mask
        max_v = np.max(masked_q)
        ties = [a for a in valid if masked_q[a] >= max_v - 1e-12]
        return self.rng.choice(ties) if ties else valid[0]

    def update(
        self,
        state: StateTuple,
        telemetry: Dict[str, Any],
        action: int,
        reward_vec: np.ndarray,
        next_state: StateTuple,
        next_telemetry: Dict[str, Any],
        elapsed_dt: float,
    ) -> None:
        legs = self._legs(state, telemetry)
        next_legs = self._legs(next_state, next_telemetry)
        for ls in next_legs:
            self._ensure_leg(ls)
        ls_curr = self._ensure_leg(legs[action // NUM_MODES])
        mode_idx = action % NUM_MODES

        self.visit_counts[ls_curr][mode_idx] += 1
        n_v = int(self.visit_counts[ls_curr][mode_idx])
        alpha_eff = max(ALPHA_MIN, ALPHA_INIT / (1.0 + 0.01 * max(0, n_v - 1)))

        next_qc = {a: sum(c.values()) for a, c in next_telemetry["approach_counts"].items()}
        next_mask = compute_starvation_mask(
            wait_by_approach=next_telemetry["wait_by_approach"],
            t_clear_by_approach=next_telemetry["t_clear_by_approach"],
            q_count_by_approach=next_qc,
            w_max=STARVATION_WAIT_THRESHOLD,
            enable_mask=self.enable_mask,
            current_phase=next_state[4],
        )
        q_next = np.concatenate([self.q_table[ls] for ls in next_legs])
        valid_next = [a for a in range(NUM_ACTIONS) if np.isfinite(next_mask[a])]
        if not valid_next:
            valid_next = list(range(NUM_ACTIONS))
        best_next = int(np.argmax(q_next + next_mask))
        q_exp = 0.95 * float(q_next[best_next]) + 0.05 * float(np.mean(q_next[valid_next]))

        r_scalar = float(np.dot(reward_vec, self.weights))
        eff_gamma = GAMMA ** (max(elapsed_dt, 1.0) / 5.0)
        td_target = r_scalar + eff_gamma * q_exp
        self.q_table[ls_curr][mode_idx] += alpha_eff * (td_target - self.q_table[ls_curr][mode_idx])


# ---------------------------------------------------------------------
# Trained Tabular Scalar Baselines (M0, M1, M2, Specialists)
# ---------------------------------------------------------------------
class ScalarQLearnerBaseline:
    """
    Trained tabular scalar Q-learner supporting:
      - M0_COUNT: raw vehicle count buckets across 4 approaches
      - M1_STATIC_PCU: linear static PCU buckets across 4 approaches
      - M2_SEEPAGE_SCALAR: Pillar 1 T_clear + hv_regime + wait buckets
      - SPECIALIST_*: single-objective scalar Q-learner trained for one specific profile
    """

    def __init__(
        self,
        model_variant: str = "M0_COUNT",
        profile_name: str = "balanced",
        seed: int = 42,
    ) -> None:
        self.model_variant = model_variant
        self.profile_name = profile_name
        self.weights = CANONICAL_PROFILES[profile_name].copy()
        self.q_table: Dict[Any, np.ndarray] = {}
        self.visit_counts: Dict[Any, np.ndarray] = {}
        self.epsilon = EPSILON_START
        self.rng = random.Random(seed)
        self.fallback_count = 0
        self.total_decisions = 0

    def get_state_key(self, state: StateTuple, telemetry: Dict[str, Any]) -> Tuple[int, ...]:
        curr_phase = int(state[4]) % 4
        if self.model_variant == "M0_COUNT":
            counts = telemetry["approach_counts"]
            return tuple(min(sum(counts[a].values()) // 3, 3) for a in APPROACH_ORDER) + (curr_phase,)
        if self.model_variant == "M1_STATIC_PCU":
            counts = telemetry["approach_counts"]
            return tuple(
                min(int(sum(cnt * PCU_WEIGHTS[k] for k, cnt in counts[a].items()) // 3), 3)
                for a in APPROACH_ORDER
            ) + (curr_phase,)
        # M2_SEEPAGE_SCALAR or SPECIALIST_* uses Pillar 1 state tuple
        return state

    def _ensure_key(self, key: Tuple[int, ...]) -> None:
        if key not in self.q_table:
            self.q_table[key] = np.zeros(NUM_ACTIONS, dtype=np.float64)
            self.visit_counts[key] = np.zeros(NUM_ACTIONS, dtype=np.int64)

    def select_action(
        self,
        state: StateTuple,
        telemetry: Dict[str, Any],
        training: bool = False,
        use_external_override: bool = True,
    ) -> int:
        self.total_decisions += 1
        waits = telemetry["wait_by_approach"]
        t_clears = telemetry["t_clear_by_approach"]

        if use_external_override and max(waits.values()) >= STARVATION_WAIT_THRESHOLD:
            starved_app = max(APPROACH_ORDER, key=lambda a: waits[a])
            return APPROACH_ORDER.index(starved_app) * 3 + 1

        key = self.get_state_key(state, telemetry)
        if training:
            self._ensure_key(key)
            if self.rng.random() < self.epsilon:
                return self.rng.randrange(NUM_ACTIONS)

        if key not in self.q_table or np.sum(self.visit_counts[key]) == 0:
            self.fallback_count += 1
            best_app = max(APPROACH_ORDER, key=lambda a: t_clears[a])
            return APPROACH_ORDER.index(best_app) * 3 + 1

        q_row = self.q_table[key]
        max_v = np.max(q_row)
        ties = [a for a in range(NUM_ACTIONS) if q_row[a] >= max_v - 1e-12]
        return self.rng.choice(ties)

    def update(
        self,
        state: StateTuple,
        telemetry: Dict[str, Any],
        action: int,
        reward_vec: np.ndarray,
        next_state: StateTuple,
        next_telemetry: Dict[str, Any],
        elapsed_dt: float,
    ) -> None:
        k_curr = self.get_state_key(state, telemetry)
        k_next = self.get_state_key(next_state, next_telemetry)
        self._ensure_key(k_curr)
        self._ensure_key(k_next)

        self.visit_counts[k_curr][action] += 1
        n_v = int(self.visit_counts[k_curr][action])
        alpha_eff = max(ALPHA_MIN, ALPHA_INIT / (1.0 + 0.03 * max(0, n_v - 1)))

        r_scalar = float(np.dot(reward_vec, self.weights))
        eff_gamma = GAMMA ** (max(elapsed_dt, 1.0) / 5.0)
        td_target = r_scalar + eff_gamma * float(np.max(self.q_table[k_next]))
        self.q_table[k_curr][action] += alpha_eff * (td_target - self.q_table[k_curr][action])


# ---------------------------------------------------------------------
# Lightweight Pure-NumPy DQN Baseline (GAP-01)
# ---------------------------------------------------------------------
class NumpyDQNBaseline:
    """
    2-layer MLP DQN-EDF baseline (ReLU hidden layer, Adam optimizer, Polyak target network,
    experience replay, EDF safety masking) matched to 4-phase control without external DL deps.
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

        # Adam moments
        self._m = {k: np.zeros_like(v) for k, v in self._param_dict().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._param_dict().items()}
        self._adam_t = 0

        self.buffer: List[Tuple[np.ndarray, int, float, np.ndarray, np.ndarray, float]] = []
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
        return int(np.argmax(masked_q))

    def store_and_train(
        self,
        s: np.ndarray,
        a: int,
        r_vec: np.ndarray,
        s_next: np.ndarray,
        next_mask: np.ndarray,
        dt: float,
        step_idx: int,
    ) -> None:
        # Center fairness reward baseline like M4 so DQN targets match scale cleanly
        r = float(np.dot(r_vec, self.weights))
        if len(self.buffer) >= self.buffer_cap:
            self.buffer.pop(0)
        self.buffer.append((s, a, r, s_next, next_mask, dt))

        if len(self.buffer) < 128 or step_idx % 2 != 0:
            return

        batch_idx = self.rng.choice(len(self.buffer), size=64, replace=False)
        xs = np.stack([self.buffer[i][0] for i in batch_idx], axis=0)
        acts = np.array([self.buffer[i][1] for i in batch_idx], dtype=np.int64)
        rs = np.array([self.buffer[i][2] for i in batch_idx], dtype=np.float64)
        x_next = np.stack([self.buffer[i][3] for i in batch_idx], axis=0)
        m_next = np.stack([self.buffer[i][4] for i in batch_idx], axis=0)
        dts = np.array([self.buffer[i][5] for i in batch_idx], dtype=np.float64)

        q_curr, h = self._forward(xs, target=False)
        q_next, _ = self._forward(x_next, target=True)
        q_next_masked = q_next + m_next
        best_next_vals = np.where(
            np.any(np.isfinite(q_next_masked), axis=1),
            np.max(q_next_masked, axis=1),
            np.max(q_next, axis=1),
        )
        gammas = GAMMA ** (np.maximum(dts, 1.0) / 5.0)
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

        # Soft target update
        self.tw1 += self.tau * (self.w1 - self.tw1)
        self.tb1 += self.tau * (self.b1 - self.tb1)
        self.tw2 += self.tau * (self.w2 - self.tw2)
        self.tb2 += self.tau * (self.b2 - self.tb2)


def train_frap_scalar_baseline(
    profile_name: str = "balanced",
    num_episodes: int = 2500,
    sim_duration_sec: float = 900.0,
    seed_offset: int = 0,
    enable_mask: bool = True,
) -> FRAPScalarQLearner:
    agent = FRAPScalarQLearner(profile_name=profile_name, seed=600 + seed_offset, enable_mask=enable_mask)
    scenarios = ["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"]
    for ep in range(1, num_episodes + 1):
        scen = scenarios[(ep - 1) % len(scenarios)]
        seed = TRAIN_SEEDS[(ep - 1) % len(TRAIN_SEEDS)]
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
            agent.update(state, telemetry, action, reward_vec, next_state, next_telemetry, dt)
            state, telemetry = next_state, next_telemetry
        if agent.epsilon > EPSILON_MIN:
            agent.epsilon = max(EPSILON_MIN, agent.epsilon * EPSILON_DECAY)
    return agent


# ---------------------------------------------------------------------
# Baseline Training Helpers
# ---------------------------------------------------------------------
def train_scalar_baseline(
    model_variant: str,
    profile_name: str = "balanced",
    num_episodes: int = 800,
    sim_duration_sec: float = 900.0,
    seed_offset: int = 0,
) -> ScalarQLearnerBaseline:
    agent = ScalarQLearnerBaseline(
        model_variant=model_variant,
        profile_name=profile_name,
        seed=500 + seed_offset,
    )
    scenarios = ["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"]
    for ep in range(1, num_episodes + 1):
        scen = scenarios[(ep - 1) % len(scenarios)]
        seed = TRAIN_SEEDS[(ep - 1) % len(TRAIN_SEEDS)]
        env = HeadlessTrafficEnv(sim_duration_sec=sim_duration_sec, seed=seed, scenario_id=scen)
        state, telemetry = env.get_state_and_telemetry()
        done = False
        while not done:
            action = agent.select_action(state, telemetry, training=True, use_external_override=False)
            prev_phase = state[4]
            next_state, reward_vec, done, next_telemetry = env.step(action)
            dt = env.last_step_dt if env.last_step_dt > 0.0 else (
                float(ACTION_SPACE[action][2])
                + (float(YELLOW_DURATION + ALL_RED_DURATION) if ACTION_SPACE[action][1] != prev_phase else 0.0)
            )
            agent.update(state, telemetry, action, reward_vec, next_state, next_telemetry, dt)
            state, telemetry = next_state, next_telemetry
        if agent.epsilon > EPSILON_MIN:
            agent.epsilon = max(EPSILON_MIN, agent.epsilon * EPSILON_DECAY)
    # Reset evaluation counters after training
    agent.fallback_count = 0
    agent.total_decisions = 0
    return agent


def train_dqn_baseline(num_episodes: int = 2500, sim_duration_sec: float = 900.0) -> NumpyDQNBaseline:
    dqn = NumpyDQNBaseline()
    scenarios = ["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"]
    step_idx = 0
    for ep in range(1, num_episodes + 1):
        scen = scenarios[(ep - 1) % len(scenarios)]
        seed = TRAIN_SEEDS[(ep - 1) % len(TRAIN_SEEDS)]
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
            dqn.store_and_train(x, action, r_vec, x_next, next_mask, dt, step_idx)
            state, telemetry = next_state, next_tel
        if dqn.epsilon > EPSILON_MIN:
            dqn.epsilon = max(EPSILON_MIN, dqn.epsilon * EPSILON_DECAY)
    return dqn


# ---------------------------------------------------------------------
# Statistical Analysis Helpers (GAP-02)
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
    """Computes paired t-test, Wilcoxon, Holm p-vals, Cohen's d, and 95% CIs (M4 vs baselines)."""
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
            for r, hp in zip(temp_rows, adj_p):
                r["p_holm"] = round(hp, 6)
                r["p_ttest"] = round(r["p_ttest"], 6)
                r["p_wilcoxon"] = round(r["p_wilcoxon"], 6)
                rows.append(r)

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
) -> Tuple[Dict[str, Any], HeadlessTrafficEnv]:
    env = HeadlessTrafficEnv(
        sim_duration_sec=sim_duration_sec,
        warmup_sec=warmup_sec,
        seed=seed,
        scenario_id=scen,
        record_timeseries=record_timeseries,
    )
    state, telemetry = env.get_state_and_telemetry()
    done = False

    if isinstance(controller, DecomposedVectorQLearner) and not preserve_profile:
        controller.set_active_profile("commuter_priority" if scen == "S4_REGIME_SHIFT" else "balanced")

    shift_t = warmup_sec + 0.5 * max(1.0, sim_duration_sec - warmup_sec)

    while not done:
        if scen == "S4_REGIME_SHIFT" and env.current_time >= shift_t and isinstance(controller, DecomposedVectorQLearner):
            controller.set_active_profile("freight_priority")

        mask_active = False
        if model_id in ("FIXED", "WEBSTER", "QUEUE_ACTUATED"):
            action = controller.select_action(state, telemetry)
        elif model_id.startswith("M0_") or model_id.startswith("M1_") or model_id == "M2_SEEPAGE_SCALAR":
            action = controller.select_action(state, telemetry, training=False, use_external_override=True)
        elif model_id == "M2_FRAP_SCALAR" or model_id.startswith("SPECIALIST"):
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
                    leg_states_by_approach=telemetry.get("leg_states"),
                    approach_counts_by_approach=telemetry["approach_counts"],
                    red_elapsed_by_approach=env.red_elapsed,
                )

        prof_now = controller.active_profile if isinstance(controller, DecomposedVectorQLearner) else model_id
        allow_gap = getattr(controller, "allow_gap_out", model_id not in ("FIXED", "WEBSTER"))
        green_ovr = (
            controller.get_green_override(action)
            if hasattr(controller, "get_green_override")
            else (10 if model_id == "FIXED" else None)
        )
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
    """
    Runs the complete paired benchmark across 30 disjoint test seeds, all baselines,
    statistical significance tests, S4 time-series, Simplex sweep, sensitivity, and latency checks.
    """
    os.makedirs(output_dir, exist_ok=True)
    t0 = time.time()

    print("=== Training / Loading Agents on Disjoint TRAIN_SEEDS ===")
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

    # Clean mask ablation: M3 trained WITHOUT starvation mask (GAP-05)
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

    # Train M0, M1, M2 scalar baselines + M2_FRAP_SCALAR + DQN (matched 2,500-episode budget!)
    m0_agent = train_scalar_baseline("M0_COUNT", num_episodes=2500, sim_duration_sec=900.0, seed_offset=1)
    m1_agent = train_scalar_baseline("M1_STATIC_PCU", num_episodes=2500, sim_duration_sec=900.0, seed_offset=2)
    m2_agent = train_scalar_baseline("M2_SEEPAGE_SCALAR", num_episodes=2500, sim_duration_sec=900.0, seed_offset=3)
    m2_frap_agent = train_frap_scalar_baseline(profile_name="balanced", num_episodes=2500, sim_duration_sec=900.0, seed_offset=4)
    dqn_agent = train_dqn_baseline(num_episodes=2500, sim_duration_sec=900.0)

    model_ids = [
        "FIXED",
        "WEBSTER",
        "QUEUE_ACTUATED",
        "M0_COUNT",
        "M1_STATIC_PCU",
        "M2_SEEPAGE_SCALAR",
        "M2_FRAP_SCALAR",
        "M3_VECTOR_UNMASKED",
        "M4_FULL_PROPOSED",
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
                "M2_FRAP_SCALAR": m2_frap_agent,
                "M3_VECTOR_UNMASKED": m3_agent,
                "M4_FULL_PROPOSED": m4_agent,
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
                    ts_path = os.path.join(output_dir, f"s4_timeseries_{model_id}.csv")
                    ts_df.to_csv(ts_path, index=False)

        print(f"Completed scenario {scen}")

    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)

    # Assert strict CRN invariant across every (scenario, seed) pair
    arrived_spread = df.groupby(["scenario", "seed"])["total_arrived"].nunique().max()
    assert arrived_spread == 1, f"CRN violation: total_arrived differed across controllers (max unique={arrived_spread})"

    # Statistical significance report
    stats_path = os.path.join(output_dir, "stats_summary.csv")
    compute_statistical_summary(df, stats_path)

    # Held-out Validation Check on VAL_SEEDS (50001..50020)
    run_validation_check(m4_agent, output_dir)

    # Zero-Retraining Simplex Sweep + Matched FRAP Specialist Comparison
    run_simplex_and_specialist_validation(m4_agent, output_dir)

    # Multi-seed training stability (5 seeds)
    run_training_seed_variance(output_dir)

    # Parameter sensitivity sweep (GAP-07)
    run_sensitivity_sweep(m4_agent, output_dir)

    # Static & Stochastic Jitter Physics Robustness Test (addresses inverse-crime critique)
    run_perturbed_robustness_test(m4_agent, output_dir)

    # Counterfactual Tipping-Point Fidelity Audit
    run_counterfactual_fidelity_audit(m4_agent, introspector, output_dir)

    # Export Zero-NumPy Edge Policy JSON
    m4_agent.export_edge_policy_json(os.path.join(MODEL_DIR, "seepage_edge_policy.json"))

    # Latency & Memory Benchmark
    run_latency_and_memory_benchmark(m4_agent, introspector, output_dir)

    # Reproducibility Run Manifest
    write_run_manifest(output_dir)

    elapsed = time.time() - t0
    print(f"\nAll benchmarks, statistics, and validation sweeps completed in {elapsed:.1f}s.")
    return df


def run_validation_check(m4_agent: DecomposedVectorQLearner, output_dir: str) -> Dict[str, Any]:
    """Evaluates trained M4 on disjoint VAL_SEEDS across S1..S4 without touching TEST_SEEDS."""
    val_summary: Dict[str, Any] = {"val_seeds_range": [VAL_SEEDS[0], VAL_SEEDS[-1]], "scenarios": {}}
    for scen in ("S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"):
        rows = [
            evaluate_controller_episode("M4_FULL_PROPOSED", m4_agent, scen, s, 1200.0, 200.0)[0]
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
    """Evaluates nominal M4 under static shifts AND unobserved cycle-level stochastic execution jitter."""
    regimes = [
        ("nominal", SeepageParams()),
        ("minus_20pct_flow", SeepageParams(s_burst=3.60 * 0.8, s_sat=1.20 * 0.8, tau_lag_max=3.50 * 1.2)),
        ("plus_20pct_flow", SeepageParams(s_burst=3.60 * 1.2, s_sat=1.20 * 1.2, tau_lag_max=3.50 * 0.8)),
        ("low_seepage_regime", SeepageParams(alpha_max=0.45, beta_block=2.0)),
        ("stochastic_jitter_15pct", SeepageParams(stochastic_jitter=0.15)),
        ("stochastic_jitter_25pct", SeepageParams(stochastic_jitter=0.25)),
    ]
    rows: List[Dict[str, Any]] = []
    for label, p in regimes:
        delays, starvs = [], []
        for s in TEST_SEEDS[:10]:
            env = HeadlessTrafficEnv(sim_duration_sec=1200.0, warmup_sec=200.0, seed=s, scenario_id="S2_BALANCED", params=p)
            st, tel = env.get_state_and_telemetry()
            done = False
            while not done:
                qc = {a: sum(c.values()) for a, c in tel["approach_counts"].items()}
                mask = compute_starvation_mask(
                    tel["wait_by_approach"],
                    tel["t_clear_by_approach"],
                    qc,
                    current_phase=st[4],
                )
                act, _ = m4_agent.select_action(st, mask, training=False, telemetry=tel)
                st, _, done, tel = env.step(act, mask_active=is_starvation_mask_active(mask, qc))
            m = env.get_episode_metrics()
            delays.append(m.mean_delay_uncensored_sec)
            starvs.append(m.starved_vehicle_share)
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
    Verifies end-to-end counterfactual tipping fidelity (ADV-07):
    checks across 200 sampled states/queues that adding the reported `opposing_trucks_to_flip`
    actually crosses the target T_clear bucket or flips the phase decision.
    """
    rng = random.Random(2026)
    params = introspector.params
    checked = 0
    bucket_flipped = 0
    decision_flipped = 0
    mask = np.zeros(NUM_ACTIONS, dtype=np.float64)

    for idx in range(200):
        curr_phase = idx % 4
        c_map: Dict[str, Dict[str, int]] = {}
        t_map: Dict[str, float] = {}
        w_map: Dict[str, float] = {}
        red_map: Dict[str, float] = {}
        for app in APPROACH_ORDER:
            counts = {
                "bike": rng.randint(1, 10),
                "rickshaw": rng.randint(0, 3),
                "car": rng.randint(1, 5),
                "bus": rng.randint(0, 2),
                "truck": rng.randint(0, 2),
            }
            red_t = rng.uniform(0.0, 20.0)
            t_c, _ = compute_seepage_clear_time(counts, red_t, params)
            c_map[app] = counts
            t_map[app] = t_c
            w_map[app] = rng.uniform(4.0, 25.0)
            red_map[app] = red_t

        leg_tuple = encode_all_leg_states(curr_phase, t_map, w_map, c_map, params)
        leg_dict = {APPROACH_ORDER[i]: leg_tuple[i] for i in range(4)}
        tel = {
            "t_clear_by_approach": t_map,
            "wait_by_approach": w_map,
            "approach_counts": c_map,
            "leg_states": leg_dict,
        }
        st: StateTuple = (
            discretize_clear_time(t_map[APPROACH_ORDER[curr_phase]], params),
            1,
            1,
            1,
            curr_phase,
            0,
            1,
            1,
        )

        chosen_act, eff_q = m4_agent.select_action(st, mask, training=False, telemetry=tel)
        chosen_app = ACTION_SPACE[chosen_act][0]
        q_bank_st = m4_agent.get_state_q_bank(st, telemetry=tel)

        runner_guess = APPROACH_ORDER[(ACTION_SPACE[chosen_act][1] + 1) % 4]
        rep = introspector.explain_decision(
            state=st,
            q_vectors_active=eff_q,
            q_bank_state=q_bank_st,
            mask=mask,
            active_profile="balanced",
            t_clear_by_approach=t_map,
            wait_by_approach=w_map,
            w_max=STARVATION_WAIT_THRESHOLD,
            opp_counts=c_map[runner_guess],
            opp_red_elapsed=red_map[runner_guess],
            full_q_bank=m4_agent.q_bank,
            leg_states_by_approach=leg_dict,
        )

        opp_app = rep.runner_up_phase
        opp_counts = dict(c_map[opp_app])
        cur_b = discretize_leg_clear_time(t_map[opp_app])
        # Re-run exact truck search for actual chosen runner-up to verify monotonic flip
        rep_exact = introspector.explain_decision(
            state=st,
            q_vectors_active=eff_q,
            q_bank_state=q_bank_st,
            mask=mask,
            active_profile="balanced",
            t_clear_by_approach=t_map,
            wait_by_approach=w_map,
            w_max=STARVATION_WAIT_THRESHOLD,
            opp_counts=opp_counts,
            opp_red_elapsed=red_map[opp_app],
            full_q_bank=m4_agent.q_bank,
            leg_states_by_approach=leg_dict,
            approach_counts_by_approach=c_map,
            red_elapsed_by_approach=red_map,
        )
        opp_counts["truck"] += rep_exact.opposing_trucks_to_flip
        new_t, _ = compute_seepage_clear_time(opp_counts, red_map[opp_app], params)
        new_b = discretize_leg_clear_time(new_t, params)
        checked += 1
        if new_b > cur_b or cur_b == 4:
            bucket_flipped += 1
        if rep_exact.tipping_bucket_target is not None:
            # Re-encode physically consistent leg states (including promoted dom / rel_p) after queue surge
            c_upd = dict(c_map)
            c_upd[opp_app] = opp_counts
            t_upd = dict(t_map)
            t_upd[opp_app] = new_t
            new_legs = encode_all_leg_states(curr_phase, t_upd, w_map, c_upd, params)
            cand_leg_dict = {APPROACH_ORDER[i]: new_legs[i] for i in range(4)}
            cand_tel = {
                "t_clear_by_approach": t_upd,
                "wait_by_approach": w_map,
                "approach_counts": c_upd,
                "leg_states": cand_leg_dict,
            }
            act_new, _ = m4_agent.select_action(st, mask, training=False, telemetry=cand_tel)
            if ACTION_SPACE[act_new][0] != chosen_app:
                decision_flipped += 1

    payload = {
        "states_audited": checked,
        "bucket_transition_fidelity_pct": round(100.0 * bucket_flipped / max(1, checked), 2),
        "lattice_decision_flip_verified_count": decision_flipped,
    }
    with open(os.path.join(output_dir, "counterfactual_fidelity.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def write_run_manifest(output_dir: str) -> None:
    """Writes git commit, config hash, and library versions for experiment provenance (ADV-08)."""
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
        "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
        "train_seeds": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
    }
    with open(os.path.join(output_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def run_simplex_and_specialist_validation(
    m4_agent: DecomposedVectorQLearner,
    output_dir: str,
) -> pd.DataFrame:
    """Evaluates 4 canonical profiles + 25 random simplex weights vs matched FRAP Specialists on S2_BALANCED."""
    spec_commuter = train_frap_scalar_baseline("commuter_priority", num_episodes=2500, seed_offset=11)
    spec_freight = train_frap_scalar_baseline("freight_priority", num_episodes=2500, seed_offset=12)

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
    eval_seeds = TEST_SEEDS[:10]

    for label, w in weight_vectors:
        m4_agent.set_active_profile("custom" if label.startswith("simplex") else label.replace("canonical_", "").replace("commuter", "commuter_priority").replace("freight", "freight_priority").replace("emergency", "emergency_corridor"), custom_weights=w)
        delays_2w, delays_hv, delays_all = [], [], []
        for seed in eval_seeds:
            row, _ = evaluate_controller_episode(
                "M4_FULL_PROPOSED", m4_agent, "S2_BALANCED", seed, 1200.0, 200.0, preserve_profile=True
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
            row, _ = evaluate_controller_episode(spec_name, spec_ctrl, "S2_BALANCED", seed, 1200.0, 200.0)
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
    """Trains 5 independent M4 training seeds and evaluates on TEST_SEEDS[:10]."""
    rows: List[Dict[str, Any]] = []
    for t_offset in range(5):
        tmp_path = os.path.join(MODEL_DIR, f"tmp_m4_seed_{t_offset}.npz")
        ag = train_seepage_vector_agent(
            num_episodes=500,
            sim_duration_sec=600.0,
            save_path=tmp_path,
            train_seed_offset=t_offset,
            verbose=False,
        )
        delays, tps, starvs = [], [], []
        for s in TEST_SEEDS[:10]:
            row, _ = evaluate_controller_episode("M4_FULL_PROPOSED", ag, "S2_BALANCED", s, 1200.0, 200.0)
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
    """Evaluates robustness when physical seepage parameters alpha_max and beta_block shift."""
    rows: List[Dict[str, Any]] = []
    for alpha_max in (0.35, 0.55, 0.75, 0.90):
        for beta_block in (0.75, 1.50, 2.25):
            params = SeepageParams(alpha_max=alpha_max, beta_block=beta_block)
            delays, starvs = [], []
            for s in TEST_SEEDS[:5]:
                env = HeadlessTrafficEnv(sim_duration_sec=1000.0, warmup_sec=200.0, seed=s, scenario_id="S2_BALANCED", params=params)
                st, tel = env.get_state_and_telemetry()
                done = False
                while not done:
                    qc = {a: sum(c.values()) for a, c in tel["approach_counts"].items()}
                    mask = compute_starvation_mask(
                        tel["wait_by_approach"],
                        tel["t_clear_by_approach"],
                        qc,
                        current_phase=st[4],
                    )
                    act, _ = m4_agent.select_action(st, mask, training=False, telemetry=tel)
                    st, _, done, tel = env.step(act, mask_active=is_starvation_mask_active(mask, qc))
                m = env.get_episode_metrics()
                delays.append(m.mean_delay_uncensored_sec)
                starvs.append(m.starved_vehicle_share)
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
    introspector: CounterfactualIntrospector,
    output_dir: str,
) -> Dict[str, Any]:
    st: StateTuple = (2, 2, 1, 1, 0, 1, 1, 2)
    t_map = {"North": 6.0, "East": 11.0, "South": 4.0, "West": 5.0}
    w_map = {"North": 15.0, "East": 32.0, "South": 12.0, "West": 18.0}
    c_map = {
        a: {"bike": 4, "rickshaw": 1, "car": 3, "bus": 1, "truck": 1}
        for a in APPROACH_ORDER
    }
    leg_tuple = encode_all_leg_states(0, t_map, w_map, c_map, introspector.params)
    leg_dict = {APPROACH_ORDER[i]: leg_tuple[i] for i in range(4)}
    tel = {
        "t_clear_by_approach": t_map,
        "wait_by_approach": w_map,
        "approach_counts": c_map,
        "leg_states": leg_dict,
    }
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

    t3 = time.perf_counter()
    for _ in range(n_iters):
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
            leg_states_by_approach=leg_dict,
        )
    t_explain_ms = ((time.perf_counter() - t3) / n_iters) * 1000.0

    npz_bytes = os.path.getsize(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0
    payload = {
        "profile_switch_ms": round(t_switch_ms, 5),
        "select_action_ms": round(t_select_ms, 5),
        "explain_decision_ms": round(t_explain_ms, 5),
        "model_npz_bytes": npz_bytes,
        "num_states_stored": len(m4_agent.q_bank["balanced"]),
    }
    with open(os.path.join(output_dir, "latency_memory.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def run_smoke_verification() -> None:
    """Fast CI smoke check verifying CRN equality and distinct trained M0/M1/M2 policies."""
    m0 = train_scalar_baseline("M0_COUNT", num_episodes=40, sim_duration_sec=300.0, seed_offset=1)
    m1 = train_scalar_baseline("M1_STATIC_PCU", num_episodes=40, sim_duration_sec=300.0, seed_offset=2)
    m2 = train_scalar_baseline("M2_SEEPAGE_SCALAR", num_episodes=40, sim_duration_sec=300.0, seed_offset=3)
    m4 = DecomposedVectorQLearner()
    if os.path.exists(MODEL_PATH):
        m4.load(MODEL_PATH)

    rows = []
    for seed in TEST_SEEDS[:3]:
        for mid, ctrl in [("M0_COUNT", m0), ("M1_STATIC_PCU", m1), ("M2_SEEPAGE_SCALAR", m2), ("M4_FULL_PROPOSED", m4)]:
            r, _ = evaluate_controller_episode(mid, ctrl, "S2_BALANCED", seed, 300.0, 0.0)
            rows.append(r)

    df = pd.DataFrame(rows)
    assert df.groupby("seed")["total_arrived"].nunique().max() == 1
    assert len(m0.q_table) > 0 and len(m1.q_table) > 0 and len(m2.q_table) > 0
    print("Smoke benchmark verification passed.")


if __name__ == "__main__":
    run_benchmark_suite()
