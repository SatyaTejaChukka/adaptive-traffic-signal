"""Observation-driven baseline controllers (`Phase E1` + Decision 6).

Every baseline operates strictly from boundary :class:`Observation` fields and
routes requests cleanly through :class:`LegalPhaseShield` (and optionally
:class:`HeuristicEDFScheduler`). Implements ``QUEUE_PRESSURE_PROXY`` instead
of claiming network Max-Pressure stability on a sink-only intersection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Protocol, Tuple
import numpy as np

from config import (
    ACTION_SPACE,
    ALL_RED_DURATION,
    APPROACH_ORDER,
    GREEN_DURATION_OPTIONS,
    MAX_GREEN_DURATION,
    SCENARIO_CONFIGS,
    YELLOW_DURATION,
)
from rl_agent import NUM_ACTIONS, NUM_MODES, min_green_for_clear_time
from rl_state import SeepageParams
from seepagerl.control.fairness import HeuristicEDFScheduler, ServiceFairnessDecision
from seepagerl.control.features import E2ContinuousEncoder
from seepagerl.control.objectives import effective_smdp_discount, scalarize_cost_reward
from seepagerl.environment.types import Observation


@dataclass(frozen=True)
class ControllerProposal:
    """Standardized action decision emitted by any observation-only controller."""

    action_idx: int
    raw_action_idx: int
    policy_source: str
    allow_gap_out: bool = True
    green_override: Optional[int] = None
    fairness_decision: Optional[ServiceFairnessDecision] = None


class ObservationController(Protocol):
    """Unified interface for baselines, MORL policies, and neural agents."""

    controller_id: str

    def act(self, obs: Observation, training: bool = False) -> ControllerProposal:
        ...


class FixedTimePolicy:
    """Clockwise N -> E -> S -> W fixed-time controller without early gap-out."""

    def __init__(self, controller_id: str = "FIXED", fixed_green_sec: int = GREEN_DURATION_OPTIONS[1]) -> None:
        self.controller_id = controller_id
        self.fixed_green_sec = int(fixed_green_sec)

    def act(self, obs: Observation, training: bool = False) -> ControllerProposal:
        del training
        curr = int(obs.signal_state.phase_idx) % 4
        nxt = (curr + 1) % 4
        slot = next(
            (i for i, opt in enumerate(GREEN_DURATION_OPTIONS) if opt >= self.fixed_green_sec),
            len(GREEN_DURATION_OPTIONS) - 1,
        )
        act_idx = nxt * NUM_MODES + slot
        return ControllerProposal(
            action_idx=act_idx,
            raw_action_idx=act_idx,
            policy_source="fixed_timer",
            allow_gap_out=False,
            green_override=self.fixed_green_sec,
        )


class WebsterFixedPolicy:
    """4-phase Webster fixed splits capped cleanly to [6s, MAX_GREEN_DURATION]."""

    def __init__(
        self,
        scenario_id: str,
        params: SeepageParams = SeepageParams(),
        controller_id: str = "WEBSTER",
    ) -> None:
        self.controller_id = controller_id
        self.scenario_id = scenario_id
        self.params = params
        self.green_ns, self.green_ew = self._compute_splits(scenario_id)

    def _compute_splits(self, scenario_id: str) -> Tuple[int, int]:
        cfg = SCENARIO_CONFIGS.get(scenario_id, SCENARIO_CONFIGS["S2_BALANCED"])
        mean_pcu = sum(
            prob * self.params.pcu_weights[cls_name]
            for cls_name, prob in cfg["class_probs"].items()
        )
        hv_share = cfg["class_probs"].get("bus", 0.0) + cfg["class_probs"].get("truck", 0.0)
        y_ns = (cfg["arrival_prob_ns"] * mean_pcu) / self.params.s_sat
        y_ew = (cfg["arrival_prob_ew"] * mean_pcu) / self.params.s_sat
        y_total = min(0.88, 2.0 * (y_ns + y_ew))
        expected_lag = self.params.tau_lag_max * (1.0 - math.exp(-self.params.lambda_hv * max(0.0, hv_share * 6.0)))
        lost_time = 4.0 * (float(YELLOW_DURATION + ALL_RED_DURATION) + expected_lag)
        c0 = (1.5 * lost_time + 5.0) / max(0.12, 1.0 - y_total)
        eff_green = max(24.0, c0 - lost_time)
        share_ns = y_ns / max(1e-6, y_ns + y_ew)
        g_ns = max(6, min(MAX_GREEN_DURATION, int(round(0.5 * eff_green * share_ns + expected_lag))))
        g_ew = max(6, min(MAX_GREEN_DURATION, int(round(0.5 * eff_green * (1.0 - share_ns) + expected_lag))))
        return int(g_ns), int(g_ew)

    def act(self, obs: Observation, training: bool = False) -> ControllerProposal:
        del training
        curr = int(obs.signal_state.phase_idx) % 4
        nxt = (curr + 1) % 4
        g = self.green_ns if nxt in (0, 2) else self.green_ew
        slot = next(
            (i for i, opt in enumerate(GREEN_DURATION_OPTIONS) if opt >= g),
            len(GREEN_DURATION_OPTIONS) - 1,
        )
        act_idx = nxt * NUM_MODES + slot
        return ControllerProposal(
            action_idx=act_idx,
            raw_action_idx=act_idx,
            policy_source="webster_fixed",
            allow_gap_out=False,
            green_override=g,
        )


class LongestQueueProxyPolicy:
    """Isolated-intersection PCU queue-pressure proxy controller (`QUEUE_PRESSURE_PROXY`).

    Explicitly scopes to single-intersection upstream queues with switch hysteresis
    and optional :class:`HeuristicEDFScheduler` rather than claiming Varaiya (2013)
    network Max-Pressure backpressure stability.
    """

    def __init__(
        self,
        controller_id: str = "QUEUE_PRESSURE_PROXY",
        scheduler: Optional[HeuristicEDFScheduler] = None,
        use_edf: bool = True,
        switch_hysteresis_pcu: float = 1.5,
    ) -> None:
        self.controller_id = controller_id
        self.use_edf = bool(use_edf)
        self.scheduler = scheduler if scheduler is not None else HeuristicEDFScheduler(enable_edf=self.use_edf)
        self.switch_hysteresis_pcu = float(switch_hysteresis_pcu)

    def act(self, obs: Observation, training: bool = False) -> ControllerProposal:
        del training
        curr_phase = int(obs.signal_state.phase_idx) % 4
        curr_app = APPROACH_ORDER[curr_phase]
        pcu_map = obs.estimated_pcu_by_approach

        if max(pcu_map.values()) <= 0.0:
            raw_idx = curr_phase * NUM_MODES
        else:
            raw_app = max(
                APPROACH_ORDER,
                key=lambda a: pcu_map[a] + (self.switch_hysteresis_pcu if a == curr_app and pcu_map[a] > 0.0 else 0.0),
            )
            target_g = min_green_for_clear_time(obs.clearance_sec_by_approach.get(raw_app, 0.0))
            raw_slot = next(
                (i for i, opt in enumerate(GREEN_DURATION_OPTIONS) if opt >= target_g),
                len(GREEN_DURATION_OPTIONS) - 1,
            )
            raw_idx = APPROACH_ORDER.index(raw_app) * NUM_MODES + raw_slot

        f_dec = self.scheduler.evaluate(obs)
        if not self.use_edf or raw_idx in f_dec.feasible_action_indices:
            return ControllerProposal(
                action_idx=raw_idx,
                raw_action_idx=raw_idx,
                policy_source="queue_pressure_proxy",
                allow_gap_out=True,
                fairness_decision=f_dec,
            )

        override_idx = self.scheduler.recommend_fallback_action(obs, f_dec)
        return ControllerProposal(
            action_idx=override_idx,
            raw_action_idx=raw_idx,
            policy_source=f"edf_override:{f_dec.reason}",
            allow_gap_out=True,
            fairness_decision=f_dec,
        )


class ContinuousDQNPolicy:
    """Observation-driven neural Adam DQN baseline built cleanly on :class:`E2ContinuousEncoder`."""

    def __init__(
        self,
        controller_id: str = "DQN_E2",
        profile_name: str = "balanced",
        encoder: Optional[E2ContinuousEncoder] = None,
        scheduler: Optional[HeuristicEDFScheduler] = None,
        seed: int = 2026,
        lr: float = 1e-3,
        gamma: float = 0.90,
        epsilon_start: float = 0.50,
        epsilon_min: float = 0.04,
        epsilon_decay: float = 0.9985,
        hidden_dim: int = 48,
    ) -> None:
        self.controller_id = controller_id
        self.profile_name = profile_name
        self.encoder = encoder or E2ContinuousEncoder()
        self.scheduler = scheduler or HeuristicEDFScheduler(enable_edf=True)
        self.gamma = float(gamma)
        self.lr = float(lr)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.rng = random.Random(int(seed))
        self.np_rng = np.random.default_rng(int(seed))

        d = self.encoder.feature_dim
        self.w1 = self.np_rng.normal(0.0, math.sqrt(2.0 / d), size=(d, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = self.np_rng.normal(0.0, math.sqrt(2.0 / hidden_dim), size=(hidden_dim, NUM_ACTIONS))
        self.b2 = np.zeros(NUM_ACTIONS, dtype=np.float64)

        self._m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._adam_t = 0
        self._replay: List[Tuple[np.ndarray, int, float, np.ndarray, Tuple[int, ...], float, bool]] = []
        self._replay_cap = 20000

    def _params(self) -> Dict[str, np.ndarray]:
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    def q_values(self, feat: np.ndarray) -> np.ndarray:
        x = feat if feat.ndim == 2 else feat.reshape(1, -1)
        h = np.maximum(0.0, x @ self.w1 + self.b1)
        q = h @ self.w2 + self.b2
        return q[0] if feat.ndim == 1 else q

    def act(self, obs: Observation, training: bool = False) -> ControllerProposal:
        feat = self.encoder.encode(obs)
        q = self.q_values(feat)
        f_dec = self.scheduler.evaluate(obs)
        legal = obs_legal = f_dec.feasible_action_indices
        if not obs_legal:
            obs_legal = tuple(range(NUM_ACTIONS))

        raw_idx = int(np.argmax(q))
        if training and self.rng.random() < self.epsilon:
            chosen = self.rng.choice(obs_legal)
            src = "epsilon_explore"
        else:
            masked_scores = [q[a] if a in obs_legal else -math.inf for a in range(NUM_ACTIONS)]
            max_q = max(masked_scores)
            best = [a for a, v in enumerate(masked_scores) if v >= max_q - 1e-12]
            chosen = self.rng.choice(best) if training else best[0]
            src = "dqn_e2" if chosen == raw_idx else f"edf_override:{f_dec.reason}"

        return ControllerProposal(
            action_idx=int(chosen),
            raw_action_idx=int(raw_idx),
            policy_source=src,
            allow_gap_out=True,
            fairness_decision=f_dec if legal else None,
        )

    def observe_transition(
        self,
        obs: Observation,
        action_idx: int,
        reward_vec: np.ndarray,
        next_obs: Observation,
        elapsed_dt: float,
        done: bool,
        batch_size: int = 32,
    ) -> float:
        r_scalar = scalarize_cost_reward(reward_vec, profile_name=self.profile_name)
        f_next = self.scheduler.evaluate(next_obs).feasible_action_indices
        if not f_next:
            f_next = tuple(range(NUM_ACTIONS))
        item = (
            self.encoder.encode(obs),
            int(action_idx),
            float(r_scalar),
            self.encoder.encode(next_obs),
            f_next,
            float(elapsed_dt),
            bool(done),
        )
        if len(self._replay) >= self._replay_cap:
            self._replay.pop(0)
        self._replay.append(item)

        if len(self._replay) < batch_size:
            return 0.0

        idxs = self.rng.sample(range(len(self._replay)), batch_size)
        xb = np.stack([self._replay[i][0] for i in idxs], axis=0)
        ab = np.array([self._replay[i][1] for i in idxs], dtype=np.int64)
        rb = np.array([self._replay[i][2] for i in idxs], dtype=np.float64)
        xnb = np.stack([self._replay[i][3] for i in idxs], axis=0)
        fnb = [self._replay[i][4] for i in idxs]
        dtb = np.array([self._replay[i][5] for i in idxs], dtype=np.float64)
        db = np.array([self._replay[i][6] for i in idxs], dtype=np.float64)

        h = np.maximum(0.0, xb @ self.w1 + self.b1)
        q = h @ self.w2 + self.b2
        qn = self.q_values(xnb)

        targets = np.empty(batch_size, dtype=np.float64)
        for i in range(batch_size):
            if db[i] > 0.5:
                targets[i] = rb[i]
            else:
                g_eff = effective_smdp_discount(float(dtb[i]), gamma=self.gamma)
                next_max = max(float(qn[i, a]) for a in fnb[i])
                targets[i] = rb[i] + g_eff * next_max

        td = q[np.arange(batch_size), ab] - targets
        loss_td = float(np.mean(np.abs(td)))
        td_clipped = np.clip(td, -5.0, 5.0) / float(batch_size)

        dq = np.zeros_like(q)
        dq[np.arange(batch_size), ab] = td_clipped
        gw2 = h.T @ dq
        gb2 = np.sum(dq, axis=0)
        dh = (dq @ self.w2.T) * (h > 0.0)
        gw1 = xb.T @ dh
        gb1 = np.sum(dh, axis=0)

        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        grads = {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2}
        params = self._params()
        for name, grad in grads.items():
            self._m[name] = b1 * self._m[name] + (1.0 - b1) * grad
            self._v[name] = b2 * self._v[name] + (1.0 - b2) * (grad * grad)
            m_hat = self._m[name] / (1.0 - b1 ** self._adam_t)
            v_hat = self._v[name] / (1.0 - b2 ** self._adam_t)
            params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

        return loss_td

    def decay_epsilon(self) -> None:
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


_KEEP_REF = ACTION_SPACE
