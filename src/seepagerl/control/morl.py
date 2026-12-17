"""Comparable MORL, Preference-Specialist, and E0/E1 Tabular SMDP Controllers (`Phase D3`).

Implements clean unbiased SMDP updates grounded in ``objectives.py`` with strict
visited-action gating so non-positive cost-based Q-values (r <= 0.0) are never
corrupted by zero-initialized unvisited state-action entries during Bellman
bootstrapping or evaluation. Also provides schema-verified V6 edge export.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config import ACTION_SPACE, APPROACH_ORDER
from rl_agent import NUM_ACTIONS, NUM_MODES
from rl_state import SeepageParams
from seepagerl.control.baselines import ControllerProposal, LongestQueueProxyPolicy
from seepagerl.control.fairness import HeuristicEDFScheduler, ServiceFairnessDecision
from seepagerl.control.features import E0CountPCUEncoder, E1PairwiseFRAPEncoder
from seepagerl.control.objectives import (
    V6_CANONICAL_PROFILES,
    effective_smdp_discount,
    get_profile_weights,
    resolve_profile_name,
)
from seepagerl.environment.types import Observation


class TabularE0SMDPController:
    """E0 simple count/PCU tabular vector Q-learner (ablation baseline against E1 seepage/FRAP)."""

    def __init__(
        self,
        controller_id: str = "TABULAR_E0",
        profile_name: str = "balanced",
        encoder: Optional[E0CountPCUEncoder] = None,
        scheduler: Optional[HeuristicEDFScheduler] = None,
        use_edf: bool = True,
        alpha: float = 0.25,
        alpha_min: float = 0.02,
        gamma: float = 0.90,
        epsilon: float = 0.50,
        epsilon_min: float = 0.04,
        epsilon_decay: float = 0.9985,
        seed: int = 10042,
    ) -> None:
        self.controller_id = controller_id
        resolved, _ = resolve_profile_name(profile_name)
        self.profile_name = resolved
        self.weights = get_profile_weights(resolved)
        self.encoder = encoder or E0CountPCUEncoder()
        self.use_edf = bool(use_edf)
        self.scheduler = scheduler if scheduler is not None else HeuristicEDFScheduler(enable_edf=self.use_edf)
        self.alpha = float(alpha)
        self.alpha_min = float(alpha_min)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.rng = random.Random(int(seed))
        self.q_table: Dict[Tuple[int, ...], np.ndarray] = {}
        self.visits: Dict[Tuple[int, ...], np.ndarray] = {}
        self.running_v_anchor = np.zeros(3, dtype=np.float64)

    def _ensure_state(self, key: Tuple[int, ...]) -> None:
        if key not in self.q_table:
            self.q_table[key] = np.zeros((NUM_ACTIONS, 3), dtype=np.float64)
            self.visits[key] = np.zeros(NUM_ACTIONS, dtype=np.int64)

    def set_weights(self, weights: np.ndarray) -> None:
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / float(np.sum(w))

    def act(self, obs: Observation, training: bool = False) -> ControllerProposal:
        key = self.encoder.encode(obs).as_key()
        self._ensure_state(key)
        f_dec = self.scheduler.evaluate(obs)
        feasible = f_dec.feasible_action_indices if f_dec.feasible_action_indices else tuple(range(NUM_ACTIONS))
        scores = self.q_table[key] @ self.weights
        visited_feasible = [a for a in feasible if int(self.visits[key][a]) > 0]

        if training and self.rng.random() < self.epsilon:
            chosen = self.rng.choice(feasible)
            raw_idx = chosen
            src = "e0_explore"
        elif not training and not visited_feasible:
            chosen = self.scheduler.recommend_fallback_action(obs, f_dec)
            raw_idx = chosen
            src = "e0_unseen_fallback"
        else:
            eval_pool = visited_feasible if (not training and visited_feasible) else feasible
            vals = [float(scores[a]) if a in eval_pool else -math.inf for a in range(NUM_ACTIONS)]
            mx = max(vals)
            best = [a for a, v in enumerate(vals) if v >= mx - 1e-12]
            chosen = self.rng.choice(best) if training else best[0]
            all_visited = [a for a in range(NUM_ACTIONS) if int(self.visits[key][a]) > 0]
            raw_idx = max(all_visited, key=lambda a: float(scores[a])) if (not training and all_visited) else int(np.argmax(scores))
            src = "e0_learned" if chosen == raw_idx else f"edf_override:{f_dec.reason}"

        return ControllerProposal(
            action_idx=int(chosen),
            raw_action_idx=int(raw_idx),
            policy_source=src,
            allow_gap_out=True,
            fairness_decision=f_dec,
        )

    def update(
        self,
        obs: Observation,
        action_idx: int,
        reward_vec: np.ndarray,
        next_obs: Observation,
        elapsed_dt: float,
        done: bool,
    ) -> float:
        key = self.encoder.encode(obs).as_key()
        next_key = self.encoder.encode(next_obs).as_key()
        self._ensure_state(key)
        self._ensure_state(next_key)

        if done:
            target = np.asarray(reward_vec, dtype=np.float64)
        else:
            f_next = self.scheduler.evaluate(next_obs).feasible_action_indices
            if not f_next:
                f_next = tuple(range(NUM_ACTIONS))
            visited_next = [a for a in f_next if int(self.visits[next_key][a]) > 0]
            g_eff = effective_smdp_discount(elapsed_dt, gamma=self.gamma)
            if visited_next:
                next_scores = self.q_table[next_key] @ self.weights
                best_a = max(visited_next, key=lambda a: float(next_scores[a]))
                next_v = self.q_table[next_key][best_a]
            else:
                next_v = self.running_v_anchor
            target = np.asarray(reward_vec, dtype=np.float64) + g_eff * next_v

        self.running_v_anchor = 0.995 * self.running_v_anchor + 0.005 * target
        td = target - self.q_table[key][action_idx]
        self.visits[key][action_idx] += 1
        n_v = int(self.visits[key][action_idx])
        alpha_eff = max(self.alpha_min, self.alpha / math.sqrt(float(n_v)))
        self.q_table[key][action_idx] += alpha_eff * td
        return float(np.linalg.norm(td))

    def decay_epsilon(self) -> None:
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class PairwiseFRAPSMDPController:
    """Factorized Pairwise-FRAP SMDP Q-learner operating strictly on :class:`Observation` + unbiased costs.

    Supports both single-profile specialists (1 policy key) and coverage-set
    multi-profile GPI across ``V6_CANONICAL_PROFILES`` or dense preference grids.
    Uses visited-action eligibility gating so negative cost Q-values are never
    dominated by unvisited zero entries during Bellman updates or greedy eval.
    """

    def __init__(
        self,
        controller_id: str = "PAIRWISE_FRAP_MORL",
        profiles: Tuple[str, ...] = tuple(V6_CANONICAL_PROFILES.keys()),
        active_profile: str = "balanced",
        params: SeepageParams = SeepageParams(),
        scheduler: Optional[HeuristicEDFScheduler] = None,
        use_edf: bool = True,
        alpha: float = 0.30,
        alpha_min: float = 0.015,
        gamma: float = 0.90,
        epsilon: float = 0.50,
        epsilon_min: float = 0.04,
        epsilon_decay: float = 0.9985,
        seed: int = 10042,
    ) -> None:
        self.controller_id = controller_id
        self.profiles = tuple(resolve_profile_name(p)[0] for p in profiles)
        self.active_profile, _ = resolve_profile_name(active_profile)
        self.active_weights = get_profile_weights(self.active_profile)
        self.params = params
        self.encoder = E1PairwiseFRAPEncoder(params=params)
        self.use_edf = bool(use_edf)
        self.scheduler = scheduler if scheduler is not None else HeuristicEDFScheduler(enable_edf=self.use_edf)
        self.alpha = float(alpha)
        self.alpha_min = float(alpha_min)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.rng = random.Random(int(seed))

        self.q_bank: Dict[str, Dict[Tuple[int, ...], np.ndarray]] = {p: {} for p in self.profiles}
        self.pair_bank: Dict[str, Dict[Tuple[int, ...], np.ndarray]] = {p: {} for p in self.profiles}
        self.visit_counts: Dict[str, Dict[Tuple[int, ...], np.ndarray]] = {p: {} for p in self.profiles}
        self.running_v_anchor: Dict[str, np.ndarray] = {p: np.zeros(3, dtype=np.float64) for p in self.profiles}

    def set_active_profile(self, profile_name: str, custom_weights: Optional[np.ndarray] = None) -> None:
        if custom_weights is not None:
            w = np.asarray(custom_weights, dtype=np.float64)
            if w.shape != (3,) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
                raise ValueError("custom_weights must be a valid Simplex^3 vector")
            self.active_weights = w / float(np.sum(w))
            self.active_profile = "custom"
            return
        resolved, _ = resolve_profile_name(profile_name)
        self.active_profile = resolved
        self.active_weights = get_profile_weights(resolved)

    def _ensure_keys(self, prof: str, ls: Tuple[int, ...], p_tuple: Tuple[Tuple[int, ...], ...]) -> None:
        if ls not in self.q_bank[prof]:
            self.q_bank[prof][ls] = np.tile(self.running_v_anchor[prof], (NUM_MODES, 1))
            self.visit_counts[prof][ls] = np.zeros(NUM_MODES, dtype=np.int64)
        for ps in p_tuple:
            if ps not in self.pair_bank[prof]:
                self.pair_bank[prof][ps] = np.zeros((NUM_MODES, 3), dtype=np.float64)

    def _is_action_visited(self, prof: str, legs: Dict[str, Tuple[int, ...]], a_idx: int) -> bool:
        app = ACTION_SPACE[a_idx][0]
        mode = a_idx % NUM_MODES
        vc = self.visit_counts[prof].get(legs[app])
        return vc is not None and int(vc[mode]) > 0

    def _assemble_q(
        self,
        prof: str,
        legs: Dict[str, Tuple[int, ...]],
        pairs: Dict[str, Tuple[Tuple[int, ...], ...]],
    ) -> np.ndarray:
        q_mat = np.zeros((NUM_ACTIONS, 3), dtype=np.float64)
        qb = self.q_bank[prof]
        pb = self.pair_bank[prof]
        default_self = np.tile(self.running_v_anchor[prof], (NUM_MODES, 1))
        z = np.zeros((NUM_MODES, 3), dtype=np.float64)
        for d_idx, app in enumerate(APPROACH_ORDER):
            ls = legs[app]
            q_self = qb.get(ls, default_self)
            q_pair_sum = np.zeros((NUM_MODES, 3), dtype=np.float64)
            for ps in pairs[app]:
                q_pair_sum += pb.get(ps, z)
            s = d_idx * NUM_MODES
            q_mat[s:s + NUM_MODES] = q_self + (q_pair_sum / 3.0)
        return q_mat

    def compute_gpi_scores(
        self,
        obs: Observation,
        require_visited: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """Compute empirical GPI envelope ``max_m w^T Q^{pi_m}(s, a)`` and cross-profile spread."""
        enc = self.encoder.encode(obs)
        gpi_scores = np.full(NUM_ACTIONS, -math.inf, dtype=np.float64)
        per_prof_best: List[np.ndarray] = []

        for p in self.profiles:
            q_m = self._assemble_q(p, enc.leg_states, enc.pair_states)
            s_m = q_m @ self.active_weights
            if require_visited:
                for a_idx in range(NUM_ACTIONS):
                    if not self._is_action_visited(p, enc.leg_states, a_idx):
                        s_m[a_idx] = -math.inf
            gpi_scores = np.maximum(gpi_scores, s_m)
            finite_sm = np.where(np.isfinite(s_m), s_m, 0.0)
            per_prof_best.append(finite_sm)

        spread = float(np.std(np.stack(per_prof_best, axis=0), axis=0).mean()) if len(per_prof_best) > 1 else 0.0
        return gpi_scores, spread

    def _has_visited(self, obs: Observation) -> bool:
        enc = self.encoder.encode(obs)
        return any(
            self._is_action_visited(p, enc.leg_states, a_idx)
            for p in self.profiles
            for a_idx in range(NUM_ACTIONS)
        )

    def act(self, obs: Observation, training: bool = False) -> ControllerProposal:
        f_dec: ServiceFairnessDecision = self.scheduler.evaluate(obs)
        feasible = f_dec.feasible_action_indices if f_dec.feasible_action_indices else tuple(range(NUM_ACTIONS))
        enc = self.encoder.encode(obs)

        if training:
            prof = self.active_profile if self.active_profile in self.q_bank else self.profiles[0]
            q_act = self._assemble_q(prof, enc.leg_states, enc.pair_states)
            scores = q_act @ self.active_weights
            raw_idx = int(np.argmax(scores))
            if self.rng.random() < self.epsilon:
                chosen = self.rng.choice(feasible)
                src = "frap_explore"
            else:
                vals = [float(scores[a]) if a in feasible else -math.inf for a in range(NUM_ACTIONS)]
                mx = max(vals)
                best = [a for a, v in enumerate(vals) if v >= mx - 1e-12]
                chosen = self.rng.choice(best)
                src = "frap_gpi" if chosen == raw_idx else f"edf_override:{f_dec.reason}"
        else:
            scores, _ = self.compute_gpi_scores(obs, require_visited=True)
            visited_feasible = [a for a in feasible if math.isfinite(scores[a])]
            if not visited_feasible:
                chosen = self.scheduler.recommend_fallback_action(obs, f_dec)
                raw_idx = chosen
                src = "frap_unseen_fallback"
            else:
                vals = [float(scores[a]) if a in visited_feasible else -math.inf for a in range(NUM_ACTIONS)]
                mx = max(vals)
                best = [a for a, v in enumerate(vals) if v >= mx - 1e-12]
                chosen = best[0]
                finite_all = [a for a in range(NUM_ACTIONS) if math.isfinite(scores[a])]
                raw_idx = max(finite_all, key=lambda a: float(scores[a])) if finite_all else chosen
                src = "frap_gpi" if chosen == raw_idx else f"edf_override:{f_dec.reason}"

        return ControllerProposal(
            action_idx=int(chosen),
            raw_action_idx=int(raw_idx),
            policy_source=src,
            allow_gap_out=True,
            fairness_decision=f_dec,
        )

    def update(
        self,
        obs: Observation,
        action_idx: int,
        reward_vec: np.ndarray,
        next_obs: Observation,
        elapsed_dt: float,
        done: bool,
    ) -> float:
        prof = self.active_profile if self.active_profile in self.q_bank else self.profiles[0]
        enc = self.encoder.encode(obs)
        next_enc = self.encoder.encode(next_obs)

        app = ACTION_SPACE[action_idx][0]
        mode_idx = action_idx % NUM_MODES
        ls = enc.leg_states[app]
        p_tup = enc.pair_states[app]
        self._ensure_keys(prof, ls, p_tup)

        if done:
            target = np.asarray(reward_vec, dtype=np.float64)
        else:
            f_next = self.scheduler.evaluate(next_obs).feasible_action_indices
            if not f_next:
                f_next = tuple(range(NUM_ACTIONS))
            visited_next = [a for a in f_next if self._is_action_visited(prof, next_enc.leg_states, a)]
            g_eff = effective_smdp_discount(elapsed_dt, gamma=self.gamma)
            if visited_next:
                q_next_mat = self._assemble_q(prof, next_enc.leg_states, next_enc.pair_states)
                w_p = get_profile_weights(prof)
                scores_next = q_next_mat @ w_p
                best_a = max(visited_next, key=lambda a: float(scores_next[a]))
                next_v = q_next_mat[best_a]
            else:
                next_v = self.running_v_anchor[prof]
            target = np.asarray(reward_vec, dtype=np.float64) + g_eff * next_v

        self.running_v_anchor[prof] = 0.995 * self.running_v_anchor[prof] + 0.005 * target

        q_pred = self.q_bank[prof][ls][mode_idx] + (
            self.pair_bank[prof][p_tup[0]][mode_idx]
            + self.pair_bank[prof][p_tup[1]][mode_idx]
            + self.pair_bank[prof][p_tup[2]][mode_idx]
        ) / 3.0
        td = target - q_pred

        self.visit_counts[prof][ls][mode_idx] += 1
        n_v = int(self.visit_counts[prof][ls][mode_idx])
        alpha_eff = max(self.alpha_min, self.alpha / math.sqrt(float(n_v)))

        # Normalized LMS split across self and pairwise heads (||[1, 1/3, 1/3, 1/3]||^2 = 4/3 -> 0.75, 0.25)
        self.q_bank[prof][ls][mode_idx] += 0.75 * alpha_eff * td
        for ps in p_tup:
            self.pair_bank[prof][ps][mode_idx] += 0.25 * alpha_eff * td

        return float(np.linalg.norm(td))

    def decay_epsilon(self) -> None:
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def export_edge_policy_v6(self, filepath: str) -> str:
        """Export pure-JSON versioned edge artifact (Schema 6.0.0, E1.5.0, shield 1.0)."""
        self_tables = {
            p: {",".join(map(str, k)): np.round(v, 5).tolist() for k, v in bank.items()}
            for p, bank in self.q_bank.items()
        }
        pair_tables = {
            p: {",".join(map(str, k)): np.round(v, 5).tolist() for k, v in bank.items()}
            for p, bank in self.pair_bank.items()
        }
        visited_self = {
            p: {",".join(map(str, k)): v.tolist() for k, v in vc.items()}
            for p, vc in self.visit_counts.items()
        }
        payload_core = {
            "schema_version": "6.0.0",
            "architecture": "Seepage-Pairwise-FRAP-v6",
            "encoder_schema": self.encoder.schema_version,
            "shield_version": "LegalPhaseShield-1.0",
            "action_space": {str(k): list(v) for k, v in ACTION_SPACE.items()},
            "profiles": {p: list(V6_CANONICAL_PROFILES[p]) for p in self.profiles},
            "self_tables": self_tables,
            "pair_tables": pair_tables,
            "visited_self": visited_self,
        }
        canonical_bytes = json.dumps(payload_core, sort_keys=True).encode("utf-8")
        payload_core["artifact_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload_core, sort_keys=True), encoding="utf-8")
        return str(out)


class V6EdgePolicyController:
    """Version-checked zero-training edge controller failing closed to `QUEUE_PRESSURE_PROXY` on corruption."""

    def __init__(
        self,
        filepath: str,
        active_profile: str = "balanced",
        params: SeepageParams = SeepageParams(),
        scheduler: Optional[HeuristicEDFScheduler] = None,
    ) -> None:
        self.controller_id = "EDGE_V6"
        self.encoder = E1PairwiseFRAPEncoder(params=params)
        self.scheduler = scheduler or HeuristicEDFScheduler(enable_edf=True)
        self._fallback = LongestQueueProxyPolicy(controller_id="EDGE_V6_FAIL_CLOSED", scheduler=self.scheduler)
        self.failed_closed = False
        self.fail_reason = ""
        self.self_tables: Dict[str, Dict[Tuple[int, ...], List[List[float]]]] = {}
        self.pair_tables: Dict[str, Dict[Tuple[int, ...], List[List[float]]]] = {}
        self.visited_self: Dict[str, Dict[Tuple[int, ...], List[int]]] = {}
        self.profiles: Tuple[str, ...] = ()

        resolved, _ = resolve_profile_name(active_profile)
        self.active_profile = resolved
        self.active_weights = [float(x) for x in V6_CANONICAL_PROFILES[resolved]]

        try:
            raw: Dict[str, Any] = json.loads(Path(filepath).read_text(encoding="utf-8"))
            if raw.get("schema_version") != "6.0.0":
                raise ValueError(f"Unsupported schema_version: {raw.get('schema_version')!r}")
            if raw.get("encoder_schema") != self.encoder.schema_version:
                raise ValueError(f"Encoder mismatch: {raw.get('encoder_schema')!r}")
            recorded_hash = str(raw.get("artifact_sha256", ""))
            core = {k: v for k, v in raw.items() if k != "artifact_sha256"}
            actual_hash = hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
            if not recorded_hash or recorded_hash != actual_hash:
                raise ValueError("Edge artifact SHA256 integrity verification failed")

            self.profiles = tuple(raw["profiles"].keys())
            self.self_tables = {
                p: {tuple(int(x) for x in k.split(",")): v for k, v in tbl.items()}
                for p, tbl in raw["self_tables"].items()
            }
            self.pair_tables = {
                p: {tuple(int(x) for x in k.split(",")): v for k, v in tbl.items()}
                for p, tbl in raw["pair_tables"].items()
            }
            self.visited_self = {
                p: {tuple(int(x) for x in k.split(",")): v for k, v in tbl.items()}
                for p, tbl in raw.get("visited_self", {}).items()
            }
        except Exception as exc:
            self.failed_closed = True
            self.fail_reason = str(exc)

    def set_active_profile(self, profile_name: str) -> None:
        resolved, _ = resolve_profile_name(profile_name)
        self.active_profile = resolved
        self.active_weights = [float(x) for x in V6_CANONICAL_PROFILES[resolved]]

    def act(self, obs: Observation, training: bool = False) -> ControllerProposal:
        del training
        if self.failed_closed or not self.profiles:
            prop = self._fallback.act(obs, training=False)
            return ControllerProposal(
                action_idx=prop.action_idx,
                raw_action_idx=prop.raw_action_idx,
                policy_source=f"edge_fail_closed:{self.fail_reason}",
                allow_gap_out=prop.allow_gap_out,
                green_override=prop.green_override,
                fairness_decision=prop.fairness_decision,
            )

        f_dec = self.scheduler.evaluate(obs)
        feasible = f_dec.feasible_action_indices if f_dec.feasible_action_indices else tuple(range(NUM_ACTIONS))
        enc = self.encoder.encode(obs)

        scores = [-math.inf] * NUM_ACTIONS
        z = [[0.0, 0.0, 0.0] for _ in range(NUM_MODES)]
        for p in self.profiles:
            sb = self.self_tables[p]
            pb = self.pair_tables[p]
            vb = self.visited_self.get(p, {})
            for d_idx, app in enumerate(APPROACH_ORDER):
                ls = enc.leg_states[app]
                if ls not in sb:
                    continue
                q_s = sb[ls]
                v_modes = vb.get(ls, [1] * NUM_MODES)
                ps_tup = enc.pair_states[app]
                p0, p1, p2 = pb.get(ps_tup[0], z), pb.get(ps_tup[1], z), pb.get(ps_tup[2], z)
                for m in range(NUM_MODES):
                    if int(v_modes[m]) <= 0:
                        continue
                    a_idx = d_idx * NUM_MODES + m
                    val = sum(
                        self.active_weights[h] * (q_s[m][h] + (p0[m][h] + p1[m][h] + p2[m][h]) / 3.0)
                        for h in range(3)
                    )
                    if val > scores[a_idx]:
                        scores[a_idx] = val

        visited_feasible = [a for a in feasible if math.isfinite(scores[a])]
        if not visited_feasible:
            chosen = self.scheduler.recommend_fallback_action(obs, f_dec)
            return ControllerProposal(
                action_idx=chosen,
                raw_action_idx=chosen,
                policy_source="edge_unseen_fallback",
                allow_gap_out=True,
                fairness_decision=f_dec,
            )

        finite_all = [a for a in range(NUM_ACTIONS) if math.isfinite(scores[a])]
        raw_idx = max(finite_all, key=lambda a: scores[a])
        mx = max(scores[a] for a in visited_feasible)
        best = [a for a in visited_feasible if scores[a] >= mx - 1e-12]
        chosen = best[0]
        return ControllerProposal(
            action_idx=int(chosen),
            raw_action_idx=int(raw_idx),
            policy_source="edge_v6" if chosen == raw_idx else f"edf_override:{f_dec.reason}",
            allow_gap_out=True,
            fairness_decision=f_dec,
        )
