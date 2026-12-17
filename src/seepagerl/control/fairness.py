"""Decoupled heuristic EDF service-priority scheduler with explicit intervention logging (`Phase D4`).

Sits strictly downstream of :class:`LegalPhaseShield` hardware legality and
never claims to provide an unconditional hard maximum-wait guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple
import numpy as np

import config as root_config
from rl_agent import NUM_ACTIONS, _compute_edf_mask_list, is_starvation_mask_active, min_green_for_clear_time
from seepagerl.config.schema import SignalTimingConfig
from seepagerl.control.shield import LegalPhaseShield
from seepagerl.environment.types import Observation


@dataclass(frozen=True)
class ServiceFairnessDecision:
    """Traceable heuristic scheduler output separating legality from fairness overrides."""

    feasible_mask: Tuple[float, ...]
    feasible_action_indices: Tuple[int, ...]
    edf_active: bool
    reason: str
    infeasible_relaxation: bool
    max_wait_sec: float
    w_target_exceeded: bool
    most_waiting_approach: str


class HeuristicEDFScheduler:
    """Explicitly heuristic EDF deadline scheduler with Case A/B/C tracking."""

    def __init__(
        self,
        timing: SignalTimingConfig = SignalTimingConfig(),
        shield: LegalPhaseShield | None = None,
        enable_edf: bool = True,
    ) -> None:
        self.timing = timing
        self.shield = shield or LegalPhaseShield(timing=timing)
        self.enable_edf = bool(enable_edf)

    def evaluate(self, obs: Observation) -> ServiceFairnessDecision:
        """Compute feasible action mask combining legal hardware mask + EDF wait heuristic."""
        legal_mask = self.shield.legal_mask(obs.signal_state)
        legal_indices = tuple(i for i, m in enumerate(legal_mask) if math.isfinite(m))
        waits = {a: float(obs.max_wait_sec_by_approach[a]) for a in root_config.APPROACH_ORDER}
        t_clear = {a: float(obs.clearance_sec_by_approach[a]) for a in root_config.APPROACH_ORDER}
        q_counts = {a: sum(obs.queue_counts_by_approach[a].values()) for a in root_config.APPROACH_ORDER}
        max_wait = max(waits.values()) if waits else 0.0
        w_target = float(self.timing.w_target_sec)
        w_exceeded = max_wait > w_target
        most_wait_app = max(
            root_config.APPROACH_ORDER,
            key=lambda a: (waits[a], q_counts[a]),
        )

        if not legal_indices or not self.enable_edf:
            return ServiceFairnessDecision(
                feasible_mask=legal_mask,
                feasible_action_indices=legal_indices,
                edf_active=False,
                reason="disabled_or_not_boundary",
                infeasible_relaxation=False,
                max_wait_sec=max_wait,
                w_target_exceeded=w_exceeded,
                most_waiting_approach=most_wait_app,
            )

        edf_list = _compute_edf_mask_list(
            wait_by_approach=waits,
            t_clear_by_approach=t_clear,
            q_count_by_approach=q_counts,
            w_max=w_target,
            enable_mask=True,
            current_phase=int(obs.signal_state.phase_idx),
            yellow_sec=float(self.timing.yellow_duration_sec),
            all_red_sec=float(self.timing.all_red_duration_sec),
            margin=float(self.timing.lookahead_margin_sec),
            green_mode_specs=self.timing.green_mode_specs,
            duration_options=tuple(spec[1] for spec in self.timing.green_mode_specs),  # type: ignore[arg-type]
        )

        combined = tuple(
            edf_list[i] if math.isfinite(legal_mask[i]) else -math.inf
            for i in range(NUM_ACTIONS)
        )
        feasible_idx = tuple(i for i, v in enumerate(combined) if math.isfinite(v))
        if not feasible_idx:
            # Fail safe onto legal indices only if shield-vs-heuristic intersection empties
            return ServiceFairnessDecision(
                feasible_mask=legal_mask,
                feasible_action_indices=legal_indices,
                edf_active=False,
                reason="shield_fallback_empty_intersection",
                infeasible_relaxation=True,
                max_wait_sec=max_wait,
                w_target_exceeded=w_exceeded,
                most_waiting_approach=most_wait_app,
            )

        occ = [a for a in root_config.APPROACH_ORDER if q_counts[a] > 0]
        if not occ:
            reason = "idle_intersection_hold"
            infeasible_relax = False
        elif max_wait >= w_target - float(self.timing.lookahead_margin_sec):
            reason = "case_a_deadline_critical"
            infeasible_relax = False
        else:
            # Detect whether Case B lookahead found any candidate directly
            intergreen = float(self.timing.yellow_duration_sec + self.timing.all_red_duration_sec)
            deadline = w_target - 2.0
            any_case_b = False
            min_g0 = int(self.timing.green_mode_specs[0][0])
            max_g_top = float(self.timing.green_mode_specs[-1][1])
            for a_idx, (app_str, phase_int, _) in root_config.ACTION_SPACE.items():
                if q_counts[app_str] <= 0:
                    continue
                sw = intergreen if phase_int != int(obs.signal_state.phase_idx) else 0.0
                min_g, max_g, gap_out, _ = self.timing.green_mode_specs[a_idx % len(self.timing.green_mode_specs)]
                exp_g = min(float(max_g), max(float(min_g), float(math.ceil(t_clear[app_str])))) if gap_out else float(max_g)
                rem = sorted((o for o in occ if o != app_str), key=lambda o: (waits[o], q_counts[o]), reverse=True)
                t_sim = sw + exp_g
                ok = True
                for opp in rem:
                    t_sim += intergreen
                    if waits[opp] + t_sim > deadline:
                        ok = False
                        break
                    t_sim += min(max_g_top, max(float(min_g0), float(math.ceil(t_clear[opp]))))
                if ok:
                    any_case_b = True
                    break
            if any_case_b:
                reason = "case_b_lookahead" if len(feasible_idx) < sum(3 for a in occ) else "none"
                infeasible_relax = False
            else:
                reason = "case_c_infeasible_relaxation"
                infeasible_relax = True

        edf_active = is_starvation_mask_active(np.asarray(combined, dtype=np.float64), q_counts)
        return ServiceFairnessDecision(
            feasible_mask=combined,
            feasible_action_indices=feasible_idx,
            edf_active=bool(edf_active),
            reason=reason,
            infeasible_relaxation=infeasible_relax,
            max_wait_sec=max_wait,
            w_target_exceeded=w_exceeded,
            most_waiting_approach=most_wait_app,
        )

    @staticmethod
    def recommend_fallback_action(obs: Observation, decision: ServiceFairnessDecision) -> int:
        """Select a deterministic legal action when an agent encounters an unseen state."""
        t_clear = obs.clearance_sec_by_approach
        app = decision.most_waiting_approach
        target_g = min_green_for_clear_time(t_clear.get(app, 0.0))
        legal = set(decision.feasible_action_indices)
        app_idx = root_config.APPROACH_ORDER.index(app)
        candidates = sorted(
            i for i in legal if root_config.ACTION_SPACE[i][0] == app
        )
        for c in candidates:
            if root_config.ACTION_SPACE[c][2] >= target_g:
                return c
        if candidates:
            return candidates[-1]
        if decision.feasible_action_indices:
            return decision.feasible_action_indices[0]
        return app_idx * len(root_config.GREEN_DURATION_OPTIONS)
