"""Deterministic, configuration-driven legal phase shield for SeepageRL.

The legal shield enforces signal hardware constraints, configured phase
conflict groups, minimum/maximum green bounds, and active intergreen
intervals. It intentionally has zero access to queue counts, wait times,
clearance estimates, or learned Q-values; EDF fairness pressure lives in a
separate heuristic scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Optional, Tuple, Union

import config as root_config
from seepagerl.config.schema import ApproachConflictConfig, SignalTimingConfig
from seepagerl.environment.types import RequestedAction, SignalState


@dataclass(frozen=True)
class ShieldDecision:
    """Audit record returned by :meth:`LegalPhaseShield.check_request`."""

    allowed: bool
    requested_action_idx: int
    executed_action_idx: int
    legal_action_indices: Tuple[int, ...]
    active_phase_group: Tuple[str, ...]
    requires_clearance: bool
    blocked_reason: str = ""


class LegalPhaseShield:
    """Checks action requests strictly against conflict groups and signal timing."""

    def __init__(
        self,
        timing: Optional[SignalTimingConfig] = None,
        conflicts: Optional[ApproachConflictConfig] = None,
        action_space: Optional[Mapping[int, Tuple[str, int, int]]] = None,
    ) -> None:
        self.timing = timing or SignalTimingConfig()
        self.conflicts = conflicts or ApproachConflictConfig()
        raw_actions = dict(root_config.ACTION_SPACE if action_space is None else action_space)
        if not raw_actions:
            raise ValueError("action_space must not be empty")

        self._mode_specs = tuple(self.timing.green_mode_specs)
        self._conflicts = {frozenset((a, b)) for a, b in self.conflicts.conflict_pairs}
        self._actions: Dict[int, Tuple[str, int, int]] = {}

        num_modes = len(self._mode_specs)
        for raw_idx, (approach, phase_idx, budget) in raw_actions.items():
            idx = int(raw_idx)
            p_idx = int(phase_idx)
            g_budget = int(budget)
            if not 0 <= p_idx < len(self.conflicts.phase_active_map):
                raise ValueError(f"Action {idx} references unknown phase {p_idx}")
            active_group = tuple(self.conflicts.phase_active_map[p_idx])
            if approach not in active_group:
                raise ValueError(
                    f"Action {idx} approach {approach!r} is not present in phase {p_idx} group {active_group!r}"
                )
            self._assert_conflict_free(active_group, context=f"phase {p_idx}")
            min_g, max_g, _, _ = self._mode_specs[idx % num_modes]
            if g_budget < min_g or g_budget > max_g:
                raise ValueError(
                    f"Action {idx} budget {g_budget}s violates mode bounds [{min_g}, {max_g}]"
                )
            self._actions[idx] = (str(approach), p_idx, g_budget)

    def _assert_conflict_free(self, active_group: Tuple[str, ...], context: str) -> None:
        for i in range(len(active_group)):
            for j in range(i + 1, len(active_group)):
                if frozenset((active_group[i], active_group[j])) in self._conflicts:
                    raise ValueError(
                        f"{context} co-activates conflicting approaches "
                        f"{active_group[i]!r} and {active_group[j]!r}"
                    )

    def active_approaches(self, signal_state: SignalState) -> Tuple[str, ...]:
        """Return active green approaches verified conflict-free; empty during clearance."""
        if signal_state.color != "GREEN":
            return ()
        if not 0 <= signal_state.phase_idx < len(self.conflicts.phase_active_map):
            raise ValueError(f"SignalState has out-of-range phase_idx {signal_state.phase_idx}")
        group = tuple(self.conflicts.phase_active_map[signal_state.phase_idx])
        self._assert_conflict_free(group, context=f"SignalState phase {signal_state.phase_idx}")
        return group

    def is_decision_boundary(self, signal_state: SignalState) -> Tuple[bool, str]:
        """Check whether the hardware signal state is open for a new macro action."""
        if signal_state.color != "GREEN":
            return False, f"clearance_active:{signal_state.color}"
        if signal_state.green_rem_sec > 0:
            return False, "green_interval_active"
        if signal_state.green_elapsed_sec < signal_state.green_min_sec:
            return False, "min_green_not_elapsed"
        return True, ""

    def legal_action_indices(self, signal_state: SignalState) -> Tuple[int, ...]:
        """Return sorted legal action indices at the current signal state."""
        at_boundary, _ = self.is_decision_boundary(signal_state)
        if not at_boundary:
            return ()
        return tuple(sorted(self._actions))

    def legal_mask(self, signal_state: SignalState) -> Tuple[float, ...]:
        """Return an additive mask in {0.0, -inf}^|A| encoding pure hardware legality."""
        legal = set(self.legal_action_indices(signal_state))
        ordered_keys = sorted(self._actions)
        return tuple(0.0 if a in legal else -math.inf for a in ordered_keys)

    def check_request(
        self,
        requested: Union[int, RequestedAction],
        signal_state: SignalState,
        green_budget_override: Optional[int] = None,
    ) -> ShieldDecision:
        """Fail-closed legality check for an incoming action request."""
        action_idx = int(requested.action_idx if isinstance(requested, RequestedAction) else requested)
        legal = self.legal_action_indices(signal_state)
        active_group = self.active_approaches(signal_state)

        if action_idx not in self._actions:
            return ShieldDecision(
                allowed=False,
                requested_action_idx=action_idx,
                executed_action_idx=-1,
                legal_action_indices=legal,
                active_phase_group=active_group,
                requires_clearance=False,
                blocked_reason=f"unknown_action:{action_idx}",
            )

        at_boundary, boundary_reason = self.is_decision_boundary(signal_state)
        if not at_boundary:
            return ShieldDecision(
                allowed=False,
                requested_action_idx=action_idx,
                executed_action_idx=-1,
                legal_action_indices=legal,
                active_phase_group=active_group,
                requires_clearance=False,
                blocked_reason=boundary_reason,
            )

        _, target_phase, default_budget = self._actions[action_idx]
        min_g, max_g, _, _ = self._mode_specs[action_idx % len(self._mode_specs)]
        budget = default_budget if green_budget_override is None else int(green_budget_override)
        if budget < min_g:
            return ShieldDecision(
                allowed=False,
                requested_action_idx=action_idx,
                executed_action_idx=-1,
                legal_action_indices=legal,
                active_phase_group=active_group,
                requires_clearance=False,
                blocked_reason=f"budget_below_min:{budget}<{min_g}",
            )
        if budget > max_g:
            return ShieldDecision(
                allowed=False,
                requested_action_idx=action_idx,
                executed_action_idx=-1,
                legal_action_indices=legal,
                active_phase_group=active_group,
                requires_clearance=False,
                blocked_reason=f"budget_above_max:{budget}>{max_g}",
            )

        switched = target_phase != signal_state.phase_idx
        needs_clearance = switched and (
            self.timing.yellow_duration_sec > 0 or self.timing.all_red_duration_sec > 0
        )
        return ShieldDecision(
            allowed=True,
            requested_action_idx=action_idx,
            executed_action_idx=action_idx,
            legal_action_indices=legal,
            active_phase_group=active_group,
            requires_clearance=needs_clearance,
            blocked_reason="",
        )
