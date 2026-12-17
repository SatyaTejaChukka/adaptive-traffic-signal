"""Discrete, controller-independent signal phase automaton for the v1 geometry.

This module owns signal timing transitions only. It does not model vehicle
conflicts beyond the configured phase groups, pedestrian clearance, detectors,
or the EDF wait heuristic. One call to :meth:`tick` advances exactly one
simulation second.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional, Tuple, Union

import config as root_config
from seepagerl.config.schema import ApproachConflictConfig, SignalTimingConfig
from seepagerl.environment.types import RequestedAction, SignalState


class SignalAutomaton:
    """Enforce legal green/yellow/all-red timing for configured protected phases.

    The automaton starts at a decision boundary with approach 0 green and no
    active green budget. A controller can request one of the configured macro
    actions at a green decision boundary. Phase changes execute yellow then
    all-red before the target green starts; same-phase actions continue green
    without intergreen. The automaton never selects a traffic policy action.
    """

    def __init__(
        self,
        timing: Optional[SignalTimingConfig] = None,
        conflicts: Optional[ApproachConflictConfig] = None,
    ) -> None:
        self.timing = timing or SignalTimingConfig()
        self.conflicts = conflicts or ApproachConflictConfig()
        if len(self.conflicts.phase_active_map) != len(self.conflicts.approaches):
            raise ValueError("The current four-action controller requires one configured phase per approach")

        self._actions: Dict[int, Tuple[str, int, int]] = dict(root_config.ACTION_SPACE)
        self._mode_specs = tuple(self.timing.green_mode_specs)
        if not self._mode_specs:
            raise ValueError("At least one green timing mode is required")
        for action_idx, (approach, phase_idx, action_green_budget) in self._actions.items():
            if not 0 <= phase_idx < len(self.conflicts.phase_active_map):
                raise ValueError(f"Action {action_idx} refers to unknown phase {phase_idx}")
            if self.conflicts.phase_active_map[phase_idx] != (approach,):
                raise ValueError(
                    f"Action {action_idx} approach {approach!r} does not match its configured phase group"
                )
            mode_idx = action_idx % len(self._mode_specs)
            min_green, mode_max_green, _, _ = self._mode_specs[mode_idx]
            if action_green_budget != mode_max_green:
                raise ValueError(
                    f"Action {action_idx} green budget {action_green_budget}s disagrees "
                    f"with configured mode maximum {mode_max_green}s"
                )
            if action_green_budget < min_green:
                raise ValueError(f"Action {action_idx} green budget is below its configured minimum")

        first = self.conflicts.approaches[0]
        self._state = SignalState(
            current_approach=first,
            phase_idx=0,
            color="GREEN",
            yellow_rem_sec=0,
            all_red_rem_sec=0,
            green_rem_sec=0,
            green_elapsed_sec=0,
            max_green_sec=max(root_config.GREEN_DURATION_OPTIONS),
            green_min_sec=0,
        )
        self._pending_target: Optional[Tuple[int, str]] = None
        self._pending_green_budget = 0
        self._pending_min_green = 0

    @property
    def state(self) -> SignalState:
        """Return the immutable signal state at the current one-second boundary."""
        return self._state

    @property
    def active_approaches(self) -> Tuple[str, ...]:
        """Approaches with green right-of-way; empty during yellow/all-red."""
        if self._state.color != "GREEN":
            return ()
        return tuple(self.conflicts.phase_active_map[self._state.phase_idx])

    def legal_action_indices(self) -> Tuple[int, ...]:
        """Return phase/timing actions legal at this decision boundary.

        Demand-based empty-approach pruning and EDF fairness are deliberately
        excluded; those are policy/scheduler concerns, not signal legality.
        """
        s = self._state
        if s.color != "GREEN" or s.green_rem_sec > 0:
            return ()
        if s.green_elapsed_sec < s.green_min_sec:
            return ()
        return tuple(sorted(self._actions))

    def request(
        self,
        action: Union[int, RequestedAction],
        green_budget_override: Optional[int] = None,
        allow_gap_out: bool = True,
    ) -> SignalState:
        """Request a configured action and enter clearance or green execution.

        Raises ``ValueError`` without changing the state when a request arrives
        during an active interval, names an unknown action, or violates the
        phase/timing contract.
        """
        action_idx = int(action.action_idx if isinstance(action, RequestedAction) else action)
        if action_idx not in self._actions:
            raise ValueError(f"Unknown signal action index: {action_idx}")
        if action_idx not in self.legal_action_indices():
            raise ValueError(
                f"Action {action_idx} is not legal at this signal boundary "
                f"(color={self._state.color}, green_remaining={self._state.green_rem_sec})"
            )

        approach, phase_idx, action_green_budget = self._actions[action_idx]
        mode_idx = action_idx % len(self._mode_specs)
        min_green, max_green, mode_gap_out, _ = self._mode_specs[mode_idx]
        green_budget = action_green_budget if green_budget_override is None else int(green_budget_override)
        if green_budget > max_green:
            raise ValueError(
                f"Action {action_idx} green budget {green_budget}s exceeds configured mode maximum {max_green}s"
            )
        if green_budget < min_green:
            raise ValueError(f"Action {action_idx} green budget is below its configured minimum")
        effective_min_green = min(min_green, green_budget) if (allow_gap_out and mode_gap_out) else green_budget

        switched = phase_idx != self._state.phase_idx
        if switched:
            self._pending_target = (phase_idx, approach)
            self._pending_green_budget = green_budget
            self._pending_min_green = effective_min_green
            if self.timing.yellow_duration_sec > 0:
                self._state = replace(
                    self._state,
                    color="YELLOW",
                    yellow_rem_sec=self.timing.yellow_duration_sec,
                    all_red_rem_sec=0,
                    green_rem_sec=0,
                )
            elif self.timing.all_red_duration_sec > 0:
                self._state = replace(
                    self._state,
                    color="ALL_RED",
                    yellow_rem_sec=0,
                    all_red_rem_sec=self.timing.all_red_duration_sec,
                    green_rem_sec=0,
                )
            else:
                self._activate_pending_green()
        else:
            self._state = replace(
                self._state,
                current_approach=approach,
                color="GREEN",
                yellow_rem_sec=0,
                all_red_rem_sec=0,
                green_rem_sec=green_budget,
                green_elapsed_sec=0,
                max_green_sec=green_budget,
                green_min_sec=effective_min_green,
            )
        return self._state

    def tick(self) -> SignalState:
        """Advance exactly one second and return the new signal state."""
        s = self._state
        if s.color == "YELLOW":
            remaining = max(0, s.yellow_rem_sec - 1)
            if remaining > 0:
                self._state = replace(s, yellow_rem_sec=remaining)
            elif self.timing.all_red_duration_sec > 0:
                self._state = replace(
                    s,
                    color="ALL_RED",
                    yellow_rem_sec=0,
                    all_red_rem_sec=self.timing.all_red_duration_sec,
                )
            else:
                self._activate_pending_green()
        elif s.color == "ALL_RED":
            remaining = max(0, s.all_red_rem_sec - 1)
            if remaining > 0:
                self._state = replace(s, all_red_rem_sec=remaining)
            else:
                self._activate_pending_green()
        elif s.green_rem_sec > 0:
            self._state = replace(
                s,
                green_rem_sec=s.green_rem_sec - 1,
                green_elapsed_sec=s.green_elapsed_sec + 1,
            )
        return self._state

    def gap_out(self) -> bool:
        """End the active green early after minimum green; return whether it ended."""
        s = self._state
        if s.color != "GREEN" or s.green_rem_sec <= 0 or s.green_elapsed_sec < s.green_min_sec:
            return False
        self._state = replace(s, green_rem_sec=0)
        return True

    def _activate_pending_green(self) -> None:
        if self._pending_target is None:
            raise RuntimeError("Signal clearance ended without a pending target phase")
        phase_idx, approach = self._pending_target
        budget = self._pending_green_budget
        min_green = self._pending_min_green
        self._state = SignalState(
            current_approach=approach,
            phase_idx=phase_idx,
            color="GREEN",
            yellow_rem_sec=0,
            all_red_rem_sec=0,
            green_rem_sec=budget,
            green_elapsed_sec=0,
            max_green_sec=budget,
            green_min_sec=min_green,
        )
        self._pending_target = None
        self._pending_green_budget = 0
        self._pending_min_green = 0
