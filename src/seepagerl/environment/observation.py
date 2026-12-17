"""Policy-visible observation builder separating detector outputs from simulator truth (Phase C1)."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Mapping, Optional, Tuple

from config import APPROACH_ORDER
from rl_state import SeepageParams, StateTuple, build_seepage_rl_state
from seepagerl.environment.metrics import QueuedVehicle
from seepagerl.environment.types import Observation, SignalState


class ObservationBuilder:
    """Assembles legacy RL telemetry and typed :class:`Observation` without leaking simulator truth."""

    def __init__(
        self,
        telemetry_params: SeepageParams,
        observation_rng: Optional[random.Random] = None,
    ) -> None:
        self.telemetry_params = telemetry_params
        self.observation_rng = observation_rng or random.Random(0)

    def build_state_and_telemetry(
        self,
        queues: Mapping[str, List[QueuedVehicle]],
        red_elapsed: Mapping[str, float],
        current_phase: int,
        active_platoon_in_motion: bool,
    ) -> Tuple[StateTuple, Dict[str, Any]]:
        """Build state tuple and detector telemetry using only queue counts, waits, and red timers."""
        return build_seepage_rl_state(
            queues=queues,
            red_elapsed=red_elapsed,
            current_phase=current_phase,
            params=self.telemetry_params,
            active_platoon_in_motion=active_platoon_in_motion,
        )

    def build_observation(
        self,
        sim_time_sec: float,
        signal_state: SignalState,
        state: StateTuple,
        telemetry: Dict[str, Any],
    ) -> Observation:
        """Build an immutable truth-hiding boundary :class:`Observation`."""
        counts = {app: dict(c) for app, c in telemetry["approach_counts"].items()}
        pcu = {
            app: round(sum(cnt.get(k, 0) * self.telemetry_params.pcu_weights[k] for k in self.telemetry_params.pcu_weights), 4)
            for app, cnt in counts.items()
        }
        return Observation(
            sim_time_sec=float(sim_time_sec),
            signal_state=signal_state,
            global_state_tuple=state,
            queue_counts_by_approach=counts,
            estimated_pcu_by_approach=pcu,
            max_wait_sec_by_approach={app: float(telemetry["wait_by_approach"][app]) for app in APPROACH_ORDER},
            clearance_sec_by_approach={app: float(telemetry["t_clear_by_approach"][app]) for app in APPROACH_ORDER},
            leg_states=dict(telemetry.get("leg_states", {})),
            pair_states=dict(telemetry.get("pair_states", {})),
            observation_confidence=1.0,
        )
