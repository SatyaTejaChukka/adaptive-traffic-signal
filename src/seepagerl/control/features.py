"""Observation-only feature encoders E0, E1, E2 for SeepageRL ablations (`Phase D1`).

Every encoder reads strictly from :class:`seepagerl.environment.types.Observation`
so hidden simulator state (`arrival_schedule`, `jitter_schedule`, individual
vehicle ages, and fractional discharge credits) cannot leak to policies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Protocol, Tuple

import numpy as np

from config import APPROACH_ORDER, GREEN_MODE_SPECS, STARVATION_WAIT_THRESHOLD
from rl_state import (
    LegStateTuple,
    PairStateTuple,
    SeepageParams,
    StateTuple,
    encode_all_leg_states,
    encode_pair_states_for_leg,
)
from seepagerl.environment.types import Observation
from seepagerl.model.seepage import SeepageClearancePredictor


class ObservationEncoder(Protocol):
    """Protocol implemented by E0, E1, and E2 state/feature encoders."""

    schema_version: str

    def encode(self, obs: Observation) -> object:
        ...


@dataclass(frozen=True)
class SimpleCountPCUState:
    """E0 transparent non-seepage per-approach summary derived purely from ``Observation``."""

    schema_version: str
    current_phase: int
    green_elapsed_sec: int
    counts_by_approach: Tuple[int, int, int, int]
    pcu_bins_by_approach: Tuple[int, int, int, int]
    wait_bins_by_approach: Tuple[int, int, int, int]

    def as_key(self) -> Tuple[int, ...]:
        return (
            self.current_phase,
            *self.pcu_bins_by_approach,
            *self.wait_bins_by_approach,
        )


class E0CountPCUEncoder:
    """E0 simple benchmark: discretized queue PCUs, waits, and signal phase (no seepage)."""

    schema_version = "E0.1.0"

    def __init__(
        self,
        pcu_cutoffs: Tuple[float, ...] = (0.0, 4.0, 10.0, 20.0),
        wait_cutoffs: Tuple[float, ...] = (12.0, 26.0, 40.0),
    ) -> None:
        self.pcu_cutoffs = pcu_cutoffs
        self.wait_cutoffs = wait_cutoffs

    @staticmethod
    def _bin(val: float, cutoffs: Tuple[float, ...]) -> int:
        for idx, cut in enumerate(cutoffs):
            if val <= cut:
                return idx
        return len(cutoffs)

    def encode(self, obs: Observation) -> SimpleCountPCUState:
        counts = tuple(sum(obs.queue_counts_by_approach[a].values()) for a in APPROACH_ORDER)
        pcu_bins = tuple(self._bin(obs.estimated_pcu_by_approach[a], self.pcu_cutoffs) for a in APPROACH_ORDER)
        wait_bins = tuple(self._bin(obs.max_wait_sec_by_approach[a], self.wait_cutoffs) for a in APPROACH_ORDER)
        return SimpleCountPCUState(
            schema_version=self.schema_version,
            current_phase=int(obs.signal_state.phase_idx),
            green_elapsed_sec=int(obs.signal_state.green_elapsed_sec),
            counts_by_approach=counts,  # type: ignore[arg-type]
            pcu_bins_by_approach=pcu_bins,  # type: ignore[arg-type]
            wait_bins_by_approach=wait_bins,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PairwiseFRAPEncodedState:
    """E1 phase-invariant leg and pairwise competition tuples built purely from ``Observation``."""

    schema_version: str
    global_state: StateTuple
    leg_states: Dict[str, LegStateTuple]
    pair_states: Dict[str, Tuple[PairStateTuple, ...]]


class E1PairwiseFRAPEncoder:
    """E1 factorized encoder reconstructing self-leg and pair tuples strictly from ``Observation``."""

    schema_version = "E1.5.0"

    def __init__(self, params: SeepageParams = SeepageParams()) -> None:
        self.params = params

    def encode(self, obs: Observation) -> PairwiseFRAPEncodedState:
        counts = {a: dict(obs.queue_counts_by_approach[a]) for a in APPROACH_ORDER}
        waits = {a: float(obs.max_wait_sec_by_approach[a]) for a in APPROACH_ORDER}
        t_clear = {a: float(obs.clearance_sec_by_approach[a]) for a in APPROACH_ORDER}
        curr_phase = int(obs.signal_state.phase_idx)
        legs_tup = encode_all_leg_states(curr_phase, t_clear, waits, counts, self.params)
        leg_states = {app: legs_tup[idx] for idx, app in enumerate(APPROACH_ORDER)}
        pair_states = {
            app: encode_pair_states_for_leg(idx, curr_phase, t_clear, waits, self.params)
            for idx, app in enumerate(APPROACH_ORDER)
        }
        return PairwiseFRAPEncodedState(
            schema_version=self.schema_version,
            global_state=obs.global_state_tuple,
            leg_states=leg_states,
            pair_states=pair_states,
        )


class E2ContinuousEncoder:
    """E2 continuous normalized observation encoder with optional clearance uncertainty."""

    schema_version = "E2.2.0"

    def __init__(
        self,
        predictor: SeepageClearancePredictor | None = None,
        w_target_sec: float = STARVATION_WAIT_THRESHOLD,
        max_green_sec: float = float(GREEN_MODE_SPECS[-1][1]),
    ) -> None:
        self.predictor = predictor
        self.w_target_sec = float(w_target_sec)
        self.max_green_sec = float(max_green_sec)
        # Per-approach (4 * 8) + current_phase one-hot (4) + elapsed + color flags (3) + uncertainty (4) = 44
        self.feature_dim = 44

    def encode(self, obs: Observation) -> np.ndarray:
        feats: List[float] = []
        sig = obs.signal_state
        max_pcu = max([1.0] + [obs.estimated_pcu_by_approach[a] for a in APPROACH_ORDER])

        unc_stds: List[float] = []
        for idx, app in enumerate(APPROACH_ORDER):
            c = obs.queue_counts_by_approach[app]
            total_c = float(sum(c.values()))
            feats.extend([
                min(1.0, float(c.get("bike", 0)) / 15.0),
                min(1.0, float(c.get("rickshaw", 0)) / 10.0),
                min(1.0, float(c.get("car", 0)) / 12.0),
                min(1.0, float(c.get("bus", 0) + c.get("truck", 0)) / 6.0),
                min(1.0, obs.estimated_pcu_by_approach[app] / 25.0),
                obs.estimated_pcu_by_approach[app] / max_pcu,
                min(1.5, obs.max_wait_sec_by_approach[app] / max(1.0, self.w_target_sec)),
                min(1.5, obs.clearance_sec_by_approach[app] / max(1.0, self.max_green_sec)),
            ])
            if self.predictor is not None:
                pred = self.predictor.predict_distribution(
                    dict(c),
                    red_elapsed_sec=min(60.0, obs.max_wait_sec_by_approach[app]),
                    n_samples=24,
                    seed=idx,
                )
                unc_stds.append(min(1.0, pred.std_sec / max(1.0, self.max_green_sec)))
            else:
                unc_stds.append(0.0)
            _ = total_c

        for p_idx in range(4):
            feats.append(1.0 if p_idx == sig.phase_idx else 0.0)
        feats.append(min(1.0, float(sig.green_elapsed_sec) / max(1.0, self.max_green_sec)))
        feats.append(1.0 if sig.color == "GREEN" else 0.0)
        feats.append(1.0 if sig.color == "YELLOW" else 0.0)
        feats.append(1.0 if sig.color == "ALL_RED" else 0.0)
        feats.extend(unc_stds)
        return np.asarray(feats, dtype=np.float64)
