"""
Controller-side clearance prediction with uncertainty intervals (`Phase C3`).

Keeps the decision-side parametric clearance predictor explicitly separate
from the physical discrete-event/simulator discharge engine, supporting both
deterministic ``legacy_parametric`` point predictions and Monte Carlo parameter
uncertainty intervals ``[p10, p50, p90]``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import random
from typing import Dict, Tuple

from rl_state import SeepageParams, compute_seepage_clear_time


@dataclass(frozen=True)
class SeepageParameterUncertainty:
    """Standard-deviation priors around nominal parameters for predictor intervals."""

    s_burst_std: float = 0.45
    s_sat_std: float = 0.15
    alpha_max_std: float = 0.10
    tau_seep_std: float = 1.50
    tau_lag_max_std: float = 0.55
    beta_block_std: float = 0.25


@dataclass(frozen=True)
class ClearancePrediction:
    """Uncertainty-aware approach clearance time prediction (all times in seconds)."""

    point_sec: float
    mean_sec: float
    std_sec: float
    p10_sec: float
    p50_sec: float
    p90_sec: float
    breakdown: Dict[str, float]
    model_name: str = "legacy_parametric"


class SeepageClearancePredictor:
    """Controller-side seepage discharge predictor decoupled from simulator execution."""

    def __init__(
        self,
        params: SeepageParams = SeepageParams(),
        uncertainty: SeepageParameterUncertainty = SeepageParameterUncertainty(),
        model_name: str = "legacy_parametric",
    ) -> None:
        self.params = params
        self.uncertainty = uncertainty
        self.model_name = model_name

    def predict_point(
        self,
        vehicle_counts: Dict[str, int],
        red_elapsed_sec: float,
        in_motion: bool = False,
    ) -> Tuple[float, Dict[str, float]]:
        """Return deterministic point estimate ``(T_clear_sec, breakdown)``."""
        return compute_seepage_clear_time(
            vehicle_counts=vehicle_counts,
            red_elapsed_sec=red_elapsed_sec,
            params=self.params,
            in_motion=in_motion,
        )

    def predict_distribution(
        self,
        vehicle_counts: Dict[str, int],
        red_elapsed_sec: float,
        in_motion: bool = False,
        n_samples: int = 64,
        seed: int = 0,
    ) -> ClearancePrediction:
        """Predict clearance time mean, dispersion, and [p10, p50, p90] interval."""
        point_sec, breakdown = self.predict_point(vehicle_counts, red_elapsed_sec, in_motion=in_motion)
        if point_sec <= 0.0 or n_samples <= 1:
            return ClearancePrediction(
                point_sec=point_sec,
                mean_sec=point_sec,
                std_sec=0.0,
                p10_sec=point_sec,
                p50_sec=point_sec,
                p90_sec=point_sec,
                breakdown=breakdown,
                model_name=self.model_name,
            )

        rng = random.Random(int(seed))
        samples = []
        u = self.uncertainty
        base = self.params
        for _ in range(int(n_samples)):
            sampled = replace(
                base,
                s_burst=max(0.5, rng.gauss(base.s_burst, u.s_burst_std)),
                s_sat=max(0.4, rng.gauss(base.s_sat, u.s_sat_std)),
                alpha_max=min(0.95, max(0.0, rng.gauss(base.alpha_max, u.alpha_max_std))),
                tau_seep=max(1.0, rng.gauss(base.tau_seep, u.tau_seep_std)),
                tau_lag_max=max(0.0, rng.gauss(base.tau_lag_max, u.tau_lag_max_std)),
                beta_block=max(0.0, rng.gauss(base.beta_block, u.beta_block_std)),
            )
            t_s, _ = compute_seepage_clear_time(
                vehicle_counts=vehicle_counts,
                red_elapsed_sec=red_elapsed_sec,
                params=sampled,
                in_motion=in_motion,
            )
            samples.append(t_s)

        samples.sort()
        n = len(samples)
        mean_val = sum(samples) / float(n)
        var_val = sum((x - mean_val) ** 2 for x in samples) / float(max(1, n - 1))

        def _pct(q: float) -> float:
            idx = max(0, min(n - 1, int(round(q * (n - 1)))))
            return float(samples[idx])

        return ClearancePrediction(
            point_sec=float(point_sec),
            mean_sec=float(mean_val),
            std_sec=float(var_val ** 0.5),
            p10_sec=_pct(0.10),
            p50_sec=_pct(0.50),
            p90_sec=_pct(0.90),
            breakdown=breakdown,
            model_name=self.model_name,
        )
