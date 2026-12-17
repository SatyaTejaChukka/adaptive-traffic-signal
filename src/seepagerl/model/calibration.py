"""Parameter calibration and held-out validation metrics for SeepageRL (`Phase C3`)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from rl_state import SeepageParams, compute_seepage_clear_time
from seepagerl.model.seepage import SeepageClearancePredictor, SeepageParameterUncertainty


@dataclass(frozen=True)
class CalibrationSample:
    """Single observed queue-clearance trial from an independent micro-simulator or study."""

    sample_id: str
    split: str  # "train" | "val" | "test"
    regime: str
    vehicle_counts: Dict[str, int]
    red_elapsed_sec: float
    observed_clear_sec: float
    in_motion: bool = False


@dataclass(frozen=True)
class FitReport:
    """Summary of predictor accuracy and empirical uncertainty interval coverage."""

    n_samples: int
    mae_sec: float
    rmse_sec: float
    bias_sec: float
    r2: float
    pi80_coverage: float


@dataclass(frozen=True)
class CalibrationResult:
    """Fitted seepage parameters, approximate standard errors, and split metrics."""

    fitted_params: SeepageParams
    param_stderr: Dict[str, float]
    train_fit: FitReport
    val_fit: FitReport
    converged: bool
    cost: float


DEFAULT_PARAM_BOUNDS: Tuple[Tuple[float, ...], Tuple[float, ...]] = (
    # (s_burst, s_sat, alpha_max, tau_lag_max, beta_block)
    (1.2, 0.5, 0.15, 0.0, 0.2),
    (5.5, 2.2, 0.95, 7.0, 3.0),
)


def evaluate_predictor_fit(
    predictor: SeepageClearancePredictor,
    samples: Sequence[CalibrationSample],
    n_mc: int = 64,
    seed: int = 0,
) -> FitReport:
    """Compute held-out fit metrics and [p10, p90] interval coverage over ``samples``."""
    if not samples:
        raise ValueError("Calibration evaluation requires at least one sample")

    obs = np.empty(len(samples), dtype=np.float64)
    preds = np.empty(len(samples), dtype=np.float64)
    covered = 0
    for idx, sample in enumerate(samples):
        dist = predictor.predict_distribution(
            vehicle_counts=sample.vehicle_counts,
            red_elapsed_sec=sample.red_elapsed_sec,
            in_motion=sample.in_motion,
            n_samples=n_mc,
            seed=seed + idx,
        )
        obs[idx] = float(sample.observed_clear_sec)
        preds[idx] = float(dist.point_sec)
        if dist.p10_sec - 1e-6 <= sample.observed_clear_sec <= dist.p90_sec + 1e-6:
            covered += 1

    err = preds - obs
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    var_obs = float(np.sum((obs - np.mean(obs)) ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / max(var_obs, 1e-9)
    return FitReport(
        n_samples=len(samples),
        mae_sec=round(mae, 4),
        rmse_sec=round(rmse, 4),
        bias_sec=round(bias, 4),
        r2=round(r2, 4),
        pi80_coverage=round(float(covered) / float(len(samples)), 4),
    )


def fit_seepage_parameters(
    samples: Iterable[CalibrationSample],
    init_params: SeepageParams = SeepageParams(),
    bounds: Tuple[Tuple[float, ...], Tuple[float, ...]] = DEFAULT_PARAM_BOUNDS,
) -> CalibrationResult:
    """Fit ``(s_burst, s_sat, alpha_max, tau_lag_max, beta_block)`` on ``split == 'train'`` only."""
    all_samples = list(samples)
    train = [s for s in all_samples if s.split == "train"]
    val = [s for s in all_samples if s.split == "val"]
    if not train:
        raise ValueError("fit_seepage_parameters requires split='train' samples")
    if not val:
        val = train

    x0 = np.array(
        [
            float(init_params.s_burst),
            float(init_params.s_sat),
            float(init_params.alpha_max),
            float(init_params.tau_lag_max),
            float(init_params.beta_block),
        ],
        dtype=np.float64,
    )
    x0 = np.clip(x0, np.asarray(bounds[0]) + 1e-4, np.asarray(bounds[1]) - 1e-4)

    def _residuals(vec: np.ndarray) -> np.ndarray:
        cand = replace(
            init_params,
            s_burst=float(vec[0]),
            s_sat=float(vec[1]),
            alpha_max=float(vec[2]),
            tau_lag_max=float(vec[3]),
            beta_block=float(vec[4]),
        )
        res = np.empty(len(train), dtype=np.float64)
        for i, smp in enumerate(train):
            t_pred, _ = compute_seepage_clear_time(
                smp.vehicle_counts,
                smp.red_elapsed_sec,
                params=cand,
                in_motion=smp.in_motion,
            )
            res[i] = t_pred - float(smp.observed_clear_sec)
        return res

    opt = least_squares(_residuals, x0, bounds=bounds, method="trf", max_nfev=300)
    names = ("s_burst", "s_sat", "alpha_max", "tau_lag_max", "beta_block")
    fitted = replace(
        init_params,
        s_burst=float(opt.x[0]),
        s_sat=float(opt.x[1]),
        alpha_max=float(opt.x[2]),
        tau_lag_max=float(opt.x[3]),
        beta_block=float(opt.x[4]),
    )

    dof = max(1, len(train) - len(names))
    s_sq = float(np.sum(opt.fun ** 2)) / float(dof)
    try:
        cov = np.linalg.pinv(opt.jac.T @ opt.jac) * s_sq
        se = [float(math.sqrt(max(0.0, cov[i, i]))) for i in range(len(names))]
    except np.linalg.LinAlgError:
        se = [0.0] * len(names)
    stderr_map = {k: round(v, 4) for k, v in zip(names, se)}

    unc = SeepageParameterUncertainty(
        s_burst_std=max(0.05, stderr_map["s_burst"]),
        s_sat_std=max(0.03, stderr_map["s_sat"]),
        alpha_max_std=max(0.02, stderr_map["alpha_max"]),
        tau_lag_max_std=max(0.05, stderr_map["tau_lag_max"]),
        beta_block_std=max(0.05, stderr_map["beta_block"]),
    )
    predictor = SeepageClearancePredictor(params=fitted, uncertainty=unc, model_name="calibrated_parametric")
    return CalibrationResult(
        fitted_params=fitted,
        param_stderr=stderr_map,
        train_fit=evaluate_predictor_fit(predictor, train, n_mc=64, seed=101),
        val_fit=evaluate_predictor_fit(predictor, val, n_mc=64, seed=202),
        converged=bool(opt.success),
        cost=float(opt.cost),
    )
