"""Paired and cluster-bootstrap inference across independent training runs (`Phase E3`)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci_mean(values: Sequence[float], n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float]:
    """Return 95% bootstrap confidence interval for mean of ``values``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1 or float(np.std(arr)) <= 1e-12:
        m = float(np.mean(arr))
        return (m, m)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def holm_bonferroni(p_vals: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_vals)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_vals), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def summarize_paired_comparison(
    df: pd.DataFrame,
    reference_model: str = "PAIRWISE_FRAP_MORL",
    metric_col: str = "mean_delay_uncensored_sec",
    seed_col: str = "seed",
    run_offset_col: str = "train_seed_offset",
) -> pd.DataFrame:
    """Compare models against ``reference_model`` per scenario over paired seeds and training runs.

    First averages each controller over its independent ``train_seed_offset`` replicates per
    evaluation seed so replicated training runs are not treated as independent traffic samples,
    and reports cluster mean/SD across training offsets separately.
    """
    rows: List[Dict[str, object]] = []
    if df.empty or reference_model not in set(df["model_id"]):
        return pd.DataFrame(rows)

    for scen, grp in df.groupby("scenario"):
        ref_full = grp[grp["model_id"] == reference_model]
        ref_by_seed = ref_full.groupby(seed_col)[metric_col].mean()

        p_raw_list: List[float] = []
        temp_rows: List[Dict[str, object]] = []

        for model_id, m_grp in grp.groupby("model_id"):
            m_by_seed = m_grp.groupby(seed_col)[metric_col].mean()
            common = ref_by_seed.index.intersection(m_by_seed.index)
            if len(common) == 0:
                continue

            diffs = (ref_by_seed.loc[common] - m_by_seed.loc[common]).to_numpy(dtype=np.float64)
            mean_diff = float(np.mean(diffs))
            ci_lo, ci_hi = bootstrap_ci_mean(diffs)
            sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
            d_cohen = mean_diff / sd_diff if sd_diff > 1e-12 else 0.0

            if model_id == reference_model or len(common) <= 1 or np.all(np.abs(diffs) <= 1e-12):
                p_t = 1.0
                p_w = 1.0
            else:
                _, p_t_raw = stats.ttest_rel(ref_by_seed.loc[common], m_by_seed.loc[common])
                p_t = float(p_t_raw) if math.isfinite(p_t_raw) else 1.0
                try:
                    _, p_w_raw = stats.wilcoxon(diffs, zero_method="wilcox")
                    p_w = float(p_w_raw) if math.isfinite(p_w_raw) else 1.0
                except ValueError:
                    p_w = 1.0

            # Training-seed replicate dispersion when train_seed_offset varies
            train_means = m_grp.groupby(run_offset_col)[metric_col].mean() if run_offset_col in m_grp else pd.Series([float(m_by_seed.mean())])
            train_sd = float(train_means.std(ddof=1)) if len(train_means) > 1 else 0.0

            p_raw_list.append(p_t)
            temp_rows.append({
                "scenario": scen,
                "reference_model": reference_model,
                "baseline_model": model_id,
                "metric": metric_col,
                "n_eval_seeds": int(len(common)),
                "n_train_runs": int(len(train_means)),
                "ref_mean": round(float(ref_by_seed.loc[common].mean()), 4),
                "baseline_mean": round(float(m_by_seed.loc[common].mean()), 4),
                "baseline_train_sd": round(train_sd, 4),
                "diff_ref_minus_base": round(mean_diff, 4),
                "diff_ci95_lo": round(ci_lo, 4),
                "diff_ci95_hi": round(ci_hi, 4),
                "cohens_d": round(d_cohen, 4),
                "p_ttest": round(p_t, 6),
                "p_wilcoxon": round(p_w, 6),
            })

        p_holm = holm_bonferroni(p_raw_list)
        for row, ph in zip(temp_rows, p_holm):
            row["p_holm"] = round(ph, 6)
            rows.append(row)

    return pd.DataFrame(rows)
