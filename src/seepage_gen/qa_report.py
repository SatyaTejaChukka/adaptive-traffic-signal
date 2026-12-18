"""Plane 1 out-of-core corpus QA reporter using Polars, DuckDB, and Plotly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def generate_qa_report(
    zarr_path: Path,
    episode_summaries_path: Path,
    out_html_path: Path,
    out_json_path: Path,
    chunk_size: int = 8192,
) -> Dict[str, Any]:
    """Audit Zarr corpus arrays out-of-core and export a Polars/DuckDB/Plotly QA HTML report."""
    import duckdb
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import polars as pl
    import zarr

    zarr_path = Path(zarr_path)
    episode_summaries_path = Path(episode_summaries_path)
    out_html_path = Path(out_html_path)
    out_json_path = Path(out_json_path)

    root = zarr.open_group(str(zarr_path), mode="r")
    n_total = int(root["obs"].shape[0])

    nan_count = 0
    inf_count = 0
    max_reward = -1e9
    min_cmdp = 1e9
    max_cmdp = -1e9
    illegal_actions = 0

    for start in range(0, n_total, chunk_size):
        end = min(n_total, start + chunk_size)
        obs = np.asarray(root["obs"][start:end])
        next_obs = np.asarray(root["next_obs"][start:end])
        rew = np.asarray(root["reward_vec"][start:end])
        vmu = np.asarray(root["mc_return_v_mu"][start:end])
        cost = np.asarray(root["cmdp_cost_vec"][start:end])
        acts = np.asarray(root["action"][start:end])
        masks = np.asarray(root["valid_action_mask"][start:end])

        for arr in (obs, next_obs, rew, vmu, cost):
            nan_count += int(np.isnan(arr).sum())
            inf_count += int(np.isinf(arr).sum())
        max_reward = max(max_reward, float(rew.max()))
        min_cmdp = min(min_cmdp, float(cost.min()))
        max_cmdp = max(max_cmdp, float(cost.max()))

        # Ensure every recorded action was allowed by its valid_action_mask
        chosen_ok = masks[np.arange(len(acts)), acts]
        illegal_actions += int((~chosen_ok).sum())

    ep_df = pl.read_parquet(episode_summaries_path)
    posix_ep = str(episode_summaries_path).replace("\\", "/")

    scen_stats = duckdb.sql(
        f"""
        SELECT
            scenario_id,
            COUNT(*) AS episodes,
            SUM(num_transitions) AS transitions,
            AVG(headway_cv) AS mean_headway_cv,
            AVG(spillback_rate) AS mean_spillback,
            AVG(starvation_rate) AS mean_starvation,
            SUM(shield_interventions) AS total_shield_interventions
        FROM '{posix_ep}'
        GROUP BY scenario_id
        ORDER BY scenario_id
        """
    ).df()

    tier_stats = duckdb.sql(
        f"""
        SELECT
            policy_tier,
            COUNT(*) AS episodes,
            SUM(num_transitions) AS transitions,
            AVG(mean_r_delay) AS avg_r_delay,
            AVG(mean_r_emis) AS avg_r_emis
        FROM '{posix_ep}'
        GROUP BY policy_tier
        ORDER BY policy_tier
        """
    ).df()

    qa_passed = bool(
        nan_count == 0
        and inf_count == 0
        and max_reward <= 1e-5
        and min_cmdp >= -1e-6
        and max_cmdp <= 1.0 + 1e-5
        and illegal_actions == 0
        and n_total > 0
    )

    summary = {
        "qa_passed": qa_passed,
        "total_transitions": n_total,
        "num_episodes": int(ep_df.height),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "illegal_actions": illegal_actions,
        "max_reward_value": round(max_reward, 6),
        "min_cmdp_cost": round(min_cmdp, 6),
        "max_cmdp_cost": round(max_cmdp, 6),
        "mean_headway_cv": round(float(ep_df["headway_cv"].mean() or 0.0), 4),
        "mean_spillback_rate": round(float(ep_df["spillback_rate"].mean() or 0.0), 4),
        "mean_starvation_rate": round(float(ep_df["starvation_rate"].mean() or 0.0), 4),
        "scenario_breakdown": scen_stats.to_dict(orient="records"),
        "tier_breakdown": tier_stats.to_dict(orient="records"),
    }

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Transitions per Scenario Family",
            "Mean Headway CV per Scenario",
            "Transitions per Behavior Tier",
            "Mean Spillback & Starvation Rates",
        ),
    )
    sc_names: List[str] = scen_stats["scenario_id"].tolist()
    fig.add_trace(go.Bar(x=sc_names, y=scen_stats["transitions"].tolist(), name="Transitions"), row=1, col=1)
    fig.add_trace(go.Bar(x=sc_names, y=scen_stats["mean_headway_cv"].tolist(), name="Headway CV"), row=1, col=2)
    fig.add_trace(
        go.Bar(x=tier_stats["policy_tier"].tolist(), y=tier_stats["transitions"].tolist(), name="Tier Count"),
        row=2,
        col=1,
    )
    fig.add_trace(go.Bar(x=sc_names, y=scen_stats["mean_spillback"].tolist(), name="Spillback C1"), row=2, col=2)
    fig.add_trace(go.Bar(x=sc_names, y=scen_stats["mean_starvation"].tolist(), name="Starvation C2"), row=2, col=2)
    fig.update_layout(
        title=f"SeepageRL v2 Corpus QA Report ({n_total:,} transitions | QA Passed={qa_passed})",
        height=720,
        template="plotly_dark",
    )

    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html_path), include_plotlyjs="cdn")
    out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
