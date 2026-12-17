"""End-to-end immutable Phase C3 -> G2 scientific benchmark & SUMO cross-validation runner."""

from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from seepagerl.analysis.counterfactual import explain_morl_decision
from seepagerl.analysis.figures import generate_run_figures
from seepagerl.analysis.statistics import summarize_paired_comparison
from seepagerl.control.baselines import (
    ContinuousDQNPolicy,
    FixedTimePolicy,
    LongestQueueProxyPolicy,
    WebsterFixedPolicy,
)
from seepagerl.control.morl import PairwiseFRAPSMDPController, TabularE0SMDPController
from seepagerl.control.objectives import V6_CANONICAL_PROFILES
from seepagerl.environment.simulator import TrafficIntersectionSimulator
from seepagerl.experiments.evaluate import evaluate_controller_on_episode, evaluate_suite
from seepagerl.experiments.manifest import create_run_dir, write_run_manifest
from seepagerl.experiments.protocol import ExperimentProtocolConfig
from seepagerl.experiments.train import train_controller
from seepagerl.model.calibration import CalibrationSample, evaluate_predictor_fit, fit_seepage_parameters
from seepagerl.model.seepage import SeepageClearancePredictor, SeepageParameterUncertainty
from seepagerl.model.validation import collect_sumo_discharge_trials, run_sumo_closed_loop_episode


def _dense_simplex_weights() -> List[np.ndarray]:
    """Generate a deterministic 15-point lattice spanning the 2D Simplex^3."""
    pts: List[np.ndarray] = []
    for i in range(5):
        for j in range(5 - i):
            k = 4 - i - j
            pts.append(np.array([i, j, k], dtype=np.float64) / 4.0)
    return pts


def _calc_epsilon_decay(num_episodes: int, eps_start: float = 0.50, eps_min: float = 0.04) -> float:
    span = max(1, int(round(0.85 * num_episodes)))
    return float((eps_min / max(1e-6, eps_start)) ** (1.0 / float(span)))


def _worker_sumo_cal(job: Tuple[int, Dict[str, Any], int]) -> CalibrationSample:
    idx, spec, seed = job
    return collect_sumo_discharge_trials(trials_spec=[spec], seed=seed + idx, port_base=19200 + idx * 3)[0]


def _worker_train_and_eval(
    job: Tuple[str, int, ExperimentProtocolConfig, Tuple[int, ...]],
) -> Tuple[str, int, Any, List[Dict[str, Any]], List[Dict[str, Any]]]:
    model_id, offset, protocol, eval_seeds = job
    decay = _calc_epsilon_decay(protocol.num_train_episodes)
    if model_id == "TABULAR_E0":
        ctrl: Any = TabularE0SMDPController(
            controller_id=model_id, epsilon_decay=decay, seed=10042 + offset
        )
        multi = False
    elif model_id == "DQN_E2":
        ctrl = ContinuousDQNPolicy(
            controller_id=model_id, epsilon_decay=decay, seed=20042 + offset
        )
        multi = False
    elif model_id == "PAIRWISE_FRAP_UNMASKED":
        ctrl = PairwiseFRAPSMDPController(
            controller_id=model_id, use_edf=False, epsilon_decay=decay, seed=30042 + offset
        )
        multi = True
    elif model_id == "PAIRWISE_FRAP_MORL":
        ctrl = PairwiseFRAPSMDPController(
            controller_id=model_id, use_edf=True, epsilon_decay=decay, seed=10042 + offset
        )
        multi = True
    else:
        raise ValueError(f"Unknown trainable model_id: {model_id}")

    t_rows = train_controller(ctrl, protocol, offset, multi_profile=multi, log_every=0)
    b_rows = evaluate_suite(
        {model_id: ctrl},
        scenarios=protocol.scenarios,
        seeds=eval_seeds,
        sim_duration_sec=protocol.eval_sim_duration_sec,
        warmup_sec=protocol.eval_warmup_sec,
        train_seed_offset=offset,
    )
    return model_id, offset, ctrl, t_rows, b_rows


def _worker_train_specialist(job: Tuple[str, ExperimentProtocolConfig]) -> Tuple[str, PairwiseFRAPSMDPController]:
    prof_name, proto = job
    sp_ep = max(200, proto.num_train_episodes // 2)
    sp_proto = ExperimentProtocolConfig(
        run_id=f"{proto.run_id}_sp",
        num_train_episodes=sp_ep,
        train_sim_duration_sec=proto.train_sim_duration_sec,
        eval_sim_duration_sec=proto.eval_sim_duration_sec,
        eval_warmup_sec=proto.eval_warmup_sec,
        train_seed_offsets=(0,),
    )
    sp = PairwiseFRAPSMDPController(
        controller_id=f"SPECIALIST_{prof_name.upper()}",
        profiles=(prof_name,),
        active_profile=prof_name,
        epsilon_decay=_calc_epsilon_decay(sp_ep),
        seed=40042,
    )
    train_controller(sp, sp_proto, train_seed_offset=0, multi_profile=False, log_every=0)
    return prof_name, sp


def _worker_sumo_eval(job: Tuple[int, str, Any, str, int, float]) -> Dict[str, Any]:
    job_idx, cid, ctrl, scen, s_seed, dur_sec = job
    res = run_sumo_closed_loop_episode(
        controller=ctrl,
        controller_id=cid,
        scenario_id=scen,
        seed=int(s_seed),
        sim_duration_sec=dur_sec,
        port=19500 + job_idx * 2,
    )
    return asdict(res)


def run_complete_pipeline(
    run_id: str | None = None,
    num_train_episodes: int = 1200,
    train_offsets: tuple[int, ...] = (0, 1, 2),
    eval_seeds_limit: int | None = None,
    sumo_trials_count: int = 24,
    sumo_eval_duration_sec: float = 240.0,
    max_workers: int | None = None,
) -> Path:
    """Execute full C3 calibration + E1-E3 paired multi-replicate eval + SUMO cross-check."""
    rid = run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    protocol = ExperimentProtocolConfig(
        run_id=rid,
        num_train_episodes=int(num_train_episodes),
        train_seed_offsets=tuple(train_offsets),
    )
    run_dir = create_run_dir(rid)
    workers = max_workers or min(6, max(1, os.cpu_count() or 2))
    t_start = time.time()

    # =========================================================================
    # Stage 1 (Phase C3): Real SUMO Sublane Discharge Calibration & Validation
    # =========================================================================
    print(f"[{rid}] Stage 1/5: Running {sumo_trials_count} Eclipse SUMO Sublane calibration trials (workers={workers})...", flush=True)
    rng_tr = random.Random(777)
    specs = []
    regimes = [
        ("2w_heavy", {"bike": (5, 11), "rickshaw": (1, 3), "car": (1, 3), "bus": (0, 0), "truck": (0, 0)}),
        ("balanced", {"bike": (3, 7), "rickshaw": (1, 2), "car": (2, 5), "bus": (0, 1), "truck": (0, 1)}),
        ("hv_heavy", {"bike": (1, 4), "rickshaw": (0, 2), "car": (2, 4), "bus": (1, 2), "truck": (1, 2)}),
    ]
    splits = ("train", "train", "val", "test")
    for idx in range(sumo_trials_count):
        reg_name, ranges = regimes[idx % len(regimes)]
        specs.append({
            "sample_id": f"sumo_{idx:02d}",
            "split": splits[idx % len(splits)],
            "regime": reg_name,
            "counts": {k: rng_tr.randint(lo, hi) for k, (lo, hi) in ranges.items()},
            "red_elapsed_sec": float(rng_tr.choice((10, 18, 25))),
        })

    if workers > 1 and len(specs) > 1:
        sumo_samples_by_idx: Dict[int, CalibrationSample] = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker_sumo_cal, (i, specs[i], 777)): i for i in range(len(specs))}
            for fut in as_completed(futs):
                i = futs[fut]
                sumo_samples_by_idx[i] = fut.result()
        sumo_samples = [sumo_samples_by_idx[i] for i in range(len(specs))]
    else:
        sumo_samples = collect_sumo_discharge_trials(trials_spec=specs, seed=777)

    cal_res = fit_seepage_parameters(sumo_samples)
    test_samples = [s for s in sumo_samples if s.split == "test"] or [s for s in sumo_samples if s.split == "val"]
    unc = SeepageParameterUncertainty(
        s_burst_std=max(0.08, cal_res.param_stderr["s_burst"]),
        s_sat_std=max(0.05, cal_res.param_stderr["s_sat"]),
        alpha_max_std=max(0.03, cal_res.param_stderr["alpha_max"]),
        tau_lag_max_std=max(0.08, cal_res.param_stderr["tau_lag_max"]),
        beta_block_std=max(0.08, cal_res.param_stderr["beta_block"]),
    )
    cal_predictor = SeepageClearancePredictor(params=cal_res.fitted_params, uncertainty=unc, model_name="sumo_calibrated")
    test_fit = evaluate_predictor_fit(cal_predictor, test_samples, n_mc=64, seed=303)

    trial_rows = []
    for i, smp in enumerate(sumo_samples):
        dist = cal_predictor.predict_distribution(smp.vehicle_counts, smp.red_elapsed_sec, seed=400 + i)
        trial_rows.append({
            "sample_id": smp.sample_id,
            "split": smp.split,
            "regime": smp.regime,
            "red_elapsed_sec": smp.red_elapsed_sec,
            "sumo_clear_sec": smp.observed_clear_sec,
            "pred_point_sec": round(dist.point_sec, 3),
            "pred_p10_sec": round(dist.p10_sec, 3),
            "pred_p50_sec": round(dist.p50_sec, 3),
            "pred_p90_sec": round(dist.p90_sec, 3),
            **{f"n_{k}": int(v) for k, v in smp.vehicle_counts.items()},
        })
    pd.DataFrame(trial_rows).to_csv(run_dir / "sumo_calibration_trials.csv", index=False)

    cal_summary = {
        "fitted_params": {
            "s_burst": cal_res.fitted_params.s_burst,
            "s_sat": cal_res.fitted_params.s_sat,
            "alpha_max": cal_res.fitted_params.alpha_max,
            "tau_lag_max": cal_res.fitted_params.tau_lag_max,
            "beta_block": cal_res.fitted_params.beta_block,
        },
        "param_stderr": cal_res.param_stderr,
        "train_fit": asdict(cal_res.train_fit),
        "val_fit": asdict(cal_res.val_fit),
        "test_fit": asdict(test_fit),
    }
    (run_dir / "calibration_summary.json").write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")
    print(f"    Calibration Test Fit: RMSE={test_fit.rmse_sec:.3f}s R2={test_fit.r2:.3f} PI80={test_fit.pi80_coverage:.2f}", flush=True)

    # =========================================================================
    # Stage 2 (Phase D/E2): Multi-Seed Independent Training & Test Eval
    # =========================================================================
    eval_seeds = protocol.test_seeds[:eval_seeds_limit] if eval_seeds_limit is not None else protocol.test_seeds
    print(f"[{rid}] Stage 2/5: Training {len(protocol.train_seed_offsets)} seeds x 4 controllers ({protocol.num_train_episodes} ep, workers={workers})...", flush=True)

    bench_rows: List[Dict[str, Any]] = []
    train_logs: List[Dict[str, Any]] = []

    rule_baselines = {
        "FIXED": lambda scen: FixedTimePolicy(),
        "WEBSTER": lambda scen: WebsterFixedPolicy(scen),
        "QUEUE_PRESSURE_PROXY": lambda scen: LongestQueueProxyPolicy(use_edf=True),
    }
    bench_rows.extend(
        evaluate_suite(
            rule_baselines,
            scenarios=protocol.scenarios,
            seeds=eval_seeds,
            sim_duration_sec=protocol.eval_sim_duration_sec,
            warmup_sec=protocol.eval_warmup_sec,
            train_seed_offset=0,
        )
    )

    model_ids = ("TABULAR_E0", "DQN_E2", "PAIRWISE_FRAP_UNMASKED", "PAIRWISE_FRAP_MORL")
    jobs = [(m_id, off, protocol, tuple(eval_seeds)) for off in protocol.train_seed_offsets for m_id in model_ids]
    trained_models: Dict[Tuple[str, int], Any] = {}

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker_train_and_eval, job) for job in jobs]
            for fut in as_completed(futs):
                m_id, off, ctrl, t_rows, b_rows = fut.result()
                trained_models[(m_id, off)] = ctrl
                train_logs.extend(t_rows)
                bench_rows.extend(b_rows)
                print(f"    Finished {m_id} seed_offset={off} (final delay={t_rows[-1]['mean_delay_uncensored']:.2f}s)", flush=True)
    else:
        for job in jobs:
            m_id, off, ctrl, t_rows, b_rows = _worker_train_and_eval(job)
            trained_models[(m_id, off)] = ctrl
            train_logs.extend(t_rows)
            bench_rows.extend(b_rows)

    first_off = protocol.train_seed_offsets[0]
    rep_m4 = trained_models[("PAIRWISE_FRAP_MORL", first_off)]
    rep_e0 = trained_models[("TABULAR_E0", first_off)]
    rep_dqn = trained_models[("DQN_E2", first_off)]

    pd.DataFrame(train_logs).to_csv(run_dir / "training_log.csv", index=False)
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(run_dir / "test_benchmark_results.csv", index=False)

    # =========================================================================
    # Stage 3 (Phase D3 / H3): Dense Simplex Coverage vs Specialists
    # =========================================================================
    print(f"[{rid}] Stage 3/5: Dense 15-point Simplex coverage vs trained Specialists (VAL_SEEDS)...", flush=True)
    specialists_rep: Dict[str, PairwiseFRAPSMDPController] = {}
    sp_jobs = [(p_name, protocol) for p_name in V6_CANONICAL_PROFILES]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(sp_jobs))) as pool:
            for p_name, sp_ctrl in pool.map(_worker_train_specialist, sp_jobs):
                specialists_rep[p_name] = sp_ctrl
    else:
        for sj in sp_jobs:
            p_name, sp_ctrl = _worker_train_specialist(sj)
            specialists_rep[p_name] = sp_ctrl

    simplex_rows: List[Dict[str, Any]] = []
    val_sub = protocol.val_seeds[:8]
    for w_idx, w_vec in enumerate(_dense_simplex_weights()):
        for s in val_sub:
            row_morl = evaluate_controller_on_episode(
                rep_m4,
                "PAIRWISE_FRAP_MORL",
                "S2_BALANCED",
                int(s),
                sim_duration_sec=protocol.eval_sim_duration_sec,
                warmup_sec=protocol.eval_warmup_sec,
                active_profile="custom",
                custom_weights=w_vec,
            )
            row_morl["simplex_idx"] = w_idx
            row_morl["w"] = [round(float(x), 3) for x in w_vec]
            simplex_rows.append(row_morl)

    for p_name, sp_ctrl in specialists_rep.items():
        for s in val_sub:
            row_sp = evaluate_controller_on_episode(
                sp_ctrl,
                f"SPECIALIST_{p_name.upper()}",
                "S2_BALANCED",
                int(s),
                sim_duration_sec=protocol.eval_sim_duration_sec,
                warmup_sec=protocol.eval_warmup_sec,
                active_profile=p_name,
            )
            row_sp["simplex_idx"] = -1
            row_sp["w"] = [round(float(x), 3) for x in V6_CANONICAL_PROFILES[p_name]]
            simplex_rows.append(row_sp)

    pd.DataFrame(simplex_rows).to_csv(run_dir / "simplex_coverage.csv", index=False)

    # =========================================================================
    # Stage 4 (Phase C3/H6): Independent SUMO Sublane Closed-Loop Evaluation
    # =========================================================================
    print(f"[{rid}] Stage 4/5: Running Eclipse SUMO Sublane closed-loop validation (workers={workers})...", flush=True)
    sumo_ctrls = {
        "FIXED": FixedTimePolicy(),
        "QUEUE_PRESSURE_PROXY": LongestQueueProxyPolicy(use_edf=True),
        "TABULAR_E0": rep_e0,
        "DQN_E2": rep_dqn,
        "PAIRWISE_FRAP_MORL": rep_m4,
    }
    sumo_jobs = [
        (idx, cid, ctrl, scen, int(s_seed), sumo_eval_duration_sec)
        for idx, (s_seed, scen, (cid, ctrl)) in enumerate(
            (s, sc, item)
            for s in protocol.sumo_cross_seeds
            for sc in ("S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT")
            for item in sumo_ctrls.items()
        )
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs_su = [pool.submit(_worker_sumo_eval, j) for j in sumo_jobs]
            sumo_rows = [fut.result() for fut in as_completed(futs_su)]
    else:
        sumo_rows = [_worker_sumo_eval(j) for j in sumo_jobs]
    pd.DataFrame(sumo_rows).to_csv(run_dir / "sumo_closed_loop_eval.csv", index=False)

    sim_cf = TrafficIntersectionSimulator(sim_duration_sec=120.0, seed=50001, scenario_id="S2_BALANCED")
    for _ in range(3):
        sim_cf.step(0)
    obs_cf = sim_cf.get_observation()
    cf_exp = explain_morl_decision(rep_m4, obs_cf, predictor=cal_predictor)
    (run_dir / "counterfactual_sample.json").write_text(json.dumps(asdict(cf_exp), indent=2), encoding="utf-8")
    rep_m4.export_edge_policy_v6(str(run_dir / "edge_policy_v6.json"))

    # =========================================================================
    # Stage 5 (Phase E3 & G2): Paired Statistics, Manifest & Run Figures
    # =========================================================================
    print(f"[{rid}] Stage 5/5: Computing paired inference, manifest, and verified figures...", flush=True)
    df_stats = summarize_paired_comparison(df_bench, reference_model="PAIRWISE_FRAP_MORL")
    df_stats.to_csv(run_dir / "paired_statistics.csv", index=False)

    artifacts = {
        "calibration_summary": "calibration_summary.json",
        "sumo_calibration_trials": "sumo_calibration_trials.csv",
        "training_log": "training_log.csv",
        "test_benchmark_results": "test_benchmark_results.csv",
        "paired_statistics": "paired_statistics.csv",
        "simplex_coverage": "simplex_coverage.csv",
        "sumo_closed_loop_eval": "sumo_closed_loop_eval.csv",
        "counterfactual_sample": "counterfactual_sample.json",
        "edge_policy_v6": "edge_policy_v6.json",
    }
    write_run_manifest(
        run_dir=run_dir,
        protocol=protocol,
        command=f"python -m seepagerl.experiments.run --run-id {rid}",
        artifacts_written=artifacts,
        extra={"elapsed_sec": round(time.time() - t_start, 2), "workers": workers},
    )
    figs = generate_run_figures(run_dir)
    if figs:
        for k, p in figs.items():
            artifacts[k] = str(p.relative_to(run_dir)).replace("\\", "/")
        write_run_manifest(
            run_dir=run_dir,
            protocol=protocol,
            command=f"python -m seepagerl.experiments.run --run-id {rid}",
            artifacts_written=artifacts,
            extra={"elapsed_sec": round(time.time() - t_start, 2), "workers": workers},
        )

    print(f"[{rid}] Complete in {time.time() - t_start:.1f}s -> {run_dir}", flush=True)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="SeepageRL Phase C3-G2 Immutable Scientific Pipeline")
    parser.add_argument("--run-id", default=None, help="Immutable run directory ID under artifacts/runs/")
    parser.add_argument("--episodes", type=int, default=1200, help="Episodes per independent training seed")
    parser.add_argument("--offsets", type=int, nargs="+", default=[0, 1, 2], help="Independent training seed offsets")
    parser.add_argument("--eval-seeds", type=int, default=None, help="Optional limit on TEST_SEEDS count")
    parser.add_argument("--sumo-trials", type=int, default=24, help="SUMO Sublane discharge calibration trials")
    parser.add_argument("--sumo-duration", type=float, default=240.0, help="SUMO closed-loop evaluation duration (s)")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes")
    args = parser.parse_args()
    run_complete_pipeline(
        run_id=args.run_id,
        num_train_episodes=args.episodes,
        train_offsets=tuple(args.offsets),
        eval_seeds_limit=args.eval_seeds,
        sumo_trials_count=args.sumo_trials,
        sumo_eval_duration_sec=args.sumo_duration,
        max_workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
