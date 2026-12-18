"""Phase 0 calibration & verification gate: GEH, SQV, Indo-HCM 2017 SF_0(w), seepage R_s, and multi-worker stress."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import ctypes
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from seepage_gen import import_libsumo
from seepage_gen.networks import build_network, build_vtype_xml, load_v2_anchors, resolve_sumo_binary


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB cross-platform."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
        return 0.0
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def geh_statistic(modeled: float, observed: float) -> float:
    """Compute the GEH traffic engineering goodness-of-fit statistic."""
    m = float(modeled)
    c = float(observed)
    denom = m + c
    if denom <= 1e-9:
        return 0.0
    return math.sqrt((2.0 * (m - c) ** 2) / denom)


def sqv_statistic(modeled: float, observed: float, scale_f: float = 1000.0) -> float:
    """Compute Friedrich's Scalable Quality Value (SQV) in [0, 1]."""
    m = float(modeled)
    c = float(observed)
    if c <= 1e-9:
        return 1.0 if m <= 1e-9 else 0.0
    err = math.sqrt(((m - c) ** 2) / (float(scale_f) * c))
    return 1.0 / (1.0 + err)


def indo_hcm_base_usf(width_m: float) -> float:
    """Indo-HCM (2017) Ch. 6 base unit saturation flow ``USF_0(w)`` in PCU/hr/m."""
    w = float(width_m)
    if w < 7.0:
        return 630.0
    if w <= 10.5:
        return 1140.0 - 60.0 * w
    return 500.0


def indo_hcm_saturation_flow(
    width_m: float,
    f_bb: float = 1.0,
    f_br: float = 1.0,
    f_is: float = 1.0,
) -> float:
    """Indo-HCM (2017) saturation flow ``SF = USF_0(w) * w * f_bb * f_br * f_is`` (PCU/hr)."""
    return indo_hcm_base_usf(width_m) * float(width_m) * float(f_bb) * float(f_br) * float(f_is)


@dataclass(frozen=True)
class WidthCalibrationResult:
    """Measured SUMO SL2015 vs Indo-HCM 2017 saturation discharge result for one width."""

    width_m: float
    lateral_resolution_m: float
    indo_hcm_sf_pcu_hr: float
    sumo_sf_pcu_hr: float
    rel_error: float
    geh: float
    sqv: float
    frontal_2w_seepage_ratio: float
    discharged_vehicles: int
    window_sec: float
    mean_co2_mg_per_s: float
    mean_pmx_mg_per_s: float


def measure_sumo_saturation_flow(
    width_m: float,
    lateral_resolution_m: float = 0.5,
    seed: int = 42,
    red_hold_sec: float = 30.0,
    green_measure_sec: float = 22.0,
    turn_weights: Tuple[float, float, float] = (0.75, 0.125, 0.125),
    anchors: Optional[Mapping[str, Any]] = None,
) -> WidthCalibrationResult:
    """Measure steady-state queue saturation flow and 2W seepage inside ``libsumo`` SL2015."""
    data = dict(anchors) if anchors is not None else load_v2_anchors()
    vtypes = data["sumo_sublane_v2"]["vtypes"]
    pcu_map = {spec["sumo_id"]: float(spec["pcu_chandra"]) for spec in vtypes.values()}

    libsumo = import_libsumo()
    sumo_bin = resolve_sumo_binary("sumo")

    # Standard mixed Indian urban queue composition: 45% 2W, 15% 3W, 28% Car, 6% Bus, 6% Truck
    cls_keys = ["bike", "rickshaw", "car", "bus", "truck"]
    cls_weights = [0.45, 0.15, 0.28, 0.06, 0.06]
    rng = random.Random(int(seed))

    with tempfile.TemporaryDirectory(prefix=f"seepage_sat_{width_m}_") as tmp:
        work_dir = Path(tmp)
        net_spec = build_network(
            "E1_ISO_SYMM",
            work_dir=work_dir,
            approach_width_m=width_m,
            lefthand=True,
            lateral_resolution_m=lateral_resolution_m,
        )
        rou_path = work_dir / "sat_probe.rou.xml"
        cfg_path = work_dir / "sat_probe.sumocfg"

        # Spawn dense continuous stream (enough to sustain >30s saturated discharge across widths up to 10.5m)
        n_vehicles = int(round(160 * (width_m / 3.5)))
        lines = [
            "<routes>",
            build_vtype_xml(data),
            '    <route id="r_NS" edges="N_in S_out"/>',
            '    <route id="r_NE" edges="N_in E_out"/>',
            '    <route id="r_NW" edges="N_in W_out"/>',
        ]
        for i in range(n_vehicles):
            c_name = rng.choices(cls_keys, weights=cls_weights, k=1)[0]
            sumo_id = vtypes[c_name]["sumo_id"]
            route_id = rng.choices(["r_NS", "r_NE", "r_NW"], weights=list(turn_weights), k=1)[0]
            dep_t = 0.05 * i
            lines.append(
                f'    <vehicle id="sat_{i}" type="{sumo_id}" route="{route_id}" '
                f'depart="{dep_t:.2f}" departLane="best" departPos="free" departSpeed="0"/>'
            )
        lines.append("</routes>")
        rou_path.write_text("\n".join(lines), encoding="utf-8")

        cfg_xml = f"""<configuration>
    <input>
        <net-file value="{net_spec.net_path.name}"/>
        <route-files value="{rou_path.name}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="120"/>
        <step-length value="0.5"/>
    </time>
    <processing>
        <lateral-resolution value="{net_spec.lateral_resolution_m}"/>
        <time-to-teleport value="-1"/>
    </processing>
</configuration>
"""
        cfg_path.write_text(cfg_xml, encoding="utf-8")

        try:
            libsumo.close()
        except Exception:
            pass
        libsumo.start([sumo_bin, "-c", str(cfg_path), "--seed", str(seed), "--no-step-log", "true", "--no-warnings", "true"])
        try:
            links = libsumo.trafficlight.getControlledLinks("J0")
            n_links = len(links)
            n_green = "".join(
                "G" if (grp and any(c[0].startswith("N_in_") for c in grp)) else "r"
                for grp in links
            )
            all_red = "r" * n_links
            edge_len = float(libsumo.lane.getLength("N_in_0"))

            # Phase 1: Red hold to accumulate queue & allow 2W lateral seepage to stop line
            libsumo.trafficlight.setRedYellowGreenState("J0", all_red)
            for _ in range(int(round(red_hold_sec / 0.5))):
                libsumo.simulationStep()

            # Measure frontal 2W/3W seepage ratio in Zone 1 (0..15m behind stop line) vs total queued 2W/3W
            queued_ids = list(libsumo.edge.getLastStepVehicleIDs("N_in"))
            total_2w3w = 0
            front_2w3w = 0
            for vid in queued_ids:
                vt = libsumo.vehicle.getTypeID(vid)
                if vt in ("moto_2w", "auto_3w"):
                    total_2w3w += 1
                    pos = float(libsumo.vehicle.getLanePosition(vid))
                    if edge_len - pos <= 25.0:
                        front_2w3w += 1
            seep_ratio = float(front_2w3w) / float(max(1, total_2w3w))

            # Phase 2: Switch North to GREEN; discard first 2.0s startup lost time, measure steady queue discharge
            libsumo.trafficlight.setRedYellowGreenState("J0", n_green)
            for _ in range(4):  # 2.0s startup
                libsumo.simulationStep()

            prev_ids = set(libsumo.edge.getLastStepVehicleIDs("N_in"))
            # Map every vehicle's PCU as it traverses N_in
            seen_pcu: Dict[str, float] = {
                vid: pcu_map.get(libsumo.vehicle.getTypeID(vid), 1.0) for vid in prev_ids
            }
            discharged_pcu = 0.0
            discharged_count = 0
            co2_sum = 0.0
            pmx_sum = 0.0
            measured_steps = 0
            total_green_steps = int(round(green_measure_sec / 0.5))

            for _ in range(total_green_steps):
                libsumo.simulationStep()
                measured_steps += 1
                curr_ids = set(libsumo.edge.getLastStepVehicleIDs("N_in"))
                for vid in curr_ids:
                    if vid not in seen_pcu:
                        seen_pcu[vid] = pcu_map.get(libsumo.vehicle.getTypeID(vid), 1.0)
                exited = prev_ids - curr_ids
                for vid in exited:
                    discharged_pcu += seen_pcu.get(vid, 1.0)
                    discharged_count += 1
                co2_sum += float(libsumo.edge.getCO2Emission("N_in"))
                pmx_sum += float(libsumo.edge.getPMxEmission("N_in"))
                prev_ids = curr_ids
                # Stop window early if queue drains below 6 vehicles so we measure saturated rate only
                if len(curr_ids) < max(4, int(width_m)):
                    break

            window_sec = max(0.5, measured_steps * 0.5)
            sumo_sf = discharged_pcu * (3600.0 / window_sec)
            indo_sf = indo_hcm_saturation_flow(width_m)
            rel_err = abs(sumo_sf - indo_sf) / max(1e-6, indo_sf)
            return WidthCalibrationResult(
                width_m=float(width_m),
                lateral_resolution_m=float(net_spec.lateral_resolution_m),
                indo_hcm_sf_pcu_hr=round(indo_sf, 2),
                sumo_sf_pcu_hr=round(sumo_sf, 2),
                rel_error=round(rel_err, 4),
                geh=round(geh_statistic(sumo_sf, indo_sf), 3),
                sqv=round(sqv_statistic(sumo_sf, indo_sf, scale_f=1000.0), 4),
                frontal_2w_seepage_ratio=round(seep_ratio, 4),
                discharged_vehicles=int(discharged_count),
                window_sec=round(window_sec, 2),
                mean_co2_mg_per_s=round(co2_sum / max(1, measured_steps), 2),
                mean_pmx_mg_per_s=round(pmx_sum / max(1, measured_steps), 3),
            )
        finally:
            libsumo.close()


def _worker_reload_task(args: Tuple[int, int, str]) -> Dict[str, Any]:
    """Executed inside an isolated OS process: 1 ``libsumo`` instance running ``n_episodes`` reloads."""
    from seepage_gen.sumo_env import SeepageLibsumoEnv

    worker_id, n_episodes, topology_id = args
    env = SeepageLibsumoEnv(
        topology_id=topology_id,
        sim_duration_sec=60.0,
        rl_dt_sec=10.0,
        seed=500 + worker_id * 100,
    )
    steps_run = 0
    t0 = time.perf_counter()
    try:
        for ep in range(n_episodes):
            _obs, info = env.reset(seed=1000 + worker_id * 100 + ep)
            done = False
            while not done:
                mask = info["action_mask"]
                if env.num_junctions == 1:
                    valid = [i for i, ok in enumerate(mask) if ok]
                    act: Any = valid[0] if valid else 0
                else:
                    act = [
                        next((i for i, ok in enumerate(row) if ok), 0)
                        for row in mask
                    ]
                _obs, _r, term, trunc, info = env.step(act)
                steps_run += 1
                done = term or trunc
    finally:
        rss_mb = get_process_rss_mb()
        env.close()
    return {
        "worker_id": worker_id,
        "episodes": n_episodes,
        "rl_steps": steps_run,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "rss_mb": round(rss_mb, 2),
    }


def run_parallel_reload_stress_test(
    num_workers: int = 4,
    episodes_per_worker: int = 25,
    topology_id: str = "E1_ISO_SYMM",
) -> Dict[str, Any]:
    """Verify ``num_workers`` OS processes execute ``num_workers * episodes_per_worker`` reloads safely."""
    tasks = [(w, episodes_per_worker, topology_id) for w in range(num_workers)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        worker_results = list(pool.map(_worker_reload_task, tasks))
    total_eps = sum(r["episodes"] for r in worker_results)
    total_rss_mb = sum(r["rss_mb"] for r in worker_results)
    return {
        "num_workers": num_workers,
        "total_episodes": total_eps,
        "total_worker_rss_mb": round(total_rss_mb, 2),
        "wall_sec": round(time.perf_counter() - t0, 3),
        "workers": worker_results,
    }


def run_phase0_gate(
    run_id: str = "v2_phase0_gate",
    widths_m: Sequence[float] = (3.5, 7.0),
    diagnostic_widths_m: Sequence[float] = (10.5,),
    lateral_resolution_m: float = 0.5,
    stress_workers: int = 4,
    stress_episodes_per_worker: int = 25,
    wandb_mode: str = "offline",
    overwrite_incomplete: bool = True,
) -> Dict[str, Any]:
    """Execute full Phase 0 gate and record versioned TensorBoard, W&B, DuckDB, and JSON outputs."""
    from seepagerl.v2 import V2RunContext, V2TelemetryLogger, format_monitoring_commands

    anchors = load_v2_anchors()
    cfg_snap = {
        "phase": "phase0_calibration_gate",
        "widths_m": list(widths_m),
        "diagnostic_widths_m": list(diagnostic_widths_m),
        "lateral_resolution_m": lateral_resolution_m,
        "stress_workers": stress_workers,
        "stress_episodes_per_worker": stress_episodes_per_worker,
    }
    ctx = V2RunContext(
        run_id=run_id,
        phase="phase0",
        command=f"python -m seepage_gen.calibration_gate --run-id {run_id}",
        config=cfg_snap,
        dataset_id="phase0_calib_probe",
        overwrite_incomplete=overwrite_incomplete,
    )
    logger = V2TelemetryLogger(ctx, wandb_mode=wandb_mode, tags=("v2", "phase0"))
    try:
        width_results: List[WidthCalibrationResult] = []
        for idx, w in enumerate(widths_m):
            # Average across 3 seeds per primary operating width
            seed_runs = [
                measure_sumo_saturation_flow(
                    width_m=float(w),
                    lateral_resolution_m=lateral_resolution_m,
                    seed=42 + s,
                    anchors=anchors,
                )
                for s in range(3)
            ]
            avg_sf = sum(r.sumo_sf_pcu_hr for r in seed_runs) / len(seed_runs)
            avg_rs = sum(r.frontal_2w_seepage_ratio for r in seed_runs) / len(seed_runs)
            indo_sf = seed_runs[0].indo_hcm_sf_pcu_hr
            res = WidthCalibrationResult(
                width_m=float(w),
                lateral_resolution_m=float(lateral_resolution_m),
                indo_hcm_sf_pcu_hr=indo_sf,
                sumo_sf_pcu_hr=round(avg_sf, 2),
                rel_error=round(abs(avg_sf - indo_sf) / max(1e-6, indo_sf), 4),
                geh=round(geh_statistic(avg_sf, indo_sf), 3),
                sqv=round(sqv_statistic(avg_sf, indo_sf, scale_f=1000.0), 4),
                frontal_2w_seepage_ratio=round(avg_rs, 4),
                discharged_vehicles=int(round(sum(r.discharged_vehicles for r in seed_runs) / len(seed_runs))),
                window_sec=seed_runs[0].window_sec,
                mean_co2_mg_per_s=round(sum(r.mean_co2_mg_per_s for r in seed_runs) / len(seed_runs), 2),
                mean_pmx_mg_per_s=round(sum(r.mean_pmx_mg_per_s for r in seed_runs) / len(seed_runs), 3),
            )
            width_results.append(res)
            logger.log_scalars(
                step=idx,
                metrics={
                    "phase0/sumo_sf_pcu_hr": res.sumo_sf_pcu_hr,
                    "phase0/indo_hcm_sf_pcu_hr": res.indo_hcm_sf_pcu_hr,
                    "phase0/rel_error": res.rel_error,
                    "phase0/geh": res.geh,
                    "phase0/sqv": res.sqv,
                    "phase0/frontal_2w_seepage_ratio": res.frontal_2w_seepage_ratio,
                },
            )

        diag_results = [
            measure_sumo_saturation_flow(
                width_m=float(w),
                lateral_resolution_m=lateral_resolution_m,
                seed=42,
                anchors=anchors,
            )
            for w in diagnostic_widths_m
        ]

        stress_summary = run_parallel_reload_stress_test(
            num_workers=stress_workers,
            episodes_per_worker=stress_episodes_per_worker,
        )
        tol = float(anchors["indo_hcm_2017"]["tolerance_fraction"])
        sqv_min = float(anchors["empirical_literature_moments"]["validation_thresholds"]["sqv_min"])
        geh_max = float(anchors["empirical_literature_moments"]["validation_thresholds"]["geh_max"])

        max_rel_err = max(r.rel_error for r in width_results)
        min_sqv = min(r.sqv for r in width_results)
        geh_pass_frac = sum(1 for r in width_results if r.geh < geh_max) / max(1, len(width_results))
        min_seep = min(r.frontal_2w_seepage_ratio for r in width_results)

        gate_passed = bool(
            max_rel_err <= tol
            and min_sqv >= sqv_min
            and geh_pass_frac >= 0.85
            and min_seep > 0.0
            and stress_summary["total_episodes"] == stress_workers * stress_episodes_per_worker
            and stress_summary["total_worker_rss_mb"] < 3500.0
        )

        report = {
            "run_id": run_id,
            "gate_passed": gate_passed,
            "max_rel_error": max_rel_err,
            "min_sqv": min_sqv,
            "geh_pass_fraction": geh_pass_frac,
            "min_frontal_2w_seepage_ratio": min_seep,
            "width_results": [asdict(r) for r in width_results],
            "diagnostic_width_results": [asdict(r) for r in diag_results],
            "stress_summary": stress_summary,
            "monitoring_commands": format_monitoring_commands(run_id=run_id),
        }
        ctx.write_json_artifact("phase0_calibration_report.json", report)
        ctx.finalize(
            summary_metrics={
                "eval_iqm_att": float("nan"),
                "w95_sec": float("nan"),
                "spillback_rate": 0.0,
                "cm_violation": 0.0,
                "gate_passed": gate_passed,
                "max_rel_error": max_rel_err,
                "min_sqv": min_sqv,
            },
            status="completed",
            extra={"stress_summary": stress_summary},
        )
        return report
    finally:
        logger.close()


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run SeepageRL v2 Phase 0 calibration & multi-worker gate.")
    parser.add_argument("--run-id", default="v2_phase0_gate")
    parser.add_argument("--lat-res", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--episodes-per-worker", type=int, default=25)
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="offline")
    args = parser.parse_args()

    out = run_phase0_gate(
        run_id=args.run_id,
        lateral_resolution_m=args.lat_res,
        stress_workers=args.workers,
        stress_episodes_per_worker=args.episodes_per_worker,
        wandb_mode=args.wandb_mode,
    )
    print(json.dumps(out, indent=2))
