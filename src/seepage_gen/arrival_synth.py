"""Layer 2 statistical arrivals: NHPP Lewis-Shedler thinning, Cowan M3, Weibull, Dirichlet, DR & T-REX."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate

from seepage_gen.macro_od import (
    SCENARIO_FAMILIES_V2,
    VEHICLE_CLASSES,
    MacroODSample,
    ScenarioFamilySpec,
    sample_macro_od,
)
from seepage_gen.networks import NetworkSpec, load_v2_anchors


def nhpp_rate_vph(
    t_sec: np.ndarray | float,
    base_vph: float,
    peaks: Sequence[Tuple[float, float, float]],
) -> np.ndarray:
    """Evaluate Non-Homogeneous Poisson arrival intensity ``lambda(t)`` in veh/hr."""
    t_arr = np.asarray(t_sec, dtype=np.float64)
    rate = np.full_like(t_arr, float(base_vph), dtype=np.float64)
    for amp_vph, mu_sec, sigma_sec in peaks:
        rate = rate + float(amp_vph) * np.exp(-0.5 * ((t_arr - float(mu_sec)) / float(sigma_sec)) ** 2)
    return np.maximum(0.0, rate)


def nhpp_expected_mean_vph(
    duration_sec: float,
    base_vph: float,
    peaks: Sequence[Tuple[float, float, float]],
) -> float:
    """Compute exact analytical time-averaged intensity over ``[0, duration_sec]``."""
    val, _err = integrate.quad(
        lambda t: float(nhpp_rate_vph(t, base_vph, peaks)),
        0.0,
        float(duration_sec),
    )
    return float(val / max(1e-9, float(duration_sec)))


def sample_nhpp_lewis_shedler(
    duration_sec: float,
    base_vph: float,
    peaks: Sequence[Tuple[float, float, float]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample exact NHPP arrival timestamps (seconds) via Lewis-Shedler thinning."""
    grid = np.linspace(0.0, float(duration_sec), 2001)
    lambda_max_vps = float(np.max(nhpp_rate_vph(grid, base_vph, peaks))) / 3600.0
    if lambda_max_vps <= 0.0:
        return np.empty(0, dtype=np.float64)

    candidates: List[float] = []
    t = 0.0
    while t < duration_sec:
        t += float(rng.exponential(1.0 / lambda_max_vps))
        if t < duration_sec:
            candidates.append(t)
    if not candidates:
        return np.empty(0, dtype=np.float64)

    cand_arr = np.asarray(candidates, dtype=np.float64)
    accept_probs = (nhpp_rate_vph(cand_arr, base_vph, peaks) / 3600.0) / lambda_max_vps
    u = rng.random(len(cand_arr))
    return cand_arr[u <= accept_probs]


def weibull_theoretical_cv(k: float) -> float:
    """Exact theoretical coefficient of variation of Weibull(k) headways."""
    kf = float(k)
    g1 = math.gamma(1.0 + 1.0 / kf)
    g2 = math.gamma(1.0 + 2.0 / kf)
    return math.sqrt(max(0.0, (g2 / (g1 * g1)) - 1.0))


def sample_weibull_headways(
    n_samples: int,
    mean_headway_sec: float,
    k: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample Weibull(k) inter-arrival headways calibrated to exact mean ``mean_headway_sec``."""
    scale = float(mean_headway_sec) / math.gamma(1.0 + 1.0 / float(k))
    return scale * rng.weibull(float(k), size=int(n_samples))


def sample_cowan_m3_headways(
    q_veh_per_sec: float,
    alpha_free: float,
    tau_min_sec: float,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample Cowan M3 (1975) bunched-platoon + free-flow headways with exact mean ``1/q``."""
    q = float(q_veh_per_sec)
    alpha = float(alpha_free)
    tau = float(tau_min_sec)
    if q <= 0.0:
        raise ValueError(f"q_veh_per_sec must be > 0, got {q}")
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha_free must lie in (0, 1], got {alpha}")
    if tau * q >= 1.0:
        raise ValueError(f"Infeasible Cowan M3 parameters: tau*q={tau * q:.4f} >= 1.0")

    lam = (alpha * q) / (1.0 - tau * q)
    is_free = rng.random(int(n_samples)) < alpha
    headways = np.full(int(n_samples), tau, dtype=np.float64)
    n_free = int(is_free.sum())
    if n_free > 0:
        headways[is_free] = tau + rng.exponential(1.0 / lam, size=n_free)
    return headways


def sample_dirichlet_modal_mix(
    center_probs: Sequence[float],
    concentration_kappa: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample perturbed modal probabilities around ``center_probs``."""
    p = np.asarray(center_probs, dtype=np.float64)
    p = np.maximum(1e-4, p)
    p /= p.sum()
    return rng.dirichlet(np.maximum(0.25, p * float(concentration_kappa)))


def _modulated_headway_timestamps(
    duration_sec: float,
    spec: ScenarioFamilySpec,
    n_junctions: int,
    volume_scale: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate arrival timestamps combining NHPP wave rate with Cowan M3 / Weibull dispersion."""
    # First draw total intensity envelope via NHPP Lewis-Shedler thinning
    base_vph = spec.base_vph_per_junction * n_junctions * volume_scale
    peaks = tuple((amp * n_junctions * volume_scale, mu, sig) for amp, mu, sig in spec.peaks)
    nhpp_times = sample_nhpp_lewis_shedler(duration_sec, base_vph, peaks, rng)
    n_target = max(12, len(nhpp_times))

    # Re-shape local inter-arrival spacing around mean rate via Cowan M3 or Weibull
    mean_rate_vps = max(0.05, n_target / max(1.0, float(duration_sec)))
    mean_h = 1.0 / mean_rate_vps
    if spec.headway_model == "cowan_m3":
        # Keep tau feasible relative to mean_h
        tau_eff = min(spec.cowan_tau_sec, 0.7 * mean_h)
        raw_h = sample_cowan_m3_headways(
            q_veh_per_sec=mean_rate_vps,
            alpha_free=spec.cowan_alpha_free,
            tau_min_sec=tau_eff,
            n_samples=n_target,
            rng=rng,
        )
    else:
        raw_h = sample_weibull_headways(
            n_samples=n_target,
            mean_headway_sec=mean_h,
            k=spec.weibull_k,
            rng=rng,
        )

    # Weight headways inversely to instantaneous NHPP intensity so rush surges keep peak density
    cum_uniform = np.cumsum(raw_h)
    if cum_uniform[-1] > 0.0:
        cum_uniform = cum_uniform * (float(duration_sec) / cum_uniform[-1])
    rates_at_t = nhpp_rate_vph(cum_uniform, base_vph, peaks)
    inv_weight = (np.mean(rates_at_t) + 1e-6) / (rates_at_t + 1e-6)
    mod_h = np.maximum(0.05, raw_h * inv_weight)
    ts = np.cumsum(mod_h)
    if ts[-1] > 0.0:
        ts = ts * (float(duration_sec) * 0.995 / ts[-1])
    eff_h = np.diff(np.concatenate([[0.0], ts]))
    return ts, eff_h


@dataclass(frozen=True)
class SynthesizedEpisodeSpec:
    """Metadata and QA statistics for one synthesized SUMO ``.rou.xml`` episode."""

    scenario_id: str
    topology_id: str
    seed: int
    route_path: Path
    vehicle_count: int
    mean_headway_sec: float
    headway_cv: float
    modal_counts: Dict[str, int]
    car_following_model: str
    volume_scale: float
    ood_epsilon: float
    detector_noise: Dict[str, float]
    incidents: Tuple[Dict[str, Any], ...]
    macro_od: MacroODSample


def synthesize_episode_demand(
    scenario_id: str,
    net_spec: NetworkSpec,
    seed: int,
    out_route_path: Path,
    duration_sec: float = 3600.0,
    ood_epsilon: float = 0.0,
    anchors: Optional[Mapping[str, Any]] = None,
) -> SynthesizedEpisodeSpec:
    """Generate a full statistical + DR + T-REX ``.rou.xml`` file for one SUMO episode."""
    if scenario_id not in SCENARIO_FAMILIES_V2:
        raise ValueError(f"Unknown scenario_id={scenario_id!r}")
    spec = SCENARIO_FAMILIES_V2[scenario_id]
    data = dict(anchors) if anchors is not None else load_v2_anchors()
    vtypes = data["sumo_sublane_v2"]["vtypes"]
    rng = np.random.default_rng(int(seed))

    # LemgoRL Domain Randomization
    cf_model = "IDM" if (spec.enable_dr and rng.random() < 0.5) else "Krauss"
    volume_scale = float(rng.uniform(0.85, 1.18)) if spec.enable_dr else 1.0
    det_noise = (
        {
            "eta_queue": float(rng.uniform(0.0, 0.06)),
            "eta_wait": float(rng.uniform(0.0, 0.10)),
        }
        if spec.enable_detector_noise
        else {"eta_queue": 0.0, "eta_wait": 0.0}
    )

    # T-REX single-lane blockage event (5-10 min window)
    incidents: List[Dict[str, Any]] = []
    if spec.enable_trex_incident and duration_sec >= 120.0:
        first_j = net_spec.junctions[net_spec.junction_order[0]]
        in_eids = list(first_j.in_edges.values())
        chosen_eid = str(rng.choice(in_eids))
        inc_dur = float(rng.uniform(min(300.0, duration_sec * 0.25), min(600.0, duration_sec * 0.45)))
        t_start = float(rng.uniform(duration_sec * 0.15, max(duration_sec * 0.20, duration_sec - inc_dur - 30.0)))
        incidents.append({"lane_id": f"{chosen_eid}_0", "start_sec": round(t_start, 1), "end_sec": round(t_start + inc_dur, 1)})

    macro = sample_macro_od(
        scenario_id=scenario_id,
        net_spec=net_spec,
        seed=seed,
        ood_epsilon=ood_epsilon,
        volume_scale=volume_scale,
    )
    timestamps, headways = _modulated_headway_timestamps(
        duration_sec=duration_sec,
        spec=spec,
        n_junctions=len(net_spec.junction_order),
        volume_scale=volume_scale,
        rng=rng,
    )
    modal_pre = sample_dirichlet_modal_mix(spec.modal_center, spec.dirichlet_kappa, rng)
    modal_post = modal_pre
    if spec.regime_shift_to is not None:
        shift_spec = SCENARIO_FAMILIES_V2[spec.regime_shift_to]
        modal_post = sample_dirichlet_modal_mix(shift_spec.modal_center, shift_spec.dirichlet_kappa, rng)

    # Build <vType> XML respecting selected Krauss vs IDM car-following model
    vtype_lines: List[str] = []
    for _cls, vt in vtypes.items():
        tau_attr = f' tau="{vt["tau"]}"' if "tau" in vt else ""
        vtype_lines.append(
            f'    <vType id="{vt["sumo_id"]}" vClass="{vt["vClass"]}" '
            f'carFollowModel="{cf_model}" '
            f'emissionClass="{vt["emission_class"]}" color="{vt["gui_color"]}" '
            f'length="{vt["length_m"]}" width="{vt["width_m"]}" '
            f'minGap="{vt["minGap_m"]}" minGapLat="{vt["minGapLat_m"]}" '
            f'maxSpeed="{vt["maxSpeed_mps"]}" maxSpeedLat="{vt["maxSpeedLat_mps"]}" '
            f'latAlignment="{vt["latAlignment"]}" lcSublane="{vt["lcSublane"]}" '
            f'lcPushy="{vt["lcPushy"]}" lcAssertive="{vt["lcAssertive"]}" lcImpatience="{vt["lcImpatience"]}" '
            f'accel="{vt["accel_mps2"]}" decel="{vt["decel_mps2"]}" sigma="{vt["sigma"]}"{tau_attr}/>'
        )

    lines: List[str] = ["<routes>"] + vtype_lines
    for r_id, edges in net_spec.routes:
        lines.append(f'    <route id="{r_id}" edges="{" ".join(edges)}"/>')

    modal_counts = {c: 0 for c in VEHICLE_CLASSES}
    route_probs = macro.route_weights
    route_ids = macro.route_ids

    for idx, dep_t in enumerate(timestamps):
        m_probs = modal_post if (spec.regime_shift_to and dep_t >= spec.regime_shift_sec) else modal_pre
        cls_choice = str(rng.choice(VEHICLE_CLASSES, p=m_probs))
        modal_counts[cls_choice] += 1
        sumo_id = vtypes[cls_choice]["sumo_id"]
        r_choice = str(rng.choice(route_ids, p=route_probs))
        lines.append(
            f'    <vehicle id="v_{idx}" type="{sumo_id}" route="{r_choice}" '
            f'depart="{float(dep_t):.2f}" departLane="best" departPos="free" departSpeed="0"/>'
        )
    lines.append("</routes>")

    out_route_path = Path(out_route_path)
    out_route_path.parent.mkdir(parents=True, exist_ok=True)
    out_route_path.write_text("\n".join(lines), encoding="utf-8")

    mean_h = float(np.mean(headways)) if len(headways) > 0 else 0.0
    cv_h = float(np.std(headways) / mean_h) if mean_h > 1e-9 else 0.0
    return SynthesizedEpisodeSpec(
        scenario_id=scenario_id,
        topology_id=net_spec.topology_id,
        seed=int(seed),
        route_path=out_route_path,
        vehicle_count=int(len(timestamps)),
        mean_headway_sec=mean_h,
        headway_cv=cv_h,
        modal_counts=modal_counts,
        car_following_model=cf_model,
        volume_scale=volume_scale,
        ood_epsilon=float(ood_epsilon),
        detector_noise=det_noise,
        incidents=tuple(incidents),
        macro_od=macro,
    )
