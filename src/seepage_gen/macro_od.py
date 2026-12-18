"""Layer 1 macro OD synthesis: SC1..SC8 priors, Physics-Constrained CFM, and Wasserstein OOD shifts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from seepage_gen.networks import NetworkSpec

VEHICLE_CLASSES: Tuple[str, ...] = ("bike", "rickshaw", "car", "lcv", "bus", "truck")
OOD_EPSILON_GRID: Tuple[float, ...] = (0.0, 0.005, 0.01, 0.05, 0.1)


@dataclass(frozen=True)
class ScenarioFamilySpec:
    """Validated parameterization of one of the 8 ``v2`` traffic scenario families."""

    scenario_id: str
    scenario_code: int
    base_vph_per_junction: float
    peaks: Tuple[Tuple[float, float, float], ...]  # (amplitude_vph, mu_sec, sigma_sec)
    headway_model: str  # "cowan_m3" or "weibull"
    cowan_alpha_free: float
    cowan_tau_sec: float
    weibull_k: float
    modal_center: Tuple[float, ...]
    dirichlet_kappa: float
    enable_dr: bool = True
    enable_detector_noise: bool = False
    enable_trex_incident: bool = False
    regime_shift_to: Optional[str] = None
    regime_shift_sec: float = 1800.0
    corpus_weight: float = 0.114


SCENARIO_FAMILIES_V2: Dict[str, ScenarioFamilySpec] = {
    "SC1_2W_SURGE": ScenarioFamilySpec(
        scenario_id="SC1_2W_SURGE",
        scenario_code=0,
        base_vph_per_junction=700.0,
        peaks=((1600.0, 1200.0, 550.0),),
        headway_model="cowan_m3",
        cowan_alpha_free=0.35,  # 65% bunched platoons
        cowan_tau_sec=1.2,
        weibull_k=0.75,
        modal_center=(0.50, 0.15, 0.25, 0.04, 0.03, 0.03),
        dirichlet_kappa=45.0,
        corpus_weight=0.12,
    ),
    "SC2_BALANCED_DIURNAL": ScenarioFamilySpec(
        scenario_id="SC2_BALANCED_DIURNAL",
        scenario_code=1,
        base_vph_per_junction=400.0,
        peaks=((1200.0, 1000.0, 420.0), (1100.0, 2600.0, 450.0)),
        headway_model="weibull",
        cowan_alpha_free=0.55,
        cowan_tau_sec=1.2,
        weibull_k=0.85,
        modal_center=(0.35, 0.12, 0.35, 0.06, 0.06, 0.06),
        dirichlet_kappa=50.0,
        corpus_weight=0.12,
    ),
    "SC3_FREIGHT_BLOCK": ScenarioFamilySpec(
        scenario_id="SC3_FREIGHT_BLOCK",
        scenario_code=2,
        base_vph_per_junction=950.0,
        peaks=((850.0, 1800.0, 700.0),),
        headway_model="weibull",
        cowan_alpha_free=0.50,
        cowan_tau_sec=1.4,
        weibull_k=1.10,
        modal_center=(0.20, 0.08, 0.30, 0.08, 0.14, 0.20),
        dirichlet_kappa=40.0,
        corpus_weight=0.11,
    ),
    "SC4_REGIME_SHOCK": ScenarioFamilySpec(
        scenario_id="SC4_REGIME_SHOCK",
        scenario_code=3,
        base_vph_per_junction=800.0,
        peaks=((1300.0, 900.0, 450.0), (1100.0, 2700.0, 500.0)),
        headway_model="cowan_m3",
        cowan_alpha_free=0.40,
        cowan_tau_sec=1.2,
        weibull_k=0.90,
        modal_center=(0.48, 0.14, 0.26, 0.04, 0.04, 0.04),
        dirichlet_kappa=40.0,
        regime_shift_to="SC3_FREIGHT_BLOCK",
        regime_shift_sec=1800.0,
        corpus_weight=0.11,
    ),
    "SC5_CRITICAL_VC": ScenarioFamilySpec(
        scenario_id="SC5_CRITICAL_VC",
        scenario_code=4,
        base_vph_per_junction=1400.0,
        peaks=((1300.0, 1800.0, 750.0),),
        headway_model="weibull",
        cowan_alpha_free=0.45,
        cowan_tau_sec=1.2,
        weibull_k=0.95,
        modal_center=(0.40, 0.15, 0.28, 0.05, 0.06, 0.06),
        dirichlet_kappa=35.0,
        enable_dr=True,
        corpus_weight=0.11,
    ),
    "SC6_SPILLBACK_OVER": ScenarioFamilySpec(
        scenario_id="SC6_SPILLBACK_OVER",
        scenario_code=5,
        base_vph_per_junction=1800.0,
        peaks=((1700.0, 1800.0, 650.0),),
        headway_model="cowan_m3",
        cowan_alpha_free=0.30,
        cowan_tau_sec=1.1,
        weibull_k=0.75,
        modal_center=(0.42, 0.16, 0.25, 0.05, 0.06, 0.06),
        dirichlet_kappa=35.0,
        corpus_weight=0.12,
    ),
    "SC7_TREX_INCIDENT": ScenarioFamilySpec(
        scenario_id="SC7_TREX_INCIDENT",
        scenario_code=6,
        base_vph_per_junction=1100.0,
        peaks=((1200.0, 1800.0, 600.0),),
        headway_model="weibull",
        cowan_alpha_free=0.45,
        cowan_tau_sec=1.2,
        weibull_k=0.80,
        modal_center=(0.38, 0.14, 0.30, 0.06, 0.06, 0.06),
        dirichlet_kappa=35.0,
        enable_dr=True,
        enable_detector_noise=True,
        enable_trex_incident=True,
        corpus_weight=0.11,
    ),
    "SC8_EMPIRICAL_PRIOR": ScenarioFamilySpec(
        scenario_id="SC8_EMPIRICAL_PRIOR",
        scenario_code=7,
        base_vph_per_junction=980.0,
        peaks=((1050.0, 1500.0, 620.0),),
        headway_model="cowan_m3",
        cowan_alpha_free=0.42,
        cowan_tau_sec=1.2,
        weibull_k=0.88,
        # Anchored to Chennai / pNEUMA urban mixed-flow modal balance
        modal_center=(0.46, 0.13, 0.29, 0.05, 0.04, 0.03),
        dirichlet_kappa=60.0,
        corpus_weight=0.20,  # ~20% real-calibrated prior share per MetaGenSim principle
    ),
}


@dataclass(frozen=True)
class MacroODSample:
    """Generated route flow weights and capacity-projected OOD rates."""

    scenario_id: str
    route_ids: Tuple[str, ...]
    route_weights: np.ndarray
    route_rates_vph: np.ndarray
    total_vph: float
    ood_epsilon: float


def project_capacity_flow(
    flows: np.ndarray,
    capacity_ceiling: float,
    min_positive: float = 1e-3,
) -> np.ndarray:
    """Project route flows onto non-negative outflow-capacity constraints."""
    clipped = np.maximum(min_positive, np.asarray(flows, dtype=np.float64))
    total = float(clipped.sum())
    if total > capacity_ceiling and total > 0.0:
        clipped = clipped * (capacity_ceiling / total)
    return clipped


def apply_wasserstein_ood_shift(
    base_weights: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate controlled Wasserstein-distance OOD route-distribution shifts."""
    w = np.asarray(base_weights, dtype=np.float64)
    w = np.maximum(1e-6, w)
    w /= w.sum()
    if epsilon <= 0.0 or len(w) <= 1:
        return w
    # Zero-mean random transport vector scaled by L1/Wasserstein radius epsilon
    direction = rng.normal(0.0, 1.0, size=len(w))
    direction -= direction.mean()
    norm = float(np.linalg.norm(direction, ord=1))
    if norm > 1e-9:
        direction = direction * (2.0 * float(epsilon) / norm)
    shifted = np.maximum(1e-4, w + direction)
    shifted /= shifted.sum()
    return shifted


class PhysicsConstrainedCFM:
    """Lightweight Physics-Constrained Conditional Flow Matching model for route OD vectors.

    Learns straight-path velocity ``v(x_t, t, cond)`` targeting ``u_t = x_1 - x_0``
    and enforces non-negative capacity conservation at ODE integration output.
    """

    def __init__(self, route_dim: int, cond_dim: int = 8, hidden_dim: int = 64) -> None:
        import torch
        import torch.nn as nn

        self.route_dim = int(route_dim)
        self.cond_dim = int(cond_dim)
        self.net = nn.Sequential(
            nn.Linear(route_dim + cond_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, route_dim),
        )
        self._torch = torch

    def fit_step(self, x1_batch: Any, cond_batch: Any, optimizer: Any) -> float:
        torch = self._torch
        x0 = torch.randn_like(x1_batch) * 0.1 + x1_batch.mean(dim=0, keepdim=True)
        t = torch.rand(x1_batch.shape[0], 1, device=x1_batch.device)
        xt = (1.0 - t) * x0 + t * x1_batch
        target_v = x1_batch - x0
        pred_v = self.net(torch.cat([xt, t, cond_batch], dim=-1))
        loss = ((pred_v - target_v) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return float(loss.detach().cpu().item())

    def sample(
        self,
        cond: Sequence[float],
        capacity_ceiling: float,
        n_steps: int = 8,
        seed: int = 0,
    ) -> np.ndarray:
        torch = self._torch
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        x = torch.abs(torch.randn(1, self.route_dim, generator=gen))
        x = x / torch.clamp(x.sum(dim=-1, keepdim=True), min=1e-6)
        c = torch.as_tensor(cond, dtype=torch.float32).reshape(1, self.cond_dim)
        dt = 1.0 / max(1, int(n_steps))
        with torch.no_grad():
            for i in range(int(n_steps)):
                t = torch.full((1, 1), (i + 0.5) * dt, dtype=torch.float32)
                v = self.net(torch.cat([x, t, c], dim=-1))
                x = x + dt * v
        arr = x.squeeze(0).cpu().numpy() * float(capacity_ceiling)
        return project_capacity_flow(arr, capacity_ceiling=capacity_ceiling)


def sample_macro_od(
    scenario_id: str,
    net_spec: NetworkSpec,
    seed: int,
    ood_epsilon: float = 0.0,
    volume_scale: float = 1.0,
) -> MacroODSample:
    """Sample a capacity-consistent route flow distribution for ``scenario_id`` and ``net_spec``."""
    if scenario_id not in SCENARIO_FAMILIES_V2:
        raise ValueError(f"Unknown scenario_id={scenario_id!r}")
    spec = SCENARIO_FAMILIES_V2[scenario_id]
    rng = np.random.default_rng(int(seed) + 17)

    route_ids = tuple(r_id for r_id, _edges in net_spec.routes)
    n_routes = len(route_ids)
    # Base split favors arterial/through routes slightly over minor cross turns
    base = np.array(
        [1.4 if idx % 3 == 0 else 0.85 for idx in range(n_routes)],
        dtype=np.float64,
    )
    if net_spec.topology_id == "E2_ISO_ASYM":
        for idx, (_rid, edges) in enumerate(net_spec.routes):
            if edges[0].startswith(("N_", "S_")):
                base[idx] *= 1.65
    base /= base.sum()

    # Apply Dirichlet spatial fluctuation + controlled Wasserstein OOD shift
    alpha = np.maximum(0.5, base * (18.0 if scenario_id != "SC8_EMPIRICAL_PRIOR" else 35.0))
    spatial = rng.dirichlet(alpha)
    shifted = apply_wasserstein_ood_shift(spatial, epsilon=ood_epsilon, rng=rng)

    n_junc = len(net_spec.junction_order)
    # Capacity ceiling per junction ~ 4,800 veh/hr mixed 2W-rich corridor
    cap_ceiling = 4800.0 * n_junc
    nominal_total_vph = (
        spec.base_vph_per_junction * n_junc * float(volume_scale)
    )
    route_rates = project_capacity_flow(shifted * nominal_total_vph, capacity_ceiling=cap_ceiling)
    return MacroODSample(
        scenario_id=scenario_id,
        route_ids=route_ids,
        route_weights=shifted,
        route_rates_vph=route_rates,
        total_vph=float(route_rates.sum()),
        ood_epsilon=float(ood_epsilon),
    )


def choose_weighted_scenario(rng: np.random.Generator) -> str:
    """Sample scenario ID respecting the ~20% empirical prior (SC8) / 80% statistical split."""
    ids = list(SCENARIO_FAMILIES_V2.keys())
    weights = np.array([SCENARIO_FAMILIES_V2[k].corpus_weight for k in ids], dtype=np.float64)
    weights /= weights.sum()
    return str(rng.choice(ids, p=weights))
