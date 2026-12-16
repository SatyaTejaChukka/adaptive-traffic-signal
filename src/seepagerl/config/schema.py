"""
Validated configuration dataclasses with explicit physical units and fail-fast
bounds checking for Phase B2 package contracts.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, Mapping, Tuple

import config as root_cfg


def _check_finite_nonneg(name: str, val: float) -> None:
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")


def _check_finite_pos(name: str, val: float) -> None:
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")


def _check_prob_dict(name: str, probs: Mapping[str, float], tol: float = 1e-4) -> None:
    if not probs:
        raise ValueError(f"{name} must not be empty")
    total = 0.0
    for key, val in probs.items():
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"{name}[{key!r}] must lie in [0, 1], got {val!r}")
        total += float(val)
    if abs(total - 1.0) > tol:
        raise ValueError(f"{name} probabilities must sum to 1.0 (+/- {tol}), got {total:.6f}")


@dataclass(frozen=True)
class SeepagePhysicsConfig:
    """Unit-bearing parametric discharge configuration for SeepageRL."""

    s_burst_veh_per_sec: float = float(root_cfg.S_BURST)
    s_sat_pcu_per_sec: float = float(root_cfg.S_SAT)
    alpha_max: float = float(root_cfg.ALPHA_MAX)
    tau_seep_sec: float = float(root_cfg.TAU_SEEP)
    tau_lag_max_sec: float = float(root_cfg.TAU_LAG_MAX)
    lambda_hv: float = float(root_cfg.LAMBDA_HV)
    beta_block: float = float(root_cfg.BETA_BLOCK)
    stochastic_jitter: float = float(root_cfg.DEFAULT_STOCHASTIC_JITTER)
    pcu_weights: Dict[str, float] = field(default_factory=lambda: dict(root_cfg.PCU_WEIGHTS))

    def __post_init__(self) -> None:
        _check_finite_pos("s_burst_veh_per_sec", self.s_burst_veh_per_sec)
        _check_finite_pos("s_sat_pcu_per_sec", self.s_sat_pcu_per_sec)
        _check_finite_pos("tau_seep_sec", self.tau_seep_sec)
        _check_finite_nonneg("tau_lag_max_sec", self.tau_lag_max_sec)
        _check_finite_nonneg("lambda_hv", self.lambda_hv)
        _check_finite_nonneg("beta_block", self.beta_block)
        if not (0.0 <= self.alpha_max <= 1.0):
            raise ValueError(f"alpha_max must lie in [0, 1], got {self.alpha_max!r}")
        if not (0.0 <= self.stochastic_jitter <= 0.5):
            raise ValueError(f"stochastic_jitter must lie in [0, 0.5], got {self.stochastic_jitter!r}")
        for cls_name, pcu in self.pcu_weights.items():
            _check_finite_pos(f"pcu_weights[{cls_name}]", float(pcu))


@dataclass(frozen=True)
class SignalTimingConfig:
    """Validated protected single-approach timing constraints (in seconds)."""

    yellow_duration_sec: int = int(root_cfg.YELLOW_DURATION)
    all_red_duration_sec: int = int(root_cfg.ALL_RED_DURATION)
    green_mode_specs: Tuple[Tuple[int, int, bool, str], ...] = tuple(root_cfg.GREEN_MODE_SPECS)
    w_target_sec: float = float(root_cfg.STARVATION_WAIT_THRESHOLD)
    lookahead_margin_sec: float = float(root_cfg.STARVATION_LOOKAHEAD_MARGIN)

    def __post_init__(self) -> None:
        if self.yellow_duration_sec < 0 or self.all_red_duration_sec < 0:
            raise ValueError("Intergreen durations must be non-negative integers")
        if not self.green_mode_specs:
            raise ValueError("green_mode_specs must contain at least one timing mode")
        prev_max = 0
        for min_g, max_g, _, label in self.green_mode_specs:
            if min_g <= 0 or max_g < min_g:
                raise ValueError(f"Invalid green mode '{label}': min={min_g}, max={max_g}")
            if max_g <= prev_max:
                raise ValueError(f"green_mode_specs max durations must be strictly increasing at '{label}'")
            prev_max = max_g
        _check_finite_pos("w_target_sec", self.w_target_sec)
        _check_finite_nonneg("lookahead_margin_sec", self.lookahead_margin_sec)
        if self.lookahead_margin_sec >= self.w_target_sec:
            raise ValueError("lookahead_margin_sec must be strictly less than w_target_sec")


@dataclass(frozen=True)
class ApproachConflictConfig:
    """
    Validates protected phase-to-approach assignments so no single phase
    simultaneously activates conflicting intersections movements.
    """

    approaches: Tuple[str, ...] = tuple(root_cfg.APPROACH_ORDER)
    phase_active_map: Tuple[Tuple[str, ...], ...] = tuple((app,) for app in root_cfg.APPROACH_ORDER)
    conflict_pairs: Tuple[Tuple[str, str], ...] = (
        ("North", "South"),
        ("North", "East"),
        ("North", "West"),
        ("East", "West"),
        ("South", "East"),
        ("South", "West"),
    )

    def __post_init__(self) -> None:
        if len(self.approaches) != 4 or len(set(self.approaches)) != 4:
            raise ValueError(f"Expected 4 distinct approaches, got {self.approaches!r}")
        if not self.phase_active_map:
            raise ValueError("phase_active_map must not be empty")
        conflicts = {frozenset((a, b)) for a, b in self.conflict_pairs}
        for p_idx, active_group in enumerate(self.phase_active_map):
            if not active_group:
                raise ValueError(f"Phase {p_idx} has zero active approaches")
            for app in active_group:
                if app not in self.approaches:
                    raise ValueError(f"Phase {p_idx} references unknown approach {app!r}")
            for i in range(len(active_group)):
                for j in range(i + 1, len(active_group)):
                    if frozenset((active_group[i], active_group[j])) in conflicts:
                        raise ValueError(
                            f"Phase {p_idx} co-activates conflicting approaches "
                            f"{active_group[i]!r} and {active_group[j]!r}"
                        )


@dataclass(frozen=True)
class ScenarioConfig:
    """Validated demand and mix parameters for one traffic scenario."""

    scenario_id: str
    arrival_prob_ns_per_sec: float
    arrival_prob_ew_per_sec: float
    class_probs: Dict[str, float]
    turn_probs: Dict[str, float] = field(default_factory=lambda: dict(root_cfg.TURN_PROBABILITIES))
    target_vc: float = 0.70

    def __post_init__(self) -> None:
        if not self.scenario_id.strip():
            raise ValueError("scenario_id must not be empty")
        for name, val in (
            ("arrival_prob_ns_per_sec", self.arrival_prob_ns_per_sec),
            ("arrival_prob_ew_per_sec", self.arrival_prob_ew_per_sec),
        ):
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1], got {val!r}")
        _check_prob_dict(f"{self.scenario_id}.class_probs", self.class_probs)
        _check_prob_dict(f"{self.scenario_id}.turn_probs", self.turn_probs)
        _check_finite_nonneg(f"{self.scenario_id}.target_vc", self.target_vc)


@dataclass(frozen=True)
class SeedPartitionConfig:
    """Validates strict pairwise disjointness of train, validation, and test seeds."""

    train_seeds: Tuple[int, ...] = tuple(root_cfg.TRAIN_SEEDS)
    val_seeds: Tuple[int, ...] = tuple(root_cfg.VAL_SEEDS)
    test_seeds: Tuple[int, ...] = tuple(root_cfg.TEST_SEEDS)

    def __post_init__(self) -> None:
        if not self.train_seeds or not self.val_seeds or not self.test_seeds:
            raise ValueError("All seed partitions must be non-empty")
        s_tr, s_va, s_te = set(self.train_seeds), set(self.val_seeds), set(self.test_seeds)
        if not s_tr.isdisjoint(s_va) or not s_tr.isdisjoint(s_te) or not s_va.isdisjoint(s_te):
            raise ValueError("train_seeds, val_seeds, and test_seeds must be pairwise disjoint")


@dataclass(frozen=True)
class PreferenceWeightConfig:
    """Validated normalized Simplex^3 preference vector [w_commuter, w_fairness, w_freight]."""

    profile_name: str
    weights: Tuple[float, float, float]

    def __post_init__(self) -> None:
        if not self.profile_name.strip():
            raise ValueError("profile_name must not be empty")
        if len(self.weights) != 3:
            raise ValueError(f"Expected 3 weights, got {len(self.weights)}")
        for idx, w in enumerate(self.weights):
            _check_finite_nonneg(f"weights[{idx}]", float(w))
        total = sum(self.weights)
        if total <= 0.0:
            raise ValueError("Sum of preference weights must be strictly > 0")
        norm = tuple(float(w) / total for w in self.weights)
        object.__setattr__(self, "weights", norm)


def validate_runtime_config() -> Dict[str, object]:
    """Builds and validates all active root `config.py` settings against Phase B2 schemas."""
    physics = SeepagePhysicsConfig()
    timing = SignalTimingConfig()
    conflicts = ApproachConflictConfig()
    seeds = SeedPartitionConfig()
    scenarios = {
        scen_id: ScenarioConfig(
            scenario_id=scen_id,
            arrival_prob_ns_per_sec=float(cfg["arrival_prob_ns"]),
            arrival_prob_ew_per_sec=float(cfg["arrival_prob_ew"]),
            class_probs=dict(cfg["class_probs"]),
            target_vc=float(cfg.get("target_vc", 0.7)),
        )
        for scen_id, cfg in root_cfg.SCENARIO_CONFIGS.items()
    }
    profiles = {
        name: PreferenceWeightConfig(profile_name=name, weights=tuple(float(v) for v in vec))  # type: ignore[arg-type]
        for name, vec in root_cfg.CANONICAL_PROFILES.items()
    }
    return {
        "physics": physics,
        "timing": timing,
        "conflicts": conflicts,
        "seeds": seeds,
        "scenarios": scenarios,
        "profiles": profiles,
    }
