"""Reproducible seed partitions and run protocol configuration (`Phase E2`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from config import TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS
from seepagerl.config.schema import SeedPartitionConfig
from seepagerl.control.objectives import V6_CANONICAL_PROFILES


@dataclass(frozen=True)
class ExperimentProtocolConfig:
    """Immutable seed, budget, horizon, and training-replicate specification."""

    run_id: str
    num_train_episodes: int = 800
    train_sim_duration_sec: float = 600.0
    eval_sim_duration_sec: float = 900.0
    eval_warmup_sec: float = 120.0
    train_seed_offsets: Tuple[int, ...] = (0, 1, 2)
    train_seeds: Tuple[int, ...] = tuple(TRAIN_SEEDS)
    val_seeds: Tuple[int, ...] = tuple(VAL_SEEDS)
    test_seeds: Tuple[int, ...] = tuple(TEST_SEEDS)
    scenarios: Tuple[str, ...] = (
        "S1_2W_SURGE",
        "S2_BALANCED",
        "S3_FREIGHT",
        "S4_REGIME_SHIFT",
        "S5_OVERLOAD_STRESS",
    )
    train_scenarios: Tuple[str, ...] = (
        "S1_2W_SURGE",
        "S2_BALANCED",
        "S3_FREIGHT",
        "S4_REGIME_SHIFT",
    )
    profiles: Tuple[str, ...] = tuple(V6_CANONICAL_PROFILES.keys())
    sumo_cross_seeds: Tuple[int, ...] = (1, 2, 3)
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")
        SeedPartitionConfig(
            train_seeds=self.train_seeds,
            val_seeds=self.val_seeds,
            test_seeds=self.test_seeds,
        )
        if self.num_train_episodes <= 0 or self.eval_sim_duration_sec <= self.eval_warmup_sec:
            raise ValueError("Invalid training episodes or evaluation duration/warmup")
        if not self.train_seed_offsets:
            raise ValueError("At least one independent training seed replicate is required")
