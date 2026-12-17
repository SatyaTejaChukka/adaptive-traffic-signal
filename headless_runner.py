"""
Compatibility wrapper and training engine for SeepageRL (`Seepage-Pairwise-FRAP-EDF`).

Phase C1 moved the core 1-second simulation engine, arrivals, 3-stage discharge,
cohort metrics accounting, and policy observation assembly into modular
`seepagerl.environment.*` components while preserving `HeadlessTrafficEnv`,
`QueuedVehicle`, `EpisodeMetrics`, and `train_seepage_vector_agent` here cleanly.
"""

import os
import time
from typing import Any, Dict, List, Optional
import numpy as np

from config import (
    ACTION_SPACE,
    ALL_RED_DURATION,
    ALPHA_INIT,
    ALPHA_MIN,
    CANONICAL_PROFILES,
    ENABLE_STARVATION_MASK,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    GAMMA,
    MODEL_PATH,
    STARVATION_WAIT_THRESHOLD,
    TRAIN_SEEDS,
    YELLOW_DURATION,
)
from rl_agent import (
    DecomposedVectorQLearner,
    compute_starvation_mask,
    is_starvation_mask_active,
)
from seepagerl.environment import (
    EpisodeMetrics,
    QueuedVehicle,
    TrafficIntersectionSimulator,
)


class HeadlessTrafficEnv(TrafficIntersectionSimulator):
    """Unified 1-second simulation environment backed by :class:`TrafficIntersectionSimulator`."""


def train_seepage_vector_agent(
    num_episodes: int = 2500,
    sim_duration_sec: float = 900.0,
    save_path: str = MODEL_PATH,
    train_seed_offset: int = 0,
    enable_mask: bool = ENABLE_STARVATION_MASK,
    convergence_log_path: Optional[str] = None,
    verbose: bool = True,
) -> DecomposedVectorQLearner:
    """
    Trains the 4-profile Pairwise-FRAP DecomposedVectorQLearner uniformly across
    ALL 16 (scenario x canonical profile) pairs using disjoint TRAIN_SEEDS with
    coprime indexing so every profile receives balanced experience.
    """
    agent = DecomposedVectorQLearner(
        active_profile="balanced",
        alpha=ALPHA_INIT,
        alpha_min=ALPHA_MIN,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        agent_seed=10042 + train_seed_offset,
    )
    scenarios = ["S1_2W_SURGE", "S2_BALANCED", "S3_FREIGHT", "S4_REGIME_SHIFT"]
    profiles = list(CANONICAL_PROFILES.keys())
    convergence_rows: List[Dict[str, Any]] = []

    start_time = time.time()
    for ep in range(1, num_episodes + 1):
        scen = scenarios[((ep - 1) // len(profiles)) % len(scenarios)]
        prof_name = profiles[(ep - 1) % len(profiles)]
        agent.set_active_profile(prof_name)

        seed_idx = ((ep - 1) * 13 + train_seed_offset * 197) % len(TRAIN_SEEDS)
        seed = TRAIN_SEEDS[seed_idx]
        env = HeadlessTrafficEnv(
            sim_duration_sec=sim_duration_sec,
            warmup_sec=0.0,
            seed=seed,
            scenario_id=scen,
        )
        state, telemetry = env.get_state_and_telemetry()
        done = False
        ep_td_norms: List[float] = []
        ep_reward_sum = np.zeros(3, dtype=np.float64)

        while not done:
            mask = compute_starvation_mask(
                wait_by_approach=telemetry["wait_by_approach"],
                t_clear_by_approach=telemetry["t_clear_by_approach"],
                q_count_by_approach={a: sum(c.values()) for a, c in telemetry["approach_counts"].items()},
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=enable_mask,
                current_phase=state[4],
            )
            action, _ = agent.select_action(state, mask, training=True, telemetry=telemetry)
            prev_phase = state[4]
            q_counts_now = {a: sum(c.values()) for a, c in telemetry["approach_counts"].items()}
            next_state, reward_vec, done, next_telemetry = env.step(
                action,
                mask_active=is_starvation_mask_active(mask, q_counts_now),
                active_profile=agent.active_profile,
            )
            ep_reward_sum += reward_vec

            next_mask = compute_starvation_mask(
                wait_by_approach=next_telemetry["wait_by_approach"],
                t_clear_by_approach=next_telemetry["t_clear_by_approach"],
                q_count_by_approach={a: sum(c.values()) for a, c in next_telemetry["approach_counts"].items()},
                w_max=STARVATION_WAIT_THRESHOLD,
                enable_mask=enable_mask,
                current_phase=next_state[4],
            )

            elapsed_dt = env.last_step_dt if env.last_step_dt > 0.0 else (
                float(ACTION_SPACE[action][2])
                + (float(YELLOW_DURATION + ALL_RED_DURATION) if ACTION_SPACE[action][1] != prev_phase else 0.0)
            )
            td_norms = agent.update(
                state,
                action,
                reward_vec,
                next_state,
                next_mask,
                elapsed_dt,
                telemetry=telemetry,
                next_telemetry=next_telemetry,
                done=done,
            )
            ep_td_norms.append(float(np.mean(list(td_norms.values()))))
            state, telemetry = next_state, next_telemetry

        if agent.epsilon > EPSILON_MIN:
            agent.epsilon = max(EPSILON_MIN, agent.epsilon * EPSILON_DECAY)

        metrics = env.get_episode_metrics()
        convergence_rows.append({
            "episode": ep,
            "scenario": scen,
            "profile": prof_name,
            "mean_td_norm": round(float(np.mean(ep_td_norms)) if ep_td_norms else 0.0, 4),
            "mean_delay": round(metrics.mean_delay_uncensored_sec, 3),
            "throughput": round(metrics.throughput_veh_per_sec, 4),
            "states_visited": len(agent.q_bank["balanced"]),
            "epsilon": round(agent.epsilon, 4),
            "reward_commuter": round(float(ep_reward_sum[0]), 2),
            "reward_fairness": round(float(ep_reward_sum[1]), 2),
            "reward_freight": round(float(ep_reward_sum[2]), 2),
        })

        if verbose and (ep % 250 == 0 or ep == num_episodes):
            elapsed = time.time() - start_time
            print(
                f"Episode {ep:4d}/{num_episodes} | Eps={agent.epsilon:.3f} | "
                f"Legs={len(agent.q_bank['balanced'])} Pairs={len(agent.pair_bank['balanced'])} | "
                f"TD={convergence_rows[-1]['mean_td_norm']:.3f} | Time={elapsed:.1f}s"
            )

    metadata = {
        "num_episodes": num_episodes,
        "sim_duration_sec": sim_duration_sec,
        "train_seed_range": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
        "train_seed_offset": train_seed_offset,
        "enable_mask": enable_mask,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    agent.save(save_path, metadata=metadata)
    if verbose:
        print(f"Saved 4-profile Pairwise-FRAP vector Q-bank to {save_path}")

    if convergence_log_path is not None:
        import pandas as pd
        os.makedirs(os.path.dirname(os.path.abspath(convergence_log_path)), exist_ok=True)
        pd.DataFrame(convergence_rows).to_csv(convergence_log_path, index=False)

    return agent


__all__ = [
    "EpisodeMetrics",
    "HeadlessTrafficEnv",
    "QueuedVehicle",
    "train_seepage_vector_agent",
]


if __name__ == "__main__":
    train_seepage_vector_agent(
        num_episodes=2500,
        convergence_log_path="experiments/training_convergence.csv",
        verbose=True,
    )
