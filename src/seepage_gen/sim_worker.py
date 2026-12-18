"""Layer 3 isolated OS worker: behavior tiers, Cal-QL MC returns, and shard collection (`libsumo`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import GREEN_MODE_SPECS
from seepage_gen.arrival_synth import SynthesizedEpisodeSpec, synthesize_episode_demand
from seepage_gen.macro_od import SCENARIO_FAMILIES_V2
from seepage_gen.networks import build_network, load_v2_anchors
from seepage_gen.sumo_env import SeepageLibsumoEnv

TOPOLOGY_CODES: Dict[str, int] = {
    "E1_ISO_SYMM": 0,
    "E2_ISO_ASYM": 1,
    "E3_CORRIDOR_2X2": 2,
    "E4_HELD_OUT_T": 3,
}

POLICY_TIER_CODES: Dict[str, int] = {
    "fixed_actuated": 0,
    "seepage_mp_sotl": 1,
    "rl_checkpoint": 2,
    "exploratory_trex": 3,
}


@dataclass(frozen=True)
class EpisodeTask:
    """Self-contained collection job executed inside one OS worker process."""

    episode_id: int
    topology_id: str
    scenario_id: str
    policy_tier: str
    seed: int
    duration_sec: float = 3600.0
    ood_epsilon: float = 0.0
    gamma: float = 0.90
    approach_width_m: float = 7.0
    preference_w: Tuple[float, float, float] = (0.40, 0.35, 0.25)
    epsilon_explore: float = 0.20


def select_behavior_action(
    obs_vec: np.ndarray,
    valid_mask: np.ndarray,
    policy_tier: str,
    step_idx: int,
    rng: np.random.Generator,
    epsilon_explore: float = 0.20,
) -> int:
    """Select an observation-only behavior action gated strictly by ``valid_mask``."""
    legal = np.flatnonzero(valid_mask)
    if len(legal) == 0:
        return 0
    if len(legal) == 1:
        return int(legal[0])

    # Extract per-approach signals from Seepage-ATS 60-dim vector
    # Slots 0..7 -> 4 approaches x 2 slots x 6 features [e_PCU, r_PCU, rho_A, phi_2W, dQ, v_bar]
    valid_apps = [a_i for a_i in range(4) if obs_vec[52 + a_i] > 0.5]
    if not valid_apps:
        return int(legal[0])

    if policy_tier == "fixed_actuated":
        # Cyclical approach rotation with Standard (4-11s) mode when legal
        target_app = valid_apps[(step_idx // 2) % len(valid_apps)]
        pref = target_app * len(GREEN_MODE_SPECS) + 1
        if pref in legal:
            return int(pref)
        for cand in legal:
            if cand // len(GREEN_MODE_SPECS) == target_app:
                return int(cand)
        return int(legal[0])

    if policy_tier == "exploratory_trex" and rng.random() < float(epsilon_explore):
        return int(rng.choice(legal))

    # Seepage-aware Efficient-MP + SOTL score over approaches
    best_app = valid_apps[0]
    best_score = -1e9
    for a_i in valid_apps:
        base = a_i * 12
        e_pcu = float(obs_vec[base + 0])
        r_pcu = float(obs_vec[base + 1])
        rho_a = float(obs_vec[base + 2])
        phi_2w = float(obs_vec[base + 3])
        is_active = obs_vec[48 + a_i] > 0.5
        score = e_pcu + 0.5 * r_pcu + 0.35 * phi_2w + 0.25 * rho_a
        if is_active:
            score += 0.15  # hysteresis bonus avoiding needless 5s intergreen switch
        if score > best_score:
            best_score = score
            best_app = a_i

    rho_sel = float(obs_vec[best_app * 12 + 2])
    mode_idx = 0 if rho_sel < 0.20 else (1 if rho_sel < 0.55 else 2)
    preferred = best_app * len(GREEN_MODE_SPECS) + mode_idx
    if preferred in legal:
        return int(preferred)

    # Fallback: best legal action on highest-scoring legal approach
    legal_by_score = sorted(
        legal.tolist(),
        key=lambda a: (
            float(obs_vec[(a // 3) * 12 + 0]) + 0.5 * float(obs_vec[(a // 3) * 12 + 1]),
            -(a % 3),
        ),
        reverse=True,
    )
    return int(legal_by_score[0])


def compute_discounted_mc_returns(rewards: np.ndarray, gamma: float = 0.90) -> np.ndarray:
    """Compute exact per-step discounted Monte-Carlo vector returns ``V^mu(s_t)`` for ``Cal-QL``."""
    t_len = rewards.shape[0]
    out = np.zeros_like(rewards, dtype=np.float32)
    running = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in range(t_len - 1, -1, -1):
        running = rewards[t] + float(gamma) * running
        out[t] = running
    return out


def run_single_episode_collect(
    task: EpisodeTask,
    shard_dir: Path,
    work_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one episode in ``SeepageLibsumoEnv`` and persist an atomic ``.npz`` shard."""
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"ep_{task.episode_id:06d}.npz"
    meta_json_path = shard_dir / f"ep_{task.episode_id:06d}.json"

    import json
    import tempfile

    anchors = load_v2_anchors()
    rng = np.random.default_rng(int(task.seed) + 77)
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"v2_worker_{task.episode_id}_") if work_root is None else None
    ep_work = Path(tmp_ctx.name) if tmp_ctx is not None else (Path(work_root) / f"ep_{task.episode_id:06d}")
    ep_work.mkdir(parents=True, exist_ok=True)

    try:
        net_spec = build_network(
            topology_id=task.topology_id,
            work_dir=ep_work,
            approach_width_m=task.approach_width_m,
            lefthand=True,
        )
        route_path = ep_work / f"ep_{task.episode_id:06d}.rou.xml"
        synth: SynthesizedEpisodeSpec = synthesize_episode_demand(
            scenario_id=task.scenario_id,
            net_spec=net_spec,
            seed=task.seed,
            out_route_path=route_path,
            duration_sec=task.duration_sec,
            ood_epsilon=task.ood_epsilon,
            anchors=anchors,
        )

        env = SeepageLibsumoEnv(
            topology_id=task.topology_id,
            approach_width_m=task.approach_width_m,
            step_length_sec=0.5,
            rl_dt_sec=10.0,
            sim_duration_sec=task.duration_sec,
            route_file=route_path,
            work_dir=ep_work,
            seed=task.seed,
            strict_shield=False,
            detector_noise=synth.detector_noise,
            anchors=anchors,
        )
        try:
            _obs, info = env.reset(
                seed=task.seed,
                options={
                    "route_file": route_path,
                    "incidents": list(synth.incidents),
                    "detector_noise": synth.detector_noise,
                },
            )
            n_j = env.num_junctions
            obs_batch = info["obs_batch"].copy()
            mask_batch = info["action_mask_batch"].copy()

            # Per-junction trajectory buffers
            buf_obs: List[np.ndarray] = [[] for _ in range(n_j)]  # type: ignore[misc]
            buf_next: List[np.ndarray] = [[] for _ in range(n_j)]  # type: ignore[misc]
            buf_act: List[List[int]] = [[] for _ in range(n_j)]
            buf_mask: List[np.ndarray] = [[] for _ in range(n_j)]  # type: ignore[misc]
            buf_rew: List[np.ndarray] = [[] for _ in range(n_j)]  # type: ignore[misc]
            buf_cost: List[np.ndarray] = [[] for _ in range(n_j)]  # type: ignore[misc]
            buf_done: List[List[bool]] = [[] for _ in range(n_j)]
            buf_trunc: List[List[bool]] = [[] for _ in range(n_j)]

            step_idx = 0
            done = False
            while not done:
                actions = [
                    select_behavior_action(
                        obs_vec=obs_batch[j],
                        valid_mask=mask_batch[j],
                        policy_tier=task.policy_tier,
                        step_idx=step_idx + j,
                        rng=rng,
                        epsilon_explore=task.epsilon_explore,
                    )
                    for j in range(n_j)
                ]
                step_arg: Any = actions[0] if n_j == 1 else actions
                _o2, _r, term, trunc, next_info = env.step(step_arg)
                next_obs_batch = next_info["obs_batch"].copy()
                next_mask_batch = next_info["action_mask_batch"].copy()
                rew_batch = next_info["reward_vec_batch"].copy()
                cost_batch = next_info["cmdp_cost_vec_batch"].copy()
                done = bool(term or trunc)

                for j in range(n_j):
                    buf_obs[j].append(obs_batch[j])
                    buf_next[j].append(next_obs_batch[j])
                    buf_act[j].append(actions[j])
                    buf_mask[j].append(mask_batch[j])
                    buf_rew[j].append(rew_batch[j])
                    buf_cost[j].append(cost_batch[j])
                    buf_done[j].append(bool(term))
                    buf_trunc[j].append(bool(trunc))

                obs_batch = next_obs_batch
                mask_batch = next_mask_batch
                step_idx += 1

            # Stack per-junction trajectories and compute discounted MC returns V^mu
            all_obs, all_next, all_act, all_mask, all_rew, all_cost, all_done, all_trunc, all_vmu = (
                [], [], [], [], [], [], [], [], []
            )
            for j in range(n_j):
                rew_j = np.asarray(buf_rew[j], dtype=np.float32)
                vmu_j = compute_discounted_mc_returns(rew_j, gamma=task.gamma)
                all_obs.append(np.asarray(buf_obs[j], dtype=np.float32))
                all_next.append(np.asarray(buf_next[j], dtype=np.float32))
                all_act.append(np.asarray(buf_act[j], dtype=np.int32))
                all_mask.append(np.asarray(buf_mask[j], dtype=bool))
                all_rew.append(rew_j)
                all_cost.append(np.asarray(buf_cost[j], dtype=np.float32))
                all_done.append(np.asarray(buf_done[j], dtype=bool))
                all_trunc.append(np.asarray(buf_trunc[j], dtype=bool))
                all_vmu.append(vmu_j)

            obs_arr = np.concatenate(all_obs, axis=0)
            n_trans = obs_arr.shape[0]
            pref_arr = np.broadcast_to(
                np.asarray(task.preference_w, dtype=np.float32), (n_trans, 3)
            ).copy()

            tmp_npz = shard_dir / f".tmp_ep_{task.episode_id:06d}.npz"
            np.savez(
                tmp_npz,
                obs=obs_arr,
                next_obs=np.concatenate(all_next, axis=0),
                action=np.concatenate(all_act, axis=0),
                valid_action_mask=np.concatenate(all_mask, axis=0),
                reward_vec=np.concatenate(all_rew, axis=0),
                cmdp_cost_vec=np.concatenate(all_cost, axis=0),
                preference_w=pref_arr,
                done=np.concatenate(all_done, axis=0),
                truncated=np.concatenate(all_trunc, axis=0),
                mc_return_v_mu=np.concatenate(all_vmu, axis=0),
                episode_id=np.full(n_trans, task.episode_id, dtype=np.int32),
                scenario_code=np.full(n_trans, SCENARIO_FAMILIES_V2[task.scenario_id].scenario_code, dtype=np.int16),
                topology_code=np.full(n_trans, TOPOLOGY_CODES[task.topology_id], dtype=np.int16),
                policy_tier=np.full(n_trans, POLICY_TIER_CODES[task.policy_tier], dtype=np.int8),
            )
            tmp_npz.replace(shard_path)

            summary = {
                "episode_id": task.episode_id,
                "topology_id": task.topology_id,
                "scenario_id": task.scenario_id,
                "policy_tier": task.policy_tier,
                "seed": task.seed,
                "num_transitions": int(n_trans),
                "vehicle_count_spawned": synth.vehicle_count,
                "episode_departed": int(next_info["episode_departed"]),
                "episode_arrived": int(next_info["episode_arrived"]),
                "mean_headway_sec": round(synth.mean_headway_sec, 4),
                "headway_cv": round(synth.headway_cv, 4),
                "car_following_model": synth.car_following_model,
                "ood_epsilon": synth.ood_epsilon,
                "modal_counts": synth.modal_counts,
                "shield_interventions": int(next_info["shield_interventions"]),
                "mean_reward_vec": [float(x) for x in np.concatenate(all_rew, axis=0).mean(axis=0)],
                "spillback_rate": float(np.concatenate(all_cost, axis=0)[:, 0].mean()),
                "starvation_rate": float(np.concatenate(all_cost, axis=0)[:, 1].mean()),
            }
            meta_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary
        finally:
            env.close()
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
