"""Resumable parallel Zarr -> Minari corpus collector for SeepageRL v2 (Phase 1A/1B)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from config import ROOT_DIR
from seepage_gen.macro_od import OOD_EPSILON_GRID, choose_weighted_scenario
from seepage_gen.sim_worker import EpisodeTask, run_single_episode_collect


def build_phase1a_task_schedule(
    num_episodes: int,
    base_seed: int = 200001,
    duration_sec: float = 3600.0,
    topologies: Sequence[str] = ("E1_ISO_SYMM", "E2_ISO_ASYM", "E3_CORRIDOR_2X2"),
    topology_probs: Sequence[float] = (0.28, 0.28, 0.44),
    tier_probs: Mapping[str, float] | None = None,
) -> List[EpisodeTask]:
    """Build deterministic stratified Phase 1A schedule (~70% non-RL tiers across topologies & scenarios)."""
    rng = np.random.default_rng(int(base_seed))
    # Default Phase 1A ratios matching 25 : 30 : 15 out of 70% non-RL share
    tiers_map = dict(
        tier_probs
        or {
            "fixed_actuated": 25.0 / 70.0,
            "seepage_mp_sotl": 30.0 / 70.0,
            "exploratory_trex": 15.0 / 70.0,
        }
    )
    tier_names = list(tiers_map.keys())
    tier_w = np.asarray([tiers_map[k] for k in tier_names], dtype=np.float64)
    tier_w /= tier_w.sum()

    topo_w = np.asarray(topology_probs, dtype=np.float64)
    topo_w /= topo_w.sum()

    tasks: List[EpisodeTask] = []
    for ep_idx in range(int(num_episodes)):
        topo = str(rng.choice(topologies, p=topo_w))
        tier = str(rng.choice(tier_names, p=tier_w))
        if tier == "exploratory_trex" and rng.random() < 0.5:
            scen = str(rng.choice(["SC6_SPILLBACK_OVER", "SC7_TREX_INCIDENT", "SC5_CRITICAL_VC"]))
        else:
            scen = choose_weighted_scenario(rng)

        ood_eps = float(rng.choice(OOD_EPSILON_GRID)) if rng.random() < 0.35 else 0.0
        pref_raw = rng.dirichlet([1.0, 1.0, 1.0])
        pref_w = (float(pref_raw[0]), float(pref_raw[1]), float(pref_raw[2]))
        width_m = 3.5 if (topo == "E1_ISO_SYMM" and ep_idx % 3 == 0) else 7.0

        tasks.append(
            EpisodeTask(
                episode_id=ep_idx,
                topology_id=topo,
                scenario_id=scen,
                policy_tier=tier,
                seed=int(base_seed) + ep_idx,
                duration_sec=float(duration_sec),
                ood_epsilon=ood_eps,
                gamma=0.90,
                approach_width_m=width_m,
                preference_w=pref_w,
                epsilon_explore=float(rng.uniform(0.10, 0.30)),
            )
        )
    return tasks


def _worker_collect_star(args: Tuple[EpisodeTask, str]) -> Dict[str, Any]:
    task, shard_dir = args
    try:
        return run_single_episode_collect(task, shard_dir=Path(shard_dir))
    except Exception as exc:
        # Convert SWIG/C++ libsumo errors into plain picklable RuntimeError for ProcessPoolExecutor
        raise RuntimeError(
            f"Worker failed on episode {task.episode_id} ({task.topology_id}/{task.scenario_id}): {exc}"
        ) from None


def merge_shards_to_zarr(
    shard_dir: Path,
    zarr_path: Path,
    episode_ids: Sequence[int],
    chunk_transitions: int = 4096,
) -> Dict[str, Any]:
    """Stream per-episode ``.npz`` shards into one compressed Zarr v3 store without loading corpus into RAM."""
    import polars as pl
    import zarr

    shard_dir = Path(shard_dir)
    zarr_path = Path(zarr_path)

    summaries: List[Dict[str, Any]] = []
    total_trans = 0
    for eid in episode_ids:
        meta_file = shard_dir / f"ep_{eid:06d}.json"
        if not meta_file.is_file():
            raise FileNotFoundError(f"Missing shard metadata: {meta_file}")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        # Flatten modal_counts for Polars/Parquet compatibility
        row = {k: v for k, v in meta.items() if k not in ("modal_counts", "mean_reward_vec")}
        for cls_k, cnt in meta.get("modal_counts", {}).items():
            row[f"count_{cls_k}"] = int(cnt)
        mr = meta.get("mean_reward_vec", [0.0, 0.0, 0.0])
        row["mean_r_delay"] = float(mr[0])
        row["mean_r_tput"] = float(mr[1])
        row["mean_r_emis"] = float(mr[2])
        summaries.append(row)
        total_trans += int(meta["num_transitions"])

    if total_trans == 0:
        raise ValueError("Cannot merge 0 transitions into Zarr corpus")

    codecs = None
    try:
        from zarr.codecs import BloscCodec

        codecs = [BloscCodec(cname="zstd", clevel=5)]
    except Exception:
        codecs = None

    root = zarr.open_group(str(zarr_path), mode="w")
    chunk_n = min(chunk_transitions, total_trans)

    def _mk(name: str, tail_shape: Tuple[int, ...], dtype: str):
        kw: Dict[str, Any] = {
            "shape": (total_trans,) + tail_shape,
            "chunks": (chunk_n,) + tail_shape,
            "dtype": dtype,
        }
        if codecs is not None:
            kw["compressors"] = codecs
        return root.create_array(name, **kw)

    arrays = {
        "obs": _mk("obs", (60,), "float32"),
        "next_obs": _mk("next_obs", (60,), "float32"),
        "action": _mk("action", (), "int32"),
        "valid_action_mask": _mk("valid_action_mask", (12,), "bool"),
        "reward_vec": _mk("reward_vec", (3,), "float32"),
        "cmdp_cost_vec": _mk("cmdp_cost_vec", (2,), "float32"),
        "preference_w": _mk("preference_w", (3,), "float32"),
        "done": _mk("done", (), "bool"),
        "truncated": _mk("truncated", (), "bool"),
        "mc_return_v_mu": _mk("mc_return_v_mu", (3,), "float32"),
        "episode_id": _mk("episode_id", (), "int32"),
        "scenario_code": _mk("scenario_code", (), "int16"),
        "topology_code": _mk("topology_code", (), "int16"),
        "policy_tier": _mk("policy_tier", (), "int8"),
    }

    offset = 0
    for eid in episode_ids:
        npz_path = shard_dir / f"ep_{eid:06d}.npz"
        with np.load(npz_path) as data:
            n = int(data["obs"].shape[0])
            for key, arr in arrays.items():
                arr[offset : offset + n] = data[key]
            offset += n

    root.attrs["total_transitions"] = int(total_trans)
    root.attrs["num_episodes"] = int(len(episode_ids))
    root.attrs["schema_version"] = "2.0.0"

    ep_df = pl.DataFrame(summaries)
    ep_parquet = zarr_path.parent / "episode_summaries.parquet"
    ep_df.write_parquet(ep_parquet)
    return {
        "total_transitions": int(total_trans),
        "num_episodes": int(len(episode_ids)),
        "zarr_path": str(zarr_path),
        "episode_summaries_path": str(ep_parquet),
    }


def export_zarr_to_minari(zarr_path: Path, minari_dataset_id: str) -> str:
    """Package a collected Zarr transition store into a standardized Minari dataset."""
    import gymnasium as gym
    import minari
    from minari.data_collector import EpisodeBuffer
    import zarr

    root = zarr.open_group(str(zarr_path), mode="r")
    obs = np.asarray(root["obs"][:], dtype=np.float32)
    next_obs = np.asarray(root["next_obs"][:], dtype=np.float32)
    actions = np.asarray(root["action"][:], dtype=np.int32)
    rewards = np.asarray(root["reward_vec"][:], dtype=np.float32)
    dones = np.asarray(root["done"][:], dtype=bool)
    truncs = np.asarray(root["truncated"][:], dtype=bool)
    ep_ids = np.asarray(root["episode_id"][:], dtype=np.int32)

    buffers: List[EpisodeBuffer] = []
    # Slice along contiguous episode+junction boundaries where done or trunc resets
    start = 0
    n = len(actions)
    for idx in range(n):
        boundary = bool(dones[idx] or truncs[idx] or idx == n - 1 or ep_ids[idx + 1] != ep_ids[idx])
        if boundary:
            end = idx + 1
            ep_obs = np.concatenate([obs[start:end], next_obs[end - 1 : end]], axis=0)
            buffers.append(
                EpisodeBuffer(
                    id=len(buffers),
                    observations=ep_obs,
                    actions=actions[start:end],
                    rewards=rewards[start:end].mean(axis=1).astype(np.float32),
                    terminations=dones[start:end],
                    truncations=truncs[start:end],
                )
            )
            start = end

    try:
        minari.delete_dataset(minari_dataset_id)
    except Exception:
        pass

    ds = minari.create_dataset_from_buffers(
        dataset_id=minari_dataset_id,
        env=None,
        buffer=buffers,
        observation_space=gym.spaces.Box(low=-10.0, high=10.0, shape=(60,), dtype=np.float32),
        action_space=gym.spaces.Discrete(12),
        algorithm_name="SeepageRL-Phase1A-MixedTiers",
        author="SatyaTejaChukka",
        data_format="arrow",
    )
    return str(ds.id)


def collect_corpus(
    dataset_id: str = "seepagerl_v2_phase1a_smoke",
    num_episodes: int = 12,
    duration_sec: float = 120.0,
    num_workers: int = 4,
    base_seed: int = 200001,
    datasets_root: Path = Path(ROOT_DIR) / "artifacts" / "datasets",
    runs_root: Path = Path(ROOT_DIR) / "artifacts" / "runs",
    tb_root: Path = Path(ROOT_DIR) / "artifacts" / "tb",
    catalog_path: Path = Path(ROOT_DIR) / "artifacts" / "runs_catalog.parquet",
    export_minari: bool = False,
    wandb_mode: str = "offline",
    keep_shards: bool = False,
) -> Dict[str, Any]:
    """Run resumable multi-worker SUMO corpus collection, QA report, and manifest versioning."""
    from seepage_gen.qa_report import generate_qa_report
    from seepagerl.v2 import V2RunContext, V2TelemetryLogger, register_dataset_manifest

    workers = max(1, min(int(num_workers), 5))
    ds_dir = Path(datasets_root) / dataset_id
    shard_dir = ds_dir / "shards"
    zarr_path = ds_dir / "corpus.zarr"
    ds_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    tasks = build_phase1a_task_schedule(
        num_episodes=num_episodes,
        base_seed=base_seed,
        duration_sec=duration_sec,
    )
    pending: List[Tuple[EpisodeTask, str]] = []
    for t in tasks:
        npz_ok = (shard_dir / f"ep_{t.episode_id:06d}.npz").is_file()
        meta_ok = (shard_dir / f"ep_{t.episode_id:06d}.json").is_file()
        if not (npz_ok and meta_ok):
            pending.append((t, str(shard_dir)))

    if pending:
        if workers == 1:
            for item in pending:
                _worker_collect_star(item)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_worker_collect_star, pending))

    merge_info = merge_shards_to_zarr(
        shard_dir=shard_dir,
        zarr_path=zarr_path,
        episode_ids=[t.episode_id for t in tasks],
    )
    qa_summary = generate_qa_report(
        zarr_path=zarr_path,
        episode_summaries_path=Path(merge_info["episode_summaries_path"]),
        out_html_path=ds_dir / "qa_report.html",
        out_json_path=ds_dir / "qa_summary.json",
    )

    minari_id = ""
    if export_minari:
        safe_name = dataset_id.replace("_", "-")
        minari_id = export_zarr_to_minari(zarr_path, f"seepagerl/{safe_name}-v0")

    manifest_path = register_dataset_manifest(
        dataset_dir=ds_dir,
        dataset_id=dataset_id,
        generator_config={
            "num_episodes": num_episodes,
            "duration_sec": duration_sec,
            "num_workers": workers,
            "base_seed": base_seed,
            "minari_id": minari_id,
            "sample_tasks": [asdict(t) for t in tasks[:3]],
        },
        qa_metrics=qa_summary,
    )
    ds_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if not keep_shards:
        import shutil

        shutil.rmtree(shard_dir, ignore_errors=True)

    run_id = f"{dataset_id}_collect"
    ctx = V2RunContext(
        run_id=run_id,
        phase="phase1a_collect",
        command=f"python -m seepage_gen.collect_corpus --dataset-id {dataset_id} --num-episodes {num_episodes}",
        config={"dataset_id": dataset_id, "num_episodes": num_episodes, "duration_sec": duration_sec, "workers": workers},
        dataset_id=dataset_id,
        dataset_sha256=ds_manifest["dataset_sha256"],
        runs_root=runs_root,
        tb_root=tb_root,
        catalog_path=catalog_path,
        overwrite_incomplete=True,
    )
    logger = V2TelemetryLogger(ctx, wandb_mode=wandb_mode, tags=("v2", "phase1a"))
    try:
        logger.log_scalars(
            step=0,
            metrics={
                "phase1a/total_transitions": float(qa_summary["total_transitions"]),
                "phase1a/nan_count": float(qa_summary["nan_count"]),
                "phase1a/mean_headway_cv": float(qa_summary["mean_headway_cv"]),
                "phase1a/spillback_rate": float(qa_summary["mean_spillback_rate"]),
                "phase1a/starvation_rate": float(qa_summary["mean_starvation_rate"]),
            },
        )
    finally:
        logger.close()

    ctx.write_json_artifact("qa_summary.json", qa_summary)
    ctx.finalize(
        summary_metrics={
            "eval_iqm_att": float("nan"),
            "w95_sec": float("nan"),
            "spillback_rate": float(qa_summary["mean_spillback_rate"]),
            "cm_violation": float(qa_summary["mean_starvation_rate"]),
            "gate_passed": bool(qa_summary["qa_passed"]),
        },
        status="completed",
        extra={"dataset_manifest": str(manifest_path), "qa_html": str(ds_dir / "qa_report.html")},
    )
    return {
        "dataset_id": dataset_id,
        "dataset_sha256": ds_manifest["dataset_sha256"],
        "manifest_path": str(manifest_path),
        "qa_report_html": str(ds_dir / "qa_report.html"),
        "qa_summary": qa_summary,
        "minari_id": minari_id,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect SeepageRL v2 Phase 1A offline corpus into Zarr/Minari.")
    parser.add_argument("--preset", choices=("custom", "smoke", "phase1a_1m"), default="custom")
    parser.add_argument("--dataset-id", default="seepagerl_v2_phase1a_smoke")
    parser.add_argument("--num-episodes", type=int, default=12)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=200001)
    parser.add_argument("--export-minari", action="store_true")
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="offline")
    args = parser.parse_args()

    if args.preset == "smoke":
        args.dataset_id = "seepagerl_v2_phase1a_smoke"
        args.num_episodes = 12
        args.duration = 120.0
    elif args.preset == "phase1a_1m":
        args.dataset_id = "seepagerl_v2_phase1a_1p05m"
        args.num_episodes = 1260
        args.duration = 3600.0
        args.export_minari = True

    out = collect_corpus(
        dataset_id=args.dataset_id,
        num_episodes=args.num_episodes,
        duration_sec=args.duration,
        num_workers=args.workers,
        base_seed=args.seed,
        export_minari=args.export_minari,
        wandb_mode=args.wandb_mode,
    )
    print(json.dumps(out, indent=2))
