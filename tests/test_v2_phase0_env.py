"""Phase 0 verification suite: v2 versioning, observability, libsumo topologies, shield, and Indo-HCM."""

from __future__ import annotations

from pathlib import Path

import pytest

from seepage_gen.calibration_gate import (
    geh_statistic,
    indo_hcm_base_usf,
    indo_hcm_saturation_flow,
    measure_sumo_saturation_flow,
    run_parallel_reload_stress_test,
    sqv_statistic,
)


def test_indo_hcm_and_statistical_gate_math() -> None:
    assert indo_hcm_base_usf(3.5) == pytest.approx(630.0)
    assert indo_hcm_saturation_flow(3.5) == pytest.approx(2205.0)
    assert indo_hcm_base_usf(7.0) == pytest.approx(720.0)
    assert indo_hcm_saturation_flow(7.0) == pytest.approx(5040.0)
    assert indo_hcm_saturation_flow(10.5) == pytest.approx(5355.0)
    assert indo_hcm_base_usf(12.0) == pytest.approx(500.0)

    assert geh_statistic(1000.0, 1000.0) == pytest.approx(0.0)
    assert geh_statistic(1100.0, 1000.0) < 5.0
    assert sqv_statistic(1000.0, 1000.0, scale_f=1000.0) == pytest.approx(1.0)
    assert sqv_statistic(1100.0, 1000.0, scale_f=1000.0) > 0.70


def test_v2_versioning_and_observability_pipeline(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    pytest.importorskip("safetensors")
    pytest.importorskip("polars")
    pytest.importorskip("duckdb")
    pytest.importorskip("tensorboard")
    pytest.importorskip("wandb")

    from seepagerl.v2 import (
        OnDeviceScalarAccumulator,
        V2RunContext,
        V2TelemetryLogger,
        apply_redo_reset,
        format_monitoring_commands,
        load_checkpoint_safetensors,
        query_runs_catalog,
        register_dataset_manifest,
    )

    ds_dir = tmp_path / "ds_smoke"
    ds_dir.mkdir()
    (ds_dir / "chunk_0.bin").write_bytes(b"seepage-v2-test")
    ds_manifest_path = register_dataset_manifest(
        dataset_dir=ds_dir,
        dataset_id="smoke_ds_v2",
        generator_config={"seed": 7},
        qa_metrics={"nan_count": 0},
    )
    assert ds_manifest_path.is_file()

    ctx = V2RunContext(
        run_id="unit_test_run_v2",
        phase="phase0_test",
        command="pytest test_v2_versioning_and_observability_pipeline",
        config={"lr": 3e-4, "batch_size": 256},
        dataset_id="smoke_ds_v2",
        dataset_sha256="abc123",
        runs_root=tmp_path / "runs",
        tb_root=tmp_path / "tb",
        catalog_path=tmp_path / "runs_catalog.parquet",
    )
    logger = V2TelemetryLogger(ctx, wandb_mode="offline", tags=("unit_test",))

    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    x = torch.randn(32, 8)
    y = torch.zeros(32, 3)

    def _loss(m: nn.Module, inp: torch.Tensor) -> torch.Tensor:
        return ((m(inp) - y) ** 2).mean()

    acc = OnDeviceScalarAccumulator(["train/loss", "train/q_mean"], device="cpu")
    acc.update({"train/loss": 0.42, "train/q_mean": -1.5})
    flushed = acc.flush()
    assert flushed["train/loss"] == pytest.approx(0.42, abs=1e-5)
    logger.log_scalars(step=0, metrics=flushed)

    diag0 = logger.log_weight_probe(step=0, model=model, sample_inputs=x, loss_fn=_loss)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05)
    diag1 = logger.log_weight_probe(step=1, model=model, sample_inputs=x, loss_fn=_loss)
    assert "plasticity/delta_w_rel_mean" in diag1
    assert diag1["plasticity/delta_w_rel_mean"] > 0.0
    assert "plasticity/dormant_ratio" in diag0
    assert apply_redo_reset(model, dormant_threshold=0.0, observed_dormant_ratio=0.5) >= 1

    ckpt = ctx.save_checkpoint(step=1, state_dict=model.state_dict(), metrics={"loss": 0.42}, is_best=True)
    loaded = load_checkpoint_safetensors(ckpt)
    assert set(loaded.keys()) == set(model.state_dict().keys())

    logger.close()
    manifest_path = ctx.finalize(summary_metrics={"eval_iqm_att": 19.5, "gate_passed": True})
    assert manifest_path.is_file()
    assert (ctx.run_dir / "train_scalars.parquet").is_file()
    assert (ctx.run_dir / "weight_updates_log.csv").is_file()
    assert list(ctx.tb_dir.glob("events.out.tfevents.*"))

    df = query_runs_catalog(catalog_path=tmp_path / "runs_catalog.parquet")
    assert len(df) == 1
    assert df.iloc[0]["run_id"] == "unit_test_run_v2"
    cmds = format_monitoring_commands("unit_test_run_v2")
    assert "tensorboard --logdir" in cmds["tensorboard"]


@pytest.mark.parametrize(
    "topology_id,expected_nj",
    [
        ("E1_ISO_SYMM", 1),
        ("E2_ISO_ASYM", 1),
        ("E3_CORRIDOR_2X2", 4),
        ("E4_HELD_OUT_T", 1),
    ],
)
def test_libsumo_env_topologies_observations_and_shield(topology_id: str, expected_nj: int) -> None:
    from seepage_gen import ensure_clean_libsumo_env

    ensure_clean_libsumo_env()
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        pass
    pytest.importorskip("libsumo")
    pytest.importorskip("gymnasium")
    pytest.importorskip("gymnasium")

    from seepage_gen.sumo_env import OBS_DIM, SeepageLibsumoEnv

    env = SeepageLibsumoEnv(
        topology_id=topology_id,
        sim_duration_sec=40.0,
        rl_dt_sec=10.0,
        seed=17,
        strict_shield=True,
    )
    try:
        obs, info = env.reset(seed=17)
        assert env.num_junctions == expected_nj
        expected_shape = (OBS_DIM,) if expected_nj == 1 else (expected_nj, OBS_DIM)
        assert obs.shape == expected_shape
        assert info["obs_batch"].shape == (expected_nj, OBS_DIM)
        assert info["neighbor_indices"].shape == (expected_nj, 5)

        if topology_id == "E4_HELD_OUT_T":
            # South approach (actions 6, 7, 8) must remain masked out on 3-leg T junction
            assert not info["action_mask"][6:9].any()
            with pytest.raises(ValueError):
                env.step(6)

        for _ in range(3):
            if expected_nj == 1:
                valid = [i for i, ok in enumerate(info["action_mask"]) if ok]
                act = valid[0]
            else:
                act = [next(i for i, ok in enumerate(row) if ok) for row in info["action_mask"]]
            obs, _rew, term, trunc, info = env.step(act)
            assert obs.shape == expected_shape
            assert (info["reward_vec_batch"] <= 0.0).all()
            assert not term
            assert not trunc

        # Verify HBEFA4 emissions are active and non-negative
        assert sum(info["co2_mg_by_junction"].values()) >= 0.0

        # Verify libsumo.load() cleanly resets episode clock back to 0 -> 10
        obs2, info2 = env.reset(seed=18)
        assert obs2.shape == expected_shape
        assert info2["sim_time_sec"] == 0.0
    finally:
        env.close()


def test_libsumo_saturation_and_4worker_parallel_reloads() -> None:
    from seepage_gen import ensure_clean_libsumo_env

    ensure_clean_libsumo_env()
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        pass
    pytest.importorskip("libsumo")
    pytest.importorskip("gymnasium")

    sat = measure_sumo_saturation_flow(width_m=7.0, lateral_resolution_m=0.5, seed=42)
    assert sat.sumo_sf_pcu_hr > 0.0
    assert sat.frontal_2w_seepage_ratio >= 0.0
    assert sat.mean_co2_mg_per_s > 0.0

    stress = run_parallel_reload_stress_test(num_workers=4, episodes_per_worker=4, topology_id="E1_ISO_SYMM")
    assert stress["total_episodes"] == 16
    assert 0.0 < stress["total_worker_rss_mb"] < 3500.0


def test_gymnasium_check_env_external_route_and_trex_incident(tmp_path: Path) -> None:
    from seepage_gen import ensure_clean_libsumo_env

    ensure_clean_libsumo_env()
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        pass
    pytest.importorskip("libsumo")
    gym = pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from seepage_gen.sumo_env import SeepageLibsumoEnv

    assert gym is not None
    for topo in ("E1_ISO_SYMM", "E3_CORRIDOR_2X2"):
        env = SeepageLibsumoEnv(topology_id=topo, sim_duration_sec=30.0, strict_shield=False, seed=31)
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    ext_dir = tmp_path / "external_routes"
    ext_dir.mkdir()
    ext_route = ext_dir / "custom.rou.xml"
    from seepage_gen.networks import build_vtype_xml, load_v2_anchors

    anchors = load_v2_anchors()
    ext_route.write_text(
        "<routes>\n"
        + build_vtype_xml(anchors)
        + '\n    <route id="r_NS" edges="N_in S_out"/>\n'
        + '    <vehicle id="vx0" type="moto_2w" route="r_NS" depart="0.5" departLane="best" departPos="free" departSpeed="0"/>\n'
        + "</routes>\n",
        encoding="utf-8",
    )
    env2 = SeepageLibsumoEnv(topology_id="E1_ISO_SYMM", approach_width_m=3.5, sim_duration_sec=30.0, seed=9)
    try:
        _obs, info = env2.reset(
            seed=9,
            options={
                "route_file": ext_route,
                "incidents": [{"lane_id": "N_in_0", "start_sec": 0.0, "end_sec": 15.0}],
            },
        )
        _obs, _r, _t, _tr, info1 = env2.step(0)
        assert info1["active_incidents"] == 1
        _obs, _r, _t, _tr, info2 = env2.step(0)
        assert info2["active_incidents"] == 0
    finally:
        env2.close()
