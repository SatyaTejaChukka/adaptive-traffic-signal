"""Phase 1A statistical generator, CFM/OOD, Zarr/Minari collector, and QA tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from seepage_gen.arrival_synth import (
    nhpp_expected_mean_vph,
    sample_cowan_m3_headways,
    sample_dirichlet_modal_mix,
    sample_nhpp_lewis_shedler,
    sample_weibull_headways,
    weibull_theoretical_cv,
)
from seepage_gen.macro_od import (
    apply_wasserstein_ood_shift,
    project_capacity_flow,
)
from seepage_gen.sim_worker import compute_discounted_mc_returns


def test_nhpp_lewis_shedler_matches_analytical_mean_983() -> None:
    # base=400 veh/hr, peaking at 1800 (+1400) around t=1800, sigma=600s -> 983.3 veh/hr
    analytical = nhpp_expected_mean_vph(3600.0, base_vph=400.0, peaks=((1400.0, 1800.0, 600.0),))
    assert analytical == pytest.approx(983.3, abs=1.0)

    rng = np.random.default_rng(123)
    counts = [
        len(sample_nhpp_lewis_shedler(3600.0, base_vph=400.0, peaks=((1400.0, 1800.0, 600.0),), rng=rng))
        for _ in range(80)
    ]
    mc_mean = float(np.mean(counts))
    assert abs(mc_mean - analytical) <= 25.0


def test_cowan_m3_and_weibull_headway_means_and_cvs() -> None:
    rng = np.random.default_rng(42)
    q = 1200.0 / 3600.0  # E[H] = 3.000s exact

    h_bunched = sample_cowan_m3_headways(q, alpha_free=0.30, tau_min_sec=1.2, n_samples=40000, rng=rng)
    h_free = sample_cowan_m3_headways(q, alpha_free=1.00, tau_min_sec=1.2, n_samples=40000, rng=rng)
    assert float(h_bunched.mean()) == pytest.approx(3.0, abs=0.05)
    assert float(h_free.mean()) == pytest.approx(3.0, abs=0.05)

    cv_bunched = float(h_bunched.std() / h_bunched.mean())
    cv_free = float(h_free.std() / h_free.mean())
    assert cv_bunched == pytest.approx(1.428, abs=0.05)
    assert cv_free == pytest.approx(0.600, abs=0.03)

    for k, expected_cv in ((0.6, 1.758), (1.0, 1.000), (2.0, 0.523)):
        assert weibull_theoretical_cv(k) == pytest.approx(expected_cv, abs=0.005)
        hw = sample_weibull_headways(n_samples=35000, mean_headway_sec=2.5, k=k, rng=rng)
        assert float(hw.mean()) == pytest.approx(2.5, abs=0.08)
        assert float(hw.std() / hw.mean()) == pytest.approx(expected_cv, abs=0.08)


def test_dirichlet_wasserstein_cfm_and_mc_returns() -> None:
    rng = np.random.default_rng(7)
    mix = sample_dirichlet_modal_mix([0.45, 0.15, 0.25, 0.05, 0.05, 0.05], 40.0, rng)
    assert mix.shape == (6,)
    assert float(mix.sum()) == pytest.approx(1.0, abs=1e-6)
    assert (mix > 0.0).all()

    base_w = np.array([0.4, 0.3, 0.2, 0.1])
    shifted = apply_wasserstein_ood_shift(base_w, epsilon=0.05, rng=rng)
    assert float(shifted.sum()) == pytest.approx(1.0, abs=1e-6)
    assert np.all(shifted > 0.0)

    proj = project_capacity_flow(np.array([-5.0, 3000.0, 3000.0]), capacity_ceiling=4000.0)
    assert np.all(proj >= 0.0)
    assert float(proj.sum()) <= 4000.0 + 1e-6

    rew = np.array([[-1.0, -2.0, -0.5], [-2.0, -1.0, -1.5]], dtype=np.float32)
    v_mu = compute_discounted_mc_returns(rew, gamma=0.90)
    assert v_mu[1] == pytest.approx(rew[1])
    assert v_mu[0] == pytest.approx(rew[0] + 0.90 * rew[1])


def test_physics_constrained_cfm_training_and_sampling() -> None:
    torch = pytest.importorskip("torch")
    from seepage_gen.macro_od import PhysicsConstrainedCFM

    cfm = PhysicsConstrainedCFM(route_dim=6, cond_dim=4, hidden_dim=32)
    opt = torch.optim.Adam(cfm.net.parameters(), lr=1e-3)
    x1 = torch.rand(16, 6)
    x1 = x1 / x1.sum(dim=-1, keepdim=True)
    cond = torch.randn(16, 4)
    loss = cfm.fit_step(x1, cond, opt)
    assert np.isfinite(loss)
    sampled = cfm.sample([0.1, -0.2, 0.3, 0.0], capacity_ceiling=2000.0, n_steps=4, seed=5)
    assert sampled.shape == (6,)
    assert np.all(sampled >= 0.0)
    assert float(sampled.sum()) <= 2000.0 + 1e-3


def test_end_to_end_phase1a_collect_zarr_minari_and_qa(tmp_path: Path) -> None:
    from seepage_gen import ensure_clean_libsumo_env

    ensure_clean_libsumo_env()
    pytest.importorskip("pyarrow")
    pytest.importorskip("libsumo")
    pytest.importorskip("gymnasium")
    pytest.importorskip("zarr")
    minari = pytest.importorskip("minari")
    pytest.importorskip("polars")
    pytest.importorskip("duckdb")
    pytest.importorskip("plotly")

    from seepage_gen.collect_corpus import collect_corpus

    res = collect_corpus(
        dataset_id="pytest_phase1a_smoke",
        num_episodes=4,
        duration_sec=40.0,
        num_workers=2,
        base_seed=910001,
        datasets_root=tmp_path / "datasets",
        runs_root=tmp_path / "runs",
        tb_root=tmp_path / "tb",
        catalog_path=tmp_path / "runs_catalog.parquet",
        export_minari=True,
        wandb_mode="disabled",
        keep_shards=False,
    )
    qa = res["qa_summary"]
    assert qa["qa_passed"] is True
    assert qa["nan_count"] == 0
    assert qa["inf_count"] == 0
    assert qa["illegal_actions"] == 0
    assert qa["max_reward_value"] <= 1e-5
    assert Path(res["manifest_path"]).is_file()
    assert Path(res["qa_report_html"]).is_file()
    assert res["minari_id"]

    # Verify Minari load round-trip and clean up local Minari store entry
    loaded_ds = minari.load_dataset(res["minari_id"])
    assert loaded_ds.total_episodes >= 4
    minari.delete_dataset(res["minari_id"])
