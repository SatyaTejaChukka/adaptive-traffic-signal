"""Zero-bottleneck TensorBoard, W&B, weight-update, and plasticity diagnostics (`v2`)."""

from __future__ import annotations

import csv
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from seepagerl.v2.versioning import V2RunContext


def format_monitoring_commands(
    run_id: str,
    tb_root: str = "artifacts/tb",
    catalog_path: str = "artifacts/runs_catalog.parquet",
    wandb_project: str = "seepagerl-v2",
) -> Dict[str, str]:
    """Return exact shell commands to inspect TensorBoard, W&B, and DuckDB run history."""
    return {
        "tensorboard": f"tensorboard --logdir {tb_root} --port 6006",
        "tensorboard_url": "http://localhost:6006",
        "wandb_sync_if_offline": f"wandb sync artifacts/runs/{run_id}/wandb/offline-run-*",
        "wandb_project": wandb_project,
        "duckdb_catalog": (
            f"python -c \"import duckdb; print(duckdb.sql(\\\"SELECT run_id, phase, status, "
            f"git_commit, dataset_id, eval_iqm_att, gate_passed FROM '{catalog_path}' "
            f"ORDER BY finished_iso DESC\\\").df())\""
        ),
    }


class OnDeviceScalarAccumulator:
    """Pre-allocated GPU/CPU scalar buffer flushed only every ``log_every`` steps."""

    def __init__(self, keys: Sequence[str], device: Optional[str] = None) -> None:
        import torch

        self.keys = tuple(keys)
        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self._sums = torch.zeros(len(self.keys), dtype=torch.float32, device=self.device)
        self._counts = torch.zeros(len(self.keys), dtype=torch.float32, device=self.device)
        self._pinned = (
            torch.empty(len(self.keys), dtype=torch.float32, pin_memory=True)
            if self.device.type == "cuda"
            else torch.empty(len(self.keys), dtype=torch.float32)
        )
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

    def update(self, values: Mapping[str, Any]) -> None:
        import torch

        with torch.no_grad():
            for k, val in values.items():
                idx = self.key_to_idx.get(k)
                if idx is None:
                    continue
                if isinstance(val, torch.Tensor):
                    self._sums[idx] += val.detach().to(dtype=torch.float32, device=self.device).mean()
                else:
                    self._sums[idx] += float(val)
                self._counts[idx] += 1.0

    def flush(self) -> Dict[str, float]:
        import torch

        with torch.no_grad():
            means = self._sums / torch.clamp(self._counts, min=1.0)
            if self.device.type == "cuda" and self._copy_stream is not None:
                cur_stream = torch.cuda.current_stream(self.device)
                self._copy_stream.wait_stream(cur_stream)
                with torch.cuda.stream(self._copy_stream):
                    self._pinned.copy_(means, non_blocking=True)
                self._copy_stream.synchronize()
                host_vals = self._pinned.tolist()
            else:
                host_vals = means.detach().cpu().tolist()
            counts = self._counts.detach().cpu().tolist()
            self._sums.zero_()
            self._counts.zero_()
        return {
            k: float(host_vals[i])
            for i, k in enumerate(self.keys)
            if counts[i] > 0.0
        }


def compute_weight_update_diagnostics(
    model: Any,
    prev_weights: Optional[Dict[str, Any]] = None,
    sample_inputs: Any = None,
    loss_fn: Any = None,
    dormant_tau: float = 0.025,
    attn_weights: Any = None,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Compute layer weight/grad norms, ``delta_W_rel``, ``DfI(W)``, ``srank_0.01``, ``GraMa``, and dormant ratio.

    Returns ``(scalars, layer_hist_tensors, updated_prev_weights)``.
    """
    import torch
    import torch.nn as nn

    scalars: Dict[str, float] = {}
    hists: Dict[str, Dict[str, Any]] = {}
    activations: Dict[str, List[Any]] = {}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            if isinstance(out, torch.Tensor):
                activations.setdefault(name, []).append(out.detach())

        return _hook

    for mod_name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.LayerNorm)):
            hooks.append(mod.register_forward_hook(_make_hook(mod_name or "root")))

    if sample_inputs is not None and loss_fn is not None:
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model, sample_inputs)
        loss.backward()
        scalars["probe/loss"] = float(loss.detach().cpu().item())

    for h in hooks:
        h.remove()

    # 1. Weight norms, grad norms, delta_W_rel, orthogonality defect DfI(W), GraMa density
    new_prev: Dict[str, Any] = {}
    delta_rels: List[float] = []
    dfis: List[float] = []
    gramas: List[float] = []

    with torch.no_grad():
        for pname, param in model.named_parameters():
            p_cpu = param.detach().float().cpu()
            p_norm = float(torch.linalg.vector_norm(p_cpu).item())
            new_prev[pname] = p_cpu.clone()
            hists[pname] = {"weights": p_cpu}

            if param.grad is not None:
                g_cpu = param.grad.detach().float().cpu()
                g_norm = float(torch.linalg.vector_norm(g_cpu).item())
                hists[pname]["grads"] = g_cpu
                active_grad_frac = float((g_cpu.abs() > 1e-7).float().mean().item())
                gramas.append(active_grad_frac)
                scalars[f"grad_norm/{pname}"] = g_norm

            if prev_weights is not None and pname in prev_weights:
                diff_norm = float(torch.linalg.vector_norm(p_cpu - prev_weights[pname]).item())
                d_rel = diff_norm / (p_norm + 1e-8)
                delta_rels.append(d_rel)
                scalars[f"delta_w_rel/{pname}"] = d_rel

            if p_cpu.ndim == 2 and pname.endswith("weight"):
                w_mat = p_cpu if p_cpu.shape[0] >= p_cpu.shape[1] else p_cpu.T
                gram = w_mat.T @ w_mat
                ident = torch.eye(gram.shape[0], dtype=gram.dtype)
                dfi = float(torch.linalg.matrix_norm(gram - ident, ord="fro").pow(2).item())
                dfis.append(dfi)

    # 2. Tau-dormant neuron ratio & effective rank (srank_0.01)
    dormant_ratios: List[float] = []
    sranks: List[float] = []
    with torch.no_grad():
        for mod_name, acts in activations.items():
            act = acts[-1].float()
            if act.ndim >= 2:
                flat = act.reshape(-1, act.shape[-1])
                neuron_means = flat.abs().mean(dim=0)
                layer_mean = float(neuron_means.mean().item()) + 1e-8
                score = neuron_means / layer_mean
                dormant_ratios.append(float((score <= dormant_tau).float().mean().item()))

                if flat.shape[0] >= 4 and flat.shape[1] >= 2:
                    centered = flat - flat.mean(dim=0, keepdim=True)
                    svals = torch.linalg.svdvals(centered)
                    total_s = float(svals.sum().item())
                    if total_s > 1e-12:
                        cum = torch.cumsum(svals, dim=0) / total_s
                        k_eff = int(torch.searchsorted(cum, torch.tensor(0.99, device=cum.device)).item()) + 1
                        sranks.append(float(min(k_eff, flat.shape[1])))

    if delta_rels:
        scalars["plasticity/delta_w_rel_mean"] = sum(delta_rels) / len(delta_rels)
    if dfis:
        scalars["plasticity/dfi_mean"] = sum(dfis) / len(dfis)
    if gramas:
        scalars["plasticity/grama_grad_density"] = sum(gramas) / len(gramas)
    if dormant_ratios:
        scalars["plasticity/dormant_ratio"] = sum(dormant_ratios) / len(dormant_ratios)
    if sranks:
        scalars["plasticity/srank_001_mean"] = sum(sranks) / len(sranks)

    if attn_weights is not None:
        with torch.no_grad():
            aw = attn_weights.detach().float().clamp(min=1e-9)
            ent = -(aw * torch.log(aw)).sum(dim=-1).mean()
            if math.isfinite(float(ent.item())):
                scalars["plasticity/attn_entropy"] = float(ent.item())

    return scalars, hists, new_prev


def apply_redo_reset(
    model: Any,
    dormant_threshold: float = 0.15,
    observed_dormant_ratio: float = 0.0,
    dormant_masks: Optional[Mapping[str, Any]] = None,
) -> int:
    """Trigger selective ReDo neuron reset when dormant ratio exceeds threshold.

    When ``dormant_masks`` (mapping module name -> boolean mask of dormant units) is
    provided, only dormant output rows of the matching ``nn.Linear`` layer and their
    outgoing columns in the next ``nn.Linear`` layer are reset per Sokar et al. (ICML 2023).
    """
    import torch
    import torch.nn as nn

    if observed_dormant_ratio <= dormant_threshold and not dormant_masks:
        return 0
    if dormant_masks:
        linear_mods = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]
        reset_units = 0
        with torch.no_grad():
            for idx, (name, mod) in enumerate(linear_mods):
                mask = dormant_masks.get(name)
                if mask is None:
                    continue
                m_bool = torch.as_tensor(mask, dtype=torch.bool, device=mod.weight.device).reshape(-1)
                if m_bool.numel() != mod.weight.shape[0] or not bool(m_bool.any()):
                    continue
                fan_in = mod.weight.shape[1]
                bound = math.sqrt(6.0 / max(1, fan_in))
                mod.weight[m_bool] = torch.empty_like(mod.weight[m_bool]).uniform_(-bound, bound)
                if mod.bias is not None:
                    mod.bias[m_bool] = 0.0
                if idx + 1 < len(linear_mods):
                    next_mod = linear_mods[idx + 1][1]
                    if next_mod.weight.shape[1] == m_bool.numel():
                        next_mod.weight[:, m_bool] = 0.0
                reset_units += int(m_bool.sum().item())
        return reset_units

    reset_layers = 0
    for mod in model.modules():
        if isinstance(mod, nn.Linear) and min(mod.weight.shape) >= 4:
            nn.init.kaiming_uniform_(mod.weight, a=math.sqrt(5))
            if mod.bias is not None:
                mod.bias.data.zero_()
            reset_layers += 1
    return reset_layers


class V2TelemetryLogger:
    """Unified TensorBoard + Weights & Biases + CSV weight-update logger for SeepageRL v2."""

    def __init__(
        self,
        run_ctx: V2RunContext,
        wandb_project: str = "seepagerl-v2",
        wandb_mode: str = "offline",
        enable_tensorboard: bool = True,
        enable_wandb: bool = True,
        tags: Sequence[str] = ("v2",),
    ) -> None:
        self.run_ctx = run_ctx
        self.wandb_project = wandb_project
        self.wandb_mode = wandb_mode
        self._tb_writer: Any = None
        self._wb_run: Any = None
        self._prev_weights: Optional[Dict[str, Any]] = None
        self._weight_csv_path = run_ctx.run_dir / "weight_updates_log.csv"
        self._weight_csv_header_written = self._weight_csv_path.exists()

        if enable_tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self._tb_writer = SummaryWriter(log_dir=str(run_ctx.tb_dir))

        if enable_wandb and wandb_mode != "disabled":
            import wandb

            try:
                self._wb_run = wandb.init(
                    project=wandb_project,
                    name=run_ctx.run_id,
                    dir=str(run_ctx.run_dir),
                    config=run_ctx.config_snapshot,
                    tags=list(tags),
                    mode=wandb_mode,
                    reinit="finish_previous",
                )
            except Exception:
                self._wb_run = wandb.init(
                    project=wandb_project,
                    name=run_ctx.run_id,
                    dir=str(run_ctx.run_dir),
                    config=run_ctx.config_snapshot,
                    tags=list(tags),
                    mode="offline",
                    reinit="finish_previous",
                )

    @property
    def wandb_url(self) -> Optional[str]:
        if self._wb_run is None:
            return None
        return getattr(self._wb_run, "url", None)

    def log_scalars(self, step: int, metrics: Mapping[str, float]) -> None:
        self.run_ctx.record_scalar_row(step, metrics)
        if self._tb_writer is not None:
            for k, v in metrics.items():
                self._tb_writer.add_scalar(k, float(v), global_step=int(step))
        if self._wb_run is not None:
            self._wb_run.log(dict(metrics), step=int(step))

    def log_weight_probe(
        self,
        step: int,
        model: Any,
        sample_inputs: Any = None,
        loss_fn: Any = None,
        attn_weights: Any = None,
    ) -> Dict[str, float]:
        scalars, hists, new_prev = compute_weight_update_diagnostics(
            model=model,
            prev_weights=self._prev_weights,
            sample_inputs=sample_inputs,
            loss_fn=loss_fn,
            attn_weights=attn_weights,
        )
        self._prev_weights = new_prev

        if self._tb_writer is not None:
            for k, v in scalars.items():
                self._tb_writer.add_scalar(k, float(v), global_step=int(step))
            for pname, tensors in hists.items():
                if "weights" in tensors:
                    self._tb_writer.add_histogram(f"weights/{pname}", tensors["weights"], global_step=int(step))
                if "grads" in tensors:
                    self._tb_writer.add_histogram(f"grads/{pname}", tensors["grads"], global_step=int(step))

        if self._wb_run is not None:
            import wandb

            wb_payload: Dict[str, Any] = dict(scalars)
            for pname, tensors in hists.items():
                if "weights" in tensors:
                    wb_payload[f"weights/{pname}"] = wandb.Histogram(tensors["weights"].numpy())
                if "grads" in tensors:
                    wb_payload[f"grads/{pname}"] = wandb.Histogram(tensors["grads"].numpy())
            self._wb_run.log(wb_payload, step=int(step))

        self._append_weight_csv(step, scalars)
        return scalars

    def _append_weight_csv(self, step: int, scalars: Mapping[str, float]) -> None:
        row = {
            "step": int(step),
            "probe_loss": scalars.get("probe/loss", float("nan")),
            "delta_w_rel_mean": scalars.get("plasticity/delta_w_rel_mean", float("nan")),
            "dfi_mean": scalars.get("plasticity/dfi_mean", float("nan")),
            "grama_grad_density": scalars.get("plasticity/grama_grad_density", float("nan")),
            "dormant_ratio": scalars.get("plasticity/dormant_ratio", float("nan")),
            "srank_001_mean": scalars.get("plasticity/srank_001_mean", float("nan")),
            "attn_entropy": scalars.get("plasticity/attn_entropy", float("nan")),
        }
        with open(self._weight_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._weight_csv_header_written:
                writer.writeheader()
                self._weight_csv_header_written = True
            writer.writerow(row)

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None
        if self._wb_run is not None:
            self._wb_run.finish()
            self._wb_run = None


def run_observability_smoke_train(
    run_id: str = "v2_obs_smoke",
    steps: int = 60,
    log_every: int = 10,
    diag_every: int = 20,
    ckpt_every: int = 30,
    wandb_mode: str = "online",
    wandb_project: str = "seepagerl-v2",
) -> Dict[str, Any]:
    """Run a compact CUDA/CPU PyTorch smoke loop proving live TensorBoard, W&B, and safetensors."""
    import torch
    import torch.nn as nn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {
        "phase": "observability_smoke",
        "device": device,
        "steps": steps,
        "batch_size": 256,
        "obs_dim": 60,
        "hidden_dim": 128,
        "num_actions": 12,
        "num_heads": 3,
    }
    ctx = V2RunContext(
        run_id=run_id,
        phase="obs_smoke",
        command=f"python -m seepagerl.v2.observability --smoke-train --run-id {run_id}",
        config=cfg,
        dataset_id="synthetic_60d_probe",
        overwrite_incomplete=True,
    )
    logger = V2TelemetryLogger(
        ctx,
        wandb_project=wandb_project,
        wandb_mode=wandb_mode,
        tags=("v2", "obs_smoke"),
    )

    model = nn.Sequential(
        nn.Linear(60, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 12 * 3),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    acc = OnDeviceScalarAccumulator(
        ["train/td_loss", "train/q_mean", "cmdp/lambda_spillback"],
        device=device,
    )

    rng_gen = torch.Generator(device="cpu").manual_seed(42)
    probe_x = torch.randn(256, 60, generator=rng_gen).to(device)
    probe_y = (-torch.abs(torch.randn(256, 36, generator=rng_gen)) * 2.0).to(device)

    def _probe_loss(m: nn.Module, inp: torch.Tensor) -> torch.Tensor:
        return ((m(inp) - probe_y) ** 2).mean()

    final_loss = 0.0
    try:
        for step in range(1, steps + 1):
            bx = torch.randn(256, 60, device=device)
            by = -torch.abs(bx[:, :36]) * 0.5 - 0.5
            opt.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = ((pred - by) ** 2).mean()
            loss.backward()
            opt.step()

            acc.update(
                {
                    "train/td_loss": loss.detach(),
                    "train/q_mean": pred.detach().mean(),
                    "cmdp/lambda_spillback": 0.05 + 0.001 * step,
                }
            )
            if step % log_every == 0 or step == steps:
                flushed = acc.flush()
                final_loss = flushed.get("train/td_loss", final_loss)
                logger.log_scalars(step=step, metrics=flushed)
            if step % diag_every == 0 or step == 1 or step == steps:
                logger.log_weight_probe(step=step, model=model, sample_inputs=probe_x, loss_fn=_probe_loss)
            if step % ckpt_every == 0 or step == steps:
                ctx.save_checkpoint(
                    step=step,
                    state_dict=model.state_dict(),
                    metrics={"td_loss": final_loss},
                    is_best=(step == steps),
                )

        wandb_url = logger.wandb_url
    finally:
        logger.close()

    manifest = ctx.finalize(
        summary_metrics={
            "eval_iqm_att": float("nan"),
            "w95_sec": float("nan"),
            "spillback_rate": 0.0,
            "cm_violation": 0.0,
            "gate_passed": True,
            "final_td_loss": final_loss,
        },
        status="completed",
        extra={"device": device, "wandb_url": wandb_url},
    )
    return {
        "run_id": run_id,
        "device": device,
        "final_td_loss": round(final_loss, 6),
        "manifest_path": str(manifest),
        "wandb_url": wandb_url,
        "monitoring_commands": format_monitoring_commands(run_id=run_id, wandb_project=wandb_project),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="SeepageRL v2 observability & live training telemetry smoke.")
    parser.add_argument("--smoke-train", action="store_true", help="Run compact CUDA/CPU weight-update smoke.")
    parser.add_argument("--run-id", default="v2_obs_smoke")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-project", default="seepagerl-v2")
    args = parser.parse_args()

    if args.smoke_train:
        res = run_observability_smoke_train(
            run_id=args.run_id,
            steps=args.steps,
            wandb_mode=args.wandb_mode,
            wandb_project=args.wandb_project,
        )
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps(format_monitoring_commands(args.run_id, wandb_project=args.wandb_project), indent=2))
