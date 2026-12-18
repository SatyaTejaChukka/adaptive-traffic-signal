"""Immutable run versioning, safetensors checkpoints, Minari/DVC pointers, and DuckDB catalog (`v2`)."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import importlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from config import ROOT_DIR


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, Path):
        return str(obj).replace("\\", "/")
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


def collect_v2_source_hashes(root: Path = Path(ROOT_DIR)) -> Dict[str, str]:
    """Hash all active Python code and JSON configs across ``seepagerl``, ``seepage_gen``, and ``configs``."""
    hashes: Dict[str, str] = {}
    targets: List[Path] = [root / "config.py", root / "pyproject.toml"]
    for pkg_dir in (root / "src" / "seepagerl", root / "src" / "seepage_gen"):
        if pkg_dir.exists():
            targets.extend(sorted(pkg_dir.rglob("*.py")))
    cfg_dir = root / "configs"
    if cfg_dir.exists():
        targets.extend(sorted(cfg_dir.rglob("*.json")))
    for path in targets:
        if path.is_file():
            rel = str(path.relative_to(root)).replace("\\", "/")
            hashes[rel] = _sha256_file(path)
    return hashes


def collect_dependency_versions() -> Dict[str, str]:
    """Record installed Python, CUDA, SUMO, and MLOps package versions."""
    deps: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    pkgs = (
        "numpy",
        "pandas",
        "scipy",
        "torch",
        "torchrl",
        "gymnasium",
        "libsumo",
        "traci",
        "zarr",
        "minari",
        "polars",
        "duckdb",
        "plotly",
        "tensorboard",
        "wandb",
        "safetensors",
        "dvc",
        "rerun",
        "viser",
        "rliable",
    )
    for pkg in pkgs:
        try:
            mod = importlib.import_module(pkg)
            deps[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            deps[pkg] = "unavailable"
    try:
        import torch

        deps["cuda_available"] = str(bool(torch.cuda.is_available()))
        if torch.cuda.is_available():
            deps["cuda_device"] = str(torch.cuda.get_device_name(0))
    except Exception:
        deps["cuda_available"] = "False"
    return deps


def _git_state(root: Path = Path(ROOT_DIR)) -> Dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
        return {"head_commit": head, "branch": branch, "working_tree_dirty": dirty}
    except Exception as exc:
        return {"head_commit": "unknown", "branch": "unknown", "working_tree_dirty": True, "git_error": str(exc)}


def register_dataset_manifest(
    dataset_dir: Path,
    dataset_id: str,
    generator_config: Mapping[str, Any],
    qa_metrics: Mapping[str, Any],
    extra_files: Sequence[Path] = (),
) -> Path:
    """Write ``dataset_manifest.json`` with config, QA gates, and SHA-256 hashes for dataset files."""
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    file_hashes: Dict[str, str] = {}
    candidates = sorted(
        p for p in dataset_dir.rglob("*") if p.is_file() and p.name != "dataset_manifest.json"
    )
    for p in list(candidates) + [Path(x) for x in extra_files if Path(x).is_file()]:
        try:
            key = str(p.relative_to(dataset_dir)).replace("\\", "/")
        except ValueError:
            key = p.name
        file_hashes[key] = _sha256_file(p)

    corpus_digest = hashlib.sha256(
        json.dumps(file_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest = {
        "schema_version": "2.0.0",
        "dataset_id": dataset_id,
        "dataset_sha256": corpus_digest,
        "created_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": _git_state(),
        "generator_config": _to_jsonable(generator_config),
        "qa_metrics": _to_jsonable(qa_metrics),
        "files_sha256": file_hashes,
    }
    out = dataset_dir / "dataset_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def save_checkpoint_safetensors(
    path: Path,
    state_dict: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save compact model weights in ``.safetensors`` format alongside a JSON metadata sidecar."""
    from safetensors.torch import save_file
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = {
        str(k): v.detach().cpu().contiguous() if isinstance(v, torch.Tensor) else torch.as_tensor(v).cpu().contiguous()
        for k, v in state_dict.items()
    }
    save_file(contiguous, str(path))
    if metadata is not None:
        sidecar = path.with_suffix(".meta.json")
        sidecar.write_text(json.dumps(_to_jsonable(metadata), indent=2), encoding="utf-8")
    return path


def load_checkpoint_safetensors(path: Path, device: str = "cpu") -> Dict[str, Any]:
    """Load ``.safetensors`` weights onto the requested device."""
    from safetensors.torch import load_file

    return load_file(str(path), device=device)


class V2RunContext:
    """Manages immutable run outputs, checkpoints, Parquet scalars, manifest, and DuckDB catalog."""

    def __init__(
        self,
        run_id: str,
        phase: str,
        command: str,
        config: Optional[Mapping[str, Any]] = None,
        dataset_id: str = "",
        dataset_sha256: str = "",
        runs_root: Path = Path(ROOT_DIR) / "artifacts" / "runs",
        tb_root: Path = Path(ROOT_DIR) / "artifacts" / "tb",
        catalog_path: Path = Path(ROOT_DIR) / "artifacts" / "runs_catalog.parquet",
        overwrite_incomplete: bool = False,
    ) -> None:
        self.run_id = run_id
        self.phase = phase
        self.command = command
        self.dataset_id = dataset_id
        self.dataset_sha256 = dataset_sha256
        self.runs_root = Path(runs_root)
        self.run_dir = self.runs_root / run_id
        self.tb_dir = Path(tb_root) / run_id
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.catalog_path = Path(catalog_path)
        self.started_iso = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._start_wall = time.perf_counter()

        manifest_file = self.run_dir / "manifest.json"
        if self.run_dir.exists():
            if manifest_file.exists() and not overwrite_incomplete:
                raise FileExistsError(
                    f"Immutable run directory already finalized: {self.run_dir}. "
                    "Choose a new --run-id to preserve provenance."
                )
            if not overwrite_incomplete:
                raise FileExistsError(
                    f"Run directory already exists: {self.run_dir}. Use a unique run_id."
                )

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.tb_dir.mkdir(parents=True, exist_ok=True)

        self.config_snapshot = _to_jsonable(config or {})
        (self.run_dir / "config_snapshot.json").write_text(
            json.dumps(self.config_snapshot, indent=2),
            encoding="utf-8",
        )
        self._scalar_rows: List[Dict[str, Any]] = []

    def record_scalar_row(self, step: int, metrics: Mapping[str, Any]) -> None:
        row: Dict[str, Any] = {"run_id": self.run_id, "step": int(step)}
        for k, v in metrics.items():
            row[str(k)] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
        self._scalar_rows.append(row)

    def save_checkpoint(
        self,
        step: int,
        state_dict: Mapping[str, Any],
        metrics: Optional[Mapping[str, Any]] = None,
        is_best: bool = False,
        optimizer_state: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        meta = {
            "run_id": self.run_id,
            "step": int(step),
            "saved_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "metrics": _to_jsonable(metrics or {}),
        }
        ckpt_path = self.ckpt_dir / f"step_{step:06d}.safetensors"
        save_checkpoint_safetensors(ckpt_path, state_dict, metadata=meta)
        if is_best:
            save_checkpoint_safetensors(self.ckpt_dir / "best_eval_iqm.safetensors", state_dict, metadata=meta)
        if optimizer_state is not None:
            import torch

            torch.save(optimizer_state, self.ckpt_dir / f"step_{step:06d}.opt.pt")
        return ckpt_path

    def flush_scalars_parquet(self) -> Optional[Path]:
        if not self._scalar_rows:
            return None
        import polars as pl

        out = self.run_dir / "train_scalars.parquet"
        pl.DataFrame(self._scalar_rows).write_parquet(out)
        return out

    def write_json_artifact(self, filename: str, payload: Any) -> Path:
        out = self.run_dir / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_to_jsonable(payload), indent=2), encoding="utf-8")
        return out

    def finalize(
        self,
        summary_metrics: Optional[Mapping[str, Any]] = None,
        status: str = "completed",
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Flush Parquet tables, compute output SHA-256s, write ``manifest.json``, and update DuckDB catalog."""
        self.flush_scalars_parquet()
        elapsed = round(time.perf_counter() - self._start_wall, 3)

        output_hashes: Dict[str, str] = {}
        for p in sorted(self.run_dir.rglob("*")):
            if p.is_file() and p.name != "manifest.json":
                rel = str(p.relative_to(self.run_dir)).replace("\\", "/")
                output_hashes[rel] = _sha256_file(p)

        git_info = _git_state()
        deps = collect_dependency_versions()
        summary = _to_jsonable(summary_metrics or {})

        manifest = {
            "schema_version": "2.0.0",
            "run_id": self.run_id,
            "phase": self.phase,
            "status": status,
            "started_iso": self.started_iso,
            "finished_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "duration_sec": elapsed,
            "command": self.command,
            "git": git_info,
            "dataset": {
                "dataset_id": self.dataset_id,
                "dataset_sha256": self.dataset_sha256,
            },
            "dependencies": deps,
            "summary_metrics": summary,
            "source_sha256": collect_v2_source_hashes(),
            "output_sha256": output_hashes,
            "tb_dir": str(self.tb_dir.relative_to(Path(ROOT_DIR))).replace("\\", "/")
            if self.tb_dir.is_relative_to(Path(ROOT_DIR))
            else str(self.tb_dir),
            "extra": _to_jsonable(extra or {}),
        }
        manifest_path = self.run_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        self._upsert_catalog_row(
            {
                "run_id": self.run_id,
                "phase": self.phase,
                "status": status,
                "finished_iso": manifest["finished_iso"],
                "duration_sec": elapsed,
                "git_commit": git_info.get("head_commit", "unknown"),
                "working_tree_dirty": bool(git_info.get("working_tree_dirty", True)),
                "dataset_id": self.dataset_id,
                "dataset_sha256": self.dataset_sha256,
                "eval_iqm_att": float(summary.get("eval_iqm_att", float("nan"))),
                "w95_sec": float(summary.get("w95_sec", float("nan"))),
                "spillback_rate": float(summary.get("spillback_rate", float("nan"))),
                "cm_violation": float(summary.get("cm_violation", float("nan"))),
                "gate_passed": bool(summary.get("gate_passed", False)),
                "manifest_path": str(manifest_path).replace("\\", "/"),
            }
        )
        return manifest_path

    def _upsert_catalog_row(self, row: Dict[str, Any]) -> None:
        import polars as pl

        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        new_df = pl.DataFrame([row])
        if self.catalog_path.exists():
            old_df = pl.read_parquet(self.catalog_path).filter(pl.col("run_id") != self.run_id)
            combined = pl.concat([old_df, new_df], how="diagonal_relaxed")
        else:
            combined = new_df
        combined.write_parquet(self.catalog_path)


def query_runs_catalog(
    sql: Optional[str] = None,
    catalog_path: Path = Path(ROOT_DIR) / "artifacts" / "runs_catalog.parquet",
) -> Any:
    """Query the local versioned run registry via DuckDB and return a DataFrame."""
    import duckdb

    cat = Path(catalog_path)
    if not cat.exists():
        raise FileNotFoundError(f"Run catalog does not exist yet: {cat}")
    posix = str(cat).replace("\\", "/")
    query = sql or (
        "SELECT run_id, phase, status, git_commit, working_tree_dirty, "
        "dataset_id, eval_iqm_att, w95_sec, spillback_rate, gate_passed, finished_iso "
        f"FROM '{posix}' ORDER BY finished_iso DESC"
    )
    return duckdb.sql(query).df()
