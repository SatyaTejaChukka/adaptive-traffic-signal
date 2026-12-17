"""Immutable run-directory manifest and provenance hash recorder (`Phase E2`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import scipy

from config import ROOT_DIR
from seepagerl.experiments.protocol import ExperimentProtocolConfig


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_source_hashes(root: Path = Path(ROOT_DIR)) -> Dict[str, str]:
    """Hash all active configuration and Python package modules deterministically."""
    hashes: Dict[str, str] = {}
    targets: List[Path] = [root / "config.py", root / "pyproject.toml"]
    src_pkg = root / "src" / "seepagerl"
    if src_pkg.exists():
        targets.extend(sorted(src_pkg.rglob("*.py")))
    cfg_dir = root / "configs"
    if cfg_dir.exists():
        targets.extend(sorted(cfg_dir.rglob("*.json")))

    for path in targets:
        if path.is_file():
            rel = str(path.relative_to(root)).replace("\\", "/")
            hashes[rel] = _sha256_file(path)
    return hashes


def _git_state(root: Path = Path(ROOT_DIR)) -> Dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
        return {"head_commit": head, "working_tree_dirty": dirty}
    except Exception as exc:
        return {"head_commit": "unknown", "working_tree_dirty": True, "git_error": str(exc)}


def create_run_dir(run_id: str, base_dir: Path = Path(ROOT_DIR) / "artifacts" / "runs") -> Path:
    """Create a strictly fresh immutable directory under ``artifacts/runs/<run_id>/``."""
    out_dir = base_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def write_run_manifest(
    run_dir: Path,
    protocol: ExperimentProtocolConfig,
    command: str,
    artifacts_written: Dict[str, str],
    extra: Dict[str, Any] | None = None,
) -> Path:
    """Write ``manifest.json`` containing full provenance, versions, seeds, and output hashes."""
    import importlib

    deps: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }
    for pkg in ("traci", "sumolib", "sumo"):
        try:
            mod = importlib.import_module(pkg)
            deps[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            deps[pkg] = "unavailable"

    output_hashes: Dict[str, str] = {}
    for key, rel_path in artifacts_written.items():
        p = run_dir / rel_path
        if p.exists() and p.is_file():
            output_hashes[rel_path] = _sha256_file(p)

    manifest = {
        "run_id": protocol.run_id,
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": command,
        "git": _git_state(),
        "dependencies": deps,
        "protocol": {
            "num_train_episodes": protocol.num_train_episodes,
            "train_sim_duration_sec": protocol.train_sim_duration_sec,
            "eval_sim_duration_sec": protocol.eval_sim_duration_sec,
            "eval_warmup_sec": protocol.eval_warmup_sec,
            "train_seed_offsets": list(protocol.train_seed_offsets),
            "train_seeds_count": len(protocol.train_seeds),
            "train_seeds": list(protocol.train_seeds),
            "val_seeds": list(protocol.val_seeds),
            "test_seeds": list(protocol.test_seeds),
            "scenarios": list(protocol.scenarios),
            "train_scenarios": list(protocol.train_scenarios),
            "profiles": list(protocol.profiles),
            "sumo_cross_seeds": list(protocol.sumo_cross_seeds),
        },
        "source_sha256": collect_source_hashes(),
        "output_sha256": output_hashes,
        "extra": extra or {},
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
