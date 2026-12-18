"""SeepageRL v2: Deep Multi-Objective World-Model RL, Versioning, and Observability."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "V2RunContext": ("seepagerl.v2.versioning", "V2RunContext"),
    "load_checkpoint_safetensors": ("seepagerl.v2.versioning", "load_checkpoint_safetensors"),
    "query_runs_catalog": ("seepagerl.v2.versioning", "query_runs_catalog"),
    "register_dataset_manifest": ("seepagerl.v2.versioning", "register_dataset_manifest"),
    "OnDeviceScalarAccumulator": ("seepagerl.v2.observability", "OnDeviceScalarAccumulator"),
    "V2TelemetryLogger": ("seepagerl.v2.observability", "V2TelemetryLogger"),
    "apply_redo_reset": ("seepagerl.v2.observability", "apply_redo_reset"),
    "compute_weight_update_diagnostics": ("seepagerl.v2.observability", "compute_weight_update_diagnostics"),
    "format_monitoring_commands": ("seepagerl.v2.observability", "format_monitoring_commands"),
    "run_observability_smoke_train": ("seepagerl.v2.observability", "run_observability_smoke_train"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
