"""SeepageRL v2 calibrated data generation and libsumo SL2015 simulation package."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys


def ensure_clean_libsumo_env() -> str:
    """Prevent Windows SUMO/tools Python 3.11 bindings from shadowing PyPI ``libsumo``.

    Returns the resolved ``SUMO_HOME`` directory while stripping any ``SUMO\\tools``
    entries from ``PYTHONPATH`` and ``sys.path`` before importing ``libsumo``.
    """
    sumo_home = os.environ.get("SUMO_HOME", "").strip()
    if not sumo_home:
        sumo_bin = shutil.which("sumo")
        if sumo_bin:
            sumo_home = str(Path(sumo_bin).resolve().parent.parent)
            os.environ["SUMO_HOME"] = sumo_home

    tools_markers = ("sumo\\tools", "sumo/tools")
    raw_pypath = os.environ.get("PYTHONPATH", "")
    if raw_pypath:
        kept = [
            entry
            for entry in raw_pypath.split(os.pathsep)
            if entry and not any(m in entry.lower() for m in tools_markers)
        ]
        os.environ["PYTHONPATH"] = os.pathsep.join(kept)

    sys.path[:] = [
        entry
        for entry in sys.path
        if not any(m in entry.lower() for m in tools_markers)
    ]
    return sumo_home


def import_libsumo():
    """Safely import PyPI ``libsumo`` on Windows/Linux after clearing ``SUMO\\tools``."""
    ensure_clean_libsumo_env()
    # On Windows, pyarrow submodules must bind Arrow DLLs before libsumo modifies DLL paths.
    try:
        import pyarrow  # noqa: F401
        import pyarrow.dataset  # noqa: F401
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        pass
    import libsumo  # type: ignore

    return libsumo


__all__ = ["ensure_clean_libsumo_env", "import_libsumo"]
