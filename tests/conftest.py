"""Pytest session guards ensuring safe optional DLL load order on Windows."""

from __future__ import annotations

try:
    import pyarrow  # noqa: F401
    import pyarrow.dataset  # noqa: F401
    import pyarrow.parquet  # noqa: F401
except ImportError:
    pass
