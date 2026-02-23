"""Core helpers for NIAC prototype (Mesa detection, stubs)."""
from __future__ import annotations

try:  # pragma: no cover - environment dependent
    import mesa  # noqa: F401
except ImportError:
    USING_MESA_STUB = True
else:
    USING_MESA_STUB = False

__all__ = ["USING_MESA_STUB"]
