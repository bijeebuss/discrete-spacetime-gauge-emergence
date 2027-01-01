"""Modular experiment library for Campaign #2 (gauge-bridge-001)."""
from __future__ import annotations

import importlib
from typing import Any

_SWEEP_MODULES = {
    "exp_gauge005",
    "exp_gauge006",
    "exp_gauge007",
    "exp_gauge008",
}


def __getattr__(name: str) -> Any:
    """Backwards-compatible re-export for `from gauge_lib import exp_gauge00N`."""
    if name in _SWEEP_MODULES or name.startswith("exp_gauge"):
        return importlib.import_module(f".sweeps.{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
