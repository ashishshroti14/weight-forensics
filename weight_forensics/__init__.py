"""weight-forensics: Zero-base forensic scanner for open-weight LLMs."""
from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_THRESHOLDS",
    "ForensicResult",
    "evaluate_forensics",
    "scan_model",
    "__version__",
]
__version__ = "1.0.0"


def __getattr__(name: str) -> Any:
    if name in ("DEFAULT_THRESHOLDS", "ForensicResult", "evaluate_forensics", "scan_model"):
        from . import scanner

        return getattr(scanner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
