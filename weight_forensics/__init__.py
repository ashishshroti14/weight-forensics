"""weight-forensics: Zero-base forensic scanner for open-weight LLMs."""
from __future__ import annotations

from typing import Any

__all__ = ["ForensicResult", "scan_model", "__version__"]
__version__ = "0.2.0"


def __getattr__(name: str) -> Any:
    if name in ("ForensicResult", "scan_model"):
        from . import scanner

        return getattr(scanner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
