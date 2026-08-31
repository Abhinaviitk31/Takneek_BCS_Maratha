"""Shared helpers for the format preprocessors.

The logging contract for the whole package: a clean load prints NOTHING, and
any load with a problem prints exactly ONE line. Individual loaders therefore
collect issues and return them; only `dispatch.load_any_image` prints.
"""
from __future__ import annotations

LOADER_VERBOSE = False       # True also logs clean loads; for debugging only


def warn(source, issues) -> None:
    """Emit one `[WARN] <source>: a; b; c` line, or nothing if `issues` is empty."""
    if issues:
        print(f"[WARN] {source}: " + "; ".join(str(i) for i in issues), flush=True)
