"""Resolve dataset roots, tolerating both ``data/`` and ``datasets/`` layouts."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ..utils.config import resolve_path


def _alternates(path: Path) -> Iterable[Path]:
    yield path
    parts = list(path.parts)
    for old, new in (("datasets", "data"), ("data", "datasets")):
        if old in parts:
            index = parts.index(old)
            alternate = Path(*parts[:index], new, *parts[index + 1 :])
            if alternate != path:
                yield alternate


def resolve_dataset_path(configured: str | Path, must_exist: bool = False) -> Path:
    """Return the first existing candidate (configured path first).

    Supports projects where the raw-data folder is called either ``data`` or
    ``datasets``. When nothing exists, the configured path is returned so error
    messages point at the intended location.
    """
    base = resolve_path(configured)
    for candidate in _alternates(base):
        if candidate.exists():
            return candidate
    if must_exist:
        return base
    return base
