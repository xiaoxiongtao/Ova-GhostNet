"""Writing experiment artifacts (config snapshots, history, metrics)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


def to_builtin(obj: Any) -> Any:
    """Recursively convert NumPy/pandas/Path values to JSON-safe objects."""
    if isinstance(obj, Mapping):
        return {str(key): to_builtin(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


class ResultsWriter:
    """Owns the layout of a single run directory.

    ``<run_dir>`` receives ``config.yaml``, ``train.log``, ``history.jsonl``,
    ``history.csv`` and ``checkpoints/``. Evaluation artifacts are written by
    :mod:`ovaghostnet.engine.evaluator`.
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.eval_dir = self.run_dir / "eval"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_config(self, config: Mapping[str, Any]) -> Path:
        from .config import config_to_yaml

        path = self.run_dir / "config.yaml"
        path.write_text(config_to_yaml(config), encoding="utf-8")
        return path

    def append_history(self, row: Mapping[str, Any]) -> None:
        path = self.run_dir / "history.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(to_builtin(dict(row)), ensure_ascii=False) + "\n")

    def read_history(self) -> list[dict[str, Any]]:
        path = self.run_dir / "history.jsonl"
        rows: list[dict[str, Any]] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def write_history_csv(self, rows: Iterable[Mapping[str, Any]]) -> Path | None:
        rows = [dict(row) for row in rows]
        if not rows:
            return None
        # Union of keys, preserving first-seen order.
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        path = self.run_dir / "history.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: to_builtin(row.get(key, "")) for key in fieldnames})
        return path

    def save_json(self, filename: str, payload: Any) -> Path:
        path = self.run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(to_builtin(payload), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path


def write_dataframe(frame: Any, path: str | Path) -> Path:
    """Write a pandas DataFrame as CSV, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")
    return path


def frame_to_markdown(frame: Any, index: bool = False, **kwargs: Any) -> str:
    """Render a DataFrame as Markdown, with a no-``tabulate`` fallback."""
    try:
        return frame.to_markdown(index=index, **kwargs)
    except ImportError:
        columns = [str(column) for column in frame.columns]
        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        for _, row in frame.iterrows():
            lines.append("| " + " | ".join(str(row[column]) for column in frame.columns) + " |")
        return "\n".join(lines)
