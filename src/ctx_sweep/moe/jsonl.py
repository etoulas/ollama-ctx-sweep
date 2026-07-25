"""Incremental JSONL results log (§6.1).

Each run appends exactly one JSON object and flushes immediately, so an interrupted sweep still
leaves a complete record of every finished run on disk for resumability and post-hoc analysis.
"""

from __future__ import annotations

import json
from pathlib import Path


def append_run(path: Path, obj: dict[str, object]) -> None:
    """Append one run object to ``path`` as a single JSON line, flushed to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, sort_keys=True))
        fh.write("\n")
        fh.flush()


def read_runs(path: Path) -> list[dict[str, object]]:
    """Read all run objects from ``path``; returns an empty list if the file doesn't exist."""
    if not path.exists():
        return []
    runs: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs
