"""SQLite persistence for sweep results."""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    model                   TEXT    NOT NULL,
    quant                   TEXT,
    params_b                REAL,
    arch_max_ctx            INTEGER,
    kv_cache_type           TEXT    NOT NULL,
    flash_attention         INTEGER NOT NULL,
    reserve_gb              REAL    NOT NULL,
    max_fitting_ctx         INTEGER NOT NULL,
    vram_used_mb            INTEGER,
    vram_free_mb            INTEGER,
    spillover_ctx           INTEGER,
    spillover_mb            INTEGER,
    input_tokens_per_s      REAL,
    output_tokens_per_s     REAL,
    prompt_eval_count       INTEGER,
    prompt_eval_duration_ns INTEGER,
    eval_count              INTEGER,
    eval_duration_ns        INTEGER,
    ollama_version          TEXT,
    gpu_name                TEXT,
    measured_at             TEXT    NOT NULL,
    PRIMARY KEY (model, kv_cache_type, reserve_gb)
);
"""

# Columns added after the first schema, for additively migrating older DBs (see Store._migrate).
_ADDED_COLUMNS = {
    "spillover_ctx": "INTEGER",
    "spillover_mb": "INTEGER",
}


@dataclass
class RunResult:
    """One row: the outcome of sweeping a single model."""

    model: str
    quant: str | None
    params_b: float | None
    arch_max_ctx: int | None
    kv_cache_type: str
    flash_attention: bool
    reserve_gb: float
    max_fitting_ctx: int
    vram_used_mb: int | None = None
    vram_free_mb: int | None = None
    spillover_ctx: int | None = None  # first probed ctx above the limit that didn't fit (or None)
    spillover_mb: int | None = None  # system-RAM MB resident there (size - size_vram)
    input_tokens_per_s: float | None = None
    output_tokens_per_s: float | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration_ns: int | None = None
    eval_count: int | None = None
    eval_duration_ns: int | None = None
    ollama_version: str | None = None
    gpu_name: str | None = None
    measured_at: str = ""

    def with_timestamp(self) -> RunResult:
        if not self.measured_at:
            self.measured_at = datetime.now(UTC).isoformat(timespec="seconds")
        return self


class Store:
    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Additively add columns a DB from an earlier schema lacks (keeps existing rows)."""
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(runs)")}
        for col, decl in _ADDED_COLUMNS.items():
            if col not in existing:
                self._conn.execute(f"ALTER TABLE runs ADD COLUMN {col} {decl}")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def upsert(self, result: RunResult) -> None:
        row = asdict(result.with_timestamp())
        row["flash_attention"] = int(row["flash_attention"])
        cols = ", ".join(row)
        placeholders = ", ".join(f":{c}" for c in row)
        updates = ", ".join(f"{c}=excluded.{c}" for c in row if c not in {"model"})
        self._conn.execute(
            f"INSERT INTO runs ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT(model, kv_cache_type, reserve_gb) DO UPDATE SET {updates}",
            row,
        )
        self._conn.commit()

    def all_results(self) -> list[sqlite3.Row]:
        return list(self._conn.execute("SELECT * FROM runs ORDER BY params_b DESC, model"))


def export_csv(rows: list[sqlite3.Row], path: Path) -> int:
    """Write result rows to ``path`` as CSV. Returns the number of rows written."""
    columns = [f.name for f in fields(RunResult)]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row[c] for c in columns})
    return len(rows)
