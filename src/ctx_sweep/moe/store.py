"""SQLite persistence for ``moe-sweep`` — a **new ``moe_runs`` table** in the same ``results.db``.

This never touches the Ollama ``runs`` table: ``CREATE TABLE IF NOT EXISTS moe_runs`` coexists with
it. One row per configuration (a completed probe, success or failure), keyed so ``--resume`` can
skip configs already measured. Mirrors the migration pattern of ``ctx_sweep.store``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS moe_runs (
    model               TEXT    NOT NULL,
    model_path          TEXT,
    quant               TEXT,
    context             INTEGER NOT NULL,
    n_cpu_moe           INTEGER NOT NULL,
    fine                INTEGER NOT NULL,
    ot_spec             TEXT,
    success             INTEGER NOT NULL,
    failure_reason      TEXT,
    prompt_tps          REAL,
    gen_tps             REAL,
    gen_tps_min         REAL,
    gen_tps_max         REAL,
    ttft_ms             REAL,
    load_time_s         REAL,
    vram_peak_mb        INTEGER,
    vram_free_mb        INTEGER,
    ram_peak_mb         INTEGER,
    ram_min_avail_mb    INTEGER,
    spec_accept_rate    REAL,
    repeats             INTEGER,
    prompt_fill         REAL,
    n_predict           INTEGER,
    threads             INTEGER,
    ubatch              INTEGER,
    cache_type_k        TEXT    NOT NULL,
    cache_type_v        TEXT    NOT NULL,
    flash_attention     INTEGER,
    parallel            INTEGER,
    ngl                 INTEGER,
    spec_type           TEXT,
    idle_vram_mb        INTEGER,
    llama_version       TEXT,
    gpu_name            TEXT,
    driver_version      TEXT,
    cuda_version        TEXT,
    measured_at         TEXT    NOT NULL,
    PRIMARY KEY (model, context, n_cpu_moe, fine, cache_type_k, cache_type_v)
);
"""

# Columns added after the first schema, for additively migrating older DBs (see MoeStore._migrate).
_ADDED_COLUMNS: dict[str, str] = {}

_KEY_COLUMNS = ("model", "context", "n_cpu_moe", "fine", "cache_type_k", "cache_type_v")


@dataclass
class MoeRun:
    """One row: the outcome of probing a single (model, context, offload) configuration."""

    model: str
    context: int
    n_cpu_moe: int
    fine: bool
    success: bool
    cache_type_k: str
    cache_type_v: str
    model_path: str | None = None
    quant: str | None = None
    ot_spec: str | None = None
    failure_reason: str | None = None
    prompt_tps: float | None = None
    gen_tps: float | None = None
    gen_tps_min: float | None = None
    gen_tps_max: float | None = None
    ttft_ms: float | None = None
    load_time_s: float | None = None
    vram_peak_mb: int | None = None
    vram_free_mb: int | None = None
    ram_peak_mb: int | None = None
    ram_min_avail_mb: int | None = None
    spec_accept_rate: float | None = None
    repeats: int | None = None
    prompt_fill: float | None = None
    n_predict: int | None = None
    threads: int | None = None
    ubatch: int | None = None
    flash_attention: bool | None = None
    parallel: int | None = None
    ngl: int | None = None
    spec_type: str | None = None
    idle_vram_mb: int | None = None
    llama_version: str | None = None
    gpu_name: str | None = None
    driver_version: str | None = None
    cuda_version: str | None = None
    measured_at: str = ""

    def with_timestamp(self) -> MoeRun:
        if not self.measured_at:
            self.measured_at = datetime.now(UTC).isoformat(timespec="seconds")
        return self


_BOOL_COLUMNS = ("fine", "success", "flash_attention")


class MoeStore:
    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Additively add columns a DB from an earlier schema lacks (keeps existing rows)."""
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(moe_runs)")}
        for col, decl in _ADDED_COLUMNS.items():
            if col not in existing:
                self._conn.execute(f"ALTER TABLE moe_runs ADD COLUMN {col} {decl}")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> MoeStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def upsert(self, run: MoeRun) -> None:
        row = asdict(run.with_timestamp())
        for col in _BOOL_COLUMNS:
            if row.get(col) is not None:
                row[col] = int(row[col])
        cols = ", ".join(row)
        placeholders = ", ".join(f":{c}" for c in row)
        updates = ", ".join(f"{c}=excluded.{c}" for c in row if c not in _KEY_COLUMNS)
        conflict = ", ".join(_KEY_COLUMNS)
        self._conn.execute(
            f"INSERT INTO moe_runs ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT({conflict}) DO UPDATE SET {updates}",
            row,
        )
        self._conn.commit()

    def has_config(
        self, model: str, context: int, n_cpu_moe: int, fine: bool, ck: str, cv: str
    ) -> bool:
        """Whether a row for this exact configuration already exists (for ``--resume``)."""
        cur = self._conn.execute(
            "SELECT 1 FROM moe_runs WHERE model=? AND context=? AND n_cpu_moe=? AND fine=? "
            "AND cache_type_k=? AND cache_type_v=? LIMIT 1",
            (model, context, n_cpu_moe, int(fine), ck, cv),
        )
        return cur.fetchone() is not None

    def all_results(self) -> list[sqlite3.Row]:
        return list(
            self._conn.execute("SELECT * FROM moe_runs ORDER BY model, context, n_cpu_moe, fine")
        )

    def results_for(self, model: str) -> list[sqlite3.Row]:
        return [r for r in self.all_results() if r["model"] == model]


def run_columns() -> list[str]:
    return [f.name for f in fields(MoeRun)]
