"""SQLite persistence and CSV export."""

from __future__ import annotations

import csv
import sqlite3
from typing import Any

from ctx_sweep.store import RunResult, Store, export_csv


def _result(model: str, **kw: Any) -> RunResult:
    base: dict[str, Any] = dict(
        model=model,
        quant="Q4_K_M",
        params_b=14.0,
        arch_max_ctx=131072,
        kv_cache_type="q8_0",
        flash_attention=True,
        reserve_gb=2.0,
        max_fitting_ctx=24576,
    )
    base.update(kw)
    return RunResult(**base)


def test_upsert_then_read(tmp_path):
    db = tmp_path / "r.db"
    with Store(db) as s:
        s.upsert(_result("qwen:14b", output_tokens_per_s=42.3))
        rows = s.all_results()
    assert len(rows) == 1
    assert rows[0]["model"] == "qwen:14b"
    assert rows[0]["flash_attention"] == 1  # stored as int
    assert rows[0]["measured_at"]  # timestamp filled in


def test_upsert_is_idempotent_on_key(tmp_path):
    db = tmp_path / "r.db"
    with Store(db) as s:
        s.upsert(_result("qwen:14b", max_fitting_ctx=1000))
        s.upsert(_result("qwen:14b", max_fitting_ctx=2000))  # same (model, kv, reserve)
        rows = s.all_results()
    assert len(rows) == 1
    assert rows[0]["max_fitting_ctx"] == 2000  # updated, not duplicated


def test_different_kv_type_is_a_separate_row(tmp_path):
    db = tmp_path / "r.db"
    with Store(db) as s:
        s.upsert(_result("qwen:14b", kv_cache_type="q8_0"))
        s.upsert(_result("qwen:14b", kv_cache_type="f16"))
        rows = s.all_results()
    assert len(rows) == 2


def test_spillover_columns_roundtrip(tmp_path):
    db = tmp_path / "r.db"
    with Store(db) as s:
        s.upsert(_result("qwen:14b", spillover_ctx=30720, spillover_mb=5722))
        rows = s.all_results()
    assert rows[0]["spillover_ctx"] == 30720
    assert rows[0]["spillover_mb"] == 5722


# The full schema as it was *before* the spillover columns were added (all original columns).
_OLD_SCHEMA = """
CREATE TABLE runs (
    model TEXT NOT NULL, quant TEXT, params_b REAL, arch_max_ctx INTEGER,
    kv_cache_type TEXT NOT NULL, flash_attention INTEGER NOT NULL, reserve_gb REAL NOT NULL,
    max_fitting_ctx INTEGER NOT NULL, vram_used_mb INTEGER, vram_free_mb INTEGER,
    input_tokens_per_s REAL, output_tokens_per_s REAL, prompt_eval_count INTEGER,
    prompt_eval_duration_ns INTEGER, eval_count INTEGER, eval_duration_ns INTEGER,
    ollama_version TEXT, gpu_name TEXT, measured_at TEXT NOT NULL,
    PRIMARY KEY (model, kv_cache_type, reserve_gb)
);
"""


def test_migration_adds_columns_to_old_db(tmp_path):
    db = tmp_path / "old.db"
    # Simulate a DB created before spillover columns existed.
    conn = sqlite3.connect(db)
    conn.execute(_OLD_SCHEMA)
    conn.execute(
        "INSERT INTO runs (model, kv_cache_type, reserve_gb, flash_attention, max_fitting_ctx, "
        "measured_at) VALUES ('legacy:7b', 'q8_0', 2.0, 1, 8192, '2026-01-01T00:00:00')"
    )
    conn.commit()
    conn.close()

    # Opening it migrates additively; the legacy row survives and new upserts work.
    with Store(db) as s:
        cols = {r[1] for r in s._conn.execute("PRAGMA table_info(runs)")}
        assert {"spillover_ctx", "spillover_mb"} <= cols
        s.upsert(_result("new:14b", spillover_mb=1234))
        rows = {r["model"]: r for r in s.all_results()}
    assert rows["legacy:7b"]["spillover_mb"] is None  # backfilled as NULL
    assert rows["new:14b"]["spillover_mb"] == 1234


def test_export_csv_roundtrip(tmp_path):
    db = tmp_path / "r.db"
    with Store(db) as s:
        s.upsert(_result("qwen:14b", output_tokens_per_s=42.3))
        s.upsert(_result("llama:8b", params_b=8.0))
        rows = s.all_results()
    out = tmp_path / "out.csv"
    n = export_csv(rows, out)
    assert n == 2
    with out.open(newline="") as fh:
        parsed = list(csv.DictReader(fh))
    assert len(parsed) == 2
    assert "output_tokens_per_s" in parsed[0]
    models = {r["model"] for r in parsed}
    assert models == {"qwen:14b", "llama:8b"}
