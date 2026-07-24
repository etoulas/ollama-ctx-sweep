"""SQLite persistence and CSV export."""

from __future__ import annotations

import csv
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
