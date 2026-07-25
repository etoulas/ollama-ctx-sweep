"""The new ``moe_runs`` table coexists with the Ollama ``runs`` table and never touches it."""

from __future__ import annotations

from pathlib import Path

from ctx_sweep.moe.store import MoeRun, MoeStore
from ctx_sweep.store import RunResult, Store


def _run(context: int, k: int, success: bool = True, gen: float | None = 40.0) -> MoeRun:
    return MoeRun(
        model="fake-model.gguf",
        context=context,
        n_cpu_moe=k,
        fine=False,
        success=success,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        gen_tps=gen,
    )


def test_moe_table_coexists_with_runs(tmp_path: Path) -> None:
    db = tmp_path / "results.db"
    # Pre-populate the Ollama table.
    with Store(db) as store:
        store.upsert(
            RunResult(
                model="qwen:7b",
                quant="Q4",
                params_b=7.0,
                arch_max_ctx=32768,
                kv_cache_type="q8_0",
                flash_attention=True,
                reserve_gb=2.0,
                max_fitting_ctx=16384,
            )
        )
    # Opening the moe store must not disturb the existing runs row.
    with MoeStore(db) as moe:
        moe.upsert(_run(16384, 3))
        tables = {
            r[0] for r in moe._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"runs", "moe_runs"} <= tables
    with Store(db) as store:
        rows = store.all_results()
    assert len(rows) == 1 and rows[0]["model"] == "qwen:7b"


def test_upsert_and_has_config(tmp_path: Path) -> None:
    with MoeStore(tmp_path / "r.db") as store:
        assert not store.has_config("fake-model.gguf", 16384, 3, False, "q8_0", "q8_0")
        store.upsert(_run(16384, 3))
        assert store.has_config("fake-model.gguf", 16384, 3, False, "q8_0", "q8_0")
        # A different offload is a different config.
        assert not store.has_config("fake-model.gguf", 16384, 4, False, "q8_0", "q8_0")


def test_upsert_is_idempotent_on_key(tmp_path: Path) -> None:
    with MoeStore(tmp_path / "r.db") as store:
        store.upsert(_run(16384, 3, gen=40.0))
        store.upsert(_run(16384, 3, gen=42.0))  # same key, new value
        rows = store.all_results()
    assert len(rows) == 1
    assert rows[0]["gen_tps"] == 42.0
