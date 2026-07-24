"""Selecting a stored result and rendering it as a Modelfile."""

from __future__ import annotations

from typing import Any

import pytest

from ctx_sweep.modelfile import (
    ModelfileError,
    build_modelfile,
    filter_results,
    modelfile_filename,
    partition_fitting,
    select_result,
)
from ctx_sweep.store import RunResult, Store


def _seed(db, results: list[RunResult]):
    with Store(db) as s:
        for r in results:
            s.upsert(r)
        return s.all_results()


def _r(model: str, **kw: Any) -> RunResult:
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


def test_select_unique_match(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("qwen:14b")])
    row = select_result(rows, "qwen:14b")
    assert row["max_fitting_ctx"] == 24576


def test_select_by_reserve_gb(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [
            _r("qwen:14b", reserve_gb=2.0, max_fitting_ctx=16384),
            _r("qwen:14b", reserve_gb=1.0, max_fitting_ctx=24576),
        ],
    )
    row = select_result(rows, "qwen:14b", reserve_gb=1.0)
    assert row["reserve_gb"] == 1.0
    assert row["max_fitting_ctx"] == 24576


def test_select_by_kv_cache_type(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [
            _r("qwen:14b", kv_cache_type="q8_0", max_fitting_ctx=24576),
            _r("qwen:14b", kv_cache_type="f16", max_fitting_ctx=12288),
        ],
    )
    row = select_result(rows, "qwen:14b", kv_cache_type="f16")
    assert row["kv_cache_type"] == "f16"
    assert row["max_fitting_ctx"] == 12288


def test_ambiguous_match_raises_and_lists_options(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [
            _r("qwen:14b", reserve_gb=2.0),
            _r("qwen:14b", reserve_gb=1.0),
        ],
    )
    with pytest.raises(ModelfileError) as exc:
        select_result(rows, "qwen:14b")
    assert "narrow with" in str(exc.value)
    assert "reserve=1" in str(exc.value)


def test_unknown_model_lists_known(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("qwen:14b")])
    with pytest.raises(ModelfileError) as exc:
        select_result(rows, "nope:70b")
    assert "qwen:14b" in str(exc.value)


def test_no_row_for_requested_reserve(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("qwen:14b", reserve_gb=2.0)])
    with pytest.raises(ModelfileError) as exc:
        select_result(rows, "qwen:14b", reserve_gb=1.0)
    assert "reserve=1" in str(exc.value)


def test_zero_ctx_is_refused(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("big:70b", max_fitting_ctx=0)])
    with pytest.raises(ModelfileError) as exc:
        select_result(rows, "big:70b")
    assert "did not fit" in str(exc.value)


def test_build_modelfile_contents(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [_r("qwen:14b", max_fitting_ctx=24576, output_tokens_per_s=42.3, gpu_name="RTX 4060 Ti")],
    )
    out = build_modelfile(rows[0])
    assert "FROM qwen:14b" in out
    assert "PARAMETER num_ctx 24576" in out
    # Provenance that keeps num_ctx meaningful must be carried through.
    assert "OLLAMA_KV_CACHE_TYPE=q8_0" in out
    assert "OLLAMA_FLASH_ATTENTION=1" in out
    assert "42.3 output tok/s" in out


def test_build_modelfile_reflects_kv_and_flash(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [_r("qwen:14b", kv_cache_type="f16", flash_attention=False)],
    )
    out = build_modelfile(rows[0])
    assert "OLLAMA_KV_CACHE_TYPE=f16" in out
    assert "OLLAMA_FLASH_ATTENTION=0" in out


def test_partition_fitting_splits_on_ctx(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [
            _r("a:8b", max_fitting_ctx=32768),
            _r("b:70b", max_fitting_ctx=0),  # never fit
        ],
    )
    fits, skipped = partition_fitting(rows)
    assert {r["model"] for r in fits} == {"a:8b"}
    assert {r["model"] for r in skipped} == {"b:70b"}


def test_filter_results_narrows_by_reserve_and_kv(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [
            _r("a:8b", reserve_gb=1.0, kv_cache_type="q8_0"),
            _r("a:8b", reserve_gb=2.0, kv_cache_type="q8_0"),
            _r("a:8b", reserve_gb=1.0, kv_cache_type="f16"),
        ],
    )
    got = filter_results(rows, reserve_gb=1.0, kv_cache_type="q8_0")
    assert len(got) == 1
    assert got[0]["reserve_gb"] == 1.0 and got[0]["kv_cache_type"] == "q8_0"


def test_modelfile_filename_encodes_pk_and_sanitizes(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [_r("qwen2.5:14b-instruct-q4_K_M", reserve_gb=1.0, kv_cache_type="q8_0")],
    )
    name = modelfile_filename(rows[0])
    assert ":" not in name  # tag colon sanitized away
    assert name == "Modelfile.qwen2.5_14b-instruct-q4_K_M.q8_0.r1"
