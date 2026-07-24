"""Recommendation logic and rendering."""

from __future__ import annotations

from ctx_sweep.report import recommend, render
from ctx_sweep.store import RunResult, Store


def _seed(db, results: list[RunResult]):
    with Store(db) as s:
        for r in results:
            s.upsert(r)
        return s.all_results()


def _r(model, params_b, max_ctx, **kw) -> RunResult:
    return RunResult(
        model=model,
        quant="Q4_K_M",
        params_b=params_b,
        arch_max_ctx=131072,
        kv_cache_type="q8_0",
        flash_attention=True,
        reserve_gb=2.0,
        max_fitting_ctx=max_ctx,
        **kw,
    )


def test_recommend_picks_largest_eligible(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [
            _r("small:8b", 8.0, 65536),
            _r("mid:14b", 14.0, 24576),
            _r("big:27b", 27.0, 0),  # doesn't fit -> excluded
        ],
    )
    rec = recommend(rows, threshold_ctx=8192)
    assert rec is not None
    assert rec["model"] == "mid:14b"  # biggest params among those clearing 8192


def test_recommend_none_when_nothing_clears_threshold(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("small:8b", 8.0, 4096)])
    assert recommend(rows, threshold_ctx=8192) is None


def test_recommend_tie_breaks_on_context(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [
            _r("a:14b", 14.0, 16384),
            _r("b:14b", 14.0, 32768),  # same params, more ctx -> wins
        ],
    )
    rec = recommend(rows, threshold_ctx=8192)
    assert rec is not None
    assert rec["model"] == "b:14b"


def test_render_empty():
    assert "No results" in render([], threshold_ctx=8192)


def test_render_includes_models_and_recommendation(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("mid:14b", 14.0, 24576, output_tokens_per_s=42.3)])
    out = render(rows, threshold_ctx=8192)
    assert "mid:14b" in out
    assert "Recommended: mid:14b" in out


def test_render_shows_spillover_column(tmp_path):
    rows = _seed(
        tmp_path / "r.db", [_r("mid:14b", 14.0, 24576, spillover_ctx=25600, spillover_mb=900)]
    )
    out = render(rows, threshold_ctx=8192)
    assert "SPILL@+1" in out
    assert "900" in out
