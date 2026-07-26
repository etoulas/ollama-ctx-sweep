"""REPORT.md rendering: four sections, three commands, Swiss numbers (§6.2)."""

from __future__ import annotations

from pathlib import Path

from ctx_sweep.moe.config import MoeSettings
from ctx_sweep.moe.report import render_report
from ctx_sweep.moe.store import MoeRun, MoeStore


def _row(
    context: int, k: int, gen: float, *, ngl: int, ot_spec: str | None = None, success: bool = True
) -> MoeRun:
    return MoeRun(
        model="gemma-4-26B-A4B:Q4",
        context=context,
        n_cpu_moe=k,
        fine=False,
        success=success,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        gen_tps=gen,
        prompt_tps=400.0,
        vram_peak_mb=15000,
        vram_free_mb=800,
        ngl=ngl,
        ot_spec=ot_spec,
        threads=4,
        parallel=1,
        ubatch=256,
        flash_attention=True,
        gpu_name="RTX 4060 Ti",
        llama_version="4589",
    )


def _rows(tmp_path: Path) -> list:
    with MoeStore(tmp_path / "r.db") as store:
        store.upsert(_row(16384, 0, 47.0, ngl=99))
        store.upsert(_row(131072, 4, 12.0, ngl=36, ot_spec=r"-ot blk\.(3[0-9])\.ffn_.*_exps=CPU"))
        store.upsert(_row(65536, 0, 33.0, ngl=48))
        return store.all_results()


def test_report_has_all_sections(tmp_path: Path) -> None:
    text = render_report(_rows(tmp_path), MoeSettings())
    assert "## Environment" in text
    assert "### A. Frontier" in text
    assert "### C. Recommended configurations" in text
    assert "## D. Warnings" in text


def test_report_has_three_named_commands(tmp_path: Path) -> None:
    text = render_report(_rows(tmp_path), MoeSettings(tps_floor=30.0))
    assert "**Max context**" in text
    assert "**Balanced**" in text
    assert "**Max speed**" in text
    assert text.count("```bash") == 3
    assert "llama-server" in text
    assert "--top-k 64" in text  # inference sampling, not the temp-0 measurement path


def test_command_lines_carry_per_context_ngl_and_ot(tmp_path: Path) -> None:
    text = render_report(_rows(tmp_path), MoeSettings())
    # The Max-context row (131 072) used -ngl 36 with an -ot override; both must be reconstructed.
    assert "-ngl 36" in text
    assert r"-ot blk\.(3[0-9])\.ffn_.*_exps=CPU" in text
    assert "--n-cpu-moe 4" in text


def test_report_uses_swiss_grouping(tmp_path: Path) -> None:
    text = render_report(_rows(tmp_path), MoeSettings())
    assert "131 072" in text


def test_empty_report_is_graceful() -> None:
    assert "No results" in render_report([], MoeSettings())
