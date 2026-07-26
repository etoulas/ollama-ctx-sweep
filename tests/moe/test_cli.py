"""CLI behaviour: dry-run starts nothing, report-only regenerates, missing model errors."""

from __future__ import annotations

from pathlib import Path

from ctx_sweep.moe.__main__ import main
from ctx_sweep.moe.store import MoeRun, MoeStore


def test_dry_run_prints_plan_and_starts_nothing(capsys, tmp_path: Path) -> None:
    code = main(
        [
            "--model",
            str(tmp_path / "m.gguf"),
            "--contexts",
            "16384,32768",
            "--layers",
            "30",
            "--dry-run",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "dry run" in out
    assert "16384" in out and "32768" in out
    assert "llama-fit-params computes -ngl/-ot" in out
    assert "-ngl 99" not in out  # -ngl is no longer a fixed sweep-wide param


def test_missing_model_errors(tmp_path: Path) -> None:
    # report-only tolerates no model (reads whatever is stored).
    assert (
        main(["--report-only", "--db", str(tmp_path / "r.db"), "--output-dir", str(tmp_path)]) == 0
    )
    assert main([]) == 1  # a sweep needs a model


def test_report_only_writes_markdown(tmp_path: Path) -> None:
    db = tmp_path / "results.db"
    with MoeStore(db) as store:
        store.upsert(
            MoeRun(
                model="m.gguf",
                context=16384,
                n_cpu_moe=3,
                fine=False,
                success=True,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                gen_tps=40.0,
            )
        )
    code = main(["--report-only", "--db", str(db), "--output-dir", str(tmp_path)])
    assert code == 0
    report = (tmp_path / "REPORT.md").read_text()
    assert "### A. Frontier" in report
