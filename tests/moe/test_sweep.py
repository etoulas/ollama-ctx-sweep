"""The 2-D frontier: minimum-offload binary search, seeding, dense collapse, persistence, resume."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ctx_sweep.moe.config import MoeSettings
from ctx_sweep.moe.env_probe import Environment
from ctx_sweep.moe.jsonl import read_runs
from ctx_sweep.moe.probe import ConfigResult, Offload
from ctx_sweep.moe.store import MoeRun, MoeStore
from ctx_sweep.moe.sweep import _check_monotonicity, sweep_model


def _threshold_run_config(
    min_k: Callable[[int], int], calls: list[tuple[int, int]]
) -> Callable[..., ConfigResult]:
    """Fake run_config: a config succeeds iff its offload meets ``min_k(context)``."""

    def fake(settings, model_spec, context, offload: Offload, log_dir, *, baseline_vram_mb=None):
        calls.append((context, offload.n_cpu_moe))
        ok = offload.n_cpu_moe >= min_k(context)
        return ConfigResult(success=ok, gen_tps=50.0 - offload.n_cpu_moe if ok else None)

    return fake


def _settings(tmp_path: Path, contexts: list[int]) -> MoeSettings:
    return MoeSettings(
        contexts=contexts,
        repeats=1,
        cooldown_s=0.0,
        output_dir=tmp_path / "out",
        db_path=tmp_path / "r.db",
    )


def _env() -> Environment:
    return Environment(idle_vram_mb=600)


def test_finds_minimum_offload_per_context(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384, 32768])
    with MoeStore(settings.db_path) as store:
        outcomes = sweep_model(
            settings,
            "m.gguf",
            n_layers=30,
            is_moe=True,
            env=_env(),
            store=store,
            jsonl_path=settings.output_dir / "r.jsonl",
            run_config_fn=_threshold_run_config({16384: 5, 32768: 10}.__getitem__, calls),
        )
    winners = {o.context: o.n_cpu_moe for o in outcomes}
    assert winners == {16384: 5, 32768: 10}


def test_larger_context_search_is_seeded_from_previous_winner(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384, 32768])
    with MoeStore(settings.db_path) as store:
        sweep_model(
            settings,
            "m.gguf",
            n_layers=30,
            is_moe=True,
            env=_env(),
            store=store,
            jsonl_path=settings.output_dir / "r.jsonl",
            run_config_fn=_threshold_run_config({16384: 5, 32768: 10}.__getitem__, calls),
        )
    # The second context seeds its lower bound at the first winner (5), so it never probes below it.
    second_ctx_probes = [k for (c, k) in calls if c == 32768]
    assert min(second_ctx_probes) >= 5


def test_dense_model_collapses_to_offload_zero(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384])
    with MoeStore(settings.db_path) as store:
        outcomes = sweep_model(
            settings,
            "dense.gguf",
            n_layers=40,
            is_moe=False,
            env=_env(),
            store=store,
            jsonl_path=settings.output_dir / "r.jsonl",
            run_config_fn=_threshold_run_config(lambda _c: 0, calls),
        )
    assert outcomes[0].n_cpu_moe == 0
    assert all(k == 0 for (_c, k) in calls)  # offload axis collapsed


def test_no_fit_stops_and_reports_none(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384, 32768, 65536])
    with MoeStore(settings.db_path) as store:
        outcomes = sweep_model(
            settings,
            "m.gguf",
            n_layers=30,
            is_moe=True,
            env=_env(),
            store=store,
            jsonl_path=settings.output_dir / "r.jsonl",
            run_config_fn=_threshold_run_config(lambda _c: 999, calls),  # nothing ever fits
        )
    assert outcomes[0].n_cpu_moe is None
    assert len(outcomes) == 1  # larger contexts skipped once the smallest can't fit


def test_persists_every_probe_to_store_and_jsonl(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384])
    jsonl = settings.output_dir / "r.jsonl"
    with MoeStore(settings.db_path) as store:
        sweep_model(
            settings,
            "m.gguf",
            n_layers=30,
            is_moe=True,
            env=_env(),
            store=store,
            jsonl_path=jsonl,
            run_config_fn=_threshold_run_config(lambda _c: 5, calls),
        )
        rows = store.all_results()
    assert len(rows) == len(calls) > 1  # one persisted row per probe
    assert len(read_runs(jsonl)) == len(calls)


def test_resume_skips_stored_configs(tmp_path: Path) -> None:
    settings = _settings(tmp_path, [16384])
    jsonl = settings.output_dir / "r.jsonl"
    # Seed the store with the exact config the search will hit at k=30 (the top probe).
    with MoeStore(settings.db_path) as store:
        store.upsert(
            MoeRun(
                model="m.gguf",
                context=16384,
                n_cpu_moe=30,
                fine=False,
                success=True,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                gen_tps=20.0,
            )
        )
        calls: list[tuple[int, int]] = []
        sweep_model(
            settings,
            "m.gguf",
            n_layers=30,
            is_moe=True,
            env=_env(),
            store=store,
            jsonl_path=jsonl,
            resume=True,
            run_config_fn=_threshold_run_config(lambda _c: 5, calls),
        )
    assert (16384, 30) not in calls  # the cached top probe was reused, not re-run


def test_monotonicity_violation_is_warned() -> None:
    logs: list[str] = []
    _check_monotonicity({2: True, 5: False, 8: True}, 16384, logs.append)
    assert any("monotonicity violated" in m for m in logs)


def test_monotonicity_ok_is_silent() -> None:
    logs: list[str] = []
    _check_monotonicity({2: False, 5: True, 8: True}, 16384, logs.append)
    assert logs == []
