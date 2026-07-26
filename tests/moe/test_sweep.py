"""The context frontier: fit-params layout per context + --n-cpu-moe escalation on OOM."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ctx_sweep.moe.config import MoeSettings
from ctx_sweep.moe.env_probe import Environment
from ctx_sweep.moe.jsonl import read_runs
from ctx_sweep.moe.llama_fit import FitParams
from ctx_sweep.moe.probe import ConfigResult, Offload
from ctx_sweep.moe.store import MoeRun, MoeStore
from ctx_sweep.moe.sweep import _extra_ladder, sweep_model


def _fit(ngl: int = 40, ot: list[str] | None = None):
    """A fake fit_params_fn returning a fixed layout for every context."""
    return lambda settings, model, context: FitParams(ngl=ngl, ot=ot or [])


def _run_config(
    needs_extra: Callable[[int], int], calls: list[tuple[int, int]]
) -> Callable[..., ConfigResult]:
    """Fake run_config: a config succeeds iff its extra --n-cpu-moe meets needs_extra(context)."""

    def fake(settings, model_spec, context, offload: Offload, log_dir, *, baseline_vram_mb=None):
        calls.append((context, offload.n_cpu_moe))
        ok = offload.n_cpu_moe >= needs_extra(context)
        gen = 47.0 - offload.n_cpu_moe if ok else None
        return ConfigResult(success=ok, gen_tps=gen, failure_reason=None if ok else "CUDA OOM")

    return fake


def _settings(tmp_path: Path, contexts: list[int]) -> MoeSettings:
    return MoeSettings(
        contexts=contexts,
        repeats=1,
        cooldown_s=0.0,
        fit_retry_step=4,
        output_dir=tmp_path / "out",
        db_path=tmp_path / "r.db",
    )


def _env() -> Environment:
    return Environment(idle_vram_mb=600)


def _sweep(settings, store, *, n_layers, is_moe, run_config_fn, fit_params_fn, jsonl=None):
    return sweep_model(
        settings,
        "m.gguf",
        n_layers=n_layers,
        is_moe=is_moe,
        env=_env(),
        store=store,
        jsonl_path=jsonl or (settings.output_dir / "r.jsonl"),
        run_config_fn=run_config_fn,
        fit_params_fn=fit_params_fn,
    )


def test_extra_ladder_from_seed_to_max() -> None:
    assert _extra_ladder(0, 4, 12) == [0, 4, 8, 12]
    assert _extra_ladder(4, 4, 12) == [4, 8, 12]  # seeded start
    assert _extra_ladder(0, 4, 0) == [0]  # dense / no escalation


def test_fit_params_config_fits_immediately(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384, 32768])
    with MoeStore(settings.db_path) as store:
        outcomes = _sweep(
            settings, store, n_layers=30, is_moe=True,
            run_config_fn=_run_config(lambda _c: 0, calls), fit_params_fn=_fit(ngl=40),
        )
        rows = store.all_results()
    # One run per context, no escalation, ngl recorded from fit-params.
    assert [(o.context, o.n_cpu_moe) for o in outcomes] == [(16384, 0), (32768, 0)]
    assert all(k == 0 for (_c, k) in calls)
    assert {r["ngl"] for r in rows} == {40}


def test_escalates_offload_when_fit_params_overcommits(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384])
    with MoeStore(settings.db_path) as store:
        outcomes = _sweep(
            settings, store, n_layers=30, is_moe=True,
            run_config_fn=_run_config(lambda _c: 8, calls),  # needs +8 to fit
            fit_params_fn=_fit(),
        )
    # Ladder 0,4,8 → wins at 8; every rung was tried.
    assert outcomes[0].n_cpu_moe == 8
    assert [k for (_c, k) in calls] == [0, 4, 8]


def test_dense_model_has_no_escalation(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384])
    with MoeStore(settings.db_path) as store:
        outcomes = _sweep(
            settings, store, n_layers=40, is_moe=False,
            run_config_fn=_run_config(lambda _c: 0, calls), fit_params_fn=_fit(ngl=40),
        )
    assert outcomes[0].n_cpu_moe == 0
    assert calls == [(16384, 0)]  # ladder is just [0]


def test_no_fit_stops_and_reports_none(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384, 32768, 65536])
    with MoeStore(settings.db_path) as store:
        outcomes = _sweep(
            settings, store, n_layers=30, is_moe=True,
            run_config_fn=_run_config(lambda _c: 999, calls),  # never fits
            fit_params_fn=_fit(),
        )
    assert outcomes[0].n_cpu_moe is None
    assert len(outcomes) == 1  # larger contexts skipped once the smallest can't fit


def test_falls_back_to_ngl_when_fit_params_unavailable(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384])
    with MoeStore(settings.db_path) as store:
        outcomes = _sweep(
            settings, store, n_layers=30, is_moe=True,
            run_config_fn=_run_config(lambda _c: 0, calls),
            fit_params_fn=lambda *a: None,  # tool unavailable
        )
        rows = store.all_results()
    assert outcomes[0].n_cpu_moe == 0
    assert rows[0]["ngl"] == settings.ngl  # fallback -ngl (default 99)


def test_larger_context_ladder_is_seeded_from_previous_winner(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384, 32768])
    with MoeStore(settings.db_path) as store:
        _sweep(
            settings, store, n_layers=30, is_moe=True,
            run_config_fn=_run_config({16384: 4, 32768: 8}.__getitem__, calls),
            fit_params_fn=_fit(),
        )
    # First context wins at +4; the second context's ladder starts there (never probes < 4).
    second = [k for (c, k) in calls if c == 32768]
    assert min(second) >= 4


def test_persists_every_probe_to_store_and_jsonl(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    settings = _settings(tmp_path, [16384])
    jsonl = settings.output_dir / "r.jsonl"
    with MoeStore(settings.db_path) as store:
        _sweep(
            settings, store, n_layers=30, is_moe=True,
            run_config_fn=_run_config(lambda _c: 8, calls), fit_params_fn=_fit(), jsonl=jsonl,
        )
        rows = store.all_results()
    assert len(rows) == len(calls) == 3  # 0, 4, 8 all persisted
    assert len(read_runs(jsonl)) == 3


def test_resume_skips_stored_configs(tmp_path: Path) -> None:
    settings = _settings(tmp_path, [16384])
    jsonl = settings.output_dir / "r.jsonl"
    with MoeStore(settings.db_path) as store:
        store.upsert(
            MoeRun(
                model="m.gguf", context=16384, n_cpu_moe=0, fine=False, success=True,
                cache_type_k="q8_0", cache_type_v="q8_0", gen_tps=40.0, ngl=40,
            )
        )
        calls: list[tuple[int, int]] = []
        sweep_model(
            settings, "m.gguf", n_layers=30, is_moe=True, env=_env(), store=store,
            jsonl_path=jsonl, resume=True,
            run_config_fn=_run_config(lambda _c: 0, calls), fit_params_fn=_fit(),
        )
    assert (16384, 0) not in calls  # the cached extra=0 config was reused, not re-run
