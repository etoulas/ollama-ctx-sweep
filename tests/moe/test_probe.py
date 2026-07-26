"""Success criteria for a single configuration (§4.2): OOM, RAM floor, load failure, aggregation."""

from __future__ import annotations

from pathlib import Path

from fakes import FakeClient, FakeMonitor, FakeServer, make_timings

from ctx_sweep.moe.config import MoeSettings
from ctx_sweep.moe.probe import Offload, run_config

COARSE = Offload(n_cpu_moe=3, args=["--n-cpu-moe", "3"])


def _run(settings: MoeSettings, **factories):
    return run_config(
        settings,
        "fake-model.gguf",
        16384,
        COARSE,
        settings.output_dir,
        sleep=lambda _s: None,
        **factories,
    )


def _settings(tmp_path: Path, repeats: int = 1) -> MoeSettings:
    return MoeSettings(contexts=[16384], repeats=repeats, cooldown_s=0.0, output_dir=tmp_path)


def test_success_reports_throughput(tmp_path: Path) -> None:
    result = _run(
        _settings(tmp_path),
        server_factory=lambda *a: FakeServer(),
        client_factory=lambda: FakeClient(make_timings(gen_tps=47.2, prompt_tps=417.0)),
        monitor_factory=lambda: FakeMonitor(),
    )
    assert result.success
    assert result.gen_tps == 47.2
    assert result.prompt_tps == 417.0
    assert result.vram_peak_mb == 8000


def test_oom_in_log_is_a_failure(tmp_path: Path) -> None:
    result = _run(
        _settings(tmp_path),
        server_factory=lambda *a: FakeServer(oom=True),
        client_factory=lambda: FakeClient(),
        monitor_factory=lambda: FakeMonitor(),
    )
    assert not result.success
    assert result.failure_reason == "CUDA out of memory"


def test_ram_floor_breach_is_a_failure(tmp_path: Path) -> None:
    result = _run(
        _settings(tmp_path),
        server_factory=lambda *a: FakeServer(),
        client_factory=lambda: FakeClient(),
        monitor_factory=lambda: FakeMonitor(abort_after_enter=True),
    )
    assert not result.success
    assert "RAM floor" in (result.failure_reason or "")


def test_load_failure_is_reported(tmp_path: Path) -> None:
    result = _run(
        _settings(tmp_path),
        server_factory=lambda *a: FakeServer(healthy=False),
        client_factory=lambda: FakeClient(),
        monitor_factory=lambda: FakeMonitor(),
    )
    assert not result.success
    assert "healthy" in (result.failure_reason or "")


def test_benchmark_request_error_is_a_failure(tmp_path: Path) -> None:
    result = _run(
        _settings(tmp_path),
        server_factory=lambda *a: FakeServer(),
        client_factory=lambda: FakeClient(raises=RuntimeError("boom")),
        monitor_factory=lambda: FakeMonitor(),
    )
    assert not result.success
    assert "benchmark request failed" in (result.failure_reason or "")


def test_warmup_is_discarded_when_three_repeats(tmp_path: Path) -> None:
    # First (warm-up) run is slow; the two scored runs are fast → median ignores the warm-up.
    speeds = iter([10.0, 40.0, 42.0])
    result = run_config(
        _settings(tmp_path, repeats=3),
        "fake-model.gguf",
        16384,
        COARSE,
        tmp_path,
        sleep=lambda _s: None,
        server_factory=lambda *a: FakeServer(),
        client_factory=lambda: FakeClient(make_timings(gen_tps=next(speeds))),
        monitor_factory=lambda: FakeMonitor(),
    )
    assert result.success
    assert result.gen_tps == 41.0  # median of {40, 42}, warm-up 10 dropped
    assert result.repeats_done == 3
