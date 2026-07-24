"""Binary-search convergence and edge cases for sweep_model."""

from __future__ import annotations

from typing import Any, cast

import ctx_sweep.sweep as sweep
from ctx_sweep.config import Settings
from ctx_sweep.ollama import ModelInfo, OllamaClient

from .conftest import MODEL_SIZE, FakeClient

INFO = ModelInfo(name="sim:model", quant="Q4_K_M", params_b=14.0, arch_max_ctx=131072)

# A non-fitting probe leaves size_vram = MODEL_SIZE // 2 resident; the rest spills to system RAM.
SPILL_MB = round((MODEL_SIZE // 2) / 1_048_576)


def _settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "min_ctx": 2048,
        "max_ctx_cap": 131072,
        "ctx_step": 1024,
        "reserve_gb": 0,
    }
    return Settings(**{**base, **kw})


def _run(fit_limit: int, settings: Settings):
    client = FakeClient(fit_limit)
    result = sweep.sweep_model(
        cast(OllamaClient, client),
        settings,
        INFO,
        ollama_version="x",
        gpu_name="sim",
        log=lambda _m: None,
    )
    return result, client


def test_converges_within_one_step(no_gpu):
    result, _ = _run(30_000, _settings())
    # Largest multiple of 1024 <= 30000 is 29696.
    assert result.max_fitting_ctx == 29696
    assert result.max_fitting_ctx <= 30_000


def test_nothing_fits_reports_zero(no_gpu):
    result, _ = _run(100, _settings())
    assert result.max_fitting_ctx == 0
    # No throughput row when the model never fit.
    assert result.output_tokens_per_s is None
    # Spillover is recorded at min_ctx (the smallest thing we tried, which overflowed).
    assert result.spillover_ctx == 2048
    assert result.spillover_mb == SPILL_MB


def test_everything_fits_returns_arch_max(no_gpu):
    result, _ = _run(999_999, _settings())
    assert result.max_fitting_ctx == 131072
    # Fit at the arch max: nothing overflowed, so no spillover to report.
    assert result.spillover_ctx is None
    assert result.spillover_mb is None


def test_spillover_recorded_at_the_boundary(no_gpu):
    result, _ = _run(30_000, _settings())
    # The overflow point is one grid step above the winning context.
    assert result.spillover_ctx == result.max_fitting_ctx + 1024
    assert result.spillover_mb == SPILL_MB


def test_throughput_measured_at_winning_ctx(no_gpu):
    result, client = _run(30_000, _settings(bench_num_predict=128))
    # The final generate call is the throughput probe: it uses the winning ctx and 128 predicts.
    assert client.generate_calls[-1] == (result.max_fitting_ctx, 128)
    assert result.output_tokens_per_s is not None
    assert result.eval_count == 128


def test_respects_max_ctx_cap_below_arch(no_gpu):
    # Cap below what would otherwise fit: the ceiling is the cap, not the fit limit.
    result, _ = _run(999_999, _settings(max_ctx_cap=16384))
    assert result.max_fitting_ctx == 16384


def test_step_size_is_honored(no_gpu):
    result, _ = _run(30_000, _settings(ctx_step=4096))
    assert result.max_fitting_ctx % 4096 == 0
    assert result.max_fitting_ctx <= 30_000
