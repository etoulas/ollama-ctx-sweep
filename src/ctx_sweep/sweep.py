"""Per-model binary search for the largest context that stays fully in VRAM."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .config import Settings
from .nvidia import query_gpu
from .ollama import GenerateStats, ModelInfo, OllamaClient
from .store import RunResult

Logger = Callable[[str], None]


@dataclass
class FitProbe:
    """Outcome of loading a model at one context size."""

    num_ctx: int
    fully_on_gpu: bool
    vram_free_mb: int | None
    vram_used_mb: int | None
    reserve_ok: bool
    spill_mb: int | None = None  # MB resident in system RAM (size - size_vram); 0 when fully on GPU

    @property
    def fits(self) -> bool:
        return self.fully_on_gpu and self.reserve_ok


def _snap_down(value: int, step: int) -> int:
    return max(step, (value // step) * step)


def _probe(client: OllamaClient, settings: Settings, model: str, num_ctx: int) -> FitProbe:
    """Load the model at ``num_ctx`` (1-token gen), then read the GPU/CPU split and free VRAM."""
    client.generate(model, prompt="ping", num_ctx=num_ctx, num_predict=1)
    entry = client.ps_for(model)
    fully_on_gpu = bool(entry and entry.fully_on_gpu)
    used_mb = round(entry.size_vram / 1_048_576) if entry else None
    spill_mb = round(max(0, entry.size - entry.size_vram) / 1_048_576) if entry else None

    gpu = query_gpu()
    reserve_mb = settings.reserve_gb * 1024
    if gpu is None:
        # No nvidia-smi: fall back to the Ollama GPU/CPU split alone for the reserve gate.
        free_mb = None
        reserve_ok = fully_on_gpu
    else:
        free_mb = gpu.free_mb
        reserve_ok = gpu.free_mb >= reserve_mb

    client.stop(model)  # unload before the next probe so measurements don't stack
    return FitProbe(num_ctx, fully_on_gpu, free_mb, used_mb, reserve_ok, spill_mb)


def _measure_throughput(
    client: OllamaClient, settings: Settings, model: str, num_ctx: int
) -> tuple[GenerateStats, FitProbe]:
    """Run the throughput prompt at ``num_ctx`` and capture VRAM at that (real) context."""
    stats = client.generate(
        model,
        prompt=settings.bench_prompt,
        num_ctx=num_ctx,
        num_predict=settings.bench_num_predict,
    )
    entry = client.ps_for(model)
    gpu = query_gpu()
    probe = FitProbe(
        num_ctx=num_ctx,
        fully_on_gpu=bool(entry and entry.fully_on_gpu),
        vram_free_mb=gpu.free_mb if gpu else None,
        vram_used_mb=round(entry.size_vram / 1_048_576) if entry else None,
        reserve_ok=True,
        spill_mb=round(max(0, entry.size - entry.size_vram) / 1_048_576) if entry else None,
    )
    client.stop(model)
    return stats, probe


def sweep_model(
    client: OllamaClient,
    settings: Settings,
    info: ModelInfo,
    *,
    ollama_version: str,
    gpu_name: str | None,
    log: Logger = lambda _msg: None,
) -> RunResult:
    """Binary-search the largest fitting context for one model, then measure throughput there."""
    step = settings.ctx_step
    arch_max = info.arch_max_ctx or settings.max_ctx_cap
    high = _snap_down(min(arch_max, settings.max_ctx_cap), step)
    low = _snap_down(settings.min_ctx, step)

    base = RunResult(
        model=info.name,
        quant=info.quant,
        params_b=info.params_b,
        arch_max_ctx=info.arch_max_ctx,
        kv_cache_type=settings.kv_cache_type,
        flash_attention=settings.flash_attention,
        reserve_gb=settings.reserve_gb,
        max_fitting_ctx=0,
        ollama_version=ollama_version,
        gpu_name=gpu_name,
    )

    if high < low:
        log(f"  arch max ctx {arch_max} below min_ctx {low}; probing {high} only")
        low = high

    # Does the smallest context even fit? If not, the model is unusable within the reserve.
    log(f"  probe min ctx {low}")
    low_probe = _probe(client, settings, info.name, low)
    if not low_probe.fits:
        log(f"  {info.name}: does not fit even at {low} (within {settings.reserve_gb} GiB reserve)")
        base.spillover_ctx = low
        base.spillover_mb = low_probe.spill_mb
        return base

    # Does the full context fit? Then we're done immediately (nothing overflowed to measure).
    if high != low:
        log(f"  probe max ctx {high}")
        high_probe = _probe(client, settings, info.name, high)
        if high_probe.fits:
            best = high
        else:
            best, boundary = _binary_search(
                client, settings, info.name, low, high, step, log, high_probe
            )
            base.spillover_ctx = boundary.num_ctx
            base.spillover_mb = boundary.spill_mb
    else:
        best = low

    base.max_fitting_ctx = best
    log(f"  {info.name}: max fitting ctx = {best}")

    # Throughput at the winning context.
    log(f"  measure throughput at {best}")
    stats, probe = _measure_throughput(client, settings, info.name, best)
    base.input_tokens_per_s = stats.input_tokens_per_s
    base.output_tokens_per_s = stats.output_tokens_per_s
    base.prompt_eval_count = stats.prompt_eval_count
    base.prompt_eval_duration_ns = stats.prompt_eval_duration_ns
    base.eval_count = stats.eval_count
    base.eval_duration_ns = stats.eval_duration_ns
    base.vram_used_mb = probe.vram_used_mb
    base.vram_free_mb = probe.vram_free_mb
    return base


def _binary_search(
    client: OllamaClient,
    settings: Settings,
    model: str,
    low: int,
    high: int,
    step: int,
    log: Logger,
    high_probe: FitProbe,
) -> tuple[int, FitProbe]:
    """Largest fitting ctx on the grid, given low fits and high does not.

    Returns ``(best, boundary)`` where ``boundary`` is the probe at the smallest context that failed
    (= ``best + step`` at convergence) — the overflow point whose spill we record.
    """
    best = low
    lo, hi = low, high
    boundary = high_probe  # smallest failing probe seen so far
    while hi - lo > step:
        mid = _snap_down(lo + (hi - lo) // 2, step)
        if mid <= lo:
            mid = lo + step
        log(f"  probe ctx {mid} (window {lo}..{hi})")
        probe = _probe(client, settings, model, mid)
        if probe.fits:
            best = mid
            lo = mid
        else:
            hi = mid
            boundary = probe
    return best, boundary
