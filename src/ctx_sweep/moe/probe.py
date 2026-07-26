"""Run one ``(model, context, offload)`` configuration and decide if it succeeded (§4.2–§4.4).

A successful *model load* is not sufficient — CUDA allocates lazily and OOM often hits on the first
forward pass, so every probe actually processes an ~80%-context prompt and generates tokens before
declaring success. Each configuration is run ``repeats`` times; the warm-up run is discarded when
``repeats >= 3`` and the median (plus min/max) of the rest is reported.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx

from .config import MoeSettings
from .llama_client import Completion, LlamaClient
from .llama_server import LlamaServer, LlamaServerError, wait_vram_release
from .monitor import ResourceMonitor
from .prompt import prompt_tokens_for_context, synthetic_prompt

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Offload:
    """A concrete offload configuration and the args that realise it.

    ``ngl``/``ot_spec`` come from llama-fit-params; ``n_cpu_moe`` is the extra whole-layer expert
    offload the retry ladder stacks on top (0 = the fit-params recommendation as-is).
    """

    n_cpu_moe: int
    args: list[str]
    ngl: int | None = None
    fine: bool = False  # retained for the moe_runs PK; always False in fit-params mode
    ot_spec: str | None = None


class ServerLike(Protocol):
    load_time_s: float | None

    def __enter__(self) -> ServerLike: ...
    def __exit__(self, *exc: object) -> None: ...
    def had_oom(self) -> bool: ...
    def offload_report(self) -> list[str]: ...


class ClientLike(Protocol):
    def completion(
        self, prompt: str, n_predict: int, *, temperature: float = 0.0, seed: int = 0
    ) -> Completion: ...


class MonitorLike(Protocol):
    peak_vram_used_mb: int | None
    min_vram_free_mb: int | None
    peak_ram_used_mb: int | None
    min_ram_avail_mb: int | None

    @property
    def aborted(self) -> bool: ...
    def __enter__(self) -> MonitorLike: ...
    def __exit__(self, *exc: object) -> None: ...


ServerFactory = Callable[[int, list[str], Path], AbstractContextManager[ServerLike]]
ClientFactory = Callable[[], ClientLike]
MonitorFactory = Callable[[], MonitorLike]


@dataclass
class ConfigResult:
    """Aggregated outcome of a configuration across its repeats."""

    success: bool
    failure_reason: str | None = None
    prompt_tps: float | None = None
    gen_tps: float | None = None
    gen_tps_min: float | None = None
    gen_tps_max: float | None = None
    ttft_ms: float | None = None
    load_time_s: float | None = None
    vram_peak_mb: int | None = None
    vram_free_mb: int | None = None
    ram_peak_mb: int | None = None
    ram_min_avail_mb: int | None = None
    spec_accept_rate: float | None = None
    repeats_done: int = 0
    offload_report: list[str] = field(default_factory=list)


@dataclass
class _Sample:
    prompt_tps: float | None
    gen_tps: float | None
    ttft_ms: float | None
    spec_accept_rate: float | None
    load_time_s: float | None
    vram_peak_mb: int | None
    vram_free_mb: int | None
    ram_peak_mb: int | None
    ram_min_avail_mb: int | None
    offload_report: list[str]


def run_config(
    settings: MoeSettings,
    model_spec: str,
    context: int,
    offload: Offload,
    log_dir: Path,
    *,
    baseline_vram_mb: int | None = None,
    server_factory: ServerFactory | None = None,
    client_factory: ClientFactory | None = None,
    monitor_factory: MonitorFactory | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ConfigResult:
    """Probe one configuration ``repeats`` times and return the aggregated result."""
    server_factory = server_factory or _default_server_factory(settings, model_spec, log_dir)
    client_factory = client_factory or _default_client_factory(settings)
    monitor_factory = monitor_factory or (lambda: ResourceMonitor(settings.ram_floor_mb))

    n_tokens = prompt_tokens_for_context(context, settings.prompt_fill)
    prompt = synthetic_prompt(n_tokens, settings.prompt_seed)

    samples: list[_Sample] = []
    for i in range(settings.repeats):
        outcome, sample = _run_once(
            settings, context, offload, prompt, i, server_factory, client_factory, monitor_factory
        )
        if outcome is not None:  # failure short-circuits the whole configuration
            return ConfigResult(
                success=False,
                failure_reason=outcome,
                load_time_s=sample.load_time_s if sample else None,
                vram_peak_mb=sample.vram_peak_mb if sample else None,
                ram_min_avail_mb=sample.ram_min_avail_mb if sample else None,
                repeats_done=i,
                offload_report=sample.offload_report if sample else [],
            )
        assert sample is not None
        samples.append(sample)
        if not wait_vram_release(baseline_vram_mb, settings.vram_release_tol_mb):
            logger.warning(
                "VRAM did not return to baseline after run; next measurement may be affected."
            )
        if i < settings.repeats - 1:
            sleep(settings.cooldown_s)

    return _aggregate(samples, settings.repeats)


def _run_once(
    settings: MoeSettings,
    context: int,
    offload: Offload,
    prompt: str,
    index: int,
    server_factory: ServerFactory,
    client_factory: ClientFactory,
    monitor_factory: MonitorFactory,
) -> tuple[str | None, _Sample | None]:
    """One repeat. Returns ``(failure_reason, sample)``; ``failure_reason`` is None on success."""
    log_path = _log_path(settings, context, offload, index)
    monitor = monitor_factory()
    with monitor:
        try:
            with server_factory(context, offload.args, log_path) as server:
                if monitor.aborted:
                    return "host RAM floor breached during load", _sample_from(
                        monitor, None, server, server.offload_report()
                    )
                client = client_factory()
                try:
                    completion = client.completion(
                        prompt, settings.n_predict, temperature=0.0, seed=settings.prompt_seed
                    )
                except (httpx.HTTPError, RuntimeError) as exc:
                    report = server.offload_report()
                    if server.had_oom():
                        return "CUDA out of memory", _sample_from(monitor, None, server, report)
                    return f"benchmark request failed: {exc}", _sample_from(
                        monitor, None, server, report
                    )
                report = server.offload_report()
                if server.had_oom():
                    return "CUDA out of memory", _sample_from(monitor, completion, server, report)
                if monitor.aborted:
                    return "host RAM floor breached during run", _sample_from(
                        monitor, completion, server, report
                    )
                return None, _sample_from(monitor, completion, server, report)
        except LlamaServerError as exc:
            return str(exc), _sample_from(monitor, None, None, [])


def _sample_from(
    monitor: MonitorLike,
    completion: Completion | None,
    server: ServerLike | None,
    report: list[str],
) -> _Sample:
    t = completion.timings if completion else None
    return _Sample(
        prompt_tps=t.prompt_per_second if t else None,
        gen_tps=t.predicted_per_second if t else None,
        ttft_ms=t.time_to_first_token_ms if t else None,
        spec_accept_rate=completion.spec_accept_rate if completion else None,
        load_time_s=server.load_time_s if server else None,
        vram_peak_mb=monitor.peak_vram_used_mb,
        vram_free_mb=monitor.min_vram_free_mb,
        ram_peak_mb=monitor.peak_ram_used_mb,
        ram_min_avail_mb=monitor.min_ram_avail_mb,
        offload_report=report,
    )


def _aggregate(samples: list[_Sample], repeats: int) -> ConfigResult:
    """Median (+min/max gen t/s) over the samples, discarding warm-up when ``repeats >= 3``."""
    scored = samples[1:] if repeats >= 3 and len(samples) > 1 else samples
    gen = [s.gen_tps for s in scored if s.gen_tps is not None]
    prompt = [s.prompt_tps for s in scored if s.prompt_tps is not None]
    ttft = [s.ttft_ms for s in scored if s.ttft_ms is not None]
    accept = [s.spec_accept_rate for s in scored if s.spec_accept_rate is not None]
    last = scored[-1]
    return ConfigResult(
        success=True,
        prompt_tps=statistics.median(prompt) if prompt else None,
        gen_tps=statistics.median(gen) if gen else None,
        gen_tps_min=min(gen) if gen else None,
        gen_tps_max=max(gen) if gen else None,
        ttft_ms=statistics.median(ttft) if ttft else None,
        load_time_s=last.load_time_s,
        vram_peak_mb=max(
            (s.vram_peak_mb for s in scored if s.vram_peak_mb is not None), default=None
        ),
        vram_free_mb=min(
            (s.vram_free_mb for s in scored if s.vram_free_mb is not None), default=None
        ),
        ram_peak_mb=max((s.ram_peak_mb for s in scored if s.ram_peak_mb is not None), default=None),
        ram_min_avail_mb=min(
            (s.ram_min_avail_mb for s in scored if s.ram_min_avail_mb is not None), default=None
        ),
        spec_accept_rate=statistics.median(accept) if accept else None,
        repeats_done=len(samples),
        offload_report=last.offload_report,
    )


def _log_path(settings: MoeSettings, context: int, offload: Offload, index: int) -> Path:
    kind = "fine" if offload.fine else "coarse"
    return settings.output_dir / "logs" / f"c{context}_ncm{offload.n_cpu_moe}_{kind}_r{index}.log"


def _default_server_factory(
    settings: MoeSettings, model_spec: str, _log_dir: Path
) -> ServerFactory:
    def factory(context: int, offload_args: list[str], log_path: Path) -> LlamaServer:
        return LlamaServer(settings, model_spec, context, offload_args, log_path)

    return factory


def _default_client_factory(settings: MoeSettings) -> ClientFactory:
    return lambda: LlamaClient(settings.llama_host, timeout_s=settings.run_timeout_s)
