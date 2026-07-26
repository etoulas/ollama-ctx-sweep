"""The context frontier: for each context, llama-fit-params picks the offload, we verify it.

Outer loop over context sizes. For each, ``llama-fit-params`` computes the ``-ngl``/``-ot`` layout,
we run a real benchmark to measure throughput **and confirm it actually fits** (no CUDA OOM, host
RAM above the floor). If the recommendation over-commits, we escalate: add coarse ``--n-cpu-moe``
(whole-layer expert offload) on top and retry along a ladder until it fits or the layer count is
exhausted. Each context's ladder is seeded from the previous context's winning escalation, since a
larger context can only need equal-or-more offload.

Every probe (success or failure) is written incrementally to the ``moe_runs`` table and to
``results.jsonl`` so an interrupted sweep resumes without re-running finished configurations.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import MoeSettings
from .env_probe import Environment
from .jsonl import append_run
from .llama_fit import FitParams, fit_params
from .offload import coarse_args, ngl_args, ot_args
from .probe import ConfigResult, Offload, run_config
from .store import MoeRun, MoeStore

logger = logging.getLogger(__name__)

Logger = Callable[[str], None]

RunConfigFn = Callable[..., ConfigResult]
FitParamsFn = Callable[..., "FitParams | None"]


@dataclass
class ContextOutcome:
    """The winning configuration for one context size."""

    context: int
    n_cpu_moe: int | None  # extra --n-cpu-moe escalation; None ⇒ nothing fit even fully offloaded
    result: ConfigResult
    ngl: int | None = None


def _build_offload(ngl: int | None, ot: list[str], extra_ncpumoe: int) -> Offload:
    """A fit-params layout (``-ngl``/``-ot``) plus ``extra_ncpumoe`` layers of escalation on top."""
    args = ngl_args(ngl) + ot_args(ot) + coarse_args(extra_ncpumoe)
    ot_spec = " ".join(ot_args(ot)) or None
    return Offload(n_cpu_moe=extra_ncpumoe, args=args, ngl=ngl, ot_spec=ot_spec)


def _extra_ladder(seed: int, step: int, max_extra: int) -> list[int]:
    """Escalation ladder for extra ``--n-cpu-moe``: ``seed`` up to ``max_extra`` in ``step``s."""
    seed = max(0, min(seed, max_extra))
    ladder = list(range(seed, max_extra + 1, max(1, step)))
    if not ladder or ladder[-1] != max_extra:
        ladder.append(max_extra)
    return ladder


def sweep_model(
    settings: MoeSettings,
    model_spec: str,
    *,
    n_layers: int | None,
    is_moe: bool | None,
    env: Environment,
    store: MoeStore,
    jsonl_path: Path,
    resume: bool = False,
    force: bool = False,
    run_config_fn: RunConfigFn = run_config,
    fit_params_fn: FitParamsFn = fit_params,
    log: Logger = lambda _m: None,
) -> list[ContextOutcome]:
    """Sweep one model across all contexts; persist every probe. Returns per-context winners."""
    # Escalation only helps an MoE with a known layer count; otherwise it's 0 (no retry).
    dense = is_moe is False or n_layers in (None, 0)
    max_extra = 0 if dense else int(n_layers or 0)
    if is_moe is None and n_layers in (None, 0):
        log(f"  {model_spec}: layer count unknown — no offload escalation (pass --layers for MoE).")
    elif dense:
        log(f"  {model_spec}: dense/no-escalation — fit-params layout only, no --n-cpu-moe retry.")

    outcomes: list[ContextOutcome] = []
    seed_extra = 0
    for context in sorted(settings.contexts):
        ngl, ot = _resolve_layout(settings, model_spec, context, fit_params_fn, log)
        outcome = _run_context(
            settings,
            model_spec,
            context,
            ngl,
            ot,
            seed_extra,
            max_extra,
            env,
            store,
            jsonl_path,
            resume=resume,
            force=force,
            run_config_fn=run_config_fn,
            log=log,
        )
        outcomes.append(outcome)
        if outcome.n_cpu_moe is None:
            log(f"  context {context}: no configuration fit (even +{max_extra} --n-cpu-moe).")
            # Larger contexts can only need more offload; if the most-offloaded here failed, stop.
            break
        seed_extra = outcome.n_cpu_moe  # escalation only grows with context
    return outcomes


def _resolve_layout(
    settings: MoeSettings,
    model_spec: str,
    context: int,
    fit_params_fn: FitParamsFn,
    log: Logger,
) -> tuple[int | None, list[str]]:
    """The ``-ngl``/``-ot`` for this context from llama-fit-params, or the fallback ``-ngl``."""
    if settings.use_fit_params:
        fp = fit_params_fn(settings, model_spec, context)
        if fp is not None:
            ngl = fp.ngl if fp.ngl is not None else settings.ngl
            log(
                f"  context {context}: fit-params -ngl {ngl}"
                + (f" +{len(fp.ot)} -ot" if fp.ot else "")
            )
            return ngl, list(fp.ot)
        log(f"  context {context}: fit-params unavailable — fallback -ngl {settings.ngl}.")
    return settings.ngl, []


def _run_context(
    settings: MoeSettings,
    model_spec: str,
    context: int,
    ngl: int | None,
    ot: list[str],
    seed_extra: int,
    max_extra: int,
    env: Environment,
    store: MoeStore,
    jsonl_path: Path,
    *,
    resume: bool,
    force: bool,
    run_config_fn: RunConfigFn,
    log: Logger,
) -> ContextOutcome:
    """Run the fit-params layout at this context, escalating --n-cpu-moe until it fits."""
    last: ConfigResult | None = None
    for extra in _extra_ladder(seed_extra, settings.fit_retry_step, max_extra):
        if extra > 0:
            log(f"  context {context}: retry +{extra} --n-cpu-moe (fit-params over-committed).")
        offload = _build_offload(ngl, ot, extra)
        result = _probe_or_cached(
            settings,
            model_spec,
            context,
            offload,
            env,
            store,
            jsonl_path,
            resume=resume,
            force=force,
            run_config_fn=run_config_fn,
            log=log,
        )
        last = result
        if result.success:
            log(f"  context {context}: fits at -ngl {ngl} +{extra} --n-cpu-moe ({_speed(result)}).")
            return ContextOutcome(context=context, n_cpu_moe=extra, result=result, ngl=ngl)
    return ContextOutcome(
        context=context, n_cpu_moe=None, result=last or ConfigResult(success=False), ngl=ngl
    )


def _probe_or_cached(
    settings: MoeSettings,
    model_spec: str,
    context: int,
    offload: Offload,
    env: Environment,
    store: MoeStore,
    jsonl_path: Path,
    *,
    resume: bool,
    force: bool,
    run_config_fn: RunConfigFn,
    log: Logger,
) -> ConfigResult:
    """Return the result for one config, reusing a stored row when resuming (unless ``--force``)."""
    if (
        resume
        and not force
        and store.has_config(
            model_spec,
            context,
            offload.n_cpu_moe,
            offload.fine,
            settings.cache_type_k,
            settings.cache_type_v,
        )
    ):
        cached = _cached_result(store, model_spec, context, offload, settings)
        if cached is not None:
            log(
                f"    (resume) --n-cpu-moe {offload.n_cpu_moe} fine={offload.fine}: "
                f"{'ok' if cached.success else 'fail'} (cached)"
            )
            return cached

    result = run_config_fn(
        settings,
        model_spec,
        context,
        offload,
        settings.output_dir,
        baseline_vram_mb=env.idle_vram_mb,
    )
    run = _to_run(settings, model_spec, context, offload, result, env)
    store.upsert(run)
    append_run(jsonl_path, {k: _jsonable(v) for k, v in asdict(run).items()})
    return result


def _cached_result(
    store: MoeStore, model_spec: str, context: int, offload: Offload, settings: MoeSettings
) -> ConfigResult | None:
    for row in store.all_results():
        if (
            row["model"] == model_spec
            and row["context"] == context
            and row["n_cpu_moe"] == offload.n_cpu_moe
            and bool(row["fine"]) == offload.fine
            and row["cache_type_k"] == settings.cache_type_k
            and row["cache_type_v"] == settings.cache_type_v
        ):
            return ConfigResult(
                success=bool(row["success"]),
                failure_reason=row["failure_reason"],
                prompt_tps=row["prompt_tps"],
                gen_tps=row["gen_tps"],
                gen_tps_min=row["gen_tps_min"],
                gen_tps_max=row["gen_tps_max"],
                ttft_ms=row["ttft_ms"],
                load_time_s=row["load_time_s"],
                vram_peak_mb=row["vram_peak_mb"],
                vram_free_mb=row["vram_free_mb"],
                ram_peak_mb=row["ram_peak_mb"],
                ram_min_avail_mb=row["ram_min_avail_mb"],
                spec_accept_rate=row["spec_accept_rate"],
            )
    return None


def _to_run(
    settings: MoeSettings,
    model_spec: str,
    context: int,
    offload: Offload,
    result: ConfigResult,
    env: Environment,
) -> MoeRun:
    return MoeRun(
        model=model_spec,
        context=context,
        n_cpu_moe=offload.n_cpu_moe,
        fine=offload.fine,
        success=result.success,
        cache_type_k=settings.cache_type_k,
        cache_type_v=settings.cache_type_v,
        model_path=model_spec if Path(model_spec).exists() else None,
        quant=model_spec.rsplit(":", 1)[-1] if ":" in model_spec else None,
        ot_spec=offload.ot_spec,
        failure_reason=result.failure_reason,
        prompt_tps=result.prompt_tps,
        gen_tps=result.gen_tps,
        gen_tps_min=result.gen_tps_min,
        gen_tps_max=result.gen_tps_max,
        ttft_ms=result.ttft_ms,
        load_time_s=result.load_time_s,
        vram_peak_mb=result.vram_peak_mb,
        vram_free_mb=result.vram_free_mb,
        ram_peak_mb=result.ram_peak_mb,
        ram_min_avail_mb=result.ram_min_avail_mb,
        spec_accept_rate=result.spec_accept_rate,
        repeats=settings.repeats,
        prompt_fill=settings.prompt_fill,
        n_predict=settings.n_predict,
        threads=settings.threads,
        ubatch=settings.ubatch,
        flash_attention=settings.flash_attention,
        parallel=settings.parallel,
        ngl=offload.ngl if offload.ngl is not None else settings.ngl,
        spec_type=settings.spec_type,
        idle_vram_mb=env.idle_vram_mb,
        llama_version=env.llama_version,
        gpu_name=env.gpu_name,
        driver_version=env.driver_version,
        cuda_version=env.cuda_version,
    )


def _jsonable(value: object) -> object:
    return str(value) if isinstance(value, Path) else value


def _speed(result: ConfigResult) -> str:
    return f"{result.gen_tps:.1f} gen t/s" if result.gen_tps is not None else "no throughput"
