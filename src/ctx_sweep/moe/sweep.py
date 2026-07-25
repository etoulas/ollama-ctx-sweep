"""The two-dimensional frontier sweep: context size × minimum expert offload.

Outer loop over context sizes; for each, a **binary search over ``--n-cpu-moe`` in ``[0, n_layers]``
for the *minimum* offload that runs stably**. Success is monotone *increasing* in offload (more
experts on the CPU ⇒ more likely to fit) — the inverse of the Ollama tool, where more context is
*less* likely to fit. Each context's search is seeded from the previous (smaller) context's winner,
since the boundary moves monotonically upward with context.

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
from .offload import coarse_args, fine_args, fine_ladder
from .probe import ConfigResult, Offload, run_config
from .store import MoeRun, MoeStore

logger = logging.getLogger(__name__)

Logger = Callable[[str], None]

RunConfigFn = Callable[..., ConfigResult]


@dataclass
class ContextOutcome:
    """The winning configuration for one context size."""

    context: int
    n_cpu_moe: int | None  # None ⇒ nothing fit, even all-experts-on-CPU
    result: ConfigResult
    fine: Offload | None = None
    fine_result: ConfigResult | None = None


def coarse_offload(k: int) -> Offload:
    return Offload(n_cpu_moe=k, args=coarse_args(k))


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
    fine: bool = False,
    run_config_fn: RunConfigFn = run_config,
    log: Logger = lambda _m: None,
) -> list[ContextOutcome]:
    """Sweep one model across all contexts; persist every probe. Returns per-context winners."""
    # Dense models (or an unknown/absent layer count) collapse the offload axis to k = 0 only.
    dense = is_moe is False or n_layers in (None, 0)
    max_offload = 0 if dense else int(n_layers or 0)
    if dense and is_moe is None and n_layers in (None, 0):
        log(
            f"  {model_spec}: layer count unknown — probing offload 0 only (pass --layers for MoE)."
        )
    elif dense:
        log(f"  {model_spec}: dense model — offload axis collapsed, probing --n-cpu-moe 0 only.")

    probed: dict[int, bool] = {}  # k -> success, for the monotonicity check

    def probe_at(context: int, k: int) -> ConfigResult:
        offload = coarse_offload(k)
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
        probed[k] = result.success
        return result

    outcomes: list[ContextOutcome] = []
    seed_low = 0
    for context in sorted(settings.contexts):
        probed.clear()
        log(f"  context {context}: searching minimum --n-cpu-moe in [{seed_low}, {max_offload}]")
        k_min, result = _search_min_offload(context, seed_low, max_offload, probe_at, log)
        _check_monotonicity(probed, context, log)

        outcome = ContextOutcome(context=context, n_cpu_moe=k_min, result=result)
        if k_min is None:
            log(f"  context {context}: no configuration fit (even --n-cpu-moe {max_offload}).")
            outcomes.append(outcome)
            # Larger contexts can only need more offload; if the max failed here, they'll fail too.
            break

        log(f"  context {context}: minimum --n-cpu-moe = {k_min} ({_speed(result)}).")
        if fine and k_min > 0 and not dense:
            outcome.fine, outcome.fine_result = _refine_fine(
                settings,
                model_spec,
                context,
                k_min,
                env,
                store,
                jsonl_path,
                resume=resume,
                force=force,
                run_config_fn=run_config_fn,
                log=log,
            )
        outcomes.append(outcome)
        seed_low = k_min  # boundary only moves up with context
    return outcomes


def _search_min_offload(
    context: int,
    low: int,
    high: int,
    probe_at: Callable[[int, int], ConfigResult],
    log: Logger,
) -> tuple[int | None, ConfigResult]:
    """Smallest ``k`` in ``[low, high]`` whose probe succeeds, via binary search.

    Returns ``(k_min, result_at_k_min)``, or ``(None, result_at_high)`` if even ``high`` fails.
    """
    # The most-offloaded config is the most likely to fit; if it doesn't, nothing does.
    top = probe_at(context, high)
    if not top.success:
        return None, top
    if high == low:
        return high, top

    best_k, best_result = high, top
    lo, hi = low, high
    while lo < hi:
        mid = (lo + hi) // 2
        log(f"    probe --n-cpu-moe {mid} (window {lo}..{hi})")
        result = probe_at(context, mid)
        if result.success:
            best_k, best_result = mid, result
            hi = mid
        else:
            lo = mid + 1
    return best_k, best_result


def _check_monotonicity(probed: dict[int, bool], context: int, log: Logger) -> None:
    """Warn if a lower offload succeeded while a higher one failed (assumption violation, §4.1)."""
    passing = [k for k, ok in probed.items() if ok]
    failing = [k for k, ok in probed.items() if not ok]
    if passing and failing and max(failing) > min(passing):
        log(
            f"  WARNING context {context}: monotonicity violated — --n-cpu-moe {max(failing)} "
            f"failed but {min(passing)} succeeded. Boundary may be unreliable."
        )


def _refine_fine(
    settings: MoeSettings,
    model_spec: str,
    context: int,
    coarse_k: int,
    env: Environment,
    store: MoeStore,
    jsonl_path: Path,
    *,
    resume: bool,
    force: bool,
    run_config_fn: RunConfigFn,
    log: Logger,
) -> tuple[Offload | None, ConfigResult | None]:
    """Try to shave the coarse winner: offload only some tensor groups of the boundary layer (§4.6).

    Base offload is ``coarse_k - 1`` layers; the boundary layer is ``coarse_k - 1``. Walk the ladder
    of tensor-group subsets (lightest first) and take the first that fits — a finer-grained winner
    that strands less VRAM than the full coarse step.
    """
    base_k = coarse_k - 1
    boundary_layer = coarse_k - 1
    log(f"  context {context}: --fine refinement around --n-cpu-moe {coarse_k} (base {base_k}).")
    prefix_len = len(coarse_args(base_k))
    for groups in fine_ladder(boundary_layer):
        args = fine_args(base_k, boundary_layer, groups)
        ot_spec = " ".join(args[prefix_len:])  # the "-ot regex -ot regex" portion, reconstructable
        offload = Offload(n_cpu_moe=base_k, args=args, fine=True, ot_spec=ot_spec)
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
        if result.success:
            log(f"  context {context}: fine winner offloads {', '.join(groups)}")
            return offload, result
    log(f"  context {context}: no fine configuration beat the coarse winner.")
    return None, None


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
        ngl=settings.ngl,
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
