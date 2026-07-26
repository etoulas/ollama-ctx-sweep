"""CLI entry point for ``moe-sweep`` (llama.cpp MoE offload / context-frontier harness).

Flat command line matching SPEC §7. Diagnostics go to stderr; program data (the plan, the report
notice) to stdout, so output pipes cleanly — same discipline as the Ollama ``ctx-sweep``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from .config import MoeSettings
from .env_probe import Environment, collect_environment, preflight, resolve_layers
from .llama_server import install_signal_handlers
from .report import render_report
from .store import MoeStore
from .sweep import ContextOutcome, sweep_model

logger = logging.getLogger("moe_sweep")


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="moe-sweep",
        description="Map the context × expert-offload frontier for MoE GGUF models on llama.cpp.",
    )
    p.add_argument(
        "--model",
        dest="models",
        action="append",
        metavar="SPEC",
        help="GGUF spec: local path or HF repo:quant. Repeat --model for comparison mode.",
    )
    p.add_argument("--contexts", help="Comma-separated context sizes (default 16384,…,262144).")
    p.add_argument("--layers", type=int, help="Layer count (--n-cpu-moe bound); auto from GGUF.")
    p.add_argument("--repeats", type=int, help="Runs per successful config (default 3).")
    p.add_argument("--prompt-fill", type=float, help="Prompt as fraction of context (default 0.8).")
    p.add_argument("--n-predict", type=int, help="Tokens generated per benchmark (default 256).")
    p.add_argument("--ram-floor-mb", type=int, help="Abort if host RAM available drops below this.")
    p.add_argument(
        "--load-timeout", type=float, dest="load_timeout", help="Server-healthy timeout (s)."
    )
    p.add_argument("--run-timeout", type=float, dest="run_timeout", help="Benchmark timeout.")
    p.add_argument("--cooldown", type=float, help="Pause between runs (s).")
    p.add_argument("--threads", type=int, help="-t physical cores.")
    p.add_argument("--ubatch", type=int, help="-ub micro-batch.")
    p.add_argument("--cache-type", dest="cache_type", help="KV cache type for both K and V.")
    p.add_argument("--spec-type", dest="spec_type", help="Optional --spec-type (speculative).")
    p.add_argument("--tps-floor", type=float, dest="tps_floor", help="Balanced-knee gen t/s floor.")
    p.add_argument("--output-dir", dest="output_dir", help="Where logs/results.jsonl/REPORT.md go.")
    p.add_argument("--db", help="SQLite DB path (new moe_runs table; default results.db).")
    p.add_argument("--host", help="llama-server base URL (default http://127.0.0.1:8080).")
    p.add_argument("--llama-bin", dest="llama_bin", help="llama-server executable name/path.")
    p.add_argument("--llama-fit-bin", dest="llama_fit_bin", help="llama-fit-params executable.")
    p.add_argument(
        "--no-fit-params",
        action="store_true",
        help="Don't call llama-fit-params; use the -ngl fallback + --n-cpu-moe escalation.",
    )
    p.add_argument(
        "--fit-retry-step",
        type=int,
        dest="fit_retry_step",
        help="On OOM/RAM-floor, offload this many more expert layers and retry (default 4).",
    )
    p.add_argument(
        "--allow-existing-server",
        action="store_true",
        help="Start even if a llama-server is already listening (default: refuse).",
    )
    p.add_argument("--resume", action="store_true", help="Skip configs already in the DB.")
    p.add_argument("--force", action="store_true", help="Re-run configs even if already stored.")
    p.add_argument(
        "--report-only", action="store_true", help="Regenerate REPORT.md from the DB; no sweep."
    )
    p.add_argument("--dry-run", action="store_true", help="Print the plan and execute nothing.")
    p.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging.")
    return p


_FIELD_MAP = [
    ("contexts", "contexts"),
    ("layers", "layers"),
    ("repeats", "repeats"),
    ("prompt_fill", "prompt_fill"),
    ("n_predict", "n_predict"),
    ("ram_floor_mb", "ram_floor_mb"),
    ("load_timeout", "load_timeout_s"),
    ("run_timeout", "run_timeout_s"),
    ("cooldown", "cooldown_s"),
    ("threads", "threads"),
    ("ubatch", "ubatch"),
    ("spec_type", "spec_type"),
    ("tps_floor", "tps_floor"),
    ("output_dir", "output_dir"),
    ("db", "db_path"),
    ("host", "llama_host"),
    ("llama_bin", "llama_server_bin"),
    ("llama_fit_bin", "llama_fit_bin"),
    ("fit_retry_step", "fit_retry_step"),
]


def _settings_from_args(args: argparse.Namespace) -> MoeSettings:
    overrides: dict[str, Any] = {}
    for attr, field in _FIELD_MAP:
        value = getattr(args, attr, None)
        if value is not None:
            overrides[field] = value
    if args.models:
        overrides["models"] = args.models
    if getattr(args, "cache_type", None) is not None:
        overrides["cache_type_k"] = args.cache_type
        overrides["cache_type_v"] = args.cache_type
    if getattr(args, "allow_existing_server", False):
        overrides["allow_existing_server"] = True
    if getattr(args, "no_fit_params", False):
        overrides["use_fit_params"] = False
    return MoeSettings(**overrides)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _configure_logging(args.verbose)
    settings = _settings_from_args(args)

    try:
        if args.report_only:
            return _cmd_report_only(settings)
        if not settings.models:
            logger.error("No model given. Pass --model <path-or-hf-spec> (repeatable).")
            return 1
        if args.dry_run:
            print(_plan(settings))
            return 0
        return _cmd_sweep(settings, resume=args.resume, force=args.force)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1


def _cmd_report_only(settings: MoeSettings) -> int:
    with MoeStore(settings.db_path) as store:
        rows = store.all_results()
    report_path = settings.output_dir / "REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(rows, settings), encoding="utf-8")
    print(f"Wrote {report_path} ({len(rows)} stored run(s)).")
    return 0


def _cmd_sweep(settings: MoeSettings, *, resume: bool, force: bool) -> int:
    check = preflight(settings)
    if not check.ok:
        logger.error("%s", check.detail)
        return 1
    logger.info("%s", check.detail)

    install_signal_handlers()
    env = collect_environment(settings)
    _log_env(env)

    jsonl_path = settings.output_dir / "results.jsonl"
    with MoeStore(settings.db_path) as store:
        for model in settings.models:
            n_layers, is_moe = resolve_layers(settings, model)
            logger.info("== %s == (layers=%s, moe=%s)", model, n_layers, _fmt_moe(is_moe))
            outcomes = sweep_model(
                settings,
                model,
                n_layers=n_layers,
                is_moe=is_moe,
                env=env,
                store=store,
                jsonl_path=jsonl_path,
                resume=resume,
                force=force,
                log=logger.info,
            )
            _log_outcomes(model, outcomes)

        rows = store.all_results()

    report_path = settings.output_dir / "REPORT.md"
    report_path.write_text(render_report(rows, settings, env), encoding="utf-8")
    print(f"Wrote {report_path} and {jsonl_path} ({len(rows)} stored run(s)).")
    return 0


def _plan(settings: MoeSettings) -> str:
    lines = [
        "moe-sweep plan (dry run — nothing will be executed)",
        "",
        f"  models:      {', '.join(settings.models)}",
        f"  contexts:    {', '.join(str(c) for c in sorted(settings.contexts))}",
        f"  offload:     {_offload_plan(settings)}",
        f"  repeats:     {settings.repeats} (warm-up discarded when >= 3)",
        f"  prompt fill: {settings.prompt_fill:g} of context, n_predict={settings.n_predict}",
        f"  fixed:       -fa {'on' if settings.flash_attention else 'off'} "
        f"-t {settings.threads} --parallel {settings.parallel} "
        f"--cache-type-k {settings.cache_type_k} --cache-type-v {settings.cache_type_v} "
        f"-ub {settings.ubatch}"
        + (f" --spec-type {settings.spec_type}" if settings.spec_type else ""),
        f"  safety:      RAM floor {settings.ram_floor_mb} MiB, "
        f"load timeout {settings.load_timeout_s:g}s, run timeout {settings.run_timeout_s:g}s",
        f"  server:      {settings.llama_server_bin} at {settings.llama_host}",
        f"  output:      {settings.db_path} (moe_runs), "
        f"{settings.output_dir / 'results.jsonl'}, {settings.output_dir / 'REPORT.md'}",
    ]
    return "\n".join(lines)


def _offload_plan(settings: MoeSettings) -> str:
    ceiling = settings.layers or "n_layers"
    if settings.use_fit_params:
        return (
            f"{settings.llama_fit_bin} computes -ngl/-ot per context; on OOM/RAM-floor escalate "
            f"--n-cpu-moe by {settings.fit_retry_step} up to {ceiling}"
        )
    return (
        f"fit-params disabled — fallback -ngl {settings.ngl}, escalate --n-cpu-moe by "
        f"{settings.fit_retry_step} up to {ceiling}"
    )


def _log_env(env: Environment) -> None:
    logger.info(
        "GPU: %s | driver %s | CUDA %s | llama.cpp %s | idle VRAM %s MiB",
        env.gpu_name or "unknown",
        env.driver_version or "?",
        env.cuda_version or "?",
        env.llama_version or "?",
        env.idle_vram_mb if env.idle_vram_mb is not None else "?",
    )


def _log_outcomes(model: str, outcomes: list[ContextOutcome]) -> None:
    for o in outcomes:
        if o.n_cpu_moe is None:
            logger.info("  %s @ %d: no fit", model, o.context)
        else:
            gen = f"{o.result.gen_tps:.1f}" if o.result.gen_tps is not None else "-"
            logger.info(
                "  %s @ %d: min --n-cpu-moe %d, %s gen t/s", model, o.context, o.n_cpu_moe, gen
            )


def _fmt_moe(is_moe: bool | None) -> str:
    return "?" if is_moe is None else ("yes" if is_moe else "no")


if __name__ == "__main__":
    raise SystemExit(main())
