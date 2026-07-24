"""CLI entry point for ctx-sweep."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from .config import Settings
from .nvidia import query_gpu
from .ollama import OllamaClient, OllamaConnectionError
from .report import render
from .server import auto_server, managed_server
from .store import Store, export_csv
from .sweep import sweep_model

logger = logging.getLogger("ctx_sweep")


def _configure_logging(verbose: bool) -> None:
    """Send diagnostics to stderr; program data (tables, CSV notice) stays on stdout."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    # Keep httpx/httpcore's own DEBUG chatter out of our verbose output.
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ctx-sweep",
        description="Find the largest Ollama context window that fits in VRAM, per model.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--host", help="Ollama base URL (default http://127.0.0.1:11434).")
    common.add_argument("--db", help="SQLite database path (default results.db).")
    common.add_argument(
        "-v", "--verbose", action="store_true", help="Enable DEBUG logging (per-request detail)."
    )
    common.add_argument(
        "--no-manage-server",
        action="store_true",
        help="Don't start a server; use an already-running one (for run, you set the env vars).",
    )

    run = sub.add_parser("run", parents=[common], help="Sweep models and store results.")
    run.add_argument("--only", nargs="*", help="Restrict to these model tags (default: all).")
    run.add_argument("--reserve-gb", type=float, help="VRAM (GiB) to keep free (default 2.0).")
    run.add_argument("--kv-cache-type", help="f16 | q8_0 | q4_0 (default q8_0).")
    run.add_argument("--min-ctx", type=int, help="Smallest context to try.")
    run.add_argument("--max-ctx-cap", type=int, help="Never probe above this.")
    run.add_argument("--ctx-step", type=int, help="Grid granularity.")

    sub.add_parser("list-models", parents=[common], help="List models and their advertised ctx.")
    report = sub.add_parser("report", parents=[common], help="Print stored results + pick.")
    report.add_argument("--threshold", type=int, help="Min ctx for the recommendation.")
    report.add_argument("--csv", help="Also write all rows to this CSV file.")
    return p


def _settings_from_args(args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    for attr, field in [
        ("host", "ollama_host"),
        ("db", "db_path"),
        ("reserve_gb", "reserve_gb"),
        ("kv_cache_type", "kv_cache_type"),
        ("min_ctx", "min_ctx"),
        ("max_ctx_cap", "max_ctx_cap"),
        ("ctx_step", "ctx_step"),
        ("threshold", "recommend_threshold_ctx"),
    ]:
        value = getattr(args, attr, None)
        if value is not None:
            overrides[field] = value
    if getattr(args, "no_manage_server", False):
        overrides["manage_server"] = False
    return Settings(**overrides)


def _cmd_list_models(settings: Settings) -> int:
    logger.info("Listing models from %s", settings.ollama_host)
    with auto_server(settings), OllamaClient(settings.ollama_host) as client:
        names = client.list_models()
        if not names:
            print("No models found.")
            return 0
        print(f"{'MODEL':40}{'PARAMS_B':10}{'ARCH_MAX_CTX':14}{'QUANT':10}{'CAPABILITIES'}")
        for name in names:
            info = client.show(name)
            print(
                f"{info.name:40}{str(info.params_b or '-'):10}"
                f"{str(info.arch_max_ctx or '-'):14}{info.quant or '-':10}"
                f"{', '.join(info.capabilities) or '-'}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _configure_logging(getattr(args, "verbose", False))
    settings = _settings_from_args(args)

    try:
        if args.command == "list-models":
            return _cmd_list_models(settings)
        if args.command == "report":
            with Store(settings.db_path) as store:
                rows = store.all_results()
            print(render(rows, settings.recommend_threshold_ctx))
            if getattr(args, "csv", None):
                csv_path = Path(args.csv)
                n = export_csv(rows, csv_path)
                print(f"\nWrote {n} row(s) to {csv_path}")
            return 0
        if args.command == "run":
            return _run(settings, only=getattr(args, "only", None))
    except OllamaConnectionError as exc:
        logger.error("%s", exc)
        return 1
    except RuntimeError as exc:
        # Server-management problems (e.g. can't start, or one already running for `run`).
        logger.error("%s", exc)
        return 1
    return 2


def _run(settings: Settings, only: list[str] | None) -> int:
    gpu = query_gpu()
    gpu_name = gpu.name if gpu else None
    if gpu is None:
        logger.warning("nvidia-smi unavailable; using Ollama's GPU/CPU split only.")
    else:
        logger.info("GPU: %s (%d MiB total)", gpu.name, gpu.total_mb)

    with (
        managed_server(settings),
        OllamaClient(settings.ollama_host) as client,
        Store(settings.db_path) as store,
    ):
        version = client.version()
        models = only or client.list_models()
        if not models:
            logger.warning("No models to sweep.")
            return 0
        logger.info(
            "Sweeping %d model(s): kv=%s, reserve=%s GiB, flash_attention=%s (ollama %s)",
            len(models),
            settings.kv_cache_type,
            settings.reserve_gb,
            settings.flash_attention,
            version,
        )
        for name in models:
            logger.info("== %s ==", name)
            info = client.show(name)
            if not info.supports_completion:
                caps = ", ".join(info.capabilities) or "none"
                logger.info("Skipping %s: not a completion model (capabilities: %s)", name, caps)
                continue
            result = sweep_model(
                client,
                settings,
                info,
                ollama_version=version,
                gpu_name=gpu_name,
                log=logger.info,
            )
            store.upsert(result)

    with Store(settings.db_path) as store:
        print(render(store.all_results(), settings.recommend_threshold_ctx))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
