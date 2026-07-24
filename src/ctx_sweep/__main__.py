"""CLI entry point for ctx-sweep."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from .config import Settings
from .modelfile import (
    ModelfileError,
    build_modelfile,
    filter_results,
    modelfile_filename,
    partition_fitting,
    select_result,
)
from .nvidia import query_gpu
from .ollama import OllamaClient, OllamaConnectionError
from .openwebui import OpenWebUIClient, OpenWebUIError, plan_updates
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

    mf = sub.add_parser(
        "modelfile", parents=[common], help="Emit Ollama Modelfile(s) from stored results."
    )
    mf.add_argument(
        "model", nargs="?", help="Model tag to generate a Modelfile for (omit with --all)."
    )
    mf.add_argument(
        "--all",
        action="store_true",
        help="Export a Modelfile for every stored run (into --out-dir), skipping non-fitting ones.",
    )
    mf.add_argument(
        "--reserve-gb",
        type=float,
        help="Select rows measured with this VRAM reserve (e.g. 1 for 1 GiB spare).",
    )
    mf.add_argument("--kv-cache-type", help="Select rows measured with this KV cache type.")
    mf.add_argument(
        "-o", "--output", help="Single mode: write the Modelfile here instead of stdout."
    )
    mf.add_argument("--out-dir", help="Batch mode (--all): directory to write the Modelfiles into.")

    push = sub.add_parser(
        "push-webui",
        parents=[common],
        help="Write swept context sizes into Open WebUI's per-model settings.",
    )
    push.add_argument("--webui-url", help="Open WebUI base URL (or CTX_SWEEP_OPENWEBUI_URL).")
    push.add_argument(
        "--webui-api-key", help="Open WebUI admin API key (or CTX_SWEEP_OPENWEBUI_API_KEY)."
    )
    push.add_argument(
        "--reserve-gb",
        type=float,
        help="Push the slice measured with this VRAM reserve (one row per model).",
    )
    push.add_argument("--kv-cache-type", help="Narrow the slice to this KV cache type.")
    push.add_argument("--only", nargs="*", help="Restrict to these model tags (default: all).")
    push.add_argument(
        "--apply",
        action="store_true",
        help="Actually write to Open WebUI. Without it, print the diff and change nothing.",
    )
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
        ("webui_url", "openwebui_url"),
        ("webui_api_key", "openwebui_api_key"),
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


def _cmd_modelfile(settings: Settings, args: argparse.Namespace) -> int:
    """Emit a single Modelfile, or (with --all) one per stored run into a directory."""
    with Store(settings.db_path) as store:
        rows = store.all_results()

    if getattr(args, "all", False):
        if args.model:
            raise ModelfileError("Pass a model tag OR --all, not both.")
        return _export_all(rows, args)

    if not args.model:
        raise ModelfileError("Specify a model tag, or use --all to export every stored run.")

    row = select_result(
        rows,
        args.model,
        reserve_gb=getattr(args, "reserve_gb", None),
        kv_cache_type=getattr(args, "kv_cache_type", None),
    )
    content = build_modelfile(row)
    if getattr(args, "output", None):
        path = Path(args.output)
        path.write_text(content, encoding="utf-8")
        logger.info(
            "Wrote Modelfile for %s (num_ctx %d) to %s",
            row["model"],
            row["max_fitting_ctx"],
            path,
        )
        print(f"Wrote Modelfile to {path}")
    else:
        print(content, end="")
    return 0


def _export_all(rows: list[Any], args: argparse.Namespace) -> int:
    """Write one Modelfile per fitting run into --out-dir; skip non-fitting ones (no error)."""
    if not getattr(args, "out_dir", None):
        raise ModelfileError("--all needs --out-dir to say where to write the Modelfiles.")
    selected = filter_results(
        rows,
        reserve_gb=getattr(args, "reserve_gb", None),
        kv_cache_type=getattr(args, "kv_cache_type", None),
    )
    if not selected:
        raise ModelfileError("No stored results match the given filters.")

    fits, skipped = partition_fitting(selected)
    for r in skipped:
        logger.info(
            "Skipping %s (reserve=%g GiB, kv=%s): did not fit at any context — no Modelfile.",
            r["model"],
            r["reserve_gb"],
            r["kv_cache_type"],
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in fits:
        path = out_dir / modelfile_filename(r)
        path.write_text(build_modelfile(r), encoding="utf-8")
        logger.info("Wrote %s (num_ctx %d)", path, r["max_fitting_ctx"])

    print(f"Wrote {len(fits)} Modelfile(s) to {out_dir} ({len(skipped)} skipped, did not fit).")
    return 0


def _one_row_per_model(rows: list[Any]) -> list[Any]:
    """Ensure the slice has at most one result per model; else ask the user to narrow it."""
    seen: dict[str, Any] = {}
    for r in rows:
        other = seen.get(r["model"])
        if other is not None:
            raise OpenWebUIError(
                f"Multiple stored results for {r['model']!r} match "
                f"(e.g. reserve={other['reserve_gb']:g}/kv={other['kv_cache_type']} and "
                f"reserve={r['reserve_gb']:g}/kv={r['kv_cache_type']}). "
                f"Narrow with --reserve-gb / --kv-cache-type."
            )
        seen[r["model"]] = r
    return list(seen.values())


def _cmd_push_webui(settings: Settings, args: argparse.Namespace) -> int:
    """Preview (or, with --apply, perform) writing swept num_ctx into Open WebUI."""
    if not settings.openwebui_url or not settings.openwebui_api_key:
        raise OpenWebUIError(
            "Open WebUI URL and admin API key are required. Set --webui-url / --webui-api-key "
            "or CTX_SWEEP_OPENWEBUI_URL / CTX_SWEEP_OPENWEBUI_API_KEY."
        )

    with Store(settings.db_path) as store:
        rows = store.all_results()
    selected = filter_results(
        rows,
        reserve_gb=getattr(args, "reserve_gb", None),
        kv_cache_type=getattr(args, "kv_cache_type", None),
    )
    only = getattr(args, "only", None)
    if only:
        wanted = set(only)
        selected = [r for r in selected if r["model"] in wanted]
    fits, non_fitting = partition_fitting(selected)
    for r in non_fitting:
        logger.info("Skipping %s: did not fit at any context — nothing to push.", r["model"])
    fits = _one_row_per_model(fits)
    if not fits:
        raise OpenWebUIError("No fitting results match the given filters; nothing to push.")

    with OpenWebUIClient(
        settings.openwebui_url,
        settings.openwebui_api_key.get_secret_value(),
        timeout_s=settings.openwebui_timeout_s,
    ) as client:
        logger.info("Fetching current models from %s", settings.openwebui_url)
        existing = client.fetch_base_models()
        plan = plan_updates(fits, existing)
        print(plan.render())

        if not args.apply:
            print("\n(preview only — re-run with --apply to write these changes)")
            return 0
        if not plan.changes:
            print("\nNothing to apply.")
            return 0
        logger.info("Applying %d change(s) to Open WebUI", len(plan.changes))
        client.import_models(plan.to_import())
    print(f"\nUpdated {len(plan.changes)} model(s) in Open WebUI.")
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
        if args.command == "modelfile":
            return _cmd_modelfile(settings, args)
        if args.command == "push-webui":
            return _cmd_push_webui(settings, args)
        if args.command == "run":
            return _run(settings, only=getattr(args, "only", None))
    except OllamaConnectionError as exc:
        logger.error("%s", exc)
        return 1
    except (ModelfileError, OpenWebUIError) as exc:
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
