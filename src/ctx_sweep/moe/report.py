"""Render the human-readable Markdown ``REPORT.md`` (§6.2) from stored ``moe_runs`` rows.

Four sections: **A** the frontier table, **B** the environment block (without which results are not
reproducible), **C** three named, copy-pasteable ``llama-server`` commands using *inference*
sampling settings, and **D** warnings. Numbers use Swiss grouping (``131 072``).
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict

from .config import MoeSettings
from .env_probe import Environment

# The recommended *inference* sampling (distinct from the temperature-0 measurement path).
_INFERENCE_SAMPLING = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "64"]

# Flag a config as high-variance if gen t/s spread exceeds this fraction of the median (§9.5).
_VARIANCE_THRESHOLD = 0.05
# Warn on speculative-decoding acceptance below this.
_LOW_SPEC_ACCEPT = 0.30


def render_report(
    rows: list[sqlite3.Row], settings: MoeSettings, env: Environment | None = None
) -> str:
    """Full REPORT.md text for every model present in ``rows``."""
    if not rows:
        return "# moe-sweep report\n\nNo results yet. Run `moe-sweep --model <spec>` first.\n"

    by_model: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    parts = ["# moe-sweep report", "", _environment_block(rows, env)]
    for model, model_rows in by_model.items():
        parts.append(_model_section(model, model_rows, settings))
    parts.append(_warnings_section(rows))
    return "\n".join(parts).rstrip() + "\n"


# --- A. Frontier ---------------------------------------------------------------------------------


def _frontier(rows: list[sqlite3.Row]) -> dict[int, sqlite3.Row]:
    """Per context, the best successful config (fastest ⇒ minimum offload that ran)."""
    best: dict[int, sqlite3.Row] = {}
    for r in rows:
        if not r["success"]:
            continue
        ctx = r["context"]
        incumbent = best.get(ctx)
        if incumbent is None or _gen(r) > _gen(incumbent):
            best[ctx] = r
    return best


def _frontier_table(frontier: dict[int, sqlite3.Row]) -> str:
    header = (
        "| Context | `-ngl` | `-ot` | extra `--n-cpu-moe` | VRAM used | VRAM free | Prompt t/s "
        "| Gen t/s |\n|---:|---:|:--|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for ctx in sorted(frontier):
        r = frontier[ctx]
        ot = "yes" if r["ot_spec"] else "—"
        lines.append(
            f"| {_swiss(ctx)} | {r['ngl'] if r['ngl'] is not None else '—'} | {ot} "
            f"| {r['n_cpu_moe']} | {_mib(r['vram_peak_mb'])} | {_mib(r['vram_free_mb'])} "
            f"| {_num(r['prompt_tps'])} | {_num(r['gen_tps'])} |"
        )
    return "\n".join(lines)


# --- B. Environment ------------------------------------------------------------------------------


def _environment_block(rows: list[sqlite3.Row], env: Environment | None) -> str:
    sample = rows[0]
    gpu_name = (env.gpu_name if env else None) or sample["gpu_name"] or "unknown"
    gpu_total = env.gpu_total_mb if env and env.gpu_total_mb else None
    driver = (env.driver_version if env else None) or sample["driver_version"] or "unknown"
    cuda = (env.cuda_version if env else None) or sample["cuda_version"] or "unknown"
    llama = (env.llama_version if env else None) or sample["llama_version"] or "unknown"
    idle = env.idle_vram_mb if env and env.idle_vram_mb is not None else sample["idle_vram_mb"]

    lines = [
        "## Environment",
        "",
        f"- **GPU:** {gpu_name}" + (f" ({_mib(gpu_total)} total)" if gpu_total else ""),
        f"- **Driver:** {driver}",
        f"- **CUDA:** {cuda}",
        f"- **llama.cpp:** {llama}",
        f"- **Idle VRAM baseline:** {_mib(idle)}",
        f"- **Model(s):** {', '.join(sorted({r['model'] for r in rows}))}",
        "- **Fixed parameters:** "
        + ", ".join(
            f"{k}={v}"
            for k, v in {
                "-fa": "on" if sample["flash_attention"] else "off",
                "-t": sample["threads"],
                "--parallel": sample["parallel"],
                "cache-type-k": sample["cache_type_k"],
                "cache-type-v": sample["cache_type_v"],
                "-ub": sample["ubatch"],
                "spec-type": sample["spec_type"] or "-",
            }.items()
        ),
        "  (`-ngl`/`-ot` come from `llama-fit-params` per context — see the frontier table.)",
        "",
    ]
    return "\n".join(lines)


# --- C. Recommended configurations ---------------------------------------------------------------


def _model_section(model: str, rows: list[sqlite3.Row], settings: MoeSettings) -> str:
    frontier = _frontier(rows)
    parts = [f"## {model}", "", "### A. Frontier", "", _frontier_table(frontier), ""]
    parts += ["### C. Recommended configurations", ""]
    parts.append(_recommendations(frontier, settings))
    parts.append("")
    return "\n".join(parts)


def _recommendations(frontier: dict[int, sqlite3.Row], settings: MoeSettings) -> str:
    if not frontier:
        return "_No configuration ran successfully; nothing to recommend._"

    max_ctx = frontier[max(frontier)]
    max_speed = max(frontier.values(), key=_gen)
    balanced_candidates = [r for r in frontier.values() if _gen(r) >= settings.tps_floor]
    balanced = max(balanced_candidates, key=lambda r: r["context"]) if balanced_candidates else None

    blocks = [
        _named_command("Max context", "largest context that ran successfully", max_ctx, settings),
        _named_command(
            "Balanced",
            f"largest context still above {settings.tps_floor:g} gen t/s",
            balanced,
            settings,
        ),
        _named_command("Max speed", "fastest successful configuration", max_speed, settings),
    ]
    return "\n\n".join(blocks)


def _named_command(
    name: str, description: str, row: sqlite3.Row | None, settings: MoeSettings
) -> str:
    if row is None:
        return f"**{name}** — {description}: _none met the criterion._"
    ctx = _swiss(row["context"])
    speed = _num(row["gen_tps"])
    return (
        f"**{name}** — {description} (context {ctx}, {speed} gen t/s):\n\n"
        f"```bash\n{_command_line(row)}\n```"
    )


def _command_line(row: sqlite3.Row) -> str:
    argv = ["llama-server", *_model_flag(row["model"]), "-c", str(row["context"])]
    argv += ["-ngl", str(row["ngl"]), "-t", str(row["threads"]), "--parallel", str(row["parallel"])]
    argv += ["--cache-type-k", row["cache_type_k"], "--cache-type-v", row["cache_type_v"]]
    argv += ["-ub", str(row["ubatch"])]
    if row["flash_attention"]:
        argv += ["-fa", "on"]
    if row["spec_type"]:
        argv += ["--spec-type", row["spec_type"]]
    argv += _offload_flags(row)
    argv += _INFERENCE_SAMPLING
    return " ".join(argv)


def _model_flag(spec: str) -> list[str]:
    return ["-hf", spec] if ":" in spec and "/" in spec else ["-m", spec]


def _offload_flags(row: sqlite3.Row) -> list[str]:
    """Reconstruct ``-ot …`` (fit-params) + any ``--n-cpu-moe`` escalation for this row."""
    flags: list[str] = []
    if row["ot_spec"]:
        flags += row["ot_spec"].split()  # already "-ot <regex> -ot <regex>"
    if row["n_cpu_moe"]:
        flags += ["--n-cpu-moe", str(row["n_cpu_moe"])]
    return flags


# --- D. Warnings ---------------------------------------------------------------------------------


def _warnings_section(rows: list[sqlite3.Row]) -> str:
    warnings: list[str] = []

    for model in sorted({r["model"] for r in rows}):
        model_rows = [r for r in rows if r["model"] == model]
        if not any(r["success"] for r in model_rows):
            warnings.append(f"Model `{model}`: no configuration fit at any context.")

    for r in rows:
        reason = r["failure_reason"] or ""
        if "RAM floor" in reason:
            warnings.append(
                f"`{r['model']}` @ context {_swiss(r['context'])}, "
                f"--n-cpu-moe {r['n_cpu_moe']}: aborted on host RAM floor."
            )
        if r["success"] and _high_variance(r):
            spread = (r["gen_tps_max"] - r["gen_tps_min"]) / r["gen_tps"] * 100
            warnings.append(
                f"`{r['model']}` @ context {_swiss(r['context'])}, "
                f"--n-cpu-moe {r['n_cpu_moe']}: high gen t/s variance ({spread:.0f}% spread) — "
                f"isolation between runs may be inadequate."
            )
        if r["spec_accept_rate"] is not None and r["spec_accept_rate"] < _LOW_SPEC_ACCEPT:
            warnings.append(
                f"`{r['model']}` @ context {_swiss(r['context'])}: low speculative acceptance "
                f"({r['spec_accept_rate'] * 100:.0f}%)."
            )

    body = "\n".join(f"- {w}" for w in warnings) if warnings else "- None."
    return f"## D. Warnings\n\n{body}\n"


def _high_variance(r: sqlite3.Row) -> bool:
    if not r["gen_tps"] or r["gen_tps_min"] is None or r["gen_tps_max"] is None:
        return False
    return (r["gen_tps_max"] - r["gen_tps_min"]) / r["gen_tps"] > _VARIANCE_THRESHOLD


# --- formatting helpers --------------------------------------------------------------------------


def _gen(r: sqlite3.Row) -> float:
    return r["gen_tps"] if r["gen_tps"] is not None else float("-inf")


def _swiss(n: object) -> str:
    """Swiss thousands grouping: 131072 → '131 072'."""
    if not isinstance(n, int):
        return "-"
    return f"{n:,}".replace(",", " ")


def _num(value: object) -> str:
    return f"{value:.1f}" if isinstance(value, (int, float)) else "-"


def _mib(value: object) -> str:
    return f"{_swiss(int(value))} MiB" if isinstance(value, (int, float)) else "-"
