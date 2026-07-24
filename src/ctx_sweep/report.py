"""Render sweep results and pick a recommended model (param-count proxy for capability)."""

from __future__ import annotations

import sqlite3


def _fmt(value: object, width: int, digits: int | None = None) -> str:
    if value is None:
        text = "-"
    elif digits is not None and isinstance(value, (int, float)):
        text = f"{value:.{digits}f}"
    else:
        text = str(value)
    return text.ljust(width)


def render(rows: list[sqlite3.Row], threshold_ctx: int) -> str:
    if not rows:
        return "No results yet. Run `ctx-sweep run` first."

    lines: list[str] = []
    header = (
        f"{_fmt('MODEL', 34)}{_fmt('PARAMS_B', 9)}{_fmt('MAX_CTX', 9)}"
        f"{_fmt('IN_TOK/S', 10)}{_fmt('OUT_TOK/S', 10)}{_fmt('VRAM_MB', 9)}{_fmt('FREE_MB', 9)}"
        f"{_fmt('SPILL@+1', 9)}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in rows:
        lines.append(
            f"{_fmt(r['model'], 34)}{_fmt(r['params_b'], 9, 2)}{_fmt(r['max_fitting_ctx'], 9)}"
            f"{_fmt(r['input_tokens_per_s'], 10, 1)}{_fmt(r['output_tokens_per_s'], 10, 1)}"
            f"{_fmt(r['vram_used_mb'], 9)}{_fmt(r['vram_free_mb'], 9)}{_fmt(r['spillover_mb'], 9)}"
        )

    rec = recommend(rows, threshold_ctx)
    lines.append("")
    if rec is None:
        lines.append(
            f"No model reached the {threshold_ctx}-token threshold within the VRAM reserve."
        )
    else:
        lines.append(
            f"Recommended: {rec['model']} "
            f"({rec['params_b']}B params, max ctx {rec['max_fitting_ctx']}, "
            f"{_num(rec['output_tokens_per_s'])} out tok/s) "
            f"— largest model whose max ctx >= {threshold_ctx}."
        )
    return "\n".join(lines)


def _num(value: object) -> str:
    return f"{value:.1f}" if isinstance(value, (int, float)) else "-"


def recommend(rows: list[sqlite3.Row], threshold_ctx: int) -> sqlite3.Row | None:
    """Largest-param model whose max fitting context clears the threshold."""
    eligible = [r for r in rows if r["max_fitting_ctx"] >= threshold_ctx]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r["params_b"] or 0.0, r["max_fitting_ctx"]))
