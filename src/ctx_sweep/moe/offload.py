"""Build llama.cpp offload arguments.

The offload layout comes from ``llama-fit-params``: an ``-ngl`` (layers on GPU) plus zero or more
``-ot`` tensor-override regexes. When the fit-params recommendation OOMs, the sweep escalates by
adding coarse ``--n-cpu-moe`` (whole-layer expert offload) on top, along a retry ladder.
"""

from __future__ import annotations


def ngl_args(ngl: int | None) -> list[str]:
    return ["-ngl", str(ngl)] if ngl is not None else []


def ot_args(specs: list[str]) -> list[str]:
    out: list[str] = []
    for spec in specs:
        out += ["-ot", spec]
    return out


def coarse_args(n_cpu_moe: int) -> list[str]:
    """Offload the experts of the first ``n_cpu_moe`` layers to CPU (the retry escalation lever)."""
    if n_cpu_moe <= 0:
        return []
    return ["--n-cpu-moe", str(n_cpu_moe)]
