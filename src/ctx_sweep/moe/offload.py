"""Build llama.cpp expert-offload arguments (coarse ``--n-cpu-moe`` and fine ``-ot``).

Two granularities (§4.5 vs §4.6):

* **Coarse** — ``--n-cpu-moe K`` moves the experts of the first ``K`` layers to the CPU. Steps of
  roughly 0.47 GB for the reference model; simple and the deliverable that matters.
* **Fine** — ``-ot`` regexes offload individual expert *tensor groups* (``ffn_up_exps``,
  ``ffn_gate_exps``, ``ffn_down_exps``) for the boundary layer, yielding ~0.15 GB granularity.
"""

from __future__ import annotations

TENSOR_GROUPS = ("ffn_up_exps", "ffn_gate_exps", "ffn_down_exps")


def coarse_args(n_cpu_moe: int) -> list[str]:
    """llama-server args to offload the experts of the first ``n_cpu_moe`` layers to CPU."""
    if n_cpu_moe <= 0:
        return []
    return ["--n-cpu-moe", str(n_cpu_moe)]


def fine_args(base_n_cpu_moe: int, boundary_layer: int, groups: tuple[str, ...]) -> list[str]:
    """Coarse offload of the first ``base_n_cpu_moe`` layers, plus explicit ``-ot`` offload of the
    given tensor ``groups`` on ``boundary_layer`` (the layer straddling the coarse boundary).

    Example output for base=4, boundary=4, groups=(ffn_up_exps,)::

        --n-cpu-moe 4 -ot blk\\.4\\.ffn_up_exps\\.weight=CPU
    """
    args = coarse_args(base_n_cpu_moe)
    for group in groups:
        args += ["-ot", rf"blk\.{boundary_layer}\.{group}\.weight=CPU"]
    return args


def fine_ladder(boundary_layer: int) -> list[tuple[str, ...]]:
    """Ordered subsets of tensor groups to try when refining the boundary layer, lightest first.

    Each entry is the set of groups additionally pushed to CPU on ``boundary_layer``; refinement
    walks this ladder to find the minimum extra offload that fits.
    """
    return [TENSOR_GROUPS[:i] for i in range(1, len(TENSOR_GROUPS) + 1)]
