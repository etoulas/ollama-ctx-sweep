"""Collect the reproducibility environment block (§6.2-B) and the pre-sweep preflight (§8).

Results without an environment block are not reproducible, so we capture the GPU/driver/CUDA
versions, the llama.cpp version, the model file + quant, all fixed parameters, and the idle VRAM
baseline. The preflight fails fast only when a required executable (``llama-server``, and
``llama-fit-params`` unless ``--no-fit-params``) is missing from ``PATH``.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..nvidia import query_gpu
from .config import MoeSettings
from .gguf import read_gguf_info
from .monitor import idle_vram_baseline

logger = logging.getLogger(__name__)

Runner = Callable[[list[str]], str]


@dataclass
class Environment:
    """The §6.2-B environment block."""

    gpu_name: str | None = None
    gpu_total_mb: int | None = None
    driver_version: str | None = None
    cuda_version: str | None = None
    llama_version: str | None = None
    idle_vram_mb: int | None = None
    fixed_params: dict[str, object] = field(default_factory=dict)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, check=True, timeout=15
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return ""


def _capture(cmd: list[str]) -> str:
    """Run ``cmd`` and return stdout+stderr, tolerating a non-zero exit.

    Used for ``--help``/``--version`` probes: llama.cpp prints help to stderr and some builds exit
    non-zero on ``--help``, so ``check=True``/stdout-only (``_run``) would drop the output entirely.
    """
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (subprocess.SubprocessError, OSError):
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def _query_smi(field_name: str, runner: Runner) -> str | None:
    out = runner(["nvidia-smi", f"--query-gpu={field_name}", "--format=csv,noheader,nounits"])
    return out.splitlines()[0].strip() if out else None


def llama_server_version(settings: MoeSettings, runner: Runner = _capture) -> str | None:
    """Best-effort llama.cpp version/commit from ``llama-server --version`` (often on stderr)."""
    out = runner([settings.llama_server_bin, "--version"])
    if not out:
        return None
    # llama.cpp prints e.g. "version: 4589 (a1b2c3d)". Only accept a match — don't fall back to the
    # first line, which could be a shared-library / usage error.
    m = re.search(r"version:?\s*(\S+(?:\s*\([0-9a-f]+\))?)", out)
    return m.group(1) if m else None


def fixed_params(settings: MoeSettings) -> dict[str, object]:
    """The §4.5 fixed parameters recorded verbatim in the report.

    ``-ngl`` is deliberately absent: it is computed per context by llama-fit-params, so it lives in
    each ``moe_runs`` row, not the sweep-wide fixed block.
    """
    return {
        "flash_attention": settings.flash_attention,
        "threads": settings.threads,
        "parallel": settings.parallel,
        "cache_type_k": settings.cache_type_k,
        "cache_type_v": settings.cache_type_v,
        "ubatch": settings.ubatch,
        "spec_type": settings.spec_type,
    }


def collect_environment(
    settings: MoeSettings, *, runner: Runner = _run, gpu_query=query_gpu
) -> Environment:
    """Gather the full environment block for the report."""
    gpu = gpu_query()
    return Environment(
        gpu_name=gpu.name if gpu else None,
        gpu_total_mb=gpu.total_mb if gpu else None,
        driver_version=_query_smi("driver_version", runner),
        cuda_version=_cuda_version(runner),
        llama_version=llama_server_version(settings),  # uses _capture (help/version on stderr)
        idle_vram_mb=idle_vram_baseline(gpu_query),
        fixed_params=fixed_params(settings),
    )


def _cuda_version(runner: Runner) -> str | None:
    """CUDA runtime version from ``nvidia-smi`` header line, e.g. 'CUDA Version: 12.4'."""
    out = runner(["nvidia-smi"])
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    return m.group(1) if m else None


@dataclass
class Preflight:
    """Outcome of the pre-sweep capability check."""

    ok: bool
    detail: str


def preflight(settings: MoeSettings) -> Preflight:
    """Fail fast only if a required executable is missing — beats a multi-hour dead end (§8).

    We deliberately do NOT probe ``llama-server --help`` for ``--n-cpu-moe``: help output is
    unreliable across builds (on stderr, truncated, non-zero exit — and on some installs the binary
    can't even load its shared libs for ``--help`` yet runs fine normally). ``--n-cpu-moe`` is only
    used for retry escalation anyway; if a build truly lacks it, that escalation run fails with a
    clear, recorded reason rather than being blocked here.
    """
    if shutil.which(settings.llama_server_bin) is None:
        return Preflight(False, f"{settings.llama_server_bin!r} not found on PATH.")
    if settings.use_fit_params and shutil.which(settings.llama_fit_bin) is None:
        return Preflight(
            False,
            f"{settings.llama_fit_bin!r} not found on PATH — it computes -ngl/-ot per context. "
            "Install it, or pass --no-fit-params to use the -ngl fallback + escalation.",
        )
    return Preflight(
        True,
        f"Preflight OK ({settings.llama_server_bin} found"
        + ("; llama-fit-params found)." if settings.use_fit_params else "; fit-params disabled)."),
    )


def resolve_layers(settings: MoeSettings, model_spec: str) -> tuple[int | None, bool | None]:
    """Return ``(n_layers, is_moe)`` — from ``--layers`` if given, else GGUF metadata.

    ``is_moe`` is ``None`` when it can't be determined (non-local spec and no override).
    """
    if settings.layers is not None:
        return settings.layers, None
    info = read_gguf_info(Path(model_spec))
    if info is None:
        logger.warning(
            "Could not read GGUF metadata for %s; pass --layers to set the --n-cpu-moe bound.",
            model_spec,
        )
        return None, None
    return info.n_layers, info.is_moe
