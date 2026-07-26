"""Delegate the offload layout to ``llama-fit-params``.

Rather than fixing ``-ngl`` and binary-searching ``--n-cpu-moe`` ourselves, we ask an external
helper — ``llama-fit-params`` — which, given a context size, computes the right ``-ngl`` and
``-ot`` for the model to fit. Example:

    $ llama-fit-params -hf unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-IQ2_M -c 131072
    -ngl 40 -ot blk\\.(3[0-9])\\.ffn_.*_exps=CPU

We parse those flags straight from stdout and splice them into the ``llama-server`` command. The
sweep still *verifies* the recommendation with a real benchmark and escalates offload if it OOMs —
``llama-fit-params`` is a static estimator, the run is the source of truth.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field

from .config import MoeSettings
from .llama_server import model_args

logger = logging.getLogger(__name__)

Runner = Callable[[list[str]], str]

# Flag spellings llama-fit-params (and llama.cpp) may use for the two values we care about.
_NGL_FLAGS = {"-ngl", "--n-gpu-layers", "--gpu-layers"}
_OT_FLAGS = {"-ot", "--override-tensor"}


@dataclass(frozen=True)
class FitParams:
    """The offload layout ``llama-fit-params`` recommends for one (model, context)."""

    ngl: int | None
    ot: list[str] = field(default_factory=list)
    raw: str = ""

    def to_args(self) -> list[str]:
        args: list[str] = []
        if self.ngl is not None:
            args += ["-ngl", str(self.ngl)]
        for spec in self.ot:
            args += ["-ot", spec]
        return args


def parse_fit_output(text: str) -> FitParams:
    """Parse ``-ngl N`` and any ``-ot <spec>`` out of a flags line.

    Split on whitespace (not shlex) so backslashes in the ``-ot`` regex survive intact; the tool
    emits space-free tensor specs like ``blk\\.(3[0-9])\\.ffn_.*_exps=CPU``.
    """
    tokens = text.split()
    ngl: int | None = None
    ot: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _NGL_FLAGS and i + 1 < len(tokens):
            try:
                ngl = int(tokens[i + 1])
            except ValueError:
                logger.debug("Could not parse -ngl value %r from llama-fit-params", tokens[i + 1])
            i += 2
            continue
        if tok in _OT_FLAGS and i + 1 < len(tokens):
            ot.append(tokens[i + 1])
            i += 2
            continue
        i += 1
    return FitParams(ngl=ngl, ot=ot, raw=text.strip())


def _run(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("llama-fit-params invocation failed: %s", exc)
        return ""
    # Some tools print the flags on stderr; prefer stdout but fall back.
    return (proc.stdout or proc.stderr or "").strip()


def fit_params(
    settings: MoeSettings, model_spec: str, context: int, *, runner: Runner = _run
) -> FitParams | None:
    """Ask ``llama-fit-params`` for the ``-ngl``/``-ot`` at this context. None if unavailable."""
    if shutil.which(settings.llama_fit_bin) is None:
        logger.warning("%r not found on PATH; cannot compute offload.", settings.llama_fit_bin)
        return None
    out = runner([settings.llama_fit_bin, *model_args(model_spec), "-c", str(context)])
    if not out:
        return None
    fp = parse_fit_output(out)
    if fp.ngl is None and not fp.ot:
        logger.warning("llama-fit-params produced no -ngl/-ot for context %d: %r", context, out)
        return None
    return fp


def fit_params_available(settings: MoeSettings) -> bool:
    return shutil.which(settings.llama_fit_bin) is not None
