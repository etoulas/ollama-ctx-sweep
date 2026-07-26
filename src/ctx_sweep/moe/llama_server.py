"""Manage a single ``llama-server`` process for one benchmark run.

Mirrors ``ctx_sweep.server._spawn_server`` but adds what the spec demands beyond the Ollama tool:

* per-run stdout/stderr captured to a log file, retained on failure (§5.3);
* SIGINT/SIGTERM handling that kills the child before exit — no orphan holding VRAM (§5.1);
* a refusal to start if another ``llama-server`` is already listening, unless overridden (§5.4);
* verification that VRAM returns to the idle baseline before the next run (§5.1);
* parsing of the load-time buffer-size report so a silent offload fallback is *detected* (§5.3).

The subprocess spawn and the health/reachability checks are injectable so the lifecycle is testable
without a real ``llama-server`` (the Mac dev box has none).
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ..nvidia import GpuMemory, query_gpu
from .config import MoeSettings

logger = logging.getLogger(__name__)

# Substrings that mean CUDA ran out of memory somewhere in the run (load *or* first forward pass).
CUDA_OOM_MARKERS = (
    "out of memory",
    "cudaMalloc failed",
    "failed to allocate",
    "CUDA error",
    "ggml_cuda_host_malloc: failed",
)


# --- Argument construction (pure, unit-tested directly) -----------------------------------------


def model_args(spec: str) -> list[str]:
    """``-m <path>`` for a local GGUF file, else ``-hf <repo>:<quant>`` for a Hugging Face spec."""
    if Path(spec).exists():
        return ["-m", spec]
    return ["-hf", spec]


def build_argv(
    settings: MoeSettings, model_spec: str, context: int, offload_args: list[str]
) -> list[str]:
    """Full ``llama-server`` command line for one configuration (fixed params from §4.5)."""
    parsed = urlparse(settings.llama_host)
    argv = [settings.llama_server_bin, *model_args(model_spec)]
    argv += ["-c", str(context)]
    # -ngl is NOT added here — offload_args carries it (from llama-fit-params or the fallback).
    argv += ["-t", str(settings.threads)]
    argv += ["--parallel", str(settings.parallel)]
    argv += ["--cache-type-k", settings.cache_type_k, "--cache-type-v", settings.cache_type_v]
    argv += ["-ub", str(settings.ubatch)]
    if settings.flash_attention:
        argv += ["-fa", "on"]
    if settings.spec_type:
        argv += ["--spec-type", settings.spec_type]
    argv += list(offload_args)
    if parsed.hostname:
        argv += ["--host", parsed.hostname]
    if parsed.port:
        argv += ["--port", str(parsed.port)]
    return argv


def had_cuda_oom(log_text: str) -> bool:
    """Whether the captured log shows a CUDA out-of-memory condition (§4.2)."""
    lowered = log_text.lower()
    return any(marker.lower() in lowered for marker in CUDA_OOM_MARKERS)


def buffer_size_lines(log_text: str) -> list[str]:
    """The llama.cpp load-time buffer-size report lines — reveal where the offload actually landed.

    A silent fallback to a different split is a real failure mode; the caller compares these against
    the intended offload rather than assuming success.
    """
    return [ln.strip() for ln in log_text.splitlines() if "buffer size" in ln.lower()]


# --- Signal-safe process registry ---------------------------------------------------------------

_LIVE: set[subprocess.Popen] = set()
_LIVE_LOCK = threading.Lock()
_HANDLERS_INSTALLED = False


def _register(proc: subprocess.Popen) -> None:
    with _LIVE_LOCK:
        _LIVE.add(proc)


def _unregister(proc: subprocess.Popen) -> None:
    with _LIVE_LOCK:
        _LIVE.discard(proc)


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)
    if proc.poll() is None:
        proc.kill()
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)


def install_signal_handlers() -> None:
    """Install SIGINT/SIGTERM handlers that kill every live child before exiting (§5.1).

    Idempotent. Chains to the previous handler so normal Ctrl-C behaviour (KeyboardInterrupt) still
    propagates after the children are dead.
    """
    global _HANDLERS_INSTALLED
    if _HANDLERS_INSTALLED:
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous = signal.getsignal(sig)

        def handler(signum: int, frame: object, _prev: Any = previous) -> None:
            logger.warning(
                "Received signal %s — killing %d live llama-server(s).", signum, len(_LIVE)
            )
            with _LIVE_LOCK:
                procs = list(_LIVE)
            for proc in procs:
                _kill(proc)
            if callable(_prev):
                _prev(signum, frame)
            elif _prev == signal.SIG_DFL:
                raise KeyboardInterrupt if signum == signal.SIGINT else SystemExit(1)

        signal.signal(sig, handler)
    _HANDLERS_INSTALLED = True


def _is_listening(base_url: str) -> bool:
    with suppress(httpx.HTTPError):
        return httpx.get(f"{base_url.rstrip('/')}/health", timeout=2.0).status_code == 200
    return False


def wait_vram_release(
    baseline_mb: int | None,
    tolerance_mb: int,
    *,
    gpu_query: Callable[[], GpuMemory | None] = query_gpu,
    timeout_s: float = 30.0,
    interval_s: float = 0.5,
) -> bool:
    """Block until VRAM used returns to ``baseline_mb`` ± tolerance, or the timeout elapses.

    Returns True if VRAM was released (or we can't measure it, i.e. no nvidia-smi / no baseline).
    A leaked allocation poisons every subsequent measurement, so the caller warns on False.
    """
    if baseline_mb is None:
        return True
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        gpu = gpu_query()
        if gpu is None:
            return True
        if gpu.used_mb <= baseline_mb + tolerance_mb:
            return True
        time.sleep(interval_s)
    return False


class LlamaServerError(RuntimeError):
    """A managed llama-server failed to start or was refused."""


class LlamaServer:
    """Context manager owning one ``llama-server`` process for a single configuration."""

    def __init__(
        self,
        settings: MoeSettings,
        model_spec: str,
        context: int,
        offload_args: list[str],
        log_path: Path,
        *,
        spawn: Callable[..., subprocess.Popen] = subprocess.Popen,
        health_check: Callable[[], bool] | None = None,
        is_listening: Callable[[str], bool] = _is_listening,
    ) -> None:
        self._settings = settings
        self.argv = build_argv(settings, model_spec, context, offload_args)
        self._log_path = log_path
        self._spawn = spawn
        self._health_check = health_check or (lambda: _is_listening(settings.llama_host))
        self._is_listening = is_listening
        self._proc: subprocess.Popen | None = None
        self._log_fh = None
        self.load_time_s: float | None = None

    def __enter__(self) -> LlamaServer:
        install_signal_handlers()
        if not self._settings.allow_existing_server and self._is_listening(
            self._settings.llama_host
        ):
            raise LlamaServerError(
                f"A server is already listening at {self._settings.llama_host}. Stop it first, or "
                "set allow_existing_server / --allow-existing-server to override."
            )
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self._log_path.open("w", encoding="utf-8")
        logger.info("Starting llama-server: %s", " ".join(self.argv))
        logger.debug("Run log: %s", self._log_path)
        started = time.monotonic()
        self._proc = self._spawn(
            self.argv, stdout=self._log_fh, stderr=subprocess.STDOUT, env=os.environ.copy()
        )
        _register(self._proc)

        deadline = started + self._settings.load_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise LlamaServerError(
                    f"llama-server exited during startup (code {self._proc.returncode}); "
                    f"see {self._log_path}."
                )
            if self._health_check():
                self.load_time_s = time.monotonic() - started
                logger.info("llama-server healthy in %.1fs.", self.load_time_s)
                return self
            time.sleep(0.5)
        raise LlamaServerError(
            f"llama-server did not become healthy within {self._settings.load_timeout_s}s; "
            f"see {self._log_path}."
        )

    def __exit__(self, *_exc: object) -> None:
        if self._proc is not None:
            _kill(self._proc)
            _unregister(self._proc)
            self._proc = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def read_log(self) -> str:
        """Current contents of the run log (safe to call while running or after exit)."""
        try:
            return self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def had_oom(self) -> bool:
        return had_cuda_oom(self.read_log())

    def offload_report(self) -> list[str]:
        return buffer_size_lines(self.read_log())
