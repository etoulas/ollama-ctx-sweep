"""Manage an ``ollama serve`` process configured for the sweep.

Flash attention, KV-cache type, and parallelism are read by Ollama at *server startup*, so we
own the server process to guarantee them. To stay safe we never kill a server we didn't start:
if one is already running we ask the user to stop it rather than reaching for their process.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import time
from collections.abc import Iterator
from urllib.parse import urlparse

import httpx

from .config import Settings


def _reachable(base_url: str) -> bool:
    try:
        return httpx.get(f"{base_url}/api/version", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


def _server_env(settings: Settings) -> dict[str, str]:
    env = os.environ.copy()
    env["OLLAMA_FLASH_ATTENTION"] = "1" if settings.flash_attention else "0"
    env["OLLAMA_KV_CACHE_TYPE"] = settings.kv_cache_type
    env["OLLAMA_NUM_PARALLEL"] = str(settings.num_parallel)
    env["OLLAMA_MAX_LOADED_MODELS"] = str(settings.max_loaded_models)
    # Bind the managed server to the configured host:port.
    parsed = urlparse(settings.ollama_host)
    if parsed.hostname and parsed.port:
        env["OLLAMA_HOST"] = f"{parsed.hostname}:{parsed.port}"
    return env


@contextlib.contextmanager
def managed_server(settings: Settings) -> Iterator[None]:
    """Ensure a correctly-configured Ollama server is available for the duration of the block."""
    if not settings.manage_server:
        if not _reachable(settings.ollama_host):
            raise RuntimeError(
                f"No Ollama server reachable at {settings.ollama_host} and manage_server=False. "
                "Start one with the benchmark env vars, or enable server management."
            )
        # Trusting the user that this server has flash-attention + kv q8_0 set.
        yield
        return

    if _reachable(settings.ollama_host):
        raise RuntimeError(
            f"An Ollama server is already running at {settings.ollama_host}. "
            "This tool needs to start its own server with the benchmark settings "
            f"(OLLAMA_FLASH_ATTENTION={int(settings.flash_attention)}, "
            f"OLLAMA_KV_CACHE_TYPE={settings.kv_cache_type}, "
            f"OLLAMA_NUM_PARALLEL={settings.num_parallel}). "
            "Stop the running server first (e.g. `systemctl stop ollama`, or kill the "
            "`ollama serve` process), then re-run. To reuse the existing server instead, pass "
            "--no-manage-server (you must have started it with the settings above yourself)."
        )

    proc = subprocess.Popen(
        ["ollama", "serve"],
        env=_server_env(settings),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + settings.server_start_timeout_s
        while time.monotonic() < deadline:
            if _reachable(settings.ollama_host):
                break
            if proc.poll() is not None:
                raise RuntimeError("`ollama serve` exited during startup.")
            time.sleep(0.5)
        else:
            raise RuntimeError(
                f"Managed Ollama server did not become ready within "
                f"{settings.server_start_timeout_s}s."
            )
        yield
    finally:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
        if proc.poll() is None:
            proc.kill()
