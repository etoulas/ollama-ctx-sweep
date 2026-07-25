"""GPU-free fakes for the moe-sweep tests.

Mirrors the top-level ``tests/conftest.py::FakeClient`` idea: everything the sweep touches
(llama-server process, HTTP client, resource monitor) is faked so the whole harness is exercised on
a machine with neither a GPU nor a llama.cpp build. Imported directly (``from fakes import ...``);
pytest's prepend import mode puts this directory on ``sys.path``.
"""

from __future__ import annotations

from ctx_sweep.moe.llama_client import Completion, Timings
from ctx_sweep.moe.llama_server import LlamaServerError


def make_timings(gen_tps: float = 40.0, prompt_tps: float = 400.0) -> Timings:
    return Timings(
        prompt_n=100,
        prompt_ms=250.0,
        prompt_per_second=prompt_tps,
        predicted_n=256,
        predicted_ms=256_000.0 / gen_tps,
        predicted_per_second=gen_tps,
    )


class FakeServer:
    """A llama-server stand-in. ``healthy=False`` makes ``__enter__`` raise (load failure)."""

    def __init__(
        self,
        *,
        healthy: bool = True,
        oom: bool = False,
        report: list[str] | None = None,
        load_time_s: float = 1.5,
    ) -> None:
        self._healthy = healthy
        self._oom = oom
        self._report = report or []
        self.load_time_s: float | None = load_time_s

    def __enter__(self) -> FakeServer:
        if not self._healthy:
            raise LlamaServerError("fake server never became healthy")
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def had_oom(self) -> bool:
        return self._oom

    def offload_report(self) -> list[str]:
        return self._report


class FakeClient:
    """Returns a fixed completion, or raises to simulate a failed benchmark request."""

    def __init__(self, timings: Timings | None = None, *, raises: Exception | None = None) -> None:
        self._timings = timings or make_timings()
        self._raises = raises
        self.calls: list[tuple[str, int]] = []

    def completion(
        self, prompt: str, n_predict: int, *, temperature: float = 0.0, seed: int = 0
    ) -> Completion:
        self.calls.append((prompt, n_predict))
        if self._raises is not None:
            raise self._raises
        return Completion(timings=self._timings, spec_accept_rate=None)


class FakeMonitor:
    """A resource monitor whose ``aborted`` can be forced on to simulate a RAM-floor breach."""

    def __init__(self, *, abort_after_enter: bool = False) -> None:
        self._abort_after_enter = abort_after_enter
        self._entered = False
        self.peak_vram_used_mb: int | None = 8000
        self.min_vram_free_mb: int | None = 8000
        self.peak_ram_used_mb: int | None = 4000
        self.min_ram_avail_mb: int | None = 12000

    @property
    def aborted(self) -> bool:
        return self._entered and self._abort_after_enter

    def __enter__(self) -> FakeMonitor:
        self._entered = True
        return self

    def __exit__(self, *_exc: object) -> None:
        self._entered = False
