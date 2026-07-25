"""Thin synchronous llama-server HTTP client covering just what the sweep needs.

We prefer ``llama-server`` over ``llama-cli`` precisely because its ``/completion`` response returns
a structured ``timings`` object — we parse that JSON rather than scraping stderr, which is fragile
across llama.cpp versions (§4.4).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


class LlamaConnectionError(RuntimeError):
    """Raised when the llama-server can't be reached, with an actionable message."""

    def __init__(self, base_url: str) -> None:
        super().__init__(
            f"Could not connect to llama-server at {base_url}. Is it running there? "
            f"moe-sweep normally starts its own; check the load timeout and the per-run log."
        )
        self.base_url = base_url


@dataclass(frozen=True)
class Timings:
    """The ``timings`` block from a ``/completion`` response (durations in milliseconds)."""

    prompt_n: int
    prompt_ms: float
    prompt_per_second: float | None
    predicted_n: int
    predicted_ms: float
    predicted_per_second: float | None

    @property
    def time_to_first_token_ms(self) -> float:
        """TTFT ≈ prompt (prefill) time: the first token lands once the prompt is processed."""
        return self.prompt_ms

    @classmethod
    def from_json(cls, d: dict) -> Timings:
        return cls(
            prompt_n=int(d.get("prompt_n", 0)),
            prompt_ms=float(d.get("prompt_ms", 0.0)),
            prompt_per_second=_opt_float(d.get("prompt_per_second")),
            predicted_n=int(d.get("predicted_n", 0)),
            predicted_ms=float(d.get("predicted_ms", 0.0)),
            predicted_per_second=_opt_float(d.get("predicted_per_second")),
        )


@dataclass(frozen=True)
class Completion:
    """A parsed ``/completion`` result: timings plus any speculative-decoding acceptance rate."""

    timings: Timings
    spec_accept_rate: float | None = None


def _opt_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _spec_accept_rate(d: dict) -> float | None:
    """Best-effort speculative-decoding acceptance rate from a completion response.

    llama.cpp exposes draft acceptance under keys that have shifted across versions; try the common
    ones and return ``None`` if none are present (no speculative decoding active).
    """
    accepted = d.get("draft_n_accepted")
    total = d.get("draft_n")
    if isinstance(accepted, (int, float)) and isinstance(total, (int, float)) and total:
        return float(accepted) / float(total)
    rate = d.get("draft_acceptance_rate")
    return float(rate) if isinstance(rate, (int, float)) else None


class LlamaClient:
    """Small blocking client. One instance per run."""

    def __init__(self, base_url: str, timeout_s: float = 600.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self._base_url, timeout=timeout_s)
        logger.debug("llama-server client targeting %s (timeout %ss)", self._base_url, timeout_s)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LlamaClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def health_ok(self) -> bool:
        """True once the server reports ready (HTTP 200 on ``/health``)."""
        try:
            return self._client.get("/health", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False

    def completion(
        self, prompt: str, n_predict: int, *, temperature: float = 0.0, seed: int = 0
    ) -> Completion:
        """Run one deterministic completion and return the parsed timings.

        ``temperature=0`` removes sampling variance from timing (§4.3). This is the *measurement*
        path; the recommended *inference* sampling settings live only in the report output.
        """
        try:
            r = self._client.post(
                "/completion",
                json={
                    "prompt": prompt,
                    "n_predict": n_predict,
                    "temperature": temperature,
                    "seed": seed,
                    "stream": False,
                    "cache_prompt": False,
                },
            )
        except httpx.ConnectError as exc:
            raise LlamaConnectionError(self._base_url) from exc
        r.raise_for_status()
        d = r.json()
        timings = d.get("timings")
        if not isinstance(timings, dict):
            raise RuntimeError("llama-server /completion response had no 'timings' object")
        return Completion(timings=Timings.from_json(timings), spec_accept_rate=_spec_accept_rate(d))
