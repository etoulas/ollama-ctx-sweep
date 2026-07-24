"""Shared test fixtures: an in-memory fake Ollama client for the sweep."""

from __future__ import annotations

import pytest

from ctx_sweep.ollama import GenerateStats, PsEntry

MODEL_SIZE = 12_000_000_000


class FakeClient:
    """Stand-in for OllamaClient.

    A load 'fully fits on GPU' iff the requested ``num_ctx`` is <= ``fit_limit``. The last
    requested context decides what ``ps_for`` reports, mirroring how the real server responds.
    """

    def __init__(self, fit_limit: int) -> None:
        self.fit_limit = fit_limit
        self.last_ctx: int | None = None
        self.generate_calls: list[tuple[int, int]] = []  # (num_ctx, num_predict)

    def generate(
        self, name: str, prompt: str, num_ctx: int, num_predict: int, keep_alive: str | int = "5m"
    ) -> GenerateStats:
        self.last_ctx = num_ctx
        self.generate_calls.append((num_ctx, num_predict))
        return GenerateStats(
            prompt_eval_count=40,
            prompt_eval_duration_ns=47_000_000,
            eval_count=num_predict,
            eval_duration_ns=3_000_000_000,
        )

    def ps_for(self, name: str) -> PsEntry:
        on_gpu = self.last_ctx is not None and self.last_ctx <= self.fit_limit
        return PsEntry(
            name=name,
            size=MODEL_SIZE,
            size_vram=MODEL_SIZE if on_gpu else MODEL_SIZE // 2,
        )

    def stop(self, name: str) -> None:
        self.last_ctx = None


@pytest.fixture
def no_gpu(monkeypatch):
    """Make sweep behave as if nvidia-smi is unavailable (reserve gate = GPU split)."""
    import ctx_sweep.sweep as sweep

    monkeypatch.setattr(sweep, "query_gpu", lambda index=0: None)
