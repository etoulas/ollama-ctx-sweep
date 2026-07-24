"""Behavior of the auto_server fallback (used by list-models)."""

from __future__ import annotations

import contextlib

import pytest

import ctx_sweep.server as server
from ctx_sweep.config import Settings


@contextlib.contextmanager
def _spy_spawn(calls: list[str]):
    calls.append("spawned")
    yield


def test_auto_server_uses_existing_without_spawning(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(server, "_reachable", lambda _url: True)
    monkeypatch.setattr(server, "_spawn_server", lambda _s: _spy_spawn(calls))

    with server.auto_server(Settings()):
        pass

    assert calls == []  # existing server reused, nothing started


def test_auto_server_starts_one_when_unreachable(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(server, "_reachable", lambda _url: False)
    monkeypatch.setattr(server, "_spawn_server", lambda _s: _spy_spawn(calls))

    with server.auto_server(Settings(manage_server=True)):
        pass

    assert calls == ["spawned"]  # fell back to starting a temporary server


def test_auto_server_raises_when_unreachable_and_unmanaged(monkeypatch):
    monkeypatch.setattr(server, "_reachable", lambda _url: False)

    with (
        pytest.raises(RuntimeError, match="No Ollama server reachable"),
        server.auto_server(Settings(manage_server=False)),
    ):
        pass
