"""Planning the Open WebUI push and driving the command against a fake client."""

from __future__ import annotations

import argparse
from typing import Any

import httpx
import pytest

from ctx_sweep.__main__ import _cmd_push_webui, _one_row_per_model
from ctx_sweep.config import Settings
from ctx_sweep.openwebui import OpenWebUIClient, OpenWebUIError, plan_updates
from ctx_sweep.store import RunResult, Store


def _seed(db, results: list[RunResult]):
    with Store(db) as s:
        for r in results:
            s.upsert(r)
        return s.all_results()


def _r(model: str, **kw: Any) -> RunResult:
    base: dict[str, Any] = dict(
        model=model,
        quant="Q4_K_M",
        params_b=14.0,
        arch_max_ctx=131072,
        kv_cache_type="q8_0",
        flash_attention=True,
        reserve_gb=1.0,
        max_fitting_ctx=24576,
    )
    base.update(kw)
    return RunResult(**base)


def _model(id_: str, num_ctx: int | None = None, **extra: Any) -> dict:
    params: dict[str, Any] = {"temperature": 0.7}
    if num_ctx is not None:
        params["num_ctx"] = num_ctx
    return {"id": id_, "name": id_, "base_model_id": None, "params": params, "meta": {}, **extra}


# --- plan_updates ---------------------------------------------------------------------------------


def test_plan_matches_by_id_and_sets_num_ctx(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("qwen:14b", max_fitting_ctx=24576)])
    plan = plan_updates(rows, [_model("qwen:14b", num_ctx=8192)])
    assert len(plan.changes) == 1
    ch = plan.changes[0]
    assert (ch.model_id, ch.old_ctx, ch.new_ctx) == ("qwen:14b", 8192, 24576)
    # Minimal {id, params} payload; other params carried over, num_ctx updated.
    assert ch.payload == {"id": "qwen:14b", "params": {"temperature": 0.7, "num_ctx": 24576}}


def test_plan_unchanged_when_already_correct(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("qwen:14b", max_fitting_ctx=8192)])
    plan = plan_updates(rows, [_model("qwen:14b", num_ctx=8192)])
    assert plan.changes == []
    assert plan.unchanged == [("qwen:14b", 8192)]


def test_plan_reports_unmatched(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("ghost:70b")])
    plan = plan_updates(rows, [_model("qwen:14b", num_ctx=8192)])
    assert plan.unmatched == ["ghost:70b"]
    assert plan.changes == []


def test_plan_handles_model_without_params(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("qwen:14b", max_fitting_ctx=16384)])
    existing = [{"id": "qwen:14b", "name": "qwen:14b"}]  # no params key at all
    plan = plan_updates(rows, existing)
    assert plan.changes[0].payload == {"id": "qwen:14b", "params": {"num_ctx": 16384}}


def test_to_import_contains_only_changes(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [_r("a:14b", max_fitting_ctx=24576), _r("b:14b", max_fitting_ctx=8192)],
    )
    plan = plan_updates(rows, [_model("a:14b", num_ctx=8192), _model("b:14b", num_ctx=8192)])
    payload = plan.to_import()
    assert [m["id"] for m in payload] == ["a:14b"]  # b unchanged -> excluded


def test_does_not_mutate_input_model(tmp_path):
    rows = _seed(tmp_path / "r.db", [_r("qwen:14b", max_fitting_ctx=24576)])
    existing = [_model("qwen:14b", num_ctx=8192)]
    plan_updates(rows, existing)
    assert existing[0]["params"]["num_ctx"] == 8192  # original untouched


# --- selection ------------------------------------------------------------------------------------


def test_one_row_per_model_raises_on_ambiguity(tmp_path):
    rows = _seed(
        tmp_path / "r.db",
        [_r("qwen:14b", kv_cache_type="q8_0"), _r("qwen:14b", kv_cache_type="f16")],
    )
    with pytest.raises(OpenWebUIError) as exc:
        _one_row_per_model(rows)
    assert "Narrow with" in str(exc.value)


# --- client: /base with /export fallback ----------------------------------------------------------


def _client_with(handler) -> OpenWebUIClient:
    client = OpenWebUIClient("http://webui.test", "key")
    client._client = httpx.Client(
        base_url="http://webui.test", transport=httpx.MockTransport(handler)
    )
    return client


def test_fetch_base_uses_base_endpoint():
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        return httpx.Response(200, json=[{"id": "a:8b", "params": {}}])

    models = _client_with(handler).fetch_base_models()
    assert seen["path"] == "/api/v1/models/base"
    assert [m["id"] for m in models] == ["a:8b"]


def test_fetch_base_falls_back_to_export_on_404():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("/base"):
            return httpx.Response(404)
        return httpx.Response(200, json=[{"id": "b:8b", "params": {}}])

    models = _client_with(handler).fetch_base_models()
    assert calls == ["/api/v1/models/base", "/api/v1/models/export"]
    assert [m["id"] for m in models] == ["b:8b"]


def test_import_posts_wrapped_models():
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=True)

    _client_with(handler).import_models([{"id": "a:8b", "params": {"num_ctx": 4096}}])
    assert captured["path"] == "/api/v1/models/import"
    assert captured["body"] == {"models": [{"id": "a:8b", "params": {"num_ctx": 4096}}]}


# --- command flow via a fake client ---------------------------------------------------------------


class FakeWebUIClient:
    def __init__(self, existing: list[dict]) -> None:
        self._existing = existing
        self.imported: list[dict] | None = None

    def __enter__(self) -> FakeWebUIClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def fetch_base_models(self) -> list[dict]:
        return self._existing

    def import_models(self, models: list[dict]) -> None:
        self.imported = models


def _settings(tmp_path) -> Settings:
    return Settings(
        db_path=tmp_path / "r.db",
        openwebui_url="http://webui.test",
        openwebui_api_key="secret-admin-key",
    )


def _Args(**kw: Any) -> argparse.Namespace:
    return argparse.Namespace(
        reserve_gb=kw.get("reserve_gb"),
        kv_cache_type=kw.get("kv_cache_type"),
        only=kw.get("only"),
        apply=kw.get("apply", False),
    )


def test_push_preview_writes_nothing(tmp_path, monkeypatch, capsys):
    _seed(tmp_path / "r.db", [_r("qwen:14b", reserve_gb=1.0, max_fitting_ctx=24576)])
    fake = FakeWebUIClient([_model("qwen:14b", num_ctx=8192)])
    monkeypatch.setattr("ctx_sweep.__main__.OpenWebUIClient", lambda *a, **k: fake)

    rc = _cmd_push_webui(_settings(tmp_path), _Args(reserve_gb=1.0, apply=False))
    assert rc == 0
    assert fake.imported is None  # preview never writes
    out = capsys.readouterr().out
    assert "8192 => 24576" in out
    assert "preview only" in out


def test_push_apply_imports_changed_model(tmp_path, monkeypatch, capsys):
    _seed(tmp_path / "r.db", [_r("qwen:14b", reserve_gb=1.0, max_fitting_ctx=24576)])
    fake = FakeWebUIClient([_model("qwen:14b", num_ctx=8192)])
    monkeypatch.setattr("ctx_sweep.__main__.OpenWebUIClient", lambda *a, **k: fake)

    rc = _cmd_push_webui(_settings(tmp_path), _Args(reserve_gb=1.0, apply=True))
    assert rc == 0
    assert fake.imported is not None
    assert [m["id"] for m in fake.imported] == ["qwen:14b"]
    assert fake.imported[0]["params"]["num_ctx"] == 24576
    assert "Updated 1 model(s)" in capsys.readouterr().out


def test_push_requires_url_and_key(tmp_path):
    _seed(tmp_path / "r.db", [_r("qwen:14b")])
    settings = Settings(db_path=tmp_path / "r.db")  # no webui config
    with pytest.raises(OpenWebUIError) as exc:
        _cmd_push_webui(settings, _Args(reserve_gb=1.0))
    assert "API key" in str(exc.value)
