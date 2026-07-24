"""Push swept context sizes into Open WebUI's per-model settings.

Open WebUI keeps its own per-model context size at ``params.num_ctx`` (the Admin → Settings →
Models "Advanced Params → num_ctx"). It exposes the model table over a small REST API. We read the
live models, work out which need a different ``num_ctx``, and write those back.

**Read from ``/base``, not ``/export``.** An Ollama model customized in Admin is stored as a
*base-model override* — a row whose ``id`` is the Ollama tag and whose ``base_model_id`` is
``null``. But ``GET /export`` calls ``Models.get_models()``, which filters ``base_model_id != None``
(it returns only *derived* models), so those overrides never appear there. ``GET /base`` (admin,
``Models.get_base_models()``) returns exactly the ``base_model_id IS NULL`` rows — our targets. We
fall back to ``/export`` for older servers where ``/base`` doesn't exist.

**Write a minimal ``{id, params}`` payload.** ``POST /import`` upserts by ``id``; for an existing
row it does ``ModelForm(**{**existing.model_dump(), **payload})`` — i.e. it *merges our payload over
the stored row server-side* and only touches ``access_grants`` if we include that key. So sending
just ``{id, params}`` updates ``num_ctx`` while leaving name/meta/access/base_model_id untouched —
no need to echo the whole object, and no risk of disturbing ACLs or hitting the
``access_control``-vs-``access_grants`` version differences.

**Update-existing-only:** a base model never edited in Admin isn't a stored row, so it won't appear
in ``/base`` and is reported as skipped (create it once in Admin to have it updated).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_MODELS_BASE = "/api/v1/models"
_BASE_PATH = f"{_MODELS_BASE}/base"
_EXPORT_PATH = f"{_MODELS_BASE}/export"
_IMPORT_PATH = f"{_MODELS_BASE}/import"


class OpenWebUIError(RuntimeError):
    """Any Open WebUI push problem surfaced as a one-line error (no traceback)."""


class OpenWebUIConnectionError(OpenWebUIError):
    """Raised when the Open WebUI instance can't be reached, with an actionable message."""

    def __init__(self, base_url: str) -> None:
        super().__init__(
            f"Could not connect to Open WebUI at {base_url}. Is it running and reachable there? "
            f"Check --webui-url / CTX_SWEEP_OPENWEBUI_URL."
        )
        self.base_url = base_url


# --- Pure planning (no HTTP; unit-tested) ---------------------------------------------------------


@dataclass(frozen=True)
class Change:
    """One model whose ``num_ctx`` changes; ``payload`` is the minimal {id, params} to import."""

    model_id: str
    old_ctx: int | None
    new_ctx: int
    payload: dict


@dataclass(frozen=True)
class UpdatePlan:
    """What a push would do, computed offline from results + the current export."""

    changes: list[Change]
    unchanged: list[tuple[str, int]]  # (model_id, ctx) already at the target
    unmatched: list[str]  # swept tags with no Open WebUI model (skipped)

    def to_import(self) -> list[dict]:
        """The {id, params} payloads to send to /import — only the ones that actually change."""
        return [c.payload for c in self.changes]

    def render(self) -> str:
        lines = ["Open WebUI context-size update plan:"]

        lines.append(f"\nChanges ({len(self.changes)}):")
        if self.changes:
            width = max(len(c.model_id) for c in self.changes)
            for c in self.changes:
                old = "-" if c.old_ctx is None else str(c.old_ctx)
                lines.append(f"  {c.model_id:<{width}}  {old} => {c.new_ctx}")
        else:
            lines.append("  (none)")

        if self.unchanged:
            lines.append(f"\nUnchanged ({len(self.unchanged)}):")
            width = max(len(m) for m, _ in self.unchanged)
            for model_id, ctx in self.unchanged:
                lines.append(f"  {model_id:<{width}}  already {ctx}")

        if self.unmatched:
            lines.append(f"\nSkipped — not in Open WebUI ({len(self.unmatched)}):")
            for tag in self.unmatched:
                lines.append(f"  {tag}")

        return "\n".join(lines)


def plan_updates(results: list, existing: list[dict]) -> UpdatePlan:
    """Diff swept results against the current Open WebUI models.

    ``results`` are result rows (need ``["model"]`` and ``["max_fitting_ctx"]``); ``existing`` are
    model objects from ``/base``. A swept model matches the Open WebUI model whose ``id`` equals the
    Ollama tag (how Admin base-model overrides are keyed). The change payload is a minimal
    ``{id, params}`` — existing ``params`` plus the new ``num_ctx`` — that ``/import`` merges over
    the stored row, so nothing else is disturbed.
    """
    by_id = {m["id"]: m for m in existing if "id" in m}
    changes: list[Change] = []
    unchanged: list[tuple[str, int]] = []
    unmatched: list[str] = []

    for row in results:
        tag = row["model"]
        new_ctx = int(row["max_fitting_ctx"])
        model = by_id.get(tag)
        if model is None:
            unmatched.append(tag)
            continue
        existing_params = model.get("params")
        existing_params = existing_params if isinstance(existing_params, dict) else {}
        old_ctx = existing_params.get("num_ctx")
        if old_ctx == new_ctx:
            unchanged.append((tag, new_ctx))
            continue
        payload = {"id": tag, "params": {**existing_params, "num_ctx": new_ctx}}
        changes.append(Change(model_id=tag, old_ctx=old_ctx, new_ctx=new_ctx, payload=payload))

    return UpdatePlan(changes=changes, unchanged=unchanged, unmatched=unmatched)


# --- HTTP client ----------------------------------------------------------------------------------


class OpenWebUIClient:
    """Small blocking client for Open WebUI's model-management endpoints."""

    def __init__(self, base_url: str, api_key: str, timeout_s: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        logger.debug("Open WebUI client targeting %s (timeout %ss)", self._base_url, timeout_s)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenWebUIClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _raise_for_status(self, r: httpx.Response, action: str) -> None:
        try:
            r.raise_for_status()
        except httpx.HTTPStatusError as exc:
            hint = ""
            if r.status_code in (401, 403):
                hint = " (an admin API key is required — check CTX_SWEEP_OPENWEBUI_API_KEY)."
            raise OpenWebUIError(f"Open WebUI {action} failed: HTTP {r.status_code}{hint}") from exc

    def _get(self, path: str) -> httpx.Response:
        logger.debug("GET %s%s", self._base_url, path)
        try:
            r = self._client.get(path)
        except httpx.ConnectError as exc:
            raise OpenWebUIConnectionError(self._base_url) from exc
        return r

    def _post(self, path: str, json: dict) -> httpx.Response:
        logger.debug("POST %s%s", self._base_url, path)
        try:
            r = self._client.post(path, json=json)
        except httpx.ConnectError as exc:
            raise OpenWebUIConnectionError(self._base_url) from exc
        return r

    @staticmethod
    def _as_list(data: Any, action: str) -> list[dict]:
        if isinstance(data, dict) and "models" in data:  # tolerate a wrapped shape
            data = data["models"]
        if not isinstance(data, list):
            raise OpenWebUIError(f"Unexpected response from Open WebUI {action} (expected a list).")
        return data

    def fetch_base_models(self) -> list[dict]:
        """The base-model rows (``base_model_id`` null) — the Admin per-model overrides we update.

        Uses ``GET /base``; on older servers that lack it (404), falls back to ``GET /export``.
        """
        r = self._get(_BASE_PATH)
        if r.status_code == 404:  # older Open WebUI without /base — fall back to /export
            logger.debug("/base not found; falling back to /export")
            r = self._get(_EXPORT_PATH)
            self._raise_for_status(r, "export")
            return self._as_list(r.json(), "export")
        self._raise_for_status(r, "base-model listing")
        return self._as_list(r.json(), "base-model listing")

    def import_models(self, models: list[dict]) -> None:
        """Bulk upsert (additive; matched by id). No-op when ``models`` is empty."""
        if not models:
            return
        r = self._post(_IMPORT_PATH, {"models": models})
        self._raise_for_status(r, "import")
