"""Push swept context sizes into Open WebUI's per-model settings.

Open WebUI keeps its own per-model context size at ``params.num_ctx`` (the Admin → Settings →
Models "Advanced Params → num_ctx"). It exposes the model table over a small REST API. We write each
result by a **round-trip**: export the live model objects, change *only* ``params.num_ctx`` on the
ones that match a swept model, and bulk-import them back.

Why only that one field: Open WebUI's access-control representation changed across versions
(``access_control`` dict on tagged releases vs. an ``access_grants`` list on ``main``). By echoing
every other field of each object back verbatim, we never have to construct it — the push is
agnostic to the instance's version.

**Update-existing-only:** a base model never edited in Admin isn't a stored row, so it won't appear
in ``export`` and is reported as skipped (create it once in Admin to have it updated).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

_MODELS_BASE = "/api/v1/models"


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
    """One model whose ``num_ctx`` will change; ``payload`` is the full object to import back."""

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
        """The model objects to send to /import — only the ones that actually change."""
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
    model objects from ``export``. A swept model matches the Open WebUI model whose ``id`` equals
    the Ollama tag (how Admin per-model overrides are keyed). Only ``params.num_ctx`` is touched.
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
        old_ctx = (model.get("params") or {}).get("num_ctx")
        if old_ctx == new_ctx:
            unchanged.append((tag, new_ctx))
            continue
        payload = copy.deepcopy(model)
        params = payload.get("params")
        if not isinstance(params, dict):
            params = {}
        params["num_ctx"] = new_ctx
        payload["params"] = params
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

    def export_models(self) -> list[dict]:
        """All custom models (admin key returns every model)."""
        r = self._get(f"{_MODELS_BASE}/export")
        self._raise_for_status(r, "export")
        data = r.json()
        if isinstance(data, dict) and "models" in data:  # tolerate a wrapped shape
            data = data["models"]
        if not isinstance(data, list):
            raise OpenWebUIError("Unexpected response from Open WebUI export (expected a list).")
        return data

    def import_models(self, models: list[dict]) -> None:
        """Bulk upsert (additive; matched by id). No-op when ``models`` is empty."""
        if not models:
            return
        r = self._post(f"{_MODELS_BASE}/import", {"models": models})
        self._raise_for_status(r, "import")
