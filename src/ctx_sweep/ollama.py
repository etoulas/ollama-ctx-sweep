"""Thin synchronous Ollama HTTP client covering just what the sweep needs."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


class OllamaConnectionError(RuntimeError):
    """Raised when the Ollama server can't be reached, with an actionable message."""

    def __init__(self, base_url: str) -> None:
        super().__init__(
            f"Could not connect to Ollama at {base_url}. Is `ollama serve` running there? "
            f"Start it (e.g. `ollama serve`), or point --host at the right address."
        )
        self.base_url = base_url


@dataclass(frozen=True)
class ModelInfo:
    """Static facts about a model, from /api/tags and /api/show."""

    name: str  # full tag, e.g. "qwen2.5:14b-instruct-q4_K_M"
    quant: str | None  # quantization level, e.g. "Q4_K_M"
    params_b: float | None  # parameter count in billions
    arch_max_ctx: int | None  # architecture context_length
    capabilities: tuple[str, ...] = ()  # e.g. ("completion",), ("embedding",), ("completion", ...)

    @property
    def supports_completion(self) -> bool:
        """Whether the model can serve /api/generate.

        Embedding-only models 400 on generate, so they must be skipped. If Ollama reports no
        capabilities (older versions), assume it's a generative model.
        """
        return not self.capabilities or "completion" in self.capabilities


@dataclass(frozen=True)
class PsEntry:
    """A loaded-model row from /api/ps."""

    name: str
    size: int  # total bytes the model needs
    size_vram: int  # bytes actually resident in VRAM

    @property
    def fully_on_gpu(self) -> bool:
        # 100% GPU iff nothing spilled to system RAM.
        return self.size > 0 and self.size_vram >= self.size


@dataclass(frozen=True)
class GenerateStats:
    """Timing counters returned by /api/generate (durations in nanoseconds)."""

    prompt_eval_count: int
    prompt_eval_duration_ns: int
    eval_count: int
    eval_duration_ns: int

    @property
    def input_tokens_per_s(self) -> float | None:
        if self.prompt_eval_count and self.prompt_eval_duration_ns:
            return self.prompt_eval_count / (self.prompt_eval_duration_ns / 1e9)
        return None

    @property
    def output_tokens_per_s(self) -> float | None:
        if self.eval_count and self.eval_duration_ns:
            return self.eval_count / (self.eval_duration_ns / 1e9)
        return None


def _parse_params_b(param_size: str | None, model_info: dict) -> float | None:
    """Best-effort parameter count in billions.

    Prefers the exact ``general.parameter_count`` from model_info; falls back to parsing
    the human string like "14.8B" from details.parameter_size.
    """
    exact = model_info.get("general.parameter_count")
    if isinstance(exact, (int, float)) and exact > 0:
        return round(exact / 1e9, 2)
    if param_size:
        m = re.match(r"\s*([\d.]+)\s*([BM])", param_size, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            return round(val / 1000, 3) if m.group(2).upper() == "M" else round(val, 2)
    return None


def _extract_arch_max_ctx(model_info: dict) -> int | None:
    """Pull "<arch>.context_length" from the model_info blob."""
    for key, value in model_info.items():
        if key.endswith(".context_length") and isinstance(value, int):
            return value
    return None


class OllamaClient:
    """Small blocking client. One instance per sweep run."""

    def __init__(self, base_url: str, timeout_s: float = 300.0) -> None:
        self._base_url = base_url
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)
        logger.debug("Ollama client targeting %s (timeout %ss)", base_url, timeout_s)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _get(self, path: str) -> httpx.Response:
        logger.debug("GET %s%s", self._base_url, path)
        try:
            r = self._client.get(path)
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(self._base_url) from exc
        r.raise_for_status()
        return r

    def _post(self, path: str, json: dict) -> httpx.Response:
        logger.debug("POST %s%s %s", self._base_url, path, json.get("model", ""))
        try:
            r = self._client.post(path, json=json)
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(self._base_url) from exc
        r.raise_for_status()
        return r

    def version(self) -> str:
        return self._get("/api/version").json().get("version", "unknown")

    def list_models(self) -> list[str]:
        r = self._get("/api/tags")
        return [m["name"] for m in r.json().get("models", [])]

    def show(self, name: str) -> ModelInfo:
        data = self._post("/api/show", {"model": name}).json()
        details = data.get("details", {})
        model_info = data.get("model_info", {})
        return ModelInfo(
            name=name,
            quant=details.get("quantization_level"),
            params_b=_parse_params_b(details.get("parameter_size"), model_info),
            arch_max_ctx=_extract_arch_max_ctx(model_info),
            capabilities=tuple(data.get("capabilities", [])),
        )

    def generate(
        self,
        name: str,
        prompt: str,
        num_ctx: int,
        num_predict: int,
        keep_alive: str | int = "5m",
    ) -> GenerateStats:
        """Run a single generation, forcing the model to load at ``num_ctx``."""
        logger.debug("generate %s num_ctx=%d num_predict=%d", name, num_ctx, num_predict)
        r = self._post(
            "/api/generate",
            {
                "model": name,
                "prompt": prompt,
                "stream": False,
                "keep_alive": keep_alive,
                "options": {"num_ctx": num_ctx, "num_predict": num_predict},
            },
        )
        d = r.json()
        return GenerateStats(
            prompt_eval_count=d.get("prompt_eval_count", 0),
            prompt_eval_duration_ns=d.get("prompt_eval_duration", 0),
            eval_count=d.get("eval_count", 0),
            eval_duration_ns=d.get("eval_duration", 0),
        )

    def ps(self) -> list[PsEntry]:
        r = self._get("/api/ps")
        return [
            PsEntry(name=m["name"], size=m.get("size", 0), size_vram=m.get("size_vram", 0))
            for m in r.json().get("models", [])
        ]

    def ps_for(self, name: str) -> PsEntry | None:
        return next((e for e in self.ps() if e.name == name), None)

    def stop(self, name: str) -> None:
        """Unload a model by asking for it with keep_alive=0."""
        logger.debug("stop (unload) %s", name)
        self._post(
            "/api/generate",
            {"model": name, "keep_alive": 0, "prompt": "", "stream": False},
        )
