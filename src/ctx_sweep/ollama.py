"""Thin synchronous Ollama HTTP client covering just what the sweep needs."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class ModelInfo:
    """Static facts about a model, from /api/tags and /api/show."""

    name: str  # full tag, e.g. "qwen2.5:14b-instruct-q4_K_M"
    quant: str | None  # quantization level, e.g. "Q4_K_M"
    params_b: float | None  # parameter count in billions
    arch_max_ctx: int | None  # architecture context_length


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
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def version(self) -> str:
        r = self._client.get("/api/version")
        r.raise_for_status()
        return r.json().get("version", "unknown")

    def list_models(self) -> list[str]:
        r = self._client.get("/api/tags")
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def show(self, name: str) -> ModelInfo:
        r = self._client.post("/api/show", json={"model": name})
        r.raise_for_status()
        data = r.json()
        details = data.get("details", {})
        model_info = data.get("model_info", {})
        return ModelInfo(
            name=name,
            quant=details.get("quantization_level"),
            params_b=_parse_params_b(details.get("parameter_size"), model_info),
            arch_max_ctx=_extract_arch_max_ctx(model_info),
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
        r = self._client.post(
            "/api/generate",
            json={
                "model": name,
                "prompt": prompt,
                "stream": False,
                "keep_alive": keep_alive,
                "options": {"num_ctx": num_ctx, "num_predict": num_predict},
            },
        )
        r.raise_for_status()
        d = r.json()
        return GenerateStats(
            prompt_eval_count=d.get("prompt_eval_count", 0),
            prompt_eval_duration_ns=d.get("prompt_eval_duration", 0),
            eval_count=d.get("eval_count", 0),
            eval_duration_ns=d.get("eval_duration", 0),
        )

    def ps(self) -> list[PsEntry]:
        r = self._client.get("/api/ps")
        r.raise_for_status()
        return [
            PsEntry(name=m["name"], size=m.get("size", 0), size_vram=m.get("size_vram", 0))
            for m in r.json().get("models", [])
        ]

    def ps_for(self, name: str) -> PsEntry | None:
        return next((e for e in self.ps() if e.name == name), None)

    def stop(self, name: str) -> None:
        """Unload a model by asking for it with keep_alive=0."""
        self._client.post(
            "/api/generate",
            json={"model": name, "keep_alive": 0, "prompt": "", "stream": False},
        )
