"""Runtime configuration for the context-size sweep.

Values can be set via environment variables (prefix ``CTX_SWEEP_``) or overridden by CLI flags.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Sweep configuration.

    The KV-cache and flash-attention settings are applied to the managed ``ollama serve``
    process (they are read at server startup, not per request).
    """

    model_config = SettingsConfigDict(env_prefix="CTX_SWEEP_", env_file=".env", extra="ignore")

    # --- Ollama connection / server management ---
    ollama_host: str = Field(
        default="http://127.0.0.1:11434",
        description="Base URL of the Ollama server the sweep talks to.",
    )
    manage_server: bool = Field(
        default=True,
        description="If true, (re)start `ollama serve` with the required env vars for the sweep.",
    )

    # --- Server-level knobs (only used when manage_server=True) ---
    flash_attention: bool = Field(default=True, description="OLLAMA_FLASH_ATTENTION.")
    kv_cache_type: str = Field(
        default="q8_0",
        description="OLLAMA_KV_CACHE_TYPE (f16, q8_0, q4_0). Quantized needs flash_attention.",
    )
    num_parallel: int = Field(
        default=1,
        ge=1,
        description="OLLAMA_NUM_PARALLEL. Pin to 1 so KV cache isn't multiplied.",
    )
    max_loaded_models: int = Field(default=1, ge=1, description="OLLAMA_MAX_LOADED_MODELS.")

    # --- VRAM budget ---
    reserve_gb: float = Field(
        default=2.0,
        ge=0.0,
        description="VRAM (GiB) that must stay free after a model loads (e.g. for docling).",
    )

    # --- Context search grid ---
    min_ctx: int = Field(default=2048, ge=256, description="Smallest context to try.")
    max_ctx_cap: int = Field(
        default=131072,
        ge=256,
        description="Never probe above this, even if the model advertises more.",
    )
    ctx_step: int = Field(
        default=1024,
        ge=256,
        description="Grid granularity; probed contexts are multiples of this.",
    )

    # --- Throughput measurement ---
    bench_num_predict: int = Field(
        default=128, ge=1, description="Tokens to generate for the tok/s measurement."
    )
    bench_prompt: str = Field(
        default=(
            "Summarize the theory of general relativity in a few sentences, then list three "
            "practical technologies that rely on it and explain why each one needs it."
        ),
        description="Fixed prompt used for the throughput measurement.",
    )

    # --- Timeouts (seconds) ---
    load_timeout_s: float = Field(default=300.0, gt=0)
    server_start_timeout_s: float = Field(default=60.0, gt=0)

    # --- Open WebUI (push-webui command) ---
    openwebui_url: str | None = Field(
        default=None,
        description="Base URL of the Open WebUI instance, e.g. http://localhost:3000.",
    )
    openwebui_api_key: SecretStr | None = Field(
        default=None,
        description="Open WebUI **admin** API key (Settings → Account). Never logged.",
    )
    openwebui_timeout_s: float = Field(default=30.0, gt=0)

    # --- Output ---
    db_path: Path = Field(default=Path("results.db"), description="SQLite output database.")
    recommend_threshold_ctx: int = Field(
        default=8192,
        ge=0,
        description="Report recommends the largest model whose max-fitting ctx >= this.",
    )
