"""Runtime configuration for the llama.cpp MoE offload / context-frontier sweep.

Values can be set via environment variables (prefix ``CTX_SWEEP_MOE_``) or overridden by CLI flags.
This is a *separate* settings model from the Ollama ``ctx_sweep.config.Settings`` — the two tools
share nothing but the ``.env`` file and the ``results.db`` path convention.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CONTEXTS = [16384, 32768, 65536, 131072, 262144]


class MoeSettings(BaseSettings):
    """Sweep configuration for ``moe-sweep``.

    The fixed llama.cpp parameters (§4.5 of the spec) are held constant within a single sweep and
    recorded in the output; a sweep with drifting fixed parameters is worthless.
    """

    model_config = SettingsConfigDict(env_prefix="CTX_SWEEP_MOE_", env_file=".env", extra="ignore")

    # --- Models under test (comparison mode accepts several) ---
    models: list[str] = Field(
        default_factory=list,
        description="GGUF model spec(s): a local path or an HF repo:quant string. Repeatable.",
    )

    # --- Context search grid (outer loop) ---
    contexts: list[int] = Field(
        default_factory=lambda: list(DEFAULT_CONTEXTS),
        description="Context sizes to sweep, largest-fitting frontier mapped across them.",
    )

    # --- Offload layout (llama-fit-params computes -ngl/-ot; retry escalates --n-cpu-moe) ---
    use_fit_params: bool = Field(
        default=True,
        description="Ask llama-fit-params for -ngl/-ot per context (vs the -ngl fallback + retry).",
    )
    llama_fit_bin: str = Field(
        default="llama-fit-params", description="Executable that computes -ngl/-ot for a context."
    )
    fit_retry_step: int = Field(
        default=4,
        ge=1,
        description="On OOM/RAM-floor, offload this many more expert layers (--n-cpu-moe), retry.",
    )
    layers: int | None = Field(
        default=None,
        ge=1,
        description="Layer count (retry --n-cpu-moe ceiling). Auto-detected from GGUF if unset.",
    )

    # --- Benchmark request (§4.3) ---
    repeats: int = Field(default=3, ge=1, description="Runs per successful config; report median.")
    prompt_fill: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Fraction of the context the synthetic prompt fills.",
    )
    n_predict: int = Field(default=256, ge=1, description="Tokens generated per benchmark request.")
    prompt_seed: int = Field(
        default=1234, description="Seed for the deterministic synthetic prompt (identical per run)."
    )

    # --- Fixed llama.cpp parameters (§4.5); constant within a sweep, recorded in output ---
    # NOTE: -ngl is NOT fixed — it comes from llama-fit-params per context. This is only the
    # fallback used when fit-params is unavailable or disabled.
    ngl: int = Field(
        default=99, description="Fallback -ngl when llama-fit-params is unavailable/disabled."
    )
    flash_attention: bool = Field(default=True, description="-fa on.")
    threads: int = Field(default=4, ge=1, description="-t: physical cores.")
    parallel: int = Field(
        default=1,
        ge=1,
        description="--parallel: MUST be 1; >1 multiplies KV allocation and invalidates the sweep.",
    )
    cache_type_k: str = Field(default="q8_0", description="--cache-type-k.")
    cache_type_v: str = Field(default="q8_0", description="--cache-type-v.")
    ubatch: int = Field(default=256, ge=1, description="-ub: micro-batch size.")
    spec_type: str | None = Field(
        default=None,
        description="Optional --spec-type (e.g. draft-mtp); enables accept-rate stats.",
    )

    # --- Safety / RAM floor (§4.2, §5.4) ---
    ram_floor_mb: int = Field(
        default=1024,
        ge=0,
        description="Abort a run if host MemAvailable drops below this (pre-empt the OOM killer).",
    )
    vram_release_tol_mb: int = Field(
        default=256,
        ge=0,
        description="A run is done only once VRAM returns to idle baseline within this tolerance.",
    )

    # --- Timeouts / pacing (seconds) ---
    load_timeout_s: float = Field(default=300.0, gt=0, description="Server-healthy deadline.")
    run_timeout_s: float = Field(default=600.0, gt=0, description="Benchmark-completion deadline.")
    cooldown_s: float = Field(
        default=5.0, ge=0, description="Pause between runs to settle VRAM/thermals."
    )

    # --- llama.cpp server ---
    llama_server_bin: str = Field(default="llama-server", description="llama-server executable.")
    llama_host: str = Field(
        default="http://127.0.0.1:8080", description="Base URL the managed llama-server binds to."
    )
    allow_existing_server: bool = Field(
        default=False,
        description="Permit starting even if a llama-server is already listening (§5.4 override).",
    )

    # --- Reporting ---
    tps_floor: float = Field(
        default=30.0,
        ge=0.0,
        description="Balanced-knee threshold: largest context above this gen t/s (§6.2-C).",
    )

    # --- Output ---
    output_dir: Path = Field(default=Path("results"), description="Logs, results.jsonl, REPORT.md.")
    db_path: Path = Field(default=Path("results.db"), description="SQLite DB (new moe_runs table).")

    @field_validator("contexts", mode="before")
    @classmethod
    def _parse_contexts(cls, v: object) -> object:
        """Accept a comma-separated string (from the CLI/env) as well as a list."""
        if isinstance(v, str):
            return [int(part) for part in v.replace(" ", "").split(",") if part]
        return v

    @field_validator("models", mode="before")
    @classmethod
    def _parse_models(cls, v: object) -> object:
        if isinstance(v, str):
            return [part for part in v.split(",") if part]
        return v
