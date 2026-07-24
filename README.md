# ctx-sweep

Find, for each Ollama model, the **largest context window (`num_ctx`) that still fits entirely in
VRAM** — so you never spill into system RAM (which tanks tokens/s). Built for a 16 GB RTX 4060 Ti,
with a configurable VRAM reserve for a coexisting process (e.g. docling).

## How it works

- Starts its own `ollama serve` with the settings that decide how much context fits:
  `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_NUM_PARALLEL=1`,
  `OLLAMA_MAX_LOADED_MODELS=1`. (These are read at server startup, not per request.)
- For each model, **binary-searches** `num_ctx` between `--min-ctx` and the model's advertised max.
- A context **fits** when Ollama reports the model is 100% on GPU (`/api/ps`: `size_vram == size`)
  **and** `nvidia-smi` shows at least `--reserve-gb` free afterwards.
- At the winning context it runs one real generation to record **input/output tokens per second**.
- Everything lands in a SQLite table; `report` prints it and recommends the largest-param model
  whose max context clears a threshold.

> **Run this on the GPU box** (Linux/Windows with the RTX 4060 Ti), not on a Mac —
> it needs the NVIDIA GPU and a local Ollama.

## Setup

```bash
uv sync
```

## Usage

```bash
# See models and their advertised context length
uv run ctx-sweep list-models

# Full sweep (stop any running `ollama serve` first, or pass --no-manage-server)
uv run ctx-sweep run

# Try one model, more headroom for docling
uv run ctx-sweep run --only qwen2.5:14b-instruct-q4_K_M --reserve-gb 4

# Reuse a server you started yourself with the right env vars
uv run ctx-sweep run --no-manage-server

# Print stored results + recommendation
uv run ctx-sweep report --threshold 8192

# Print results and also dump every row to CSV
uv run ctx-sweep report --csv results.csv
```

### Useful flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--reserve-gb` | 2.0 | VRAM (GiB) that must stay free after load |
| `--kv-cache-type` | q8_0 | `f16`, `q8_0`, or `q4_0` (quantized needs flash attention) |
| `--min-ctx` / `--max-ctx-cap` / `--ctx-step` | 2048 / 131072 / 1024 | search grid |
| `--only` | all | restrict to specific model tags |
| `--no-manage-server` | off | use an already-running Ollama instead of starting one |
| `--host` / `--db` | localhost / results.db | connection and output |
| `-v` / `--verbose` | off | DEBUG logging (logs the target URL and every request) |

Flags go **after** the subcommand (e.g. `ctx-sweep list-models -v --host http://box:11434`).

### Logging

Diagnostics go to **stderr** via the stdlib `logging` module; program data (the results table,
CSV notices) goes to **stdout**, so you can pipe results while still seeing progress. The default
level is INFO; `-v` adds DEBUG (target URL, each API request). Connection and server-management
failures print a clear one-line error and exit code 1, not a traceback.

Server handling per command:
- **`run`** starts its own server with the benchmark env, and refuses if one is already running
  (unless `--no-manage-server`), so it never measures against unknown settings.
- **`list-models`** uses an existing server if one is reachable, otherwise **auto-starts a
  temporary one**, lists, and stops it. Pass `--no-manage-server` to require an existing server.
- **`report`** reads only the local SQLite DB — no server needed.

All flags also work as `CTX_SWEEP_*` environment variables (see `config.py`).

## Notes

- Re-run with `--kv-cache-type f16` (or `q4_0`) to compare KV-cache tradeoffs; results are keyed
  by `(model, kv_cache_type, reserve_gb)` so they don't overwrite each other.
- "Capability" in the recommendation is a parameter-count proxy. The DB leaves room to join your
  own eval scores later.
- Run the sweep with docling **not** running; the reserve models its future footprint.

## Dev

```bash
uv run ruff check .
uv run ruff format .
uv run ty check
uv run pytest
```

The test suite is GPU-free: it drives the sweep against a fake Ollama client, so binary-search
convergence, store/CSV, and the recommendation logic are all covered without a real server.
