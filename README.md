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

### Configuration

Every setting has a CLI flag and a matching `CTX_SWEEP_*` environment variable; flags win over env
vars. Variables can also live in a **`.env`** file in the project root (auto-loaded, gitignored).
Copy the template and edit:

```bash
cp .env.example .env
```

`.env.example` lists every variable with its default — connection, the search grid, timeouts, the
Open WebUI credentials, and output paths.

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

# Emit a ready-to-use Modelfile for one stored result (num_ctx baked in)
uv run ctx-sweep modelfile qwen2.5:14b-instruct-q4_K_M --reserve-gb 1

# Export a Modelfile for every stored run at once (non-fitting runs are skipped)
uv run ctx-sweep modelfile --all --out-dir modelfiles/
```

### Generating Modelfiles

`modelfile` turns stored results into Ollama `Modelfile`s with the winning `num_ctx` baked in
(`FROM <model>` + `PARAMETER num_ctx <max_fitting_ctx>`). Each emitted file carries a header noting
the `OLLAMA_KV_CACHE_TYPE` / `OLLAMA_FLASH_ATTENTION` it was measured under — that `num_ctx` only
fits when the server runs with those same settings, so don't drop them when serving.

Results are keyed by `(model, kv_cache_type, reserve_gb)`, so pick the exact row you mean:

- **One model:** `ctx-sweep modelfile <model> [--reserve-gb X] [--kv-cache-type Y] [-o file]`.
  Prints to stdout (or `-o`). If more than one stored row matches, it lists them so you can narrow.
- **All at once:** `ctx-sweep modelfile --all --out-dir DIR [--reserve-gb X] [--kv-cache-type Y]`.
  Writes one file per run (named for the model/kv/reserve). Runs that never fit
  (`max_fitting_ctx == 0`) are **skipped with a note — not an error, and no file is written.**

Then create the model: `ollama create my-qwen -f <the-file>`.

### Pushing into Open WebUI

If you serve Ollama behind **Open WebUI**, `push-webui` writes each swept context size straight into
Open WebUI's per-model setting (`params.num_ctx`, the Admin → Settings → Models "Advanced Params →
num_ctx"), so the frontend uses the VRAM-safe context without hand-editing every model.

**Credentials.** `push-webui` needs your Open WebUI URL and an **admin** API key. Set them via
environment variables (or put them in `.env`), or pass the equivalent flags:

| Setting | Env var | Flag | Default |
|---|---|---|---|
| Instance URL | `CTX_SWEEP_OPENWEBUI_URL` | `--webui-url` | — (required) |
| Admin API key | `CTX_SWEEP_OPENWEBUI_API_KEY` | `--webui-api-key` | — (required) |
| HTTP timeout (s) | `CTX_SWEEP_OPENWEBUI_TIMEOUT_S` | — | 30 |

Generate the API key in Open WebUI under **Settings → Account**; it must belong to an admin user.
Prefer the env var / `.env` over the flag so the secret doesn't land in your shell history — it's
held as a `SecretStr` and never logged.

```bash
# Put these in .env, or export them:
export CTX_SWEEP_OPENWEBUI_URL=http://localhost:3000
export CTX_SWEEP_OPENWEBUI_API_KEY=<admin API key>

# Preview the diff — writes nothing
uv run ctx-sweep push-webui --reserve-gb 1

# Actually write it
uv run ctx-sweep push-webui --reserve-gb 1 --apply
```

- **Which results:** pick a slice with `--reserve-gb` (and `--kv-cache-type` if you swept several);
  the push needs exactly one result row per model. `--only <tags…>` restricts which models.
- **Preview by default:** a normal run prints `model: old => new`, plus which models are already
  correct and which were skipped. `--apply` performs the change (a bulk, additive upsert).
- **Update-existing-only:** it updates models that already exist in Open WebUI (the Admin per-model
  overrides, matched by `id == <ollama tag>`). A base model you've never opened in Admin isn't
  stored yet, so it's reported as skipped — create it once in Admin to have it managed.
- **Only `num_ctx` is touched:** the push sends a minimal `{id, params}` that Open WebUI merges over
  the stored model, so your model's name, description, access and everything else are left exactly
  as they were — and it's safe across Open WebUI versions.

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
- **`report`** and **`modelfile`** read only the local SQLite DB — no server needed.
- **`push-webui`** reads the local DB and talks to **Open WebUI** (not Ollama); no `ollama serve`
  needed.

All flags also work as `CTX_SWEEP_*` environment variables, in the shell or a `.env` file — see
[Configuration](#configuration) and `.env.example` for the full list and defaults.

## Notes

- Re-run with `--kv-cache-type f16` (or `q4_0`) to compare KV-cache tradeoffs; results are keyed
  by `(model, kv_cache_type, reserve_gb)` so they don't overwrite each other.
- "Capability" in the recommendation is a parameter-count proxy. The DB leaves room to join your
  own eval scores later.
- Run the sweep with docling **not** running; the reserve models its future footprint.
- The results record **spillover** at the overflow boundary: `spillover_ctx` (the first grid step
  above the fitting limit) and `spillover_mb` (how much would spill into system RAM there — shown as
  `SPILL@+1` in `report`). It's empty when the model fits at its architecture max. The winning
  context itself has zero spill by construction, so this quantifies the cost of pushing one step
  further. Opening an older `results.db` migrates it in place (new columns backfilled as empty).

## Dev

```bash
uv run ruff check .
uv run ruff format .
uv run ty check
uv run pytest
```

The test suite is GPU-free: it drives the sweep against a fake Ollama client, so binary-search
convergence, store/CSV, and the recommendation logic are all covered without a real server.
