# ctx-sweep / moe-sweep

Two sibling CLIs for sizing local LLM context on a 16 GB RTX 4060 Ti, sharing one `results.db`:

- **`ctx-sweep`** (Ollama) — the largest context that fits **entirely in VRAM**, per model.
- **`moe-sweep`** (llama.cpp) — for **Mixture-of-Experts** models, the context × expert-offload
  **frontier**: for each context it asks **`llama-fit-params`** for the right `-ngl`/`-ot`, verifies
  the fit with a real benchmark, and records throughput and VRAM/RAM. Full offload to GPU is the
  *wrong* goal for MoE — see [`moe-sweep`](#moe-sweep-moe-offload--context-frontier-llamacpp) below.

## ctx-sweep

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

## `moe-sweep`: MoE offload / context frontier (llama.cpp)

For a **Mixture-of-Experts** model (e.g. `gemma-4-26B-A4B`: ~26B total / ~4B active, 128 experts),
"largest context that fits 100% in VRAM" is the **wrong** question — and answering it produces
actively harmful advice. The optimal operating point is *deliberate, targeted* offload of expert
FFN tensors to system RAM while attention, norms, router and KV cache stay on the GPU. Layer-level
offload drags latency-critical tensors along with the experts; the right control is **tensor-level**
(`-ngl` + `-ot` regexes).

So `moe-sweep` maps a **context frontier**: for each context size it asks **`llama-fit-params`** for
the right `-ngl`/`-ot` layout, then runs a real benchmark that *verifies the fit* (no CUDA OOM, host
RAM above the floor) and measures throughput. `-ngl` is therefore **not** a fixed knob — it's
computed per context. If the recommendation over-commits, the sweep **escalates**: it offloads more
expert layers (`--n-cpu-moe`) on top and retries until it fits. You pick a deliberate point on the
speed-vs-context curve; the tool measures and reports, it doesn't decide.

> **Requires the GPU box:** a CUDA `llama.cpp` build with `llama-server` **and `llama-fit-params`**
> on `PATH` (the tool preflights both; pass `--no-fit-params` to fall back to a plain `-ngl` +
> `--n-cpu-moe` escalation), the RTX 4060 Ti, and Linux (`/proc/meminfo` drives the RAM floor).
> Ollama is out of scope — it exposes no tensor-level offload control.

```bash
# Frontier over the default contexts (16384 … 262144); -ngl/-ot from llama-fit-params
uv run moe-sweep --model unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL

# A local GGUF, custom contexts
uv run moe-sweep --model /models/gemma.gguf --contexts 16384,32768,65536

# Compare an MoE against a dense model on identical hardware + prompts
uv run moe-sweep --model gemma-4-26B-A4B.gguf --model gemma-4-12b.gguf

# Print the plan and start nothing
uv run moe-sweep --model /models/gemma.gguf --dry-run

# Resume an interrupted sweep (skips configs already in the DB); --force re-runs them
uv run moe-sweep --model /models/gemma.gguf --resume

# Regenerate REPORT.md from stored results, no sweep
uv run moe-sweep --report-only
```

**How a run is judged (all must hold):** `llama-server` reaches healthy within the load timeout, a
benchmark request completes end-to-end, no CUDA OOM appears in the logs, and host available RAM
never drops below `--ram-floor-mb`. The benchmark prompt is **deterministic** and sized to ~80% of
the context (a short prompt allocates the KV cache but never stresses it), generation is fixed-length
at `temperature 0`, and each config is run `--repeats` times (median reported, warm-up discarded).

**Output** (under `--output-dir`, default `./results`):

- **`moe_runs`** table in `results.db` — one row per probed configuration (success *or* failure),
  the source of truth for `--resume` and the report. **The Ollama `runs` table is never touched.**
- **`results.jsonl`** — one object per run, appended incrementally (survives interruption).
- **`REPORT.md`** — the frontier table, a reproducibility environment block (GPU/driver/CUDA/llama.cpp
  version, model, all fixed params, idle VRAM baseline), three copy-pasteable `llama-server`
  commands (**Max context**, **Balanced** knee, **Max speed**) using inference sampling
  (`temp 1.0 / top_p 0.95 / top_k 64`), and a warnings section.
- Per-run `llama-server` logs under `results/logs/`, retained for inspection.

### Useful `moe-sweep` flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--model` | — (required, repeatable) | GGUF spec: local path or HF `repo:quant`. Repeat to compare |
| `--contexts` | 16384,32768,65536,131072,262144 | context sizes to sweep |
| `--no-fit-params` | off | skip `llama-fit-params`; use the fallback `-ngl` + `--n-cpu-moe` escalation |
| `--llama-fit-bin` | llama-fit-params | the executable that computes `-ngl`/`-ot` |
| `--fit-retry-step` | 4 | on OOM/RAM-floor, offload this many more expert layers and retry |
| `--layers` | auto (from GGUF) | escalation `--n-cpu-moe` ceiling; needed if metadata can't be read |
| `--repeats` / `--prompt-fill` / `--n-predict` | 3 / 0.8 / 256 | benchmark shape |
| `--ram-floor-mb` | 1024 | abort a run before the host OOM-killer fires |
| `--threads` / `--ubatch` / `--cache-type` | 4 / 256 / q8_0 | fixed llama.cpp params (held constant, recorded) |
| `--spec-type` | off | optional speculative decoding (records acceptance rate) |
| `--tps-floor` | 30 | Balanced-knee threshold in the report |
| `--resume` / `--force` | off | skip / re-run configs already stored |
| `--dry-run` / `--report-only` | off | print the plan / regenerate REPORT.md only |
| `--host` / `--db` / `--output-dir` | :8080 / results.db / ./results | server URL and outputs |

`-ngl` and `-ot` come from `llama-fit-params` **per context** and are recorded per row. The other
fixed llama.cpp parameters (`-fa on -t 4 --parallel 1 --cache-type-k/v q8_0 -ub 256`) are **held
constant within a sweep and recorded** — a sweep with drifting fixed params is worthless.
`--parallel 1` is not optional: any higher value multiplies KV allocation and silently invalidates
the context axis. All flags also work as `CTX_SWEEP_MOE_*` env vars / `.env` entries.

**Ctrl-C safety:** a SIGINT/SIGTERM handler kills the child `llama-server` before exit, and each run
waits for VRAM to return to the idle baseline before the next — no orphan holding 14 GB of VRAM.

## Dev

```bash
uv run ruff check .
uv run ruff format .
uv run ty check
uv run pytest
```

The test suite is GPU-free: `ctx-sweep` drives a fake Ollama client, and `moe-sweep` fakes the
`llama-server` process, HTTP client and resource monitor (`tests/moe/fakes.py`). Binary-search
convergence (both tools), the success criteria, the store/JSONL/resume path, and report rendering
are all covered without a GPU or a `llama.cpp` build.
