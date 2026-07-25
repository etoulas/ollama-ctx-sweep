# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Two sibling CLIs sharing one `results.db` (distinct tables), for sizing local LLM context on a
16 GB RTX 4060 Ti:

- **`ctx-sweep`** (Ollama, `src/ctx_sweep/`): per model, the largest `num_ctx` that fits **entirely
  in VRAM**, keeping a configurable reserve free. Results → SQLite `runs` table; a report ranks
  models.
- **`moe-sweep`** (llama.cpp, `src/ctx_sweep/moe/`): for **Mixture-of-Experts** GGUF models, the
  context × expert-offload **frontier** — per context, the *minimum* `--n-cpu-moe` that still runs
  stably. Results → new SQLite `moe_runs` table (never touches `runs`) + `results.jsonl` + `REPORT.md`.

**Read `ARCHITECTURE.md` before non-trivial work** — data structures, both SQLite schemas, the
binary-search algorithms, and the load-bearing domain facts. `ctx-sweep` is §1–12b; `moe-sweep` is
§13. Spec for the MoE tool: `SPEC-llamacpp-moe-sweep.md`. This file is just the fast start.

## Commands (uv-managed)

```bash
uv sync                                   # install deps (incl. dev group)
uv run pytest                             # full suite (~34 tests, GPU-free, <1s)
uv run pytest tests/test_sweep.py         # one file
uv run pytest -k binary_search            # one test by name substring
uv run ruff check .                       # lint (line length 100)
uv run ruff format .
uv run ty check                           # type check

# Run the tool (list-models/report work anywhere; `run` needs the GPU box)
uv run ctx-sweep list-models
uv run ctx-sweep run --only <model> --reserve-gb 4
uv run ctx-sweep report --csv results.csv --threshold 8192
uv run ctx-sweep modelfile <model> --reserve-gb 1   # emit Modelfile for that stored row
uv run ctx-sweep push-webui --reserve-gb 1 [--apply] # write num_ctx into Open WebUI (needs env creds)

# moe-sweep (GPU box: needs a CUDA llama.cpp with llama-server on PATH; --dry-run/--report-only work anywhere)
uv run moe-sweep --model <path-or-hf:quant> [--contexts 16384,32768] [--fine]
uv run moe-sweep --model <spec> --dry-run           # print the plan, start nothing
uv run moe-sweep --report-only                      # regenerate REPORT.md from moe_runs
uv run pytest tests/moe                              # the moe-sweep GPU-free suite
```

`ctx-sweep` flags go **after** the subcommand (argparse parent-parser quirk):
`ctx-sweep list-models -v --host …`. `moe-sweep` is a flat CLI — flags in any order.

## Dev-vs-run environment split (important)

Development happens on a **Mac with no NVIDIA GPU and no systemd**; the actual sweep runs on a
separate **Linux GPU box**. So:

- The whole test suite is GPU-free — `ctx-sweep` drives a `FakeClient` (`tests/conftest.py`), and
  `moe-sweep` fakes the `llama-server` process, HTTP client and monitor (`tests/moe/fakes.py`),
  never a real server. Keep it that way; new sweep logic should be testable without a GPU.
- Anything touching `nvidia-smi` (`nvidia.py`), `ollama serve` (`server.py`), `llama-server`
  (`moe/llama_server.py`) or `/proc/meminfo` (`moe/monitor.py`) can only be smoke-tested by
  simulating; real validation is on the box. `query_gpu()` returns `None` when nvidia-smi is absent.

## Non-obvious architecture facts

- **Spillover is detected via Ollama, not nvidia-smi.** `/api/ps` gives `size` vs `size_vram`;
  `size_vram >= size` means 100% GPU. nvidia-smi only gates the "reserve free" check and is optional.
- **`sweep_model` (sweep.py) is the core**: binary-search `num_ctx` on a grid (`ctx_step`) between
  `min_ctx` and the model's advertised max; a probe = load at N with a 1-token gen, read `/api/ps`,
  then unload. Throughput is measured once at the winning ctx with a 128-token gen.
- **Three settings are read at `ollama serve` startup, not per request**
  (`OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`, `OLLAMA_NUM_PARALLEL`), so `run` owns the
  server process (`managed_server`); `list-models` uses `auto_server` (reuse or temp-spawn). Never
  kill a server we didn't start.
- **Results are keyed by `(model, kv_cache_type, reserve_gb)`** in SQLite. `max_fitting_ctx` is only
  meaningful for the kv-type it was measured under — don't change `kv_cache_type`/`flash_attention`
  defaults casually, and don't collapse the key.
- **`num_parallel=1` / `max_loaded_models=1` are benchmark-isolation values, not serving advice.**
  Keep the sweep isolated; serving trade-offs (e.g. co-loading an embedder) belong in docs, not here.
- **Embedding models are skipped** in `run` via `ModelInfo.supports_completion` (from `/api/show`
  capabilities) — they 400 on `/api/generate`.
- **`push-webui` writes only `params.num_ctx`** into Open WebUI (`openwebui.py`). It **reads
  `GET /api/v1/models/base`** (base-model overrides: `id == ollama tag`, `base_model_id == null`) —
  **not `/export`**, which filters to derived models (`base_model_id != None`) and so hides every
  Ollama override (the "all models not in Open WebUI" bug). It **updates existing models only** and
  writes a **minimal `{id, params}`** that `/import` merges over the stored row server-side (leaves
  name/meta/access/base_model_id intact, and sidesteps the `access_control`-vs-`access_grants`
  version split). **Preview-by-default** (`--apply` writes). Admin API key via
  `CTX_SWEEP_OPENWEBUI_API_KEY` (`SecretStr`, never logged). Talks to Open WebUI, not Ollama.
- **Spillover is recorded at the overflow boundary, not the winner.** The winning ctx fits 100% in
  VRAM (spill = 0 by construction), so `spillover_ctx`/`spillover_mb` capture the *first ctx above*
  the limit (`max_fitting_ctx + ctx_step`, from `size − size_vram` there); NULL if the model fit at
  its arch max. New DB columns land on old DBs via `Store._migrate` (`_ADDED_COLUMNS`).
- **Output discipline:** logging → stderr, program data (tables, CSV notice) → stdout, so results
  pipe cleanly. Ollama durations are **nanoseconds** (divide by 1e9).

## Non-obvious facts — `moe-sweep` (`src/ctx_sweep/moe/`)

- **It maps a 2-D frontier, and the monotonicity is inverted vs `ctx-sweep`.** Outer loop over
  contexts; inner **binary search for the *minimum* `--n-cpu-moe` that runs** (more experts on CPU ⇒
  more likely to fit — the opposite of "more context is less likely to fit"). Each context's search
  is seeded from the previous context's winner. `_search_min_offload`/`sweep_model` in `moe/sweep.py`.
- **"Success" requires a real benchmark, not just a load.** CUDA OOMs on the first forward pass, so a
  probe loads *and* runs an ~80%-context deterministic prompt *and* generates. Success = healthy in
  time **and** completed **and** no CUDA-OOM in the log **and** host `MemAvailable` never below
  `--ram-floor-mb` (a `/proc/meminfo` monitor thread pre-empts the OOM killer). See `moe/probe.py`.
- **Timings are parsed from `llama-server`'s `/completion` `timings` JSON**, not scraped from stderr.
- **New `moe_runs` table, keyed `(model, context, n_cpu_moe, fine, cache_type_k, cache_type_v)`** —
  one row per probed config (success *or* failure), driving `--resume`. It **coexists with `runs`**
  (`CREATE TABLE IF NOT EXISTS`) and never touches it. Additive `_migrate`, same idiom as `store.py`.
- **Fixed llama.cpp params are held constant within a sweep and recorded per row** (`-ngl 99 -fa on
  -t 4 --parallel 1 --cache-type-k/v q8_0 -ub 256`); the report reconstructs command lines from them.
  `--parallel 1` is mandatory — >1 multiplies KV allocation and invalidates the context axis.
- **Dense models collapse the offload axis** (GGUF `expert_count` 0 ⇒ only `--n-cpu-moe 0` probed).
  `moe/gguf.py` reads `block_count`/`expert_count`; falls back to `--layers`.
- **Ctrl-C safety:** `moe/llama_server.py` keeps a signal-safe registry of live `Popen`s; SIGINT/
  SIGTERM kill the child before exit, and each run waits for VRAM to return to the idle baseline
  before the next. It also refuses to start if another `llama-server` is already listening.
- **`--fine`** refines a coarse winner with `-ot` regexes on the boundary layer's expert tensor
  groups (`ffn_up/gate/down_exps`), ~0.15 GB steps vs ~0.47 GB per `--n-cpu-moe` layer.

## Preferences in effect

Python tooling is **uv / ruff / ty / pytest**; models via **pydantic + pydantic-settings**. Use
`uv` for everything (no bare `pip`/`venv`).
