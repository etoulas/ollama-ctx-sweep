# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`ctx-sweep`: a CLI that finds, per Ollama model, the largest context window (`num_ctx`) that still
fits **entirely in VRAM** on a 16 GB RTX 4060 Ti, keeping a configurable reserve free. Results go
to SQLite; a report ranks models and recommends one.

**Read `ARCHITECTURE.md` before non-trivial work** — it has the data structures, SQLite schema,
the binary-search algorithm, and the load-bearing domain facts. This file is just the fast start.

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
```

CLI flags go **after** the subcommand (argparse parent-parser quirk): `ctx-sweep list-models -v --host …`.

## Dev-vs-run environment split (important)

Development happens on a **Mac with no NVIDIA GPU and no systemd**; the actual sweep runs on a
separate **Linux GPU box**. So:

- The whole test suite is GPU-free — it drives a `FakeClient` (`tests/conftest.py`), never a real
  server. Keep it that way; new sweep logic should be testable without a GPU.
- Anything touching `nvidia-smi` (`nvidia.py`) or spawning `ollama serve` (`server.py`) can only be
  smoke-tested locally by simulating; real validation is on the box. `query_gpu()` returns `None`
  when nvidia-smi is absent, and the sweep degrades to Ollama's GPU/CPU split alone.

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

## Preferences in effect

Python tooling is **uv / ruff / ty / pytest**; models via **pydantic + pydantic-settings**. Use
`uv` for everything (no bare `pip`/`venv`).
