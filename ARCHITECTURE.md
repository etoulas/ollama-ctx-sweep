# ctx-sweep — Architecture & Handoff

> A guide for a future coding agent picking up this project. Read this first, then the
> module it points you at. `README.md` covers end-user usage; this covers *how and why*.

> **Two tools live here.** Sections 1–12b describe **`ctx-sweep`** (Ollama, "largest context fully
> in VRAM"). **`moe-sweep`** (llama.cpp, the MoE offload/context *frontier*) is a separate sibling
> under `src/ctx_sweep/moe/` — see **§13**. They share only the `.env` convention and the
> `results.db` *file* (distinct tables: `runs` vs `moe_runs`).

## 1. Goal

Given many Ollama models on a machine with a **16 GB RTX 4060 Ti**, find — per model — the
**largest context window (`num_ctx`) that still fits entirely in VRAM**. Spilling KV cache into
system RAM tanks tokens/s, so "fits" means *100 % on GPU*. A configurable amount of VRAM is kept
free as headroom for a coexisting process (e.g. docling, or an embedding model). The end product
is a SQLite table of `(model → max fitting context, throughput)` plus a recommendation of the
most capable model (parameter-count proxy) whose max context clears a threshold.

**Runtime split that shaped every decision:** development happens on a MacBook (no NVIDIA GPU),
but the sweep *runs on the GPU box* (Linux, systemd Ollama). The GPU-free logic is unit-tested on
the Mac; the real sweep runs on the box.

## 2. Key domain facts (why the approach is what it is)

These are load-bearing. Don't "simplify" them away without re-checking:

- **Spillover signal comes from Ollama, not nvidia-smi.** `/api/ps` returns `size` (bytes the
  model needs) and `size_vram` (bytes actually resident). `size_vram >= size` ⟺ 100 % GPU. This
  is exact and immune to other GPU processes. `nvidia-smi` is used *only* to confirm free VRAM ≥
  reserve, and is optional (falls back gracefully if absent).
- **KV cache is linear in `num_ctx`**, so the largest fitting context is found by **binary
  search** over a grid, not linear decrement from the advertised max (which can be 128k+).
- **Three settings are read at `ollama serve` startup, not per request:**
  `OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`, `OLLAMA_NUM_PARALLEL`. To guarantee them, the
  tool **owns the server process** during a run.
- **`OLLAMA_NUM_PARALLEL` multiplies KV cache** (each parallel slot gets its own). Pinned to 1 so
  measurements are reproducible and represent max achievable context.
- **`OLLAMA_KV_CACHE_TYPE=q8_0` roughly halves KV memory** vs the f16 default (needs flash
  attention). The default sweep measures with q8_0; changing it invalidates stored numbers, so
  results are keyed by kv-type.
- **Ollama allocates KV cache at load time from `num_ctx`**, so a load + 1-token generation is
  enough to measure footprint — no need to actually fill the context.
- **Embedding-only models 400 on `/api/generate`** and must be skipped (see capabilities below).

## 3. High-level flow

```
ctx-sweep run
  └─ managed_server(settings)            # start `ollama serve` with benchmark env, wait ready
       └─ for each model:
            client.show(name)            # /api/show → ModelInfo (incl. capabilities)
            skip if not supports_completion
            sweep_model(...)             # binary search + throughput  → RunResult
            store.upsert(result)         # SQLite
  └─ (server torn down)
  print report table + recommendation

ctx-sweep list-models                    # auto_server: reuse existing server or start a temp one
ctx-sweep report [--csv f] [--threshold] # reads SQLite only, no server
```

## 4. Module map

| File | Responsibility |
|---|---|
| `config.py` | `Settings` (pydantic-settings). All tunables; env prefix `CTX_SWEEP_`. |
| `ollama.py` | Blocking HTTP client + the data structures returned by the API. Connection errors → `OllamaConnectionError`. |
| `nvidia.py` | `query_gpu()` → `GpuMemory` via `nvidia-smi`; returns `None` if unavailable. |
| `server.py` | `managed_server` (strict, for `run`), `auto_server` (lenient, for `list-models`), sharing `_spawn_server`. |
| `sweep.py` | `sweep_model` = per-model binary search + throughput. Core algorithm. |
| `store.py` | `RunResult` dataclass, `Store` (SQLite upsert/read), `export_csv`. |
| `report.py` | `render` (table) + `recommend` (rank by params). |
| `modelfile.py` | `select_result` / `filter_results` / `partition_fitting` (pick rows) + `build_modelfile` / `modelfile_filename` (render/name). |
| `openwebui.py` | `OpenWebUIClient` (export/import) + `plan_updates`/`UpdatePlan` (pure diff of results vs. live models). |
| `__main__.py` | CLI (argparse), logging config, command dispatch, error handling. |
| `tests/` | GPU-free pytest suite driving a `FakeClient` (see `tests/conftest.py`). |

## 5. Data structures

All dataclasses. Fields listed with types.

### `ollama.py`

**`ModelInfo`** (frozen) — static facts from `/api/tags` + `/api/show`:
- `name: str` — full tag, e.g. `"qwen2.5:14b-instruct-q4_K_M"`
- `quant: str | None` — e.g. `"Q4_K_M"` (from `details.quantization_level`)
- `params_b: float | None` — parameter count in billions (exact `general.parameter_count` if
  present, else parsed from `details.parameter_size` string like `"14.8B"`/`"350M"`)
- `arch_max_ctx: int | None` — from `model_info["<arch>.context_length"]`
- `capabilities: tuple[str, ...]` — from `data["capabilities"]`, e.g. `("completion","vision")`
- `.supports_completion -> bool` — `True` if `"completion"` in capabilities, or if capabilities
  is empty (older Ollama → assume generative). **Used to skip embedding models.**

**`PsEntry`** (frozen) — a loaded model from `/api/ps`:
- `name: str`, `size: int` (bytes needed), `size_vram: int` (bytes in VRAM)
- `.fully_on_gpu -> bool` — `size > 0 and size_vram >= size`

**`GenerateStats`** (frozen) — timing counters from `/api/generate` (durations in **nanoseconds**):
- `prompt_eval_count: int`, `prompt_eval_duration_ns: int`, `eval_count: int`,
  `eval_duration_ns: int`
- `.input_tokens_per_s -> float | None` = `prompt_eval_count / (prompt_eval_duration_ns / 1e9)`
- `.output_tokens_per_s -> float | None` = `eval_count / (eval_duration_ns / 1e9)`

**`OllamaClient`** — blocking `httpx.Client` wrapper. Private `_get`/`_post` log every request
(DEBUG) and translate `httpx.ConnectError` → `OllamaConnectionError`. Methods: `version()`,
`list_models()`, `show(name)`, `generate(name, prompt, num_ctx, num_predict, keep_alive)`,
`ps()`, `ps_for(name)`, `stop(name)` (unload via `keep_alive=0`).

### `nvidia.py`

**`GpuMemory`** (frozen): `name: str`, `free_mb: int`, `total_mb: int`, `used_mb: int`.

### `sweep.py`

**`FitProbe`** — outcome of loading at one `num_ctx`:
- `num_ctx: int`, `fully_on_gpu: bool`, `vram_free_mb: int | None`, `vram_used_mb: int | None`,
  `reserve_ok: bool`, `spill_mb: int | None` (system-RAM MB = `size − size_vram`; 0 when fully on GPU)
- `.fits -> bool` = `fully_on_gpu and reserve_ok`

### `store.py` — `RunResult` and the `runs` SQLite table

`RunResult` is a mutable dataclass mirroring the table. Primary key: **`(model, kv_cache_type,
reserve_gb)`** — so the same model under different kv-types or reserves are distinct rows (lets you
compare f16 vs q8_0 without overwriting). Columns:

| Column | Type | Source / meaning |
|---|---|---|
| `model` | TEXT | full tag |
| `quant` | TEXT | model quantization level |
| `params_b` | REAL | parameter count (billions) |
| `arch_max_ctx` | INTEGER | advertised context length |
| `kv_cache_type` | TEXT | server KV type used for this measurement |
| `flash_attention` | INTEGER | 0/1 |
| `reserve_gb` | REAL | headroom required free |
| `max_fitting_ctx` | INTEGER | **the result.** 0 = doesn't fit even at `min_ctx` |
| `vram_used_mb` | INTEGER | model VRAM at the winning ctx (from `/api/ps size_vram`) |
| `vram_free_mb` | INTEGER | free VRAM at the winning ctx (from nvidia-smi) |
| `spillover_ctx` | INTEGER | smallest probed ctx that *didn't* fit (= `max_fitting_ctx + ctx_step`), or NULL if the model fit at its arch max; `min_ctx` when nothing fit |
| `spillover_mb` | INTEGER | system-RAM MB resident at `spillover_ctx` (`size − size_vram`) — "push one step higher and this much spills" |
| `input_tokens_per_s` | REAL | prompt-eval rate at winning ctx |
| `output_tokens_per_s` | REAL | generation rate at winning ctx |
| `prompt_eval_count` / `prompt_eval_duration_ns` | INTEGER | raw counters (audit) |
| `eval_count` / `eval_duration_ns` | INTEGER | raw counters (audit) |
| `ollama_version` | TEXT | from `/api/version` |
| `gpu_name` | TEXT | from nvidia-smi |
| `measured_at` | TEXT | ISO-8601 UTC, filled on upsert |

`export_csv(rows, path)` writes all columns (order derived from `RunResult` fields, so it stays in
sync automatically).

**Additive migration.** `Store.__init__` runs `CREATE TABLE IF NOT EXISTS` then `_migrate()`, which
reads `PRAGMA table_info(runs)` and `ALTER TABLE … ADD COLUMN` for any column in `_ADDED_COLUMNS`
that a pre-existing DB lacks (`spillover_ctx`, `spillover_mb` so far). This lets new columns land on
old DBs without dropping rows — add the column to `_SCHEMA`, the `RunResult` dataclass, *and*
`_ADDED_COLUMNS` when extending.

### `config.py` — `Settings` (pydantic-settings, env prefix `CTX_SWEEP_`)

- Connection/server: `ollama_host` (default `http://127.0.0.1:11434`), `manage_server` (bool)
- Server env knobs: `flash_attention` (True), `kv_cache_type` ("q8_0"), `num_parallel` (1),
  `max_loaded_models` (1)
- Budget: `reserve_gb` (2.0)
- Search grid: `min_ctx` (2048), `max_ctx_cap` (131072), `ctx_step` (1024)
- Throughput: `bench_num_predict` (128), `bench_prompt` (fixed string)
- Timeouts: `load_timeout_s` (300), `server_start_timeout_s` (60)
- Output: `db_path` (`results.db`), `recommend_threshold_ctx` (8192)

## 6. The core algorithm (`sweep_model`)

For one model (`ollama.py:ModelInfo` in, `store.py:RunResult` out):

1. `high = snap_down(min(arch_max_ctx, max_ctx_cap), step)`, `low = snap_down(min_ctx, step)`.
   `_snap_down(v, step) = max(step, (v // step) * step)` keeps every probed value on the grid.
2. **Probe `low`.** If it doesn't fit → return `RunResult` with `max_fitting_ctx = 0` (model
   unusable within the reserve; no throughput measured), recording `spillover_ctx = low` and its
   `spill_mb`.
3. **Probe `high`.** If it fits → `best = high` (done; no overflow, so `spillover_*` stay NULL). Else
   **binary-search** `(low, high]`: invariant *low fits, high doesn't*; converge until
   `hi - lo <= step`; `best` = largest probed value that fit. Result is within one `ctx_step` of the
   true limit. The search also returns the **boundary probe** — the smallest failing ctx
   (`= best + step`) — whose `spill_mb` becomes `spillover_mb` (winning-ctx spill is always 0, so the
   only informative spill is at this overflow point).
4. **Throughput:** one `generate` at `best` with the fixed `bench_prompt` and
   `bench_num_predict=128` (fit probes use `num_predict=1`, too short to measure gen speed).
   Record tok/s + raw counters + VRAM at that real context.

**One probe** (`_probe`): `generate(num_ctx=N, num_predict=1)` → read `/api/ps` for the GPU/CPU
split → read nvidia-smi for free VRAM → `stop` (unload) so the next probe starts clean. `fits =
fully_on_gpu AND (nvidia free >= reserve, or if no nvidia-smi, just fully_on_gpu)`.

## 7. Server lifecycle (`server.py`)

- `_spawn_server`: `subprocess.Popen(["ollama","serve"], env=…)` with the four benchmark env vars
  + `OLLAMA_HOST` bound to the configured host:port; polls `/api/version` until ready; terminates
  (then kills) on exit. **Never kills a server it didn't start.**
- `managed_server` (used by `run`, strict): if `manage_server=False`, require an existing server
  and trust it. Else, if a server is already running → **refuse** with instructions (don't measure
  against unknown flash/kv settings). Else spawn one.
- `auto_server` (used by `list-models`, lenient): reuse an existing server if reachable; else
  spawn a temporary one (stopped on exit). Read-only, so flash/kv don't matter here.

## 8. CLI, logging, errors (`__main__.py`)

- Commands: `run`, `list-models`, `report`. Common flags (on every subcommand, **placed after the
  subcommand**): `--host`, `--db`, `-v/--verbose`, `--no-manage-server`.
- Logging: stdlib `logging` to **stderr**; program *data* (tables, CSV notice) to **stdout** — so
  results can be piped while progress is visible. `-v` = DEBUG (target URL + every request);
  httpx/httpcore DEBUG suppressed.
- Errors: `OllamaConnectionError` and server-management `RuntimeError` are caught at top level →
  one-line error + **exit code 1**, never a traceback.
- `run` skips models where `not info.supports_completion`, logging the reason.

## 9. Tests (`tests/`, GPU-free)

`conftest.py` provides **`FakeClient`** (fits iff requested `num_ctx <= fit_limit`) and a `no_gpu`
fixture (monkeypatches `sweep.query_gpu` to `None`). Coverage:
- `test_sweep.py` — convergence within one step; nothing-fits → 0; all-fits → arch max;
  throughput probe uses winning ctx + 128 predict; respects `max_ctx_cap` and `ctx_step`.
- `test_ollama.py` — param parsing, arch-ctx extraction, `PsEntry.fully_on_gpu`, tok/s math,
  `supports_completion` (completion / multimodal / embedding / unknown).
- `test_store.py` — upsert insert/read, idempotency on PK, separate row per kv-type, CSV roundtrip.
- `test_report.py` — recommendation (largest eligible, tie-break on ctx, none below threshold),
  rendering.
- `test_server.py` — `auto_server` reuse / spawn / raise branches.

## 10. Dev commands (uv)

```bash
uv sync
uv run pytest              # full suite (ctx-sweep + moe-sweep), ~0.5s, no GPU needed
uv run ruff check .        # lint (line length 100)
uv run ruff format .
uv run ty check            # type check
```

## 11. Deliberate constraints / gotchas for the next agent

- **Don't change the default `kv_cache_type`/`flash_attention` casually** — stored `max_fitting_ctx`
  values are only meaningful for the kv-type they were measured under (hence it's in the PK).
- **`num_parallel` and `max_loaded_models` are benchmark isolation values (1/1).** For *serving*,
  users want `max_loaded_models >= 2` (embedder + completion co-resident) — that's a docs concern,
  not a sweep concern. Don't bake serving assumptions into the sweep.
- **`-v` etc. go after the subcommand** (argparse parent-parser quirk).
- **The Mac has no GPU/systemd** — anything touching `nvidia-smi` or `systemctl` can only be
  smoke-tested by simulating; real validation happens on the GPU box.
- **Durations from Ollama are nanoseconds.** Divide by 1e9 for seconds.

## 12. `ctx-sweep modelfile` (`modelfile.py`)

Emits a ready-to-use `Modelfile` (`FROM <model>` + `PARAMETER num_ctx <max_fitting_ctx>`) straight
from stored results. Read-only (no server, no GPU), so it's fully unit-tested.

Because a result row is keyed by `(model, kv_cache_type, reserve_gb)`, generation is **select then
render**. `select_result(rows, model, reserve_gb=…, kv_cache_type=…)` narrows among rows sharing a
tag and raises `ModelfileError` (caught at top level → exit 1) when the model is unknown, the match
is **ambiguous** (lists the candidates so the user can disambiguate), or the only match has
`max_fitting_ctx == 0` (didn't fit — nothing to emit). This is how "give me the 1 GiB-spare result"
works: `--reserve-gb 1` picks that exact PK row.

`build_modelfile(row)` renders it with a **provenance header**: `num_ctx` only fits when the server
runs under the same KV settings it was measured with (`OLLAMA_KV_CACHE_TYPE` / `_FLASH_ATTENTION`
are read at `ollama serve` startup), so the header spells out those env vars — a q8_0-measured
`num_ctx` served under the f16 default would spill.

**Batch mode** (`--all --out-dir DIR`, `_export_all` in `__main__.py`) writes one file per stored
run via `filter_results` (same `--reserve-gb` / `--kv-cache-type` narrowing) + `partition_fitting`:
non-fitting runs (`max_fitting_ctx == 0`) are **logged and skipped, never an error and no file**.
Filenames come from `modelfile_filename(row)` — `Modelfile.<slug>.<kv>.r<reserve>`, encoding the
full PK so co-existing rows never collide.

CLI: `ctx-sweep modelfile <model> [--reserve-gb X] [--kv-cache-type Y] [-o file]` (single, content →
stdout/`-o`) or `ctx-sweep modelfile --all --out-dir DIR [...]` (batch); notices → stderr.

## 12a. `ctx-sweep push-webui` (`openwebui.py`)

Writes each swept `max_fitting_ctx` into **Open WebUI's** per-model context size — `params.num_ctx`,
the Admin → Settings → Models "Advanced Params → num_ctx" (instance-wide, all users). Reads the
local DB and talks to Open WebUI's REST API; **no Ollama/GPU involved**, so it's unit-tested with a
`FakeWebUIClient`.

**Mechanism — read `/base`, diff, write a minimal `{id, params}` via `/import`.**
`OpenWebUIClient.fetch_base_models()` pulls the live models; `plan_updates(results, existing)` (pure,
HTTP-free) diffs them; `import_models()` (`POST /api/v1/models/import`, body `{"models": […]}`, an
**additive upsert matched by `id`**) writes only the changed models. Auth is
`Authorization: Bearer <admin key>`.

- **Read from `GET /api/v1/models/base`, not `/export`.** An Ollama model customized in Admin is a
  *base-model override*: a row with `id == <ollama tag>` and `base_model_id == null`. `/export`
  calls `Models.get_models()`, which filters `base_model_id != None` (**derived models only**), so
  those overrides are invisible there — the original bug where every model showed as "not in Open
  WebUI". `/base` (`Models.get_base_models()`, admin) returns exactly the `base_model_id IS NULL`
  rows. `fetch_base_models()` falls back to `/export` on 404 for older servers that predate `/base`.
- **Write a minimal `{id, params}`, not the whole object.** `/import`'s update path is
  `ModelForm(**{**existing.model_dump(), **payload})` — it **merges our payload over the stored row
  server-side** and only touches `access_grants` if we include that key. So sending
  `{id, params: {…existing…, num_ctx}}` updates just the context size, leaving
  name/meta/access/base_model_id untouched. This also sidesteps the `access_control`-vs-
  `access_grants` version split entirely — we never send that field.

Load-bearing decisions (see §11 too):
- **Update-existing-only.** Match is `existing.id == RunResult.model` (the Ollama tag). A base model
  never edited in Admin isn't a stored row → not in `/base` → reported as *unmatched/skipped*, never
  created. `plan_updates` partitions into `changes` / `unchanged` / `unmatched`;
  `UpdatePlan.render()` is the preview, `.to_import()` feeds the write.
- **One slice per push.** `filter_results` (reused from `modelfile.py`) narrows by
  `--reserve-gb`/`--kv-cache-type`; `_one_row_per_model` (in `__main__.py`) errors if a model still
  has >1 row, telling the user to narrow. Non-fitting rows (`max_fitting_ctx == 0`) are dropped by
  `partition_fitting` and logged.
- **Preview then apply.** No `--apply` → print the diff, write nothing. Secret via
  `CTX_SWEEP_OPENWEBUI_API_KEY` (pydantic `SecretStr`, needs an **admin** key, never logged).
  `OpenWebUIError`/`OpenWebUIConnectionError` are caught at top level → one-line error, exit 1.

## 12b. Likely next features (mentioned, not built)

- Sweep multiple kv-types in one run (f16 vs q8_0 vs q4_0) for side-by-side comparison.
- A real `capability_score` column to join external eval results (currently params is the proxy).

---

## 13. `moe-sweep` — llama.cpp MoE offload / context frontier

A separate CLI (`moe-sweep`, entry point `ctx_sweep.moe.__main__:main`) living in
`src/ctx_sweep/moe/`. Spec: `SPEC-llamacpp-moe-sweep.md`. It shares nothing with the Ollama code
above except the pydantic-settings pattern, `nvidia.query_gpu`, and the `results.db` *file*.

### 13.1 Why it exists

`ctx-sweep` treats any RAM spill as failure. For a **Mixture-of-Experts** model that is wrong:
deliberate, *targeted* offload of expert FFN tensors (`ffn_*_exps`) to system RAM is the optimal
operating point. Measured on the reference model: all experts on CPU (`--n-cpu-moe 30`) → ~6.6 gen
t/s; a *tuned* offload → ~47 gen t/s. So the answer is a **context frontier** (per context, the best
offload layout + its throughput), not a 1-D "largest context in VRAM" maximum.

**We don't compute the offload ourselves — `llama-fit-params` does.** Given `-c <ctx>` and a model,
that external helper returns the right `-ngl` and `-ot` (e.g. `-ngl 40 -ot blk\.(3[0-9])\.ffn_.*_exps=CPU`).
`-ngl` is therefore *not* a fixed knob; it varies per context. The sweep's job is to *verify* the
recommendation with a real benchmark and, when it over-commits, **escalate** (offload more expert
layers via `--n-cpu-moe`) and retry until it fits. Pass `--no-fit-params` to skip the helper and use
a plain `-ngl` fallback + the same escalation.

### 13.2 Key domain facts (load-bearing)

- **"Fits" is defined by a real run, not a load.** CUDA allocates lazily; OOM frequently hits on the
  *first forward pass*, not at load. A probe therefore loads **and** processes an ~80%-context
  deterministic prompt **and** generates tokens before declaring success. Success = healthy in time
  **and** benchmark completed **and** no CUDA-OOM marker in the log **and** host `MemAvailable` never
  below the floor (§4.2 of the spec).
- **System RAM is the scarce resource** (16 GB box). A background thread watches `/proc/meminfo` and
  aborts a run the moment `MemAvailable < ram_floor_mb` — we pre-empt the OOM killer, never rely on
  it.
- **Timings come from `llama-server`'s `/completion` JSON `timings` object**, parsed structurally —
  not scraped from stderr, which drifts across llama.cpp versions.
- **`-ngl`/`-ot` are per-context (from `llama-fit-params`), not fixed.** The genuinely fixed params
  are held constant and recorded (`-fa on -t 4 --parallel 1 --cache-type-k/v q8_0 -ub 256`).
  `--parallel 1` is mandatory: >1 multiplies KV allocation and silently invalidates the context axis.
- **Escalation lever:** when the fit-params layout OOMs, coarse `--n-cpu-moe K` (whole-layer expert
  offload, ~0.47 GB steps) is added *on top* of the recommended `-ngl`/`-ot`, climbing a ladder in
  `fit_retry_step` increments up to the layer count.
- **Dense models / unknown layer count have no escalation** (ceiling 0 ⇒ the fit-params layout is run
  once as-is; if it fails, the context fails). MoE detection is GGUF `expert_count > 0`.

### 13.3 High-level flow

```
moe-sweep --model <spec> …
  preflight()                         # llama-server + (--n-cpu-moe) + llama-fit-params present? else fail
  collect_environment()               # GPU/driver/CUDA, llama.cpp version, idle VRAM baseline
  install_signal_handlers()           # SIGINT/SIGTERM → kill any live child before exit
  for each model:
    resolve_layers()                  # GGUF block_count/expert_count, or --layers
    sweep_model():                    # for context in sorted(contexts):
        _resolve_layout()             #   llama-fit-params -c <ctx> → (-ngl, -ot)   [or fallback -ngl]
        _run_context()                #   run+verify; on OOM/RAM-floor escalate --n-cpu-moe on a ladder
                                      #   (seeded from the previous context's winning escalation)
        (each probe → run_config → persist to moe_runs + results.jsonl)
  render_report() → REPORT.md
```

### 13.4 Module map (`src/ctx_sweep/moe/`)

| File | Responsibility |
|---|---|
| `config.py` | `MoeSettings` (pydantic-settings, env prefix `CTX_SWEEP_MOE_`). Comma-string validators for `contexts`/`models`. |
| `gguf.py` | Dependency-free GGUF header parser → `GgufInfo(n_layers, n_experts, architecture)`; reads only the first ~1 MiB. Returns `None` (→ fall back to `--layers`) on any problem. |
| `prompt.py` | `synthetic_prompt(n_tokens, seed)` — deterministic, non-repetitive; `prompt_tokens_for_context`. |
| `llama_fit.py` | `fit_params(settings, model, context)` runs `llama-fit-params -c …` and parses `-ngl N -ot <spec>` into `FitParams`. Returns `None` if the binary is absent (→ fallback). |
| `offload.py` | `ngl_args` / `ot_args` (from fit-params) + `coarse_args(k)` (the `--n-cpu-moe` escalation). |
| `llama_client.py` | `LlamaClient` (`/health`, `/completion`) → `Timings` / `Completion` (incl. spec-decode accept rate). |
| `monitor.py` | `ResourceMonitor` (daemon thread: peak VRAM via `query_gpu`, RAM floor via `/proc/meminfo`, sets `aborted`); `idle_vram_baseline`. Both readers are injectable seams. |
| `llama_server.py` | `LlamaServer` process lifecycle + `build_argv`/`model_args`, `had_cuda_oom`, `buffer_size_lines`, `wait_vram_release`, signal-safe process registry. |
| `env_probe.py` | `collect_environment` (§6.2-B block), `preflight` (llama-server `--n-cpu-moe` + llama-fit-params), `resolve_layers`. |
| `probe.py` | `run_config` = run one config `repeats` times, apply the success criteria, aggregate median/min/max → `ConfigResult`. `Offload` descriptor (`ngl`, `n_cpu_moe`, `ot_spec`, `args`). Factories are test seams. |
| `sweep.py` | `sweep_model` = per-context fit-params layout + escalation ladder + seeding + persistence. |
| `store.py` | `MoeRun` dataclass, `MoeStore` (new `moe_runs` table, additive `_migrate`, `has_config` for resume). |
| `jsonl.py` | `append_run` / `read_runs` (incremental JSONL). |
| `report.py` | `render_report` → Markdown REPORT.md (4 sections, 3 command lines, Swiss numbers). |
| `__main__.py` | Flat CLI (spec §7) + `--no-fit-params`/`--fit-retry-step`/`--dry-run`/`--resume`/`--force`/`--report-only`; settings bridge; stderr/stdout discipline. |

### 13.5 The `moe_runs` table

One row **per probed configuration** (success *or* failure), so `--resume` can skip finished work
and the report can show the frontier. **Coexists with `runs`** (`CREATE TABLE IF NOT EXISTS
moe_runs`); the Ollama table is never read or written by this tool.

Primary key: **`(model, context, n_cpu_moe, fine, cache_type_k, cache_type_v)`** — here `n_cpu_moe`
is the *escalation* amount (0 = the fit-params layout as-is; each retry rung is a distinct row), and
`fine` is retained for the key but is always `0` in fit-params mode. Notable columns: `ngl` (the
**per-context** fit-params value), `ot_spec` (the `-ot …` string, so the report reconstructs the
command), `success` + `failure_reason`, `prompt_tps`/`gen_tps`/`gen_tps_min`/`gen_tps_max`,
`ttft_ms`, `load_time_s`, `vram_peak_mb`/`vram_free_mb`, `ram_peak_mb`/`ram_min_avail_mb`,
`spec_accept_rate`, plus the genuinely-fixed params + environment (`threads`, `ubatch`,
`flash_attention`, `parallel`, `spec_type`, `idle_vram_mb`, `llama_version`, `gpu_name`,
`driver_version`, `cuda_version`). Additive migration via `MoeStore._migrate`, same idiom as
`ctx_sweep.store`.

### 13.6 The core algorithm (`sweep_model` / `_run_context`)

Outer loop over `sorted(contexts)`. `_resolve_layout(context)` calls `fit_params_fn` for the
`-ngl`/`-ot` (falling back to `settings.ngl` with no `-ot` when the helper is absent or
`--no-fit-params`). `_run_context` then walks the escalation ladder `_extra_ladder(seed, step,
max_extra)` — extra `--n-cpu-moe` from the seed up to the layer count in `fit_retry_step` steps —
running each rung via `_probe_or_cached` until one **succeeds** (that rung's extra offload is the
winner) or the ladder is exhausted (`n_cpu_moe = None`; since larger contexts need at least as much
offload, the outer loop **breaks**). Normally rung 0 fits and there's one run per context; escalation
only kicks in when the fit-params layout OOMs. **Seeding:** the ladder starts at the previous
context's winning escalation (it can only grow with context). `_probe_or_cached` reuses a stored row
when `--resume` (unless `--force`) and otherwise calls `run_config`, upserts the `MoeRun`, and
appends to JSONL. `_build_offload(ngl, ot, extra)` assembles the full flag list (`-ngl … -ot … [-ot
…] --n-cpu-moe extra`) that `build_argv` splices in.

### 13.7 Process lifecycle & safety (`llama_server.py`)

Mirrors `server._spawn_server` but adds: per-run stdout/stderr to a **log file** (retained on
failure); a module-level **signal-safe registry** of live `Popen`s with SIGINT/SIGTERM handlers that
kill them all before exit; **refusal to start** if another `llama-server` is already listening
(unless `allow_existing_server`); `wait_vram_release` polling VRAM back to the idle baseline ±tol
before the next run; and `had_cuda_oom` / `buffer_size_lines` parsing the captured log to detect OOM
and confirm the offload landed where intended (a silent fallback to a different split is a real
failure mode). `build_argv` is a pure function (unit-tested) and **does not add `-ngl` itself** — it
comes from `offload_args` (fit-params or fallback). `model_args` picks `-m <path>` for a local file
vs `-hf <repo:quant>` for an HF spec (reused for the `llama-fit-params` call too).

### 13.8 Tests (`tests/moe/`, GPU-free)

Fakes live in **`tests/moe/fakes.py`** (imported directly — a distinct name avoids the double-
`conftest` collision under pytest's prepend import mode): `FakeServer` (scriptable healthy/OOM/report),
`FakeClient` (fixed `Timings` or raises), `FakeMonitor` (forceable `aborted`), `make_timings`.
Fixtures in `tests/moe/conftest.py`. Coverage: prompt determinism + offload arg builders;
llama-fit-params parsing (`-ngl`/`-ot`, backslash fidelity, availability guard); GGUF parsing (a
byte-level fixture builder); `moe_runs` coexisting with `runs` + resume + idempotent upsert; probe
success criteria (OOM / RAM-floor / load-failure / request-error / warm-up discard); the frontier
(fit-params layout, escalation ladder, dense no-escalation, no-fit break, seeding, fallback -ngl,
persistence, resume) with an injected `fit_params_fn`/`run_config_fn`; server argv (no injected
-ngl) / OOM / buffer / VRAM-release; report sections/commands/Swiss numbers/-ngl+-ot reconstruction;
CLI dry-run/report-only/missing-model. Real GPU-box validation (spec §9: unattended sweep, Ctrl-C
leaves no orphans, ±5% reproducibility) still needs the Linux/CUDA machine.

### 13.9 Gotchas for the next agent

- **`-ngl` is per-context (from `llama-fit-params`), not fixed.** It lives in each `moe_runs` row and
  the report reconstructs command lines from it. `build_argv` must not inject its own `-ngl`.
- **`n_cpu_moe` in the PK is the *escalation* amount**, not a searched axis — 0 is the normal case.
  Don't collapse the `moe_runs` PK or reuse the `runs` table; the two tools' results are distinct.
- **`/proc/meminfo`, a CUDA `llama.cpp`, and `llama-fit-params` are GPU-box only** — everything is
  faked in tests (`fit_params_fn` is an injectable seam); real validation is on the box.
- **Fixed params are recorded per row for a reason** — the report reconstructs command lines from
  them. Don't drop columns the report reads.
- **`--parallel 1` is mandatory**; treat any change as invalidating the context axis.
