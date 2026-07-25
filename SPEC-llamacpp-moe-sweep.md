# Specification — `moe-sweep`: llama.cpp MoE Offload / Context Frontier Harness

**Version:** 1.0
**Date:** 25.07.2026
**Audience:** Claude Code agent implementing this tool
**Supersedes:** the existing Ollama "max context before spillover" script

---

## 1. Why the existing script must be replaced

The current script answers the question *"what is the largest context size at which this model still fits entirely in VRAM?"*

For a Mixture-of-Experts model this question is **wrong**, and it produces actively harmful recommendations.

`gemma-4-26B-A4B` is an MoE model: ~26B total parameters, ~4B active, 128 experts with top-8 routing, 30 layers (25 sliding-window attention + 5 full attention). For such a model:

- **Full GPU residency is not the goal.** Deliberate, *targeted* offload of expert FFN tensors to system RAM is the optimal operating point, not a failure state.
- **Layer-granular offload is the wrong granularity.** Offloading whole layers drags latency-critical attention tensors and KV cache to the CPU along with the experts.
- The correct control is **tensor-level**: keep attention, norms, router and KV cache on the GPU; move only `ffn_*_exps` tensors to the CPU as needed.

Empirically measured on the target hardware:

| Configuration | Prompt t/s | Generation t/s |
|---|---:|---:|
| `--n-cpu-moe 30` (all experts on CPU) | 4.3 | 6.6 |
| tuned (`--n-cpu-moe` well below 30) | 417.2 | 47.2 |

The tool specified here must therefore map a **two-dimensional frontier**, not find a single one-dimensional maximum.

---

## 2. Goal

Produce a reproducible harness that, for a given GGUF model on the target machine, empirically determines:

> For each candidate context size `C`, the **minimum** expert-offload level that loads and runs stably, and the resulting throughput and VRAM/RAM footprint.

The output must let a human pick a deliberate point on the speed-vs-context curve.

### Optimisation priority (in order)

1. **Maximum usable context**
2. **Output quality** (i.e. prefer higher quantisation where it does not force a collapse in the other two)
3. **Tokens/second**

The tool does not decide. It measures and reports so the operator can decide.

---

## 3. Target environment

| | |
|---|---|
| GPU | NVIDIA RTX 4060 Ti, 16 GB VRAM |
| CPU | Intel i5-6600K, 4 cores / 4 threads (Skylake) |
| System RAM | 16 GB (upgrade to 48 GB planned) |
| OS | Debian 13 |
| Runtime | llama.cpp (`llama-server`, `llama-cli`), CUDA build |
| Reference model | `unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL` |

**Consequences that must be designed for:**

- **System RAM is scarce (16 GB).** A sweep that pushes many experts to CPU can OOM the host. The harness must monitor available RAM and abort a run before the OOM killer fires.
- **CPU memory bandwidth (~25 GB/s) is the hard ceiling for CPU-side expert compute.** Do not expect CPU-heavy configurations to be viable; the sweep should spend most of its time near the low-offload end.
- Ollama is out of scope for this tool. It exposes no tensor-level offload control.

---

## 4. Functional requirements

### 4.1 Core sweep

**Outer loop — context sizes.** Configurable list, default:

```
16384, 32768, 65536, 131072, 262144
```

**Inner search — offload level.** For each context size, find the *minimum* offload that yields a stable run.

- Search space: `--n-cpu-moe` from `0` to `n_layers` (30 for the reference model).
- Use a **binary search**, not a linear scan. A run costs 1–3 minutes; a linear scan of 30 values per context size is unacceptable.
- Monotonicity assumption: if offload level `k` loads successfully, so does `k+1`. Binary-search the boundary. Verify this assumption holds and log a warning if a violation is observed.
- **Seed the search** for context size `C[n]` with the result from `C[n-1]` — the boundary moves monotonically upward with context. This should cut total sweep time substantially.

### 4.2 What counts as a successful run

A configuration is successful **only if all of the following hold**:

1. `llama-server` reaches a healthy state within the load timeout.
2. A benchmark request completes end-to-end without error.
3. No CUDA OOM appears in stdout/stderr at any point.
4. Host available RAM never drops below a configurable floor (default 1024 MB) during the run.

> **Critical implementation note:** a successful *model load* is not sufficient evidence of success. CUDA allocates some buffers lazily; OOM frequently occurs during the first forward pass, not at load. The probe **must** include actual prompt processing and token generation before declaring success.

### 4.3 The benchmark request

To measure real behaviour at the configured context, the probe must actually exercise it.

- Generate a synthetic prompt sized to approximately **80% of the configured context** (configurable). A short prompt allocates the KV cache but never stresses it, producing misleadingly optimistic results.
- The prompt must be **deterministic and identical across all runs** (fixed seed, fixed generator) so results are comparable.
- Prompt content should be non-repetitive natural-language-like text. Highly repetitive filler can interact unrealistically with caching and speculative decoding.
- Fix generation length (default `n_predict = 256`).
- Set `temperature = 0` for the benchmark request to remove sampling variance from timing. (Note: this differs from the recommended *inference* settings of `temp 1.0 / top_p 0.95 / top_k 64`; those belong in the recommended config output, not in the measurement path.)

### 4.4 Measurement

Prefer `llama-server` over `llama-cli`. The server's `/completion` response returns a structured `timings` object — parse that JSON rather than scraping stderr text, which is fragile across llama.cpp versions.

Capture per run:

| Metric | Source |
|---|---|
| Prompt processing t/s | `timings.prompt_per_second` |
| Generation t/s | `timings.predicted_per_second` |
| Peak VRAM used (MiB) | `nvidia-smi` polling, minus idle baseline |
| VRAM headroom (MiB) | total − peak used |
| Peak host RAM used (MiB) | `/proc/meminfo` polling |
| Time to first token | derived from `timings` |
| Model load time (s) | wall clock to healthy |
| Speculative acceptance rate | server stats, if `--spec-type` is active |

**Baselining:** measure idle VRAM usage *before* starting any server and record it. On this machine a desktop session can hold 0.5–1 GB, which is 1–2 expert layers' worth. Report it explicitly — reclaiming it is one of the cheapest available wins.

**Repetition:** run each successful configuration `N` times (default 3) and report the **median**, plus min/max. Discard the first run of each configuration as warm-up if `N >= 3`.

### 4.5 Fixed parameters (constant across the sweep)

```
-ngl 99                    # all layers to GPU; experts are pulled back via --n-cpu-moe
-fa on
-t 4                       # physical cores
--parallel 1               # do NOT let parallel slots multiply KV allocation
--cache-type-k q8_0
--cache-type-v q8_0
-ub 256
```

These must be **configurable** but **held constant within a single sweep**, and their values must be recorded in the output. A sweep with drifting fixed parameters is worthless.

`--parallel 1` is not optional. Any value above 1 multiplies KV cache allocation and silently invalidates the entire context sweep.

### 4.6 Phase 2 — fine-grained offload (implement as a separate, optional mode)

`--n-cpu-moe` moves whole layers' experts: steps of roughly 0.47 GB for the reference model. This strands 200–400 MB of VRAM at the boundary.

Optional mode `--fine` refines the winning configuration by replacing `--n-cpu-moe K` with explicit `-ot` regexes, offloading individual expert tensor groups (`ffn_up_exps`, `ffn_gate_exps`, `ffn_down_exps`) for the boundary layer. Example form:

```
-ot "blk\.(0|1|2|3)\.ffn_.*_exps\.weight=CPU"
-ot "blk\.4\.ffn_up_exps\.weight=CPU"
```

This yields ~0.15 GB granularity. Only attempt this after the coarse sweep has identified the boundary. Treat as a stretch goal — the coarse sweep is the deliverable that matters.

### 4.7 Optional mode — model comparison

Accept multiple models and run the same sweep against each, so that e.g. `gemma-4-26B-A4B` (MoE, ~4B active) can be compared head-to-head against `gemma-4-12b` (dense, 12B active) on identical hardware and identical prompts. On a bandwidth-limited CPU the smaller dense model may well win on both speed and quality; the harness should make that answerable with data rather than assumption.

---

## 5. Non-functional requirements

### 5.1 Robustness

- **Process hygiene:** each run starts a fresh `llama-server` and must terminate it cleanly. Verify VRAM is actually released (poll until it returns to baseline ± tolerance) before the next run. A leaked process poisons every subsequent measurement.
- **Timeouts:** separate, configurable timeouts for model load and for benchmark completion. A hung run must not stall the sweep.
- **Signal handling:** `SIGINT`/`SIGTERM` must kill the child server before exiting. No orphaned processes holding 14 GB of VRAM.
- **Cooldown:** configurable pause between runs (default 5 s) to let VRAM and thermals settle.

### 5.2 Resumability

Sweeps take hours. Write results **incrementally** to a JSONL file after each individual run — not at the end. On restart, skip configurations already present in the results file unless `--force` is passed.

### 5.3 Logging

- Per-run llama.cpp stdout/stderr captured to individual log files, retained on failure.
- Capture and parse the llama.cpp load-time buffer-size report lines. These reveal whether the offload landed where intended; a silent fallback to a different split is a real failure mode and must be detected, not assumed away.
- Console output should show sweep progress, current configuration, and elapsed/estimated time.

### 5.4 Safety

- Abort the run immediately if host available RAM crosses the floor. Do not rely on the OOM killer.
- Refuse to start if another `llama-server` is already running, unless explicitly overridden.

---

## 6. Output

### 6.1 Machine-readable

`results.jsonl` — one object per run, containing the full configuration, all metrics from §4.4, success/failure status, and failure reason where applicable.

### 6.2 Human-readable report (Markdown)

A generated `REPORT.md` containing:

**A. The frontier table**

| Context | min `--n-cpu-moe` | VRAM used | VRAM free | Prompt t/s | Gen t/s |
|---:|---:|---:|---:|---:|---:|
| 16 384 | | | | | |
| 32 768 | | | | | |
| 65 536 | | | | | |
| 131 072 | | | | | |
| 262 144 | | | | | |

**B. Environment block** — GPU, driver, CUDA version, llama.cpp commit/version, model file and quantisation, all fixed parameters, idle VRAM baseline. Results without this block are not reproducible.

**C. Recommended configurations** — three named candidates, each as a copy-pasteable `llama-server` command line, using inference sampling settings (`temp 1.0`, `top_p 0.95`, `top_k 64`):

- **Max context** — largest context that ran successfully
- **Balanced** — the knee of the curve (largest context still above a configurable t/s floor, default 30 t/s)
- **Max speed** — fastest successful configuration

**D. Warnings section** — assumption violations, detected silent fallbacks, high measurement variance, RAM-floor aborts, low speculative-decoding acceptance rate.

Number formatting: Swiss conventions (`131 072`), metric units throughout.

---

## 7. CLI

```
moe-sweep --model <hf-repo-or-path> [options]

  --contexts 16384,32768,65536,131072,262144
  --layers 30                      # auto-detect from GGUF metadata if possible
  --repeats 3
  --prompt-fill 0.8
  --n-predict 256
  --ram-floor-mb 1024
  --load-timeout 300
  --run-timeout 600
  --cooldown 5
  --threads 4
  --ubatch 256
  --cache-type q8_0
  --spec-type draft-mtp            # optional; sweep --spec-draft-n-max separately
  --output-dir ./results
  --resume / --force
  --fine                           # phase 2, §4.6
  --dry-run                        # print the plan, execute nothing
```

---

## 8. Implementation notes

- Python 3 is preferred. Keep external dependencies minimal — stdlib plus `requests` is sufficient. `nvidia-smi` is invoked as a subprocess; do not add a CUDA binding dependency for this.
- Auto-detect `n_layers` from GGUF metadata where feasible; fall back to the `--layers` flag.
- Do not hard-code anything specific to `gemma-4`. The harness must work for any MoE GGUF, and degrade sensibly for dense models (where the offload axis collapses and only the context sweep applies).
- Verify that the installed llama.cpp build actually supports `--n-cpu-moe` before starting a sweep. Fail fast with a clear message if not, and mention the `-ot` regex fallback.

---

## 9. Acceptance criteria

1. A full sweep of the reference model over the five default context sizes completes unattended without manual intervention or orphaned processes.
2. Killing the harness mid-sweep with Ctrl-C leaves no `llama-server` process and no held VRAM.
3. Restarting after an interruption resumes and does not re-run completed configurations.
4. `REPORT.md` is generated with all four sections populated and contains three valid, copy-pasteable command lines.
5. Re-running an identical configuration produces generation t/s within ±5% of the prior median. If it does not, the harness is measuring noise and the isolation between runs is inadequate.
6. `--dry-run` prints the complete execution plan and starts no server.
7. A deliberately impossible configuration (e.g. context 262 144 with `--n-cpu-moe 0`) is detected as a failure with a correct reason, not reported as a success and not left hanging.

---

## 10. Out of scope

- Ollama support
- Output quality evaluation (needle-in-a-haystack retrieval testing at long context is a separate, necessary tool — QAT Q4 weights combined with q8_0 KV cache at 128k context is a lot of compounding approximation, and speed figures say nothing about whether the model still retrieves correctly)
- Multi-GPU
- Automatic selection of the "best" configuration — the harness reports, the operator decides
