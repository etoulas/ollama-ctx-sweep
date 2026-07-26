"""llama-server argument construction, OOM/buffer log parsing, VRAM-release gate."""

from __future__ import annotations

from ctx_sweep.moe.config import MoeSettings
from ctx_sweep.moe.llama_server import (
    buffer_size_lines,
    build_argv,
    had_cuda_oom,
    model_args,
    wait_vram_release,
)
from ctx_sweep.nvidia import GpuMemory


def test_model_args_path_vs_hf(tmp_path) -> None:
    existing = tmp_path / "m.gguf"
    existing.write_bytes(b"x")
    assert model_args(str(existing)) == ["-m", str(existing)]
    assert model_args("unsloth/gemma:Q4") == ["-hf", "unsloth/gemma:Q4"]


def test_build_argv_carries_fixed_params_and_offload() -> None:
    settings = MoeSettings(llama_host="http://127.0.0.1:8080")
    # -ngl comes from offload_args (llama-fit-params), not from build_argv itself.
    argv = build_argv(settings, "m.gguf", 32768, ["-ngl", "40", "--n-cpu-moe", "6"])
    assert argv[0] == "llama-server"
    assert "-c" in argv and argv[argv.index("-c") + 1] == "32768"
    assert argv[argv.index("--parallel") + 1] == "1"  # never multiply KV
    assert argv[argv.index("-ngl") + 1] == "40"
    assert "--n-cpu-moe" in argv and argv[argv.index("--n-cpu-moe") + 1] == "6"
    assert argv[argv.index("--cache-type-k") + 1] == "q8_0"
    assert "-fa" in argv
    assert argv[argv.index("--port") + 1] == "8080"


def test_build_argv_does_not_inject_ngl_itself() -> None:
    # Without -ngl in offload_args, build_argv must not add one (the fallback lives in the sweep).
    argv = build_argv(MoeSettings(), "m.gguf", 16384, [])
    assert "-ngl" not in argv


def test_build_argv_includes_spec_type_when_set() -> None:
    settings = MoeSettings(spec_type="draft-mtp")
    argv = build_argv(settings, "m.gguf", 16384, [])
    assert argv[argv.index("--spec-type") + 1] == "draft-mtp"


def test_had_cuda_oom_detects_markers() -> None:
    assert had_cuda_oom("ggml_cuda: out of memory trying to allocate")
    assert had_cuda_oom("CUDA error: an illegal memory access")
    assert not had_cuda_oom("all good, server listening on 8080")


def test_buffer_size_lines_extracted() -> None:
    log = "llama_load: CUDA0 buffer size = 12000.00 MiB\nsome other line\nCPU buffer size = 400 MiB"
    lines = buffer_size_lines(log)
    assert len(lines) == 2
    assert all("buffer size" in ln.lower() for ln in lines)


def test_wait_vram_release_true_without_baseline() -> None:
    assert wait_vram_release(None, 256, gpu_query=lambda: None) is True


def test_wait_vram_release_true_when_back_to_baseline() -> None:
    gpu = GpuMemory(name="x", free_mb=15000, total_mb=16000, used_mb=650)
    assert wait_vram_release(600, 256, gpu_query=lambda: gpu, timeout_s=1.0) is True


def test_wait_vram_release_false_when_leaked() -> None:
    gpu = GpuMemory(name="x", free_mb=2000, total_mb=16000, used_mb=14000)
    assert (
        wait_vram_release(600, 256, gpu_query=lambda: gpu, timeout_s=0.2, interval_s=0.05) is False
    )
