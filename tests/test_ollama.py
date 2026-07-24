"""Parsing and derived-metric tests for the Ollama client dataclasses."""

from __future__ import annotations

import pytest

from ctx_sweep.ollama import (
    GenerateStats,
    ModelInfo,
    PsEntry,
    _extract_arch_max_ctx,
    _parse_params_b,
)


def _info(**caps) -> ModelInfo:
    return ModelInfo(name="m", quant=None, params_b=None, arch_max_ctx=None, **caps)


def test_supports_completion_true_for_completion_model():
    assert _info(capabilities=("completion",)).supports_completion is True


def test_supports_completion_true_for_multimodal():
    assert _info(capabilities=("completion", "vision")).supports_completion is True


def test_supports_completion_false_for_embedding():
    assert _info(capabilities=("embedding",)).supports_completion is False


def test_supports_completion_assumed_when_unknown():
    # Older Ollama reports no capabilities -> assume generative.
    assert _info(capabilities=()).supports_completion is True


def test_parse_params_b_prefers_exact_count():
    assert _parse_params_b("14.8B", {"general.parameter_count": 14_800_000_000}) == 14.8


def test_parse_params_b_falls_back_to_string_billions():
    assert _parse_params_b("7B", {}) == 7.0


def test_parse_params_b_handles_millions():
    assert _parse_params_b("350M", {}) == 0.35


def test_parse_params_b_none_when_unknown():
    assert _parse_params_b(None, {}) is None


def test_extract_arch_max_ctx_finds_context_length():
    info = {"qwen2.context_length": 131072, "qwen2.embedding_length": 5120}
    assert _extract_arch_max_ctx(info) == 131072


def test_extract_arch_max_ctx_missing():
    assert _extract_arch_max_ctx({"general.architecture": "qwen2"}) is None


@pytest.mark.parametrize(
    ("size", "size_vram", "expected"),
    [
        (100, 100, True),  # fully resident
        (100, 101, True),  # rounding slack still counts as on-GPU
        (100, 60, False),  # spilled to RAM
        (0, 0, False),  # not loaded
    ],
)
def test_ps_entry_fully_on_gpu(size, size_vram, expected):
    assert PsEntry("m", size=size, size_vram=size_vram).fully_on_gpu is expected


def test_generate_stats_tokens_per_second():
    stats = GenerateStats(
        prompt_eval_count=100,
        prompt_eval_duration_ns=1_000_000_000,  # 1s
        eval_count=50,
        eval_duration_ns=2_000_000_000,  # 2s
    )
    assert stats.input_tokens_per_s == 100.0
    assert stats.output_tokens_per_s == 25.0


def test_generate_stats_none_when_zero_duration():
    stats = GenerateStats(0, 0, 0, 0)
    assert stats.input_tokens_per_s is None
    assert stats.output_tokens_per_s is None
