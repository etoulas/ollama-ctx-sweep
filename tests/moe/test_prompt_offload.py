"""Deterministic prompt (§4.3) and offload-argument construction (§4.5/§4.6)."""

from __future__ import annotations

from ctx_sweep.moe.offload import coarse_args, fine_args, fine_ladder
from ctx_sweep.moe.prompt import prompt_tokens_for_context, synthetic_prompt


def test_prompt_is_deterministic() -> None:
    assert synthetic_prompt(500, seed=1234) == synthetic_prompt(500, seed=1234)


def test_prompt_varies_with_seed() -> None:
    assert synthetic_prompt(500, seed=1) != synthetic_prompt(500, seed=2)


def test_prompt_grows_with_token_target() -> None:
    short = synthetic_prompt(100, seed=7)
    long = synthetic_prompt(2000, seed=7)
    assert len(long.split()) > len(short.split())


def test_prompt_tokens_track_fill_and_context() -> None:
    assert prompt_tokens_for_context(10000, 0.8) == 8000
    assert prompt_tokens_for_context(10000, 0.5) == 5000


def test_coarse_args_zero_is_empty() -> None:
    assert coarse_args(0) == []
    assert coarse_args(3) == ["--n-cpu-moe", "3"]


def test_fine_args_emit_ot_regexes_for_boundary_layer() -> None:
    args = fine_args(4, boundary_layer=4, groups=("ffn_up_exps", "ffn_gate_exps"))
    assert args[:2] == ["--n-cpu-moe", "4"]
    assert args.count("-ot") == 2
    assert r"blk\.4\.ffn_up_exps\.weight=CPU" in args
    assert r"blk\.4\.ffn_gate_exps\.weight=CPU" in args


def test_fine_ladder_is_lightest_first() -> None:
    ladder = fine_ladder(4)
    assert [len(g) for g in ladder] == [1, 2, 3]
