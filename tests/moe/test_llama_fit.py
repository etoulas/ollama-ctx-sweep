"""Parsing llama-fit-params output ('-ngl N -ot <regex>') and the availability guard."""

from __future__ import annotations

import ctx_sweep.moe.llama_fit as lf
from ctx_sweep.moe.config import MoeSettings
from ctx_sweep.moe.llama_fit import fit_params, parse_fit_output


def test_parse_ngl_and_ot() -> None:
    fp = parse_fit_output(r"-ngl 40 -ot blk\.(3[0-9])\.ffn_.*_exps=CPU")
    assert fp.ngl == 40
    assert fp.ot == [r"blk\.(3[0-9])\.ffn_.*_exps=CPU"]


def test_parse_multiple_ot() -> None:
    fp = parse_fit_output(r"-ngl 30 -ot blk\.30\.ffn=CPU -ot blk\.31\.ffn=CPU")
    assert fp.ngl == 30
    assert fp.ot == [r"blk\.30\.ffn=CPU", r"blk\.31\.ffn=CPU"]


def test_parse_ngl_only() -> None:
    fp = parse_fit_output("-ngl 99")
    assert fp.ngl == 99
    assert fp.ot == []


def test_to_args_roundtrips() -> None:
    fp = parse_fit_output(r"-ngl 40 -ot blk\.30\.ffn=CPU")
    assert fp.to_args() == ["-ngl", "40", "-ot", r"blk\.30\.ffn=CPU"]


def test_backslashes_survive_parsing() -> None:
    # Whitespace split (not shlex) keeps the regex backslashes intact.
    spec = r"blk\.(2[0-9]|3[0-9])\.ffn_.*_exps=CPU"
    fp = parse_fit_output(f"-ngl 20 -ot {spec}")
    assert fp.ot == [spec]


def test_fit_params_returns_none_when_binary_absent(monkeypatch) -> None:
    monkeypatch.setattr(lf.shutil, "which", lambda _bin: None)
    assert fit_params(MoeSettings(), "model.gguf", 131072) is None


def test_fit_params_invokes_and_parses(monkeypatch) -> None:
    monkeypatch.setattr(lf.shutil, "which", lambda _bin: "/usr/bin/llama-fit-params")
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> str:
        calls.append(cmd)
        return r"-ngl 40 -ot blk\.(3[0-9])\.ffn_.*_exps=CPU"

    fp = fit_params(MoeSettings(), "unsloth/Qwen3:UD-IQ2_M", 131072, runner=fake_runner)
    assert fp is not None and fp.ngl == 40 and len(fp.ot) == 1
    # The context and model spec were passed through to the tool.
    assert calls[0][-2:] == ["-c", "131072"]
    assert "-hf" in calls[0] and "unsloth/Qwen3:UD-IQ2_M" in calls[0]


def test_fit_params_none_when_no_flags(monkeypatch) -> None:
    monkeypatch.setattr(lf.shutil, "which", lambda _bin: "/usr/bin/llama-fit-params")
    got = fit_params(MoeSettings(), "m.gguf", 4096, runner=lambda _c: "nothing useful here")
    assert got is None
