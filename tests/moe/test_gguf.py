"""GGUF metadata parsing (§8): block_count / expert_count, with graceful fallback."""

from __future__ import annotations

import struct
from pathlib import Path

from ctx_sweep.moe.gguf import read_gguf_info

_STRING, _UINT32 = 8, 4


def _kv_string(key: str, value: str) -> bytes:
    kb = key.encode()
    vb = value.encode()
    return (
        struct.pack("<Q", len(kb))
        + kb
        + struct.pack("<I", _STRING)
        + struct.pack("<Q", len(vb))
        + vb
    )


def _kv_u32(key: str, value: int) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", _UINT32) + struct.pack("<I", value)


def _write_gguf(path: Path, arch: str, block_count: int, expert_count: int | None) -> None:
    kvs = [_kv_string("general.architecture", arch), _kv_u32(f"{arch}.block_count", block_count)]
    if expert_count is not None:
        kvs.append(_kv_u32(f"{arch}.expert_count", expert_count))
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs))
    path.write_bytes(header + b"".join(kvs))


def test_reads_moe_metadata(tmp_path: Path) -> None:
    p = tmp_path / "model.gguf"
    _write_gguf(p, "gemma", block_count=30, expert_count=128)
    info = read_gguf_info(p)
    assert info is not None
    assert info.n_layers == 30
    assert info.n_experts == 128
    assert info.is_moe is True
    assert info.architecture == "gemma"


def test_dense_model_has_no_experts(tmp_path: Path) -> None:
    p = tmp_path / "dense.gguf"
    _write_gguf(p, "llama", block_count=40, expert_count=None)
    info = read_gguf_info(p)
    assert info is not None
    assert info.n_layers == 40
    assert info.is_moe is False


def test_non_gguf_returns_none(tmp_path: Path) -> None:
    p = tmp_path / "notgguf.bin"
    p.write_bytes(b"this is not a gguf file")
    assert read_gguf_info(p) is None


def test_missing_file_returns_none(tmp_path: Path) -> None:
    assert read_gguf_info(tmp_path / "absent.gguf") is None
