"""Minimal, dependency-free GGUF metadata reader.

We only need two facts to plan a sweep (§8):

* ``<arch>.block_count`` — the layer count, i.e. the ``--n-cpu-moe`` upper bound.
* ``<arch>.expert_count`` — > 0 means a Mixture-of-Experts model; 0/absent means dense, in which
  case the offload axis collapses and only the context sweep applies.

This parses just the GGUF header + metadata key/value table, enough to extract scalar ints. It is
best-effort: any parse problem (or a non-local ``repo:quant`` spec that isn't a file) returns
``None`` and the caller falls back to the ``--layers`` flag.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

_MAGIC = b"GGUF"

# GGUF metadata value type tags.
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _FLOAT32 = range(7)
_BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(7, 13)

_SCALAR_FMT = {
    _UINT8: "<B",
    _INT8: "<b",
    _UINT16: "<H",
    _INT16: "<h",
    _UINT32: "<I",
    _INT32: "<i",
    _FLOAT32: "<f",
    _BOOL: "<?",
    _UINT64: "<Q",
    _INT64: "<q",
    _FLOAT64: "<d",
}
_INT_TYPES = {_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _UINT64, _INT64, _BOOL}


@dataclass(frozen=True)
class GgufInfo:
    """The handful of GGUF facts the sweep needs."""

    n_layers: int | None
    n_experts: int | None
    architecture: str | None

    @property
    def is_moe(self) -> bool:
        return bool(self.n_experts and self.n_experts > 0)


class _Reader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def take(self, n: int) -> bytes:
        chunk = self._data[self._pos : self._pos + n]
        if len(chunk) != n:
            raise ValueError("unexpected end of GGUF header")
        self._pos += n
        return chunk

    def scalar(self, fmt: str) -> object:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size))[0]

    def u32(self) -> int:
        return int(struct.unpack("<I", self.take(4))[0])

    def u64(self) -> int:
        return int(struct.unpack("<Q", self.take(8))[0])

    def string(self) -> str:
        length = self.u64()
        return self.take(length).decode("utf-8", errors="replace")

    def value(self, vtype: int) -> object:
        if vtype in _SCALAR_FMT:
            return self.scalar(_SCALAR_FMT[vtype])
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            elem_type = self.u32()
            count = self.u64()
            return [self.value(elem_type) for _ in range(count)]
        raise ValueError(f"unknown GGUF value type {vtype}")


def read_gguf_info(path: Path, *, header_bytes: int = 1 << 20) -> GgufInfo | None:
    """Read block/expert counts from a local GGUF file, or return ``None`` if it can't be parsed.

    Only the first ``header_bytes`` are read — metadata lives at the very start of the file, so we
    never touch the (multi-GB) tensor payload.
    """
    try:
        with path.open("rb") as fh:
            data = fh.read(header_bytes)
    except OSError:
        return None
    if data[:4] != _MAGIC:
        return None

    reader = _Reader(data)
    try:
        reader.take(4)  # magic
        reader.u32()  # version
        reader.u64()  # tensor count
        kv_count = reader.u64()

        metadata: dict[str, object] = {}
        for _ in range(kv_count):
            key = reader.string()
            vtype = reader.u32()
            metadata[key] = reader.value(vtype)
    except (ValueError, struct.error):
        # Truncated header (metadata larger than header_bytes) or a malformed field.
        return None

    arch = metadata.get("general.architecture")
    architecture = arch if isinstance(arch, str) else None
    return GgufInfo(
        n_layers=_lookup_int(metadata, architecture, "block_count"),
        n_experts=_lookup_int(metadata, architecture, "expert_count"),
        architecture=architecture,
    )


def _lookup_int(metadata: dict[str, object], arch: str | None, suffix: str) -> int | None:
    """Find ``<arch>.<suffix>`` (preferred) or any ``*.<suffix>`` scalar int in the metadata."""
    if arch:
        exact = metadata.get(f"{arch}.{suffix}")
        if isinstance(exact, int):
            return int(exact)
    for key, value in metadata.items():
        if key.endswith(f".{suffix}") and isinstance(value, int) and not isinstance(value, bool):
            return int(value)
    return None
