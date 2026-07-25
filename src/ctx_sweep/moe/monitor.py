"""Background VRAM/RAM sampling and the host-RAM safety floor (§4.2, §4.4, §5.4).

A ``ResourceMonitor`` runs a daemon thread that polls GPU memory (via ``nvidia.query_gpu``) and host
available RAM (via ``/proc/meminfo``). It records the peak VRAM used / minimum VRAM free / peak RAM
used across a run, and — critically — sets an ``aborted`` flag the moment host ``MemAvailable``
drops below the configured floor, so the sweep can tear the run down *before* the OOM killer fires.

Both the GPU query and the meminfo reader are injectable seams, so the whole thing is testable on a
machine with neither an NVIDIA GPU nor ``/proc/meminfo`` (i.e. the Mac dev box).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..nvidia import GpuMemory, query_gpu

logger = logging.getLogger(__name__)

GpuQuery = Callable[[], GpuMemory | None]
MemReader = Callable[[], "MemInfo | None"]


@dataclass(frozen=True)
class MemInfo:
    """Host memory snapshot (MiB)."""

    total_mb: int
    available_mb: int


def read_meminfo(path: Path = Path("/proc/meminfo")) -> MemInfo | None:
    """Read ``MemTotal``/``MemAvailable`` (kB → MiB) from ``/proc/meminfo``; None if unavailable."""
    try:
        text = path.read_text()
    except OSError:
        return None
    fields: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            fields[key.strip()] = int(parts[0])  # value is in kB
    if "MemTotal" not in fields or "MemAvailable" not in fields:
        return None
    return MemInfo(total_mb=fields["MemTotal"] // 1024, available_mb=fields["MemAvailable"] // 1024)


def idle_vram_baseline(gpu_query: GpuQuery = query_gpu) -> int | None:
    """VRAM already in use before any server starts (§4.4). None if nvidia-smi is unavailable."""
    gpu = gpu_query()
    return gpu.used_mb if gpu else None


class ResourceMonitor:
    """Samples VRAM/RAM on a daemon thread and enforces the RAM floor."""

    def __init__(
        self,
        ram_floor_mb: int,
        *,
        gpu_query: GpuQuery = query_gpu,
        mem_reader: MemReader = read_meminfo,
        interval_s: float = 0.5,
    ) -> None:
        self._ram_floor_mb = ram_floor_mb
        self._gpu_query = gpu_query
        self._mem_reader = mem_reader
        self._interval_s = interval_s

        self._stop = threading.Event()
        self._aborted = threading.Event()
        self._thread: threading.Thread | None = None

        self.peak_vram_used_mb: int | None = None
        self.min_vram_free_mb: int | None = None
        self.peak_ram_used_mb: int | None = None
        self.min_ram_avail_mb: int | None = None

    @property
    def aborted(self) -> bool:
        return self._aborted.is_set()

    def _sample(self) -> None:
        gpu = self._gpu_query()
        if gpu is not None:
            self.peak_vram_used_mb = _max(self.peak_vram_used_mb, gpu.used_mb)
            self.min_vram_free_mb = _min(self.min_vram_free_mb, gpu.free_mb)
        mem = self._mem_reader()
        if mem is not None:
            used = mem.total_mb - mem.available_mb
            self.peak_ram_used_mb = _max(self.peak_ram_used_mb, used)
            self.min_ram_avail_mb = _min(self.min_ram_avail_mb, mem.available_mb)
            if mem.available_mb < self._ram_floor_mb and not self._aborted.is_set():
                logger.warning(
                    "Host RAM floor breached: %d MiB available < %d MiB floor — aborting run.",
                    mem.available_mb,
                    self._ram_floor_mb,
                )
                self._aborted.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._sample()  # one synchronous sample so we have data even for very short runs
        self._thread = threading.Thread(target=self._loop, name="moe-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> ResourceMonitor:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def _max(current: int | None, value: int) -> int:
    return value if current is None else max(current, value)


def _min(current: int | None, value: int) -> int:
    return value if current is None else min(current, value)
