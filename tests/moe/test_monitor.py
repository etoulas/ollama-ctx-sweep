"""ResourceMonitor: meminfo parsing, peak tracking, and the RAM-floor abort (§4.2, §5.4)."""

from __future__ import annotations

from pathlib import Path

from ctx_sweep.moe.monitor import MemInfo, ResourceMonitor, read_meminfo
from ctx_sweep.nvidia import GpuMemory


def test_read_meminfo_parses_kb_to_mib(tmp_path: Path) -> None:
    p = tmp_path / "meminfo"
    p.write_text("MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\nBuffers: 100 kB\n")
    info = read_meminfo(p)
    assert info == MemInfo(total_mb=16000, available_mb=8000)


def test_read_meminfo_missing_file_is_none(tmp_path: Path) -> None:
    assert read_meminfo(tmp_path / "nope") is None


def test_monitor_tracks_peaks_and_does_not_abort_above_floor() -> None:
    gpu = GpuMemory(name="x", free_mb=8000, total_mb=16000, used_mb=8000)
    mem = MemInfo(total_mb=16000, available_mb=12000)
    mon = ResourceMonitor(ram_floor_mb=1024, gpu_query=lambda: gpu, mem_reader=lambda: mem)
    mon.start()
    mon.stop()
    assert mon.peak_vram_used_mb == 8000
    assert mon.min_ram_avail_mb == 12000
    assert not mon.aborted


def test_monitor_aborts_below_ram_floor() -> None:
    mem = MemInfo(total_mb=16000, available_mb=512)  # below the 1024 floor
    mon = ResourceMonitor(ram_floor_mb=1024, gpu_query=lambda: None, mem_reader=lambda: mem)
    mon.start()
    mon.stop()
    assert mon.aborted
