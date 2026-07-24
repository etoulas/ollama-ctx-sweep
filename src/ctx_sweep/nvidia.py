"""Secondary VRAM check via nvidia-smi (used to confirm free memory >= reserve)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuMemory:
    name: str
    free_mb: int
    total_mb: int
    used_mb: int


def nvidia_smi_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def query_gpu(index: int = 0) -> GpuMemory | None:
    """Return memory stats for GPU ``index``, or None if nvidia-smi is unavailable/failing."""
    if not nvidia_smi_available():
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=name,memory.free,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None
    if not out:
        return None
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) != 4:
        return None
    try:
        return GpuMemory(
            name=parts[0],
            free_mb=int(parts[1]),
            total_mb=int(parts[2]),
            used_mb=int(parts[3]),
        )
    except ValueError:
        return None
