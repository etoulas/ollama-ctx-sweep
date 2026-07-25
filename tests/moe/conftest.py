"""Shared fixtures for the moe-sweep tests. Fake classes live in ``fakes.py``."""

from __future__ import annotations

from pathlib import Path

import pytest

from ctx_sweep.moe.config import MoeSettings
from ctx_sweep.moe.env_probe import Environment


@pytest.fixture
def settings(tmp_path: Path) -> MoeSettings:
    return MoeSettings(
        models=["fake-model.gguf"],
        contexts=[16384, 32768],
        repeats=1,
        cooldown_s=0.0,
        vram_release_tol_mb=100000,
        output_dir=tmp_path / "out",
        db_path=tmp_path / "results.db",
    )


@pytest.fixture
def env() -> Environment:
    return Environment(
        gpu_name="RTX 4060 Ti",
        gpu_total_mb=16380,
        driver_version="560.00",
        cuda_version="12.4",
        llama_version="4589 (abc1234)",
        idle_vram_mb=600,
        fixed_params={},
    )
