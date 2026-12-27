"""Pytest configuration for Project Armstrong v1.1.0-audit (Issue 7.4).

Enforces honest test-tier accounting:
  - `@pytest.mark.real_weights`: runs automatically against `~/armstrong_recovery/` when present.
  - `@pytest.mark.gpu`: skipped tests on CPU hosts are explicitly reported as `UNTESTED_NO_CUDA`
    in the terminal summary, NEVER silently counted as passed.
"""
from __future__ import annotations

from pathlib import Path
from typing import List
import pytest

_UNTESTED_GPU_NODEIDS: List[str] = []


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "real_weights: tests exercising real 40-layer Qwen3.6-35B-A3B shards from ~/armstrong_recovery",
    )
    config.addinivalue_line(
        "markers",
        "gpu: tests requiring an active CUDA GPU (skipped tests reported as UNTESTED_NO_CUDA)",
    )
    config.addinivalue_line(
        "markers",
        "experimental: tests for quarantined modules under src/armstrong/experimental/",
    )


def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo) -> None:
    if call.when in ("setup", "call") and call.excinfo is not None:
        if call.excinfo.errisinstance(pytest.skip.Exception):
            reason = str(call.excinfo.value)
            has_gpu_marker = item.get_closest_marker("gpu") is not None
            if has_gpu_marker or "cuda" in reason.lower() or "gpu" in reason.lower():
                if item.nodeid not in _UNTESTED_GPU_NODEIDS:
                    _UNTESTED_GPU_NODEIDS.append(item.nodeid)


def pytest_terminal_summary(terminalreporter, exitstatus: int, config: pytest.Config) -> None:
    recovery = Path.home() / "armstrong_recovery/models/Qwen3.6-35B-A3B"
    terminalreporter.write_sep(
        "=",
        f"Armstrong Test Tier Summary (real_weights_present={recovery.is_dir()}, UNTESTED_NO_CUDA={len(_UNTESTED_GPU_NODEIDS)})",
    )
    if _UNTESTED_GPU_NODEIDS:
        terminalreporter.write_line(
            f"[UNTESTED_NO_CUDA] {len(_UNTESTED_GPU_NODEIDS)} GPU test(s) were skipped on CPU and are UNTESTED (not PASSED):"
        )
        for nid in _UNTESTED_GPU_NODEIDS:
            terminalreporter.write_line(f"  - UNTESTED_NO_CUDA: {nid}")
