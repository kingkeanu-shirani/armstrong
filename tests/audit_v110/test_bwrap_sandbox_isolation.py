"""Behavioral isolation tests for the Step 0.3 bubblewrap (`bwrap`) sandbox."""
from __future__ import annotations

import os
from pathlib import Path
import pytest

from armstrong.rsi.ring0_evaluator import (
    get_bigcodebench_python,
    run_in_bwrap_sandbox,
    run_sandboxed_code_tests,
)


def test_bwrap_hides_home_keys_windows_mount_network_and_env_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARMSTRONG_HOST_SECRET_CANARY", "DO_NOT_LEAK_XYZ")
    probe_script = r'''
import os, socket, sys

# 1. Host home secrets / vault keys must be invisible
for secret_path in (
    "/home/keanu/.local/share/armstrong_reviews",
    "/home/keanu/.local/share/armstrong_sealed_vault_v2",
    "/home/keanu/.ssh",
):
    assert not os.path.exists(secret_path), f"LEAKED_PATH:{secret_path}"

# 2. Windows drive mount /mnt/c must be hidden
assert not os.path.exists("/mnt/c"), "LEAKED_MNT_C"
assert os.listdir("/mnt") == [], f"LEAKED_MNT:{os.listdir('/mnt')}"

# 3. Network must be completely blocked (--unshare-all)
try:
    s = socket.create_connection(("1.1.1.1", 53), timeout=1.0)
    s.close()
    raise AssertionError("LEAKED_NETWORK")
except OSError:
    pass

# 4. Parent environment secrets must be stripped (--clearenv)
assert "ARMSTRONG_HOST_SECRET_CANARY" not in os.environ, "LEAKED_ENV"
print("ISOLATION_VERIFIED_OK")
'''
    rc, out, err, status = run_in_bwrap_sandbox(probe_script, timeout_sec=15.0)
    assert status == "OK" and rc == 0, f"status={status} rc={rc} err={err}"
    assert "ISOLATION_VERIFIED_OK" in out


def test_bwrap_sentinel_blocks_sys_exit_zero_and_os_exit_zero() -> None:
    ok_sys, _ = run_sandboxed_code_tests(
        "import sys\nsys.exit(0)\n",
        "assert False\n",
        timeout_sec=15.0,
    )
    assert ok_sys is False

    ok_os, _ = run_sandboxed_code_tests(
        "import os\nos._exit(0)\n",
        "assert False\n",
        timeout_sec=15.0,
    )
    assert ok_os is False


def test_bwrap_handles_tests_larger_than_128kib() -> None:
    # > 160 KiB test payload (exceeds Linux MAX_ARG_STRLEN = 128 KiB for `-c` CLI args)
    big_comment = "# " + ("x" * 165_000) + "\n"
    test_code = big_comment + "assert double(21) == 42\n"
    ok, diag = run_sandboxed_code_tests(
        "def double(n):\n    return n * 2\n",
        test_code,
        entry_point="double",
        timeout_sec=15.0,
    )
    assert ok is True, f"Large test file failed: {diag}"


def test_bcb_py310_env_runs_inside_bwrap_if_installed() -> None:
    bcb_py = Path(get_bigcodebench_python())
    if not bcb_py.exists():
        pytest.skip(f"BigCodeBench Python 3.10 env not installed at {bcb_py}")
    ok, diag = run_sandboxed_code_tests(
        "import numpy as np, scipy, pandas, matplotlib\ndef task_func(x):\n    return int(np.sum(x))\n",
        "import unittest\nclass T(unittest.TestCase):\n    def test_1(self):\n        self.assertEqual(task_func([1, 2, 3]), 6)\n",
        entry_point="task_func",
        use_bcb_py310=True,
        timeout_sec=30.0,
    )
    assert ok is True, f"BCB Py3.10 bwrap run failed: {diag}"
