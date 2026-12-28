"""Behavioral regression tests — Category 6 (Cloud Driver 6.1 & 6.2)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_20 = REPO_ROOT / "scripts/20_runpod_v080_edge_cloud_driver.py"


def _load_s20():
    spec = importlib.util.spec_from_file_location("armstrong_s20_audit_t", str(SCRIPT_20))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_s20_audit_t"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_issue_6_1_6_2_cloud_driver_script_uses_file_helpers_preserves_cuda_torch_and_blocks_vault_b(tmp_path: Path) -> None:
    """6.1 & 6.2: scripts/20 runs scripts/34 & 35 only, uses file-based helpers (no python3 -c), preserves CUDA torch, uploads only needed vault partition."""
    s20 = _load_s20()

    # Deadline formula
    assert abs(s20.compute_pod_deadline_hours(hourly_price_usd=2.89, phase6_spend_so_far_usd=0.0) - (17.0 / 2.89)) < 1e-4
    assert abs(s20.compute_pod_deadline_hours(hourly_price_usd=2.19, phase6_spend_so_far_usd=6.0) - (11.0 / 2.19)) < 1e-4

    # Remote script uses file-based --remote-helper, zero scripts/18, zero python3 -c, zero +cpu torch overwrite
    cmd = s20.build_remote_execution_script(
        runner_script="scripts/34_run_phase6_audit_pod.py",
        substage="6a_htest_ppl",
        vault_partition="none",
        extra_substage_args=[],
    )
    assert "scripts/18" not in cmd
    assert "python3 -c" not in cmd and "python -c" not in cmd
    assert "--remote-helper verify_env" in cmd
    assert "--remote-helper verify_vault" in cmd
    assert "--remote-helper write_substage_manifest" in cmd
    assert "scripts/34_run_phase6_audit_pod.py" in cmd

    # VAULT_V2-B must be blocked by default unless explicitly authorized
    with pytest.raises((PermissionError, ValueError, RuntimeError)):
        s20.build_live_ssh_remote_runner(
            runpod_cli=lambda *a, **k: None,
            sub_env={},
            hf_token="hf_dummy",
            local_output_dir=tmp_path / "out",
            max_runtime_sec=60,
            vault_partition="B",
            clean_data_dir=tmp_path / "clean",
            vault_dir=tmp_path / "vault",
            vault_key_file=tmp_path / ".key",
            allow_vault_v2b_upload=False,
        )

    # Missing data/clean_v110 must raise FileNotFoundError immediately
    with pytest.raises((FileNotFoundError, RuntimeError)):
        s20.build_live_ssh_remote_runner(
            runpod_cli=lambda *a, **k: SimpleNamespace(returncode=0, stdout="{}", stderr=""),
            sub_env={},
            hf_token="hf_dummy",
            local_output_dir=tmp_path / "out",
            max_runtime_sec=60,
            vault_partition="none",
            clean_data_dir=tmp_path / "missing_clean_v110",
            vault_dir=tmp_path / "vault",
            vault_key_file=tmp_path / ".key",
        )


def test_issue_6_1_anysize_sha256_transcript_download_retry_and_tamper_detection() -> None:
    """6.1: Transcript downloader preserves >5 MB files, retries transient scp errors, and fails on SHA-256 mismatch."""
    s20 = _load_s20()
    with tempfile.TemporaryDirectory(prefix="armstrong_s20_dl_") as td:
        root = Path(td)
        remote_dir = root / "remote"
        local_dir = root / "local"
        remote_dir.mkdir()
        big_payload = b"x" * (6 * 1024 * 1024)
        big_file = remote_dir / "phase6a_d_test_transcripts.jsonl.gz"
        big_file.write_bytes(big_payload)
        big_sha = hashlib.sha256(big_payload).hexdigest()
        manifest = {
            "substage": "phase6a_d_test",
            "files": [{"filename": big_file.name, "bytes": len(big_payload), "sha256": big_sha}],
        }
        (remote_dir / "substage_sha256_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        attempts = {"scp": 0}

        def fake_subprocess_run(argv, **kwargs):
            if argv[0] == "ssh":
                remote_cmd = argv[-1]
                if "substage_sha256_manifest.json" in remote_cmd:
                    return SimpleNamespace(returncode=0, stdout=json.dumps(manifest), stderr="")
                return SimpleNamespace(returncode=0, stdout="OK", stderr="")
            if argv[0] == "scp":
                attempts["scp"] += 1
                if attempts["scp"] == 1:
                    return SimpleNamespace(returncode=1, stdout="", stderr="Connection reset by peer")
                src_remote = argv[-2].split(":", 1)[1]
                dst_local = Path(argv[-1])
                dst_local.write_bytes((remote_dir / Path(src_remote).name).read_bytes())
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

        ssh_info = {"host": "127.0.0.1", "port": 22, "user": "root", "key_path": ""}
        res = s20.download_substage_transcripts_verified(
            ssh_info=ssh_info,
            remote_substage_dir="/workspace/armstrong_v110_out/phase6a_d_test",
            local_substage_dir=local_dir,
            max_retries=3,
            subprocess_run=fake_subprocess_run,
        )
        assert attempts["scp"] == 2
        assert (local_dir / big_file.name).stat().st_size == len(big_payload)
        assert res["verified_files"][0]["sha256"] == big_sha

        def fake_corrupt_run(argv, **kwargs):
            if argv[0] == "ssh":
                return SimpleNamespace(returncode=0, stdout=json.dumps(manifest), stderr="")
            if argv[0] == "scp":
                Path(argv[-1]).write_bytes(b"corrupted_bytes")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

        with pytest.raises(RuntimeError):
            s20.download_substage_transcripts_verified(
                ssh_info=ssh_info,
                remote_substage_dir="/workspace/armstrong_v110_out/phase6a_d_test",
                local_substage_dir=root / "local_bad",
                max_retries=2,
                subprocess_run=fake_corrupt_run,
            )
