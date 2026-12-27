"""Phase 1 & 1-Delta failing-first cloud preflight regression tests (Issue 6.1 & updated spec)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_20 = REPO_ROOT / "scripts/20_runpod_v080_edge_cloud_driver.py"


def _load_s20():
    spec = importlib.util.spec_from_file_location("armstrong_s20_audit_t", str(SCRIPT_20))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_s20_audit_t"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_issue_6_1_cloud_driver_verifies_ring0_and_vault_v2_before_weight_download() -> None:
    """6.1: scripts/20 must verify Ring-0 manifest in bundle and sealed VAULT_V2 SHA-256 before weight download."""
    driver_src = SCRIPT_20.read_text(encoding="utf-8")
    assert "ring0_sha256_manifest.json" in driver_src, (
        "scripts/20 does not verify artifacts/ring0_sha256_manifest.json inside the git bundle"
    )
    assert "vault_v2" in driver_src.lower(), (
        "scripts/20 does not verify sealed VAULT_V2 presence + salted SHA-256 before weight download"
    )


def test_issue_6_1_detached_resumable_substages_and_anysize_sha256_transcript_download() -> None:
    """6.1 (updated spec): scripts/20 must run detached resumable sub-stages and download >5MB transcripts SHA-256-verified with retries."""
    s20 = _load_s20()
    assert hasattr(s20, "compute_pod_deadline_hours"), "Missing compute_pod_deadline_hours(($17 - spend) / hourly_rate)"
    assert hasattr(s20, "run_detached_resumable_substage"), "Missing run_detached_resumable_substage"
    assert hasattr(s20, "download_substage_transcripts_verified"), "Missing download_substage_transcripts_verified"

    # Verify deadline formula: ($17.00 - spend_so_far) / actual_hourly_price
    h_289 = s20.compute_pod_deadline_hours(hourly_price_usd=2.89, phase6_spend_so_far_usd=0.0)
    assert abs(h_289 - (17.0 / 2.89)) < 1e-4, f"Expected 5.8824h at $2.89/hr, got {h_289}"
    h_spent = s20.compute_pod_deadline_hours(hourly_price_usd=2.19, phase6_spend_so_far_usd=6.0)
    assert abs(h_spent - (11.0 / 2.19)) < 1e-4

    # Verify torch >= 2.9 + BF16 _grouped_mm check before weight download in bootstrap command
    cmd = s20.build_remote_execution_script(
        source_repo="Qwen/Qwen3.6-35B-A3B",
        target_repo="beyblado5/armstrong-qwen3.6-sub8b",
        pack_format="hybrid_hub4_uint8",
        generations=1,
        max_checkpoint_gb=5.5,
    )
    assert "_grouped_mm" in cmd, "Remote bootstrap must test a BF16 _grouped_mm GPU call before downloading weights"
    assert "torch>=2.9" in cmd or "torch >= 2.9" in cmd or "torch>=2.9.0" in cmd, (
        "Remote bootstrap must install CUDA torch >= 2.9 before transformers/weight download"
    )
    assert cmd.find("_grouped_mm") < cmd.find("snapshot_download"), (
        "BF16 _grouped_mm check must run BEFORE snapshot_download"
    )

    # Test local download of a > 5 MB transcript with transient retry AND strict SHA-256 verification
    with tempfile.TemporaryDirectory(prefix="armstrong_s20_dl_") as td:
        root = Path(td)
        remote_dir = root / "remote"
        local_dir = root / "local"
        remote_dir.mkdir()
        big_payload = b"x" * (6 * 1024 * 1024)  # 6 MiB (> 5 MB Drive limit!)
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
            # Simulate ssh manifest fetch and scp with 1 transient failure then success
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
        assert attempts["scp"] == 2, f"Expected 1 retry on transient scp error, got {attempts['scp']}"
        assert (local_dir / big_file.name).stat().st_size == len(big_payload), (
            "Downloader must preserve >5MB transcripts locally without deleting them!"
        )
        assert res["verified_files"][0]["sha256"] == big_sha

        # Corrupt checksum must raise RuntimeError (never silently ignored!)
        def fake_corrupt_run(argv, **kwargs):
            if argv[0] == "ssh":
                return SimpleNamespace(returncode=0, stdout=json.dumps(manifest), stderr="")
            if argv[0] == "scp":
                dst_local = Path(argv[-1])
                dst_local.write_bytes(b"corrupted_bytes")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

        corrupt_raised = False
        try:
            s20.download_substage_transcripts_verified(
                ssh_info=ssh_info,
                remote_substage_dir="/workspace/armstrong_v110_out/phase6a_d_test",
                local_substage_dir=root / "local_bad",
                max_retries=2,
                subprocess_run=fake_corrupt_run,
            )
        except RuntimeError:
            corrupt_raised = True
        assert corrupt_raised, "Corrupted transcript download must raise RuntimeError, never be silently ignored!"
