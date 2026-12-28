"""Step 5.6 (`6.1`, `6.2`) real local stub-pod E2E test for `scripts/20_runpod_v080_edge_cloud_driver.py`.

Exercises the full remote sequence locally against a stub pod directory (translating ssh/scp
commands to local filesystem + bash execution):
  - creates a tiny throwaway encrypted vault partition A (NEVER touching the real vault!),
    throwaway key, throwaway salted manifest, and tiny clean_v110 data folder;
  - verifies missing files stop the run immediately;
  - verifies VAULT_V2-B is refused by default and never uploaded for partition A;
  - verifies zero `scripts/18` references, zero `python3 -c` strings, and zero `+cpu` torch installs;
  - runs `build_live_ssh_remote_runner` + `build_remote_execution_script` end-to-end including
    git bundle upload, clean_v110 upload, single vault partition upload, remote `verify_env`
    + `verify_vault` + `scripts/34 --substage 6a_detector_shootout --mini-smoke`, and
    SHA-256-verified transcript download;
  - verifies pod deletion and clean secret scan.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script20():
    p = REPO_ROOT / "scripts/20_runpod_v080_edge_cloud_driver.py"
    spec = importlib.util.spec_from_file_location("armstrong_s20_e2e", str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_throwaway_vault(tmp_path: Path) -> dict[str, Path]:
    vdir = tmp_path / "throwaway_vault"
    vdir.mkdir()
    key = os.urandom(32)
    key_file = tmp_path / "throwaway_key"
    key_file.write_text(key.hex() + "\n", encoding="utf-8")

    items_a = [{"item_id": "toy_a_1", "domain": "math", "prompt": "What is 1+1?", "target": "2"}]
    pt_a = ("\n".join(json.dumps(x) for x in items_a) + "\n").encode("utf-8")
    nonce_a = os.urandom(12)
    ct_a = AESGCM(key).encrypt(nonce_a, pt_a, b"VAULT_V2-A")
    enc_a = vdir / "vault_v2_a.enc"
    enc_a.write_bytes(nonce_a + ct_a)

    # Also place a throwaway vault_v2_b.enc locally to PROVE scripts/20 does NOT upload it!
    enc_b = vdir / "vault_v2_b.enc"
    enc_b.write_bytes(b"SEALED_THROW_AWAY_B_MUST_NOT_UPLOAD")

    salt = "throwaway_test_salt_v111"
    sha_a = hashlib.sha256(salt.encode("utf-8") + enc_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(salt.encode("utf-8") + enc_b.read_bytes()).hexdigest()
    manifest = tmp_path / "throwaway_vault_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "salt": salt,
                "partitions": {
                    "VAULT_V2-A": {"filename": "vault_v2_a.enc", "salted_sha256": sha_a},
                    "VAULT_V2-B": {"filename": "vault_v2_b.enc", "salted_sha256": sha_b},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    data_dir = tmp_path / "clean_v110"
    data_dir.mkdir()
    (data_dir / "d_test.jsonl").write_text(json.dumps({"orig_id": "dt1", "domain": "math", "prompt": "2+2?", "target": "4"}) + "\n", encoding="utf-8")
    return {"vault_dir": vdir, "key_file": key_file, "manifest": manifest, "data_dir": data_dir}


def test_scripts20_no_scripts18_no_python_c_no_cpu_torch_overwrite() -> None:
    s20 = _load_script20()
    with pytest.raises(ValueError):
        s20.build_remote_execution_script(
            runner_script="scripts/18_run_v080_neuromorphic_hyper_rsi.py",
            substage="6a_detector_shootout",
            vault_partition="A",
        )
    script = s20.build_remote_execution_script(
        runner_script="scripts/34_run_phase6_audit_pod.py",
        substage="6a_detector_shootout",
        vault_partition="A",
    )
    assert "python3 -c" not in script and "python -c" not in script
    assert "scripts/18" not in script
    assert "+cpu" not in script
    assert "requirements-lock.txt" not in script
    assert "scripts/34_run_phase6_audit_pod.py" in script
    assert "--remote-helper verify_vault" in script
    assert "--helper-vault-partition A" in script


def test_scripts20_rejects_missing_files_and_blocks_vault_v2b_by_default(tmp_path: Path) -> None:
    s20 = _load_script20()
    tv = _make_throwaway_vault(tmp_path)

    # Missing clean_v110 must stop immediately
    with pytest.raises(FileNotFoundError):
        s20.resolve_local_staging_inputs(
            vault_partition="A",
            clean_data_dir=tmp_path / "nonexistent_clean_v110",
            vault_dir=tv["vault_dir"],
            vault_key_file=tv["key_file"],
            vault_manifest_path=tv["manifest"],
        )

    # Missing vault file must stop immediately
    missing_vdir = tmp_path / "empty_vdir"
    missing_vdir.mkdir()
    with pytest.raises(FileNotFoundError):
        s20.resolve_local_staging_inputs(
            vault_partition="A",
            clean_data_dir=tv["data_dir"],
            vault_dir=missing_vdir,
            vault_key_file=tv["key_file"],
            vault_manifest_path=tv["manifest"],
        )

    # VAULT_V2-B blocked by default
    with pytest.raises(PermissionError):
        s20.resolve_local_staging_inputs(
            vault_partition="B",
            clean_data_dir=tv["data_dir"],
            vault_dir=tv["vault_dir"],
            vault_key_file=tv["key_file"],
            vault_manifest_path=tv["manifest"],
        )


def test_scripts20_full_stub_pod_e2e_upload_substage_and_verified_download(tmp_path: Path) -> None:
    """Runs the real scripts/20 upload -> remote verify_env/verify_vault -> scripts/34 mini-smoke
    -> SHA-256 verified transcript download pipeline against a local stub pod.
    """
    s20 = _load_script20()
    tv = _make_throwaway_vault(tmp_path)
    pod_root = tmp_path / "stub_pod"
    pod_root.mkdir()
    local_out = tmp_path / "local_out"
    local_out.mkdir()

    # Stub subprocess adapter: runs git locally, translates ssh/scp targeting stub-pod into local ops
    def _stub_subprocess_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return subprocess.run(cmd, **kwargs)
        if cmd[0] == "scp":
            src, dst = cmd[-2], cmd[-1]
            if ":" in dst and not dst.startswith("/"):
                rem_path = Path(dst.split(":", 1)[1])
                rem_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, rem_path)
            elif ":" in src and not src.startswith("/"):
                rem_path = Path(src.split(":", 1)[1])
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(rem_path, dst)
            else:
                shutil.copy2(src, dst)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "ssh":
            remote_cmd = cmd[-1]
            return subprocess.run(
                ["bash", "-lc", remote_cmd],
                input=kwargs.get("input"),
                capture_output=True,
                text=True,
                timeout=kwargs.get("timeout", 120),
            )
        return subprocess.run(cmd, **kwargs)

    # Stub runpodctl returning our stub pod
    deleted_pods: List[str] = []
    active_pods: List[dict[str, str]] = []

    def _stub_runpod_cli(args: List[str], env: Optional[dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["pod", "list"]:
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(active_pods), stderr="")
        if args[:2] == ["gpu", "list"]:
            return subprocess.CompletedProcess(
                args, 0,
                stdout=json.dumps([{"gpuId": "NVIDIA A100-SXM4-80GB", "available": True, "secureCloud": True, "stockStatus": "High", "securePricePerHr": 2.19}]),
                stderr="",
            )
        if args[:2] == ["pod", "create"]:
            active_pods.append({"id": "stubpod_v111"})
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"id": "stubpod_v111"}), stderr="")
        if args[:2] == ["ssh", "info"]:
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"ip": "127.0.0.1", "port": 22, "user": "root"}), stderr="")
        if args[:2] == ["pod", "delete"]:
            deleted_pods.append(args[2])
            active_pods.clear()
            return subprocess.CompletedProcess(args, 0, stdout="{}", stderr="")
        raise AssertionError(f"Unexpected runpodctl args: {args}")

    rem_repo = str(pod_root / "workspace/armstrong")
    rem_out = str(pod_root / "workspace/out/6a_detector_shootout")
    rem_vdir = str(pod_root / "vault")
    rem_tok = str(pod_root / "cfg/hf_token")
    rem_vkey = str(pod_root / "cfg/vault_v2_key")
    rem_nvme = str(pod_root / "nvme_cache")

    remote_script = s20.build_remote_execution_script(
        runner_script="scripts/34_run_phase6_audit_pod.py",
        substage="6a_detector_shootout",
        extra_substage_args=("--mini-smoke",),
        vault_partition="A",
        remote_python=sys.executable,
        remote_repo_dir=rem_repo,
        remote_output_dir=rem_out,
        remote_vault_dir=rem_vdir,
        remote_vault_key_file=rem_vkey,
        remote_vault_manifest=str(tv["manifest"]),
        remote_token_file=rem_tok,
        nvme_cache_dir=rem_nvme,
        min_throughput_mb_s=0.0,
        require_cuda=False,
    )

    runner = s20.build_live_ssh_remote_runner(
        runpod_cli=_stub_runpod_cli,
        sub_env={"RUNPOD_API_KEY": "rpa_stub_test_00000000000000000000", "HF_TOKEN": "hf_stub_test_00000000000000000000"},
        hf_token="hf_stub_test_00000000000000000000",
        local_output_dir=local_out,
        max_runtime_sec=180,
        vault_partition="A",
        clean_data_dir=tv["data_dir"],
        vault_dir=tv["vault_dir"],
        vault_key_file=tv["key_file"],
        vault_manifest_path=tv["manifest"],
        remote_repo_dir=rem_repo,
        remote_output_dir=rem_out,
        remote_vault_dir=rem_vdir,
        remote_token_file=rem_tok,
        remote_vault_key_file=rem_vkey,
        ssh_ready_timeout_sec=15,
        ssh_poll_interval_sec=0.05,
        subprocess_run=_stub_subprocess_run,
        repo_root=REPO_ROOT,
    )

    rep = s20.run_cloud_driver(
        runner_script="scripts/34_run_phase6_audit_pod.py",
        substage="6a_detector_shootout",
        extra_substage_args=("--mini-smoke",),
        vault_partition="A",
        clean_data_dir=tv["data_dir"],
        vault_dir=tv["vault_dir"],
        vault_key_file=tv["key_file"],
        vault_manifest_path=tv["manifest"],
        output_dir=local_out,
        dry_run=False,
        runpod_cli=_stub_runpod_cli,
        remote_runner=lambda pod_id, _default_script: runner(pod_id, remote_script),
        env={"RUNPOD_API_KEY": "rpa_stub_test_00000000000000000000", "HF_TOKEN": "hf_stub_test_00000000000000000000"},
    )

    assert rep["status"] == "COMPLETED"
    assert rep["pod_deleted"] is True
    assert deleted_pods == ["stubpod_v111"]
    assert rep["secret_scan_clean"] is True
    # Verify ONLY vault_v2_a.enc was uploaded — NEVER vault_v2_b.enc!
    assert (Path(rem_vdir) / "vault_v2_a.enc").is_file()
    assert not (Path(rem_vdir) / "vault_v2_b.enc").exists()
    # Verify untracked data/clean_v110 arrived on stub pod
    assert (Path(rem_repo) / "data/clean_v110/d_test.jsonl").is_file()
    # Verify secrets were shredded on stub pod after run
    assert not Path(rem_tok).exists()
    assert not Path(rem_vkey).exists()
    # Verify transcripts & summary were downloaded with SHA-256 verification
    dl = rep["remote_result"]["download"]
    dl_files = {f["filename"] for f in dl["verified_files"]}
    assert "detector_shootout_iii_winner_summary.json" in dl_files
    assert "detector_iii_winner_d_test_transcripts.jsonl" in dl_files
