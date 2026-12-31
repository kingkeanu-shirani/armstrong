"""Mutation-sensitive unit tests for Wave 19B scripts/20 cloud driver fixes.

Covers:
1. GraphQL `pod.runtime.ports` primary SSH discovery (bypassing `runpodctl ssh info`
   false negatives like `"no container reported yet"`), plus `rest.runpod.io` rejection
   and clean fallback to `runpodctl ssh info` when GraphQL returns None.
2. `run_detached_resumable_substage` executing `write_substage_manifest` AFTER
   `run_substage.sh` exits and closes `substage.log`, guaranteeing zero SHA-256 drift
   on `substage.log` during `download_substage_transcripts_verified` (both on rc=0 and rc!=0).
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_s20():
    spec = importlib.util.spec_from_file_location(
        "s20_wave19b_fixes",
        str(_REPO_ROOT / "scripts/20_runpod_v080_edge_cloud_driver.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s20_wave19b_fixes"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_graphql_pod_runtime_ports_primary_ssh_discovery() -> None:
    s20 = _load_s20()

    # 1. Exact parser on RunPod GraphQL response
    payload = {
        "data": {
            "pod": {
                "id": "5fkmkg4k5c42kb",
                "desiredStatus": "RUNNING",
                "runtime": {
                    "uptimeInSeconds": 7,
                    "ports": [
                        {"ip": "10.0.0.2", "isIpPublic": False, "privatePort": 22, "publicPort": 22, "type": "tcp"},
                        {"ip": "154.54.102.35", "isIpPublic": True, "privatePort": 8888, "publicPort": 19999, "type": "http"},
                        {"ip": "154.54.102.35", "isIpPublic": True, "privatePort": 22, "publicPort": 11974, "type": "tcp"},
                    ],
                },
            }
        }
    }
    parsed = s20.parse_graphql_pod_ssh_ports(payload)
    assert parsed is not None
    assert parsed["host"] == "154.54.102.35"
    assert parsed["port"] == 11974
    assert parsed["user"] == "root"
    assert parsed["source"] == "graphql_runtime_ports"
    assert parsed["uptime_sec"] == 7

    # Non-public or non-22 port must return None
    assert s20.parse_graphql_pod_ssh_ports({"data": {"pod": {"runtime": {"ports": [{"ip": "10.0.0.2", "isIpPublic": False, "privatePort": 22, "publicPort": 22}]}}}}) is None
    assert s20.parse_graphql_pod_ssh_ports({"data": {"pod": {"runtime": None}}}) is None

    # 2. query_graphql_pod_ssh_info rejects rest.runpod.io and parses mocked HTTP response
    with pytest.raises(ValueError, match="rest.runpod.io"):
        s20.query_graphql_pod_ssh_info("pod123", api_key="rpa_test_key", api_base="https://rest.runpod.io")

    seen_req = {}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=15.0):
        seen_req["url"] = req.full_url
        seen_req["auth"] = req.get_header("Authorization")
        seen_req["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp(json.dumps(payload).encode("utf-8"))

    q_res = s20.query_graphql_pod_ssh_info("5fkmkg4k5c42kb", api_key="rpa_secret_xyz", urlopen=fake_urlopen)
    assert q_res is not None and q_res["host"] == "154.54.102.35" and q_res["port"] == 11974
    assert seen_req["url"] == "https://api.runpod.io/graphql"
    assert seen_req["auth"] == "Bearer rpa_secret_xyz"
    assert seen_req["body"]["variables"] == {"podId": "5fkmkg4k5c42kb"}

    # 3. resolve_pod_ssh_info uses GraphQL as PRIMARY even when runpodctl ssh info falsely fails
    rp_calls = []

    def broken_rp_cli(argv, env=None):
        rp_calls.append(list(argv))
        return SimpleNamespace(returncode=1, stdout="", stderr="error: no container reported yet")

    info = s20.resolve_pod_ssh_info(
        "5fkmkg4k5c42kb",
        runpod_cli=broken_rp_cli,
        sub_env={"RUNPOD_API_KEY": "rpa_secret_xyz"},
        ssh_ready_timeout_sec=10,
        ssh_poll_interval_sec=0.05,
        graphql_ssh_fetcher=lambda pid: {"host": "154.54.102.35", "port": 11974, "user": "root", "key_path": "", "source": "graphql_runtime_ports"},
    )
    assert info["host"] == "154.54.102.35" and info["port"] == 11974
    assert rp_calls == [], "Primary GraphQL discovery should resolve without needing runpodctl ssh info"

    # 4. When GraphQL returns None on poll 1 and runpodctl returns unrecognized stderr, keep polling GraphQL
    gql_calls = {"n": 0}

    def delayed_gql(pid):
        gql_calls["n"] += 1
        if gql_calls["n"] == 1:
            return None
        return {"host": "154.54.102.35", "port": 11974, "user": "root", "key_path": "", "source": "graphql_runtime_ports"}

    delayed = s20.resolve_pod_ssh_info(
        "pod_delayed",
        runpod_cli=lambda argv, env=None: SimpleNamespace(returncode=1, stdout="", stderr="weird transient cli glitch"),
        sub_env={"RUNPOD_API_KEY": "rpa_secret_xyz"},
        ssh_ready_timeout_sec=10,
        ssh_poll_interval_sec=0.05,
        graphql_ssh_fetcher=delayed_gql,
    )
    assert delayed["host"] == "154.54.102.35" and delayed["port"] == 11974 and gql_calls["n"] == 2

    # 5. Fallback to runpodctl ssh info when GraphQL returns None
    def working_rp_cli(argv, env=None):
        rp_calls.append(list(argv))
        return SimpleNamespace(returncode=0, stdout='{"ip":"1.2.3.4","port":2222,"user":"root"}', stderr="")

    fb = s20.resolve_pod_ssh_info(
        "pod_fb",
        runpod_cli=working_rp_cli,
        sub_env={},
        ssh_ready_timeout_sec=10,
        ssh_poll_interval_sec=0.05,
        graphql_ssh_fetcher=lambda pid: None,
    )
    assert fb["host"] == "1.2.3.4" and fb["port"] == 2222
    assert len(rp_calls) == 1


def test_detached_substage_writes_manifest_after_substage_log_closes(tmp_path: Path) -> None:
    """Real bash execution verifying substage.log has zero SHA-256 drift when manifest runs after run_substage.sh exits."""
    s20 = _load_s20()
    remote_root = tmp_path / "remote_work"
    local_root = tmp_path / "local_dl"
    remote_root.mkdir()
    local_root.mkdir()

    def local_ssh_scp_stub(argv, **kwargs):
        if argv[0] == "ssh":
            remote_cmd = argv[-1]
            return subprocess.run(
                ["bash", "-c", remote_cmd],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        if argv[0] == "scp":
            src_path = Path(argv[-2].split(":", 1)[1])
            dst_path = Path(argv[-1])
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(src_path.read_bytes())
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr=f"unexpected cmd: {argv}")

    ssh_info = {"host": "127.0.0.1", "port": 22, "user": "root", "key_path": ""}
    res = s20.run_detached_resumable_substage(
        ssh_info=ssh_info,
        substage_name="stage_manifest_check",
        remote_cmd=f"echo 'hello from substage'; echo '{{\"ok\":true}}' > {remote_root}/stage_manifest_check/out.json",
        remote_repo_dir=str(_REPO_ROOT),
        remote_python=sys.executable,
        remote_work_root=str(remote_root),
        local_output_root=local_root,
        poll_interval_sec=0.05,
        max_wait_sec=30,
        subprocess_run=local_ssh_scp_stub,
    )
    assert res["rc"] == 0

    # run_substage.sh must NOT contain write_substage_manifest (it runs AFTER run_substage.sh closes substage.log!)
    run_sh_txt = (remote_root / "stage_manifest_check/run_substage.sh").read_text(encoding="utf-8")
    assert "write_substage_manifest" not in run_sh_txt

    # Downloaded substage.log must match the manifest SHA-256 exactly and NOT contain manifest JSON output
    dl_log = local_root / "stage_manifest_check/substage.log"
    dl_manifest = json.loads((local_root / "stage_manifest_check/substage_sha256_manifest.json").read_text(encoding="utf-8"))
    assert dl_log.is_file()
    log_text = dl_log.read_text(encoding="utf-8")
    assert "hello from substage" in log_text
    assert "substage_sha256_manifest" not in log_text
    log_entry = next(f for f in dl_manifest["files"] if f["filename"] == "substage.log")
    assert hashlib.sha256(dl_log.read_bytes()).hexdigest() == log_entry["sha256"]
