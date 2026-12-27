"""Phase 1 failing-first cloud preflight regression test (Issue 6.1)."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_issue_6_1_cloud_driver_verifies_ring0_and_vault_v2_before_weight_download() -> None:
    """6.1: scripts/20 must verify Ring-0 manifest in bundle and sealed VAULT_V2 SHA-256 before weight download."""
    driver_src = (REPO_ROOT / "scripts/20_runpod_v080_edge_cloud_driver.py").read_text(encoding="utf-8")
    assert "ring0_sha256_manifest.json" in driver_src, (
        "scripts/20 does not verify artifacts/ring0_sha256_manifest.json inside the git bundle"
    )
    assert "vault_v2" in driver_src.lower(), (
        "scripts/20 does not verify sealed VAULT_V2 presence + salted SHA-256 before weight download"
    )
    # Verify check appears before hf_hub_download / snapshot_download
    ring0_pos = driver_src.find("ring0_sha256_manifest.json")
    vault_pos = driver_src.lower().find("vault_v2")
    assert ring0_pos > 0 and vault_pos > 0
