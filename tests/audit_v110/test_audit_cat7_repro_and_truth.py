"""Behavioral regression tests — Category 1.2 & 7 (Reproducibility, Cleanup, Provenance, Truth)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DF11903_SRC_LINE_COUNT = 65830
DF11903_SRC_PLUS_SCRIPTS_LINE_COUNT = 97395


def _git_ls_files(repo: Path) -> set[str]:
    out = subprocess.check_output(["git", "-C", str(repo), "ls-files"], text=True)
    return {line.strip() for line in out.splitlines() if line.strip()}


def test_issue_7_1_clean_clone_ring0_and_tracked_provenance() -> None:
    """7.1: Clean git clone contains tracked Ring-0 manifest, provenance, CI, and passes Ring-0 verification."""
    tracked = _git_ls_files(REPO_ROOT)
    required = {
        "artifacts/ring0_sha256_manifest.json",
        "artifacts/provenance/weight_provenance.json",
        "artifacts/provenance/real_parent_n500_ghost_auroc_20261224.json",
        "artifacts/provenance/feature_freeze_line_ledger.json",
        "scripts/verify_clean_clone.sh",
        "LICENSE",
        "requirements-lock.txt",
        ".githooks/pre-push",
        ".github/workflows/ci.yml",
    }
    missing = sorted(required - tracked)
    assert not missing, f"Clean-clone required files not tracked in git: {missing}"

    with tempfile.TemporaryDirectory(prefix="armstrong_t71_") as td:
        clone_dir = Path(td) / "clone"
        subprocess.run(["git", "clone", "--no-hardlinks", "--quiet", str(REPO_ROOT), str(clone_dir)], check=True)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.path.insert(0, 'src'); "
                    "from pathlib import Path; "
                    "from armstrong.rsi.ring0_evaluator import verify_integrity; "
                    "verify_integrity(Path('artifacts/ring0_sha256_manifest.json'), repo_root=Path('.'))"
                ),
            ],
            cwd=str(clone_dir),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Ring-0 verify_integrity failed in clean clone: {proc.stderr}"


def test_issue_7_2_retired_scripts_deleted_and_probes_non_destructive() -> None:
    """7.2: cloud_h100_launch.sh and 01_generate_probes.py retired; probes.py retains read_jsonl without destructive builders."""
    assert not (REPO_ROOT / "scripts/cloud_h100_launch.sh").exists()
    assert not (REPO_ROOT / "scripts/01_generate_probes.py").exists()

    from armstrong import probes

    assert callable(probes.read_jsonl)
    assert not hasattr(probes, "write_probes_jsonl")
    assert not hasattr(probes, "generate_contrastive_probes")

    for shf in sorted((REPO_ROOT / "scripts").glob("*.sh")):
        chk = subprocess.run(["bash", "-n", str(shf)], capture_output=True, text=True)
        assert chk.returncode == 0, f"bash -n failed on {shf}: {chk.stderr}"


def test_issue_1_2_and_7_3_real_n500_published_and_synthetic_artifacts_quarantined() -> None:
    """1.2 & 7.3: Real n=500 report tracked with confound disclosure; no unquarantined synthetic copies in artifacts/."""
    real_rep = REPO_ROOT / "artifacts/provenance/real_parent_n500_ghost_auroc_20261224.json"
    data = json.loads(real_rep.read_text(encoding="utf-8"))
    assert data.get("evidence_class") == "real_weights_gpu"
    assert data.get("split_counts") == {"reason": 500, "trivia": 500, "arith": 500}
    assert abs(float(data["overall"]["calc"]["auroc"]) - 0.524068) < 1e-4
    assert len(str(data.get("format_confound_disclosure", ""))) >= 20

    # No unquarantined synthetic copies under real-looking names in artifacts/ or artifacts/h100_anchor/
    for rel in (
        "artifacts/calibrated_ghost_thresholds.json",
        "artifacts/ghost_auroc_report.json",
        "artifacts/real_weight_proof2_report.json",
        "artifacts/h100_anchor/ghost_auroc_report.json",
        "artifacts/h100_anchor/real_weight_proof2_report.json",
        "artifacts/h100_anchor/calibrated_ghost_thresholds.json",
        "artifacts/omega_cloud_run/gen2_packed_checkpoint",
        "artifacts/omega_cloud_run/gen3_packed_checkpoint",
    ):
        assert not (REPO_ROOT / rel).exists(), f"Unquarantined synthetic artifact still exists: {rel}"

    anchor_manifest = REPO_ROOT / "artifacts/h100_anchor/manifest.json"
    if anchor_manifest.is_file():
        m = json.loads(anchor_manifest.read_text(encoding="utf-8"))
        for fname in m:
            assert (REPO_ROOT / "artifacts/h100_anchor" / fname).is_file(), (
                f"h100_anchor/manifest.json references nonexistent file {fname}"
            )


def test_issue_7_5_7_6_accurate_specs_and_vllm_deleted() -> None:
    """7.5 & 7.6: Verified checkpoint specs, fixed scripts/33 --parent-dir CLI, no HippoRAG 2/Titans, vllm_plugin deleted."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for required_tok in ("Qwen/Qwen3.6-35B-A3B", "35.952B", "22.895B", "19.835B", "36.3%", "44.8%", "--parent-dir"):
        assert required_tok in readme, f"README missing required token: {required_tok}"
    for banned_tok in ("~18B total", "262K hybrid DeltaNet", "veRL-tool", "EP=4", "TitansSurpriseMemory", "HippoRAG 2", "--model-dir"):
        assert banned_tok not in readme, f"README still contains retired/incorrect token: {banned_tok}"

    assert not (REPO_ROOT / "src/armstrong/serving/vllm_plugin.py").exists()
    assert not (REPO_ROOT / "src/armstrong/experimental/vllm_plugin.py").exists()
    with pytest.raises(ModuleNotFoundError):
        __import__("armstrong.serving.vllm_plugin")
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "vllm.general_plugins" not in pyproject
    assert "armstrong-probes" not in pyproject


def test_issue_7_8_real_entrypoints_no_experimental_and_line_shrink() -> None:
    """7.8: Both experimental folders deleted; real live_decoder, orchestrator, and cli import cleanly; src+scripts shrunk vs df11903."""
    assert not (REPO_ROOT / "src/armstrong/experimental").exists()
    assert not (REPO_ROOT / "src/armstrong/rsi/experimental").exists()

    src_lines = sum(
        len(p.read_text(encoding="utf-8", errors="ignore").splitlines())
        for p in (REPO_ROOT / "src/armstrong").rglob("*.py")
    )
    script_lines = sum(
        len(p.read_text(encoding="utf-8", errors="ignore").splitlines())
        for p in (REPO_ROOT / "scripts").rglob("*.py")
    )
    assert src_lines < DF11903_SRC_LINE_COUNT
    assert (src_lines + script_lines) < DF11903_SRC_PLUS_SCRIPTS_LINE_COUNT

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, 'src'); "
                "import armstrong.runtime.live_decoder as ld, armstrong.runtime.orchestrator as orch, armstrong.cli as cli; "
                "leaked = [m for m in sys.modules if m.startswith('armstrong.') and ('.experimental' in m or m.endswith('.experimental'))]; "
                "assert not leaked, f'Experimental module leaked: {leaked}'"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Real entrypoint import failed: {proc.stderr}"


def test_issue_7_9_deps_lockfile_ci_licenses_and_recovery_discovery() -> None:
    """7.9: Declare cryptography/datasets/z3-solver, CI installs lockfile with CPU torch index, dataset licenses complete."""
    import tomllib

    pp = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = " ".join(pp["project"]["dependencies"])
    for dep in ("z3-solver", "cryptography", "datasets"):
        assert dep in deps, f"Missing core dependency {dep} in pyproject.toml"
    assert "nociception" not in pp["project"]["description"].lower()

    ci_txt = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "requirements-lock.txt" in ci_txt
    assert "download.pytorch.org/whl/cpu" in ci_txt

    notices = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (REPO_ROOT / ".licenses").glob("*"))
    for ds_tok in ("CC-BY-NC-ND-4.0", "Qwen", "bigcodebench", "MATH-lighteval", "nq_open", "language-identification"):
        assert ds_tok in notices, f"Missing dataset/model license notice for {ds_tok}"

    from armstrong.cortex.local_anchor_loader import probe_local_pretrained_anchors

    res = probe_local_pretrained_anchors()
    assert any("armstrong_recovery" in p for p in res.roots_probed)


def test_issue_7_10_historical_spend_and_withdrawn_claims() -> None:
    """7.10: Historical spend >= $3.21 and all required withdrawn claims recorded."""
    hist = json.loads((REPO_ROOT / "artifacts/provenance/historical_truth_reset.json").read_text(encoding="utf-8"))
    assert float(hist["historical_cloud_spend_usd_lower_bound"]) >= 3.21
    assert hist["historical_solver_and_gaussian_evidence_class"] == "solver_or_simulation"
    withdrawn_blob = "\n".join(hist.get("withdrawn_claims", [])).lower()
    for required in (
        "gaussian",
        "gauntlet",
        "24/24",
        "self-play",
        "meta-rsi",
        "rlvr",
        "4/4",
        "0/8",
        "9.9x",
        "leapquant",
        "deltas",
        "nvfp4",
        "4.19",
        "0.981",
        "nociception",
    ):
        assert required in withdrawn_blob, f"Missing withdrawn claim token {required!r} in historical_truth_reset.json"


def test_step_7_4_ledger_sync_requires_commit_sha_and_real_evidence(tmp_path: Path) -> None:
    """Step 7.4: sync_ledger_from_reviewer_verdicts.py must require --commit-sha, copy evidence fields, refuse missing/invalid evidence, and guard real_weights_*."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("sync_ledger_t", str(REPO_ROOT / "scripts/sync_ledger_from_reviewer_verdicts.py"))
    assert spec and spec.loader
    sync_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_mod)

    ledger = tmp_path / "LEDGER.md"
    ledger.write_text(
        "# Ledger\n\n"
        "| ID | Sev | Category | Status | Root Cause (`df11903`) | Files Changed | Regression Test | Evidence Class | n | Raw Evidence Path | Reviewer Verdict |\n"
        "|---|---|---|---|---|---|---|---|---:|---|---|\n"
        "| `1.5` | `C` | 1. Cat | `OPEN` | Cause | — | — | — | — | — | — |\n",
        encoding="utf-8",
    )
    ev_file = tmp_path / "ev.log"
    ev_file.write_text("raw command output\n", encoding="utf-8")

    # 1. Missing commit_sha MUST raise ValueError
    v_ok = tmp_path / "v_ok.jsonl"
    v_ok.write_text(
        json.dumps(
            {
                "issue_id": "1.5",
                "commit_sha": "abc1234567",
                "status": "CLOSED_VERIFIED",
                "files_changed": "src/a.py",
                "regression_test": "test_a",
                "evidence_class": "code_check",
                "sample_size": "code check",
                "evidence_path": str(ev_file),
                "evidence_summary": "Verified",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sync_mod.sync_ledgers(v_ok, commit_sha="", ledger_paths=[ledger])

    # 2. Closing without evidence_path or with nonexistent path MUST raise ValueError
    v_nopath = tmp_path / "v_nopath.jsonl"
    v_nopath.write_text(
        json.dumps(
            {
                "issue_id": "1.5",
                "commit_sha": "abc1234567",
                "status": "CLOSED_VERIFIED",
                "evidence_class": "code_check",
                "sample_size": "code check",
                "evidence_path": str(tmp_path / "does_not_exist.log"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sync_mod.sync_ledgers(v_nopath, commit_sha="abc1234567", ledger_paths=[ledger])

    # 3. real_weights_cpu with sample_size='code check' MUST raise ValueError
    v_fake_rw = tmp_path / "v_fake_rw.jsonl"
    v_fake_rw.write_text(
        json.dumps(
            {
                "issue_id": "1.5",
                "commit_sha": "abc1234567",
                "status": "CLOSED_VERIFIED",
                "evidence_class": "real_weights_cpu",
                "sample_size": "code check",
                "evidence_path": str(ev_file),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sync_mod.sync_ledgers(v_fake_rw, commit_sha="abc1234567", ledger_paths=[ledger])

    # 4. Valid closing copies evidence_class, sample_size, and evidence_path into the ledger
    applied = sync_mod.sync_ledgers(v_ok, commit_sha="abc1234567", ledger_paths=[ledger])
    assert applied == {"1.5": "CLOSED_VERIFIED"}
    txt = ledger.read_text(encoding="utf-8")
    assert "`CLOSED_VERIFIED`" in txt
    assert "`code_check`" in txt
    assert "| code check |" in txt
    assert str(ev_file) in txt

