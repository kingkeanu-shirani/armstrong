"""Phase 1 failing-first regression tests (Issues 1.2, 5.6, 7.1, 7.2, 7.3, 7.5, 7.6, 7.8, 7.9, 7.10).

Every test is self-contained and runnable on parent commit df11903 (failing for the exact
audit defect) as well as on the remediated commit inside a read-only clean clone (passing).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
DF11903_SRC_LINE_COUNT = 65830


def _git_ls_files(repo: Path) -> set[str]:
    out = subprocess.check_output(["git", "-C", str(repo), "ls-files"], text=True)
    return {line.strip() for line in out.splitlines() if line.strip()}


def test_issue_7_1_clean_clone_ring0_and_tracked_provenance() -> None:
    """7.1: Clean git clone must contain tracked Ring-0 manifest, provenance, CI, and pass Ring-0."""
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
        subprocess.run(
            ["git", "clone", "--no-hardlinks", "--quiet", str(REPO_ROOT), str(clone_dir)],
            check=True,
        )
        manifest = clone_dir / "artifacts/ring0_sha256_manifest.json"
        assert manifest.is_file(), "Ring-0 manifest missing inside fresh clean git clone"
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


def test_issue_7_2_cloud_h100_launch_syntax_and_readme_no_synthetic_probe_overwrite() -> None:
    """7.2: cloud_h100_launch.sh must not have orphaned lines 61-65 (exit 127) and README must not overwrite probes."""
    script_path = REPO_ROOT / "scripts/cloud_h100_launch.sh"
    src = script_path.read_text(encoding="utf-8")
    bash_chk = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True)
    assert bash_chk.returncode == 0, f"bash -n failed: {bash_chk.stderr}"
    # Orphaned --probes-dir line at column start causes bash exit 127 after Step 2
    orphaned = [
        (i, ln)
        for i, ln in enumerate(src.splitlines(), start=1)
        if re.match(r"^\s*--probes-dir\b", ln)
        and i > 1
        and not src.splitlines()[i - 2].rstrip().endswith("\\")
    ]
    assert not orphaned, f"Orphaned duplicated CLI line(s) in cloud_h100_launch.sh: {orphaned}"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    # Quickstart must not invoke 01_generate_probes.py into --out-dir probes without --real-hf/clean dir
    bad_cmd = re.search(
        r"01_generate_probes\.py[^\n]*--out-dir\s+probes\b(?![^\n]*--real-hf)",
        readme,
    )
    assert bad_cmd is None, (
        f"README quickstart overwrites probes/ with synthetic 4-template probes: {bad_cmd.group(0)}"
    )


def test_issue_1_2_and_7_3_real_n500_published_and_synthetic_h100_anchor_quarantined() -> None:
    """1.2 & 7.3: Real 40L n=500 report must be tracked with format-confound disclosure; synthetic h100_anchor quarantined."""
    real_rep = REPO_ROOT / "artifacts/provenance/real_parent_n500_ghost_auroc_20261224.json"
    assert real_rep.is_file(), "Real n=500 parent ghost AUROC report is missing from artifacts/provenance/"
    data = json.loads(real_rep.read_text(encoding="utf-8"))
    assert data.get("evidence_class") == "real_weights_gpu", f"Expected evidence_class=real_weights_gpu, got {data.get('evidence_class')}"
    split_counts = data.get("split_counts", {})
    assert split_counts.get("reason") == 500 and split_counts.get("arith") == 500 and split_counts.get("trivia") == 500
    calc_auroc = float(data["overall"]["calc"]["auroc"])
    assert abs(calc_auroc - 0.524068) < 1e-4, f"Unexpected calc AUROC: {calc_auroc}"
    assert "format_confound_disclosure" in data and len(str(data["format_confound_disclosure"])) >= 20

    anchor_dir = REPO_ROOT / "artifacts/h100_anchor"
    if anchor_dir.is_dir():
        for banned_name in (
            "ghost_auroc_report.json",
            "real_weight_proof2_report.json",
            "calibrated_ghost_thresholds.json",
        ):
            assert not (anchor_dir / banned_name).exists(), (
                f"Unquarantined synthetic CPU smoke file still present: artifacts/h100_anchor/{banned_name}"
            )


def test_issue_5_6_withdrawn_22b_419gib_and_397gib_claims() -> None:
    """5.6: Withdraw 4.19 GiB / 3.97 GiB '22B' claims; label unpruned-22.895B projections honestly."""
    dossier_src = (REPO_ROOT / "scripts/24_generate_noon_executive_dossier.py").read_text(encoding="utf-8")
    assert "4.1941" not in dossier_src and "4.19 GiB" not in dossier_src, (
        "scripts/24 still emits withdrawn 4.19 GiB '22B' claim assuming unperformed 42% expert cut"
    )
    assert "3.97 GiB" not in dossier_src, (
        "scripts/24 still emits withdrawn 3.97 GiB '22B' claim assuming unperformed 42% expert cut"
    )
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "4.19 GiB" not in readme and "3.97 GiB" not in readme


def test_issue_7_5_and_7_6_accurate_specs_and_vllm_quarantined() -> None:
    """7.5 & 7.6: Accurate 35.952B/22.895B/19.835B specs; withdraw unverified ~18B/262K/veRL; quarantine vllm_plugin."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for required_tok in ("Qwen/Qwen3.6-35B-A3B", "35.952B", "22.895B", "19.835B", "36.3%", "44.8%"):
        assert required_tok in readme, f"README missing accurate verified spec token: {required_tok}"
    for withdrawn_tok in ("~18B total", "262K hybrid DeltaNet KV cache", "veRL-tool", "EP=4"):
        assert withdrawn_tok not in readme, f"README still contains unverified withdrawn claim: {withdrawn_tok}"

    assert not (REPO_ROOT / "src/armstrong/serving/vllm_plugin.py").exists(), (
        "Unverified vllm_plugin.py must be moved out of src/armstrong/serving/ into src/armstrong/experimental/"
    )
    assert (REPO_ROOT / "src/armstrong/experimental/vllm_plugin.py").is_file(), (
        "vllm_plugin.py must exist under src/armstrong/experimental/"
    )


def test_issue_7_8_feature_freeze_experimental_quarantine_and_line_shrink() -> None:
    """7.8: Default package imports load zero experimental modules; non-experimental src/armstrong shrinks vs df11903."""
    exp_dir = REPO_ROOT / "src/armstrong/experimental"
    assert exp_dir.is_dir(), "src/armstrong/experimental/ directory missing (Feature Freeze 7.8)"

    # Count non-experimental Python lines under src/armstrong/
    prod_lines = 0
    for pyf in (REPO_ROOT / "src/armstrong").rglob("*.py"):
        rel_parts = pyf.relative_to(REPO_ROOT / "src/armstrong").parts
        if "experimental" in rel_parts:
            continue
        prod_lines += len(pyf.read_text(encoding="utf-8", errors="ignore").splitlines())
    assert prod_lines < DF11903_SRC_LINE_COUNT, (
        f"Default-imported production src/armstrong lines ({prod_lines}) did not shrink below df11903 ({DF11903_SRC_LINE_COUNT})"
    )

    # Fresh interpreter check: importing default packages loads zero experimental modules
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, 'src'); "
                "import armstrong, armstrong.cortex, armstrong.runtime, armstrong.subcortical, "
                "armstrong.rsi, armstrong.memory, armstrong.training, armstrong.cerebellum; "
                "leaked = [m for m in sys.modules if '.experimental' in m]; "
                "assert not leaked, f'Default import loaded experimental modules: {leaked}'"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Default import check failed: {proc.stderr}"

    ledger_path = REPO_ROOT / "artifacts/provenance/feature_freeze_line_ledger.json"
    assert ledger_path.is_file(), "Missing artifacts/provenance/feature_freeze_line_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert int(ledger["after"]["default_prod_lines"]) < int(ledger["before_df11903"]["default_prod_lines"])


def test_issue_7_9_version_deps_license_ci_and_recovery_discovery() -> None:
    """7.9: Unified version 1.1.0a0, z3-solver in core deps, lockfile, LICENSE, notices, ~/armstrong_recovery discovery."""
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.1.0a0"' in pyproject, "pyproject.toml version must be unified to 1.1.0a0"
    deps_block = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert "z3-solver" in deps_block, "z3-solver must be listed in core [project].dependencies"

    init_src = (REPO_ROOT / "src/armstrong/__init__.py").read_text(encoding="utf-8")
    assert '1.1.0a0' in init_src, "armstrong.__version__ must match 1.1.0a0"
    assert (REPO_ROOT / "LICENSE").is_file(), "Root LICENSE (Apache-2.0) missing"
    assert (REPO_ROOT / "requirements-lock.txt").is_file(), "Pinned requirements-lock.txt missing"
    assert (REPO_ROOT / ".github/workflows/ci.yml").is_file(), "CI workflow missing"
    assert (REPO_ROOT / ".githooks/pre-push").is_file(), "Pre-push hook missing"

    notices_dir = REPO_ROOT / ".licenses"
    assert notices_dir.is_dir(), ".licenses/ notices directory missing"
    notices_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in notices_dir.glob("*"))
    assert "CC-BY-NC-ND-4.0" in notices_text, "GSM-Symbolic CC-BY-NC-ND-4.0 non-commercial status not documented"
    assert "Qwen" in notices_text, "Qwen base model license notice missing"

    loader_src = (REPO_ROOT / "src/armstrong/cortex/local_anchor_loader.py").read_text(encoding="utf-8")
    assert "armstrong_recovery" in loader_src, "local_anchor_loader.py does not search ~/armstrong_recovery"


def test_issue_7_10_historical_spend_and_solver_evidence_class() -> None:
    """7.10: Record historical cloud spend >= $3.21 and tag historical solver/synthetic scores as solver_or_simulation."""
    hist_path = REPO_ROOT / "artifacts/provenance/historical_truth_reset.json"
    assert hist_path.is_file(), "Missing tracked artifacts/provenance/historical_truth_reset.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    assert float(hist["historical_cloud_spend_usd_lower_bound"]) >= 3.21
    assert hist["historical_solver_and_gaussian_evidence_class"] == "solver_or_simulation"
    assert any("2.93" in str(item) for item in hist.get("spend_breakdown", []))
    assert any("0.2768" in str(item) for item in hist.get("spend_breakdown", []))
