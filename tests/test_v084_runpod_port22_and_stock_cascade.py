"""Tests for Project Armstrong v0.8.4: RunPod v3.2 port-22 template mapping,
>=140 GB disk sizing, High-stock-first 80 GB GPU cascade, stalled-pod deletion
between multi-SKU retries, < $5.00 remaining watchdog, and overnight continuity fallback hook."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python") if (REPO_ROOT / ".venv" / "bin" / "python").is_file() else sys.executable
SCRIPT_20 = REPO_ROOT / "scripts" / "20_runpod_v080_edge_cloud_driver.py"


def _load_s20():
    spec = importlib.util.spec_from_file_location("armstrong_s20_v084_test", str(SCRIPT_20))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_s20_v084_test"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeHf:
    def __init__(self, used_gb_dec: float = 91.7127, remote_gb_dec: float = 4.5034) -> None:
        self.used_gb_dec = used_gb_dec
        self.remote_gb_dec = remote_gb_dec

    def list_models(self, author: str):
        return [SimpleNamespace(id=f"{author}/armstrong-18b-a3b-brodmann-v070-rsi", private=True)]

    def list_repo_tree(self, repo_id: str, repo_type: str = "model", recursive: bool = True):
        gb_dec = 1_000_000_000.0
        if "v070-rsi" in repo_id:
            return [SimpleNamespace(path="model.safetensors", size=int(self.used_gb_dec * gb_dec))]
        return [SimpleNamespace(path="model.safetensors", size=int(self.remote_gb_dec * gb_dec))]


class TestV084RunPodPort22AndStockCascade(unittest.TestCase):
    def setUp(self) -> None:
        self.s20 = _load_s20()

    def _make_fake_home(self, root: Path) -> Path:
        home = root / "home"
        sec = home / ".config" / "armstrong"
        sec.mkdir(parents=True, exist_ok=True)
        env_file = sec / "cloud_secrets.env"
        env_file.write_text(
            "RUNPOD_API_KEY=rpa_testsecretvalue1234567890\n"
            "HF_TOKEN=hf_testsecretvalue1234567890abc\n",
            encoding="utf-8",
        )
        os.chmod(env_file, 0o600)
        return home

    def test_build_pod_create_cmd_template_ports_disk_and_fallback(self) -> None:
        cmd = self.s20.build_pod_create_cmd(
            gpu_id="NVIDIA A100-SXM4-80GB",
            preferred_dc="US-MD-1",
        )
        self.assertIn("--template-id", cmd)
        self.assertEqual(cmd[cmd.index("--template-id") + 1], "runpod-torch-v280")
        self.assertNotIn("--image", cmd)
        self.assertEqual(cmd[cmd.index("--ports") + 1], "22/tcp")
        self.assertEqual(cmd[cmd.index("--cloud-type") + 1], "SECURE")
        self.assertIn("--ssh", cmd)
        self.assertIn("--wait", cmd)
        self.assertEqual(cmd[cmd.index("--wait-timeout") + 1], "10m")
        self.assertGreaterEqual(int(cmd[cmd.index("--container-disk-in-gb") + 1]), 140)
        self.assertEqual(cmd[cmd.index("--data-center-ids") + 1], "US-MD-1")

        # Image fallback when template_id is empty
        img_cmd = self.s20.build_pod_create_cmd(
            gpu_id="NVIDIA H100 80GB HBM3",
            template_id="",
            image=self.s20.DEFAULT_RUNPOD_IMAGE,
        )
        self.assertNotIn("--template-id", img_cmd)
        self.assertEqual(img_cmd[img_cmd.index("--image") + 1], self.s20.DEFAULT_RUNPOD_IMAGE)
        self.assertEqual(img_cmd[img_cmd.index("--ports") + 1], "22/tcp")

        # Guards reject undersized disk and missing 22/tcp
        with self.assertRaisesRegex(ValueError, "140"):
            self.s20.build_pod_create_cmd(gpu_id="NVIDIA A100-SXM4-80GB", container_disk_gb=100)
        with self.assertRaisesRegex(ValueError, "22/tcp"):
            self.s20.build_pod_create_cmd(gpu_id="NVIDIA A100-SXM4-80GB", ports="8888/http")

    def test_high_stock_first_ranking_beats_low_stock_pcie(self) -> None:
        # Deliberately pass Low-stock H100 PCIe FIRST in gpu_cascade
        catalog = [
            {
                "gpuId": "NVIDIA H100 PCIe",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 2.89,
                "stockStatus": "Low",
                "dataCenterAvailability": [{"dataCenterId": "US-KS-2", "stockStatus": "Low"}],
            },
            {
                "gpuId": "NVIDIA H100 80GB HBM3",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 4.39,
                "stockStatus": "High",
                "dataCenterAvailability": [{"dataCenterId": "US-NE-1", "stockStatus": "High"}],
            },
            {
                "gpuId": "NVIDIA A100-SXM4-80GB",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 2.19,
                "stockStatus": "High",
                "dataCenterAvailability": [{"dataCenterId": "US-MD-1", "stockStatus": "High"}],
            },
        ]

        def fake_rp(args, env=None):
            return SimpleNamespace(returncode=0, stdout=json.dumps(catalog), stderr="")

        ranked = self.s20.select_gpu_cascade_candidates(
            fake_rp,
            env={},
            gpu_cascade=(
                ("NVIDIA H100 PCIe", 2.89),
                ("NVIDIA A100-SXM4-80GB", 2.19),
                ("NVIDIA H100 80GB HBM3", 4.39),
            ),
            cost_cap_usd=6.00,
            remaining_cost_cap_usd=5.00,
        )
        self.assertEqual(
            [c["gpu_id"] for c in ranked],
            ["NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe"],
        )
        self.assertEqual(ranked[0]["preferred_dc"], "US-MD-1")
        self.assertEqual(ranked[0]["stock_status"], "High")
        self.assertEqual(ranked[2]["stock_status"], "Low")
        for c in ranked:
            self.assertLessEqual(c["max_runtime_sec"] * c["secure_usd_hr"] / 3600.0, 5.00 + 1e-6)

    def test_multi_sku_retry_deletes_stalled_pod_verifies_empty_then_succeeds(self) -> None:
        gb_dec = 1_000_000_000.0
        catalog = [
            {
                "gpuId": "NVIDIA A100-SXM4-80GB",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 2.19,
                "stockStatus": "High",
                "dataCenterAvailability": [{"dataCenterId": "US-MD-1", "stockStatus": "High"}],
            },
            {
                "gpuId": "NVIDIA H100 80GB HBM3",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 4.39,
                "stockStatus": "High",
                "dataCenterAvailability": [{"dataCenterId": "US-NE-1", "stockStatus": "Medium"}],
            },
            {
                "gpuId": "NVIDIA H100 PCIe",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 2.89,
                "stockStatus": "Low",
                "dataCenterAvailability": [{"dataCenterId": "US-KS-2", "stockStatus": "Low"}],
            },
        ]
        state: dict = {"pods": [], "events": [], "create_n": 0}

        def rp_retry_then_ok(args, env=None):
            if args[:2] == ["gpu", "list"]:
                return SimpleNamespace(returncode=0, stdout=json.dumps(catalog), stderr="")
            if args[:2] == ["pod", "list"]:
                state["events"].append(("list", len(state["pods"])))
                return SimpleNamespace(returncode=0, stdout=json.dumps(state["pods"]), stderr="")
            if args[:2] == ["pod", "create"]:
                state["create_n"] += 1
                gpu = args[args.index("--gpu-id") + 1]
                self.assertEqual(args[args.index("--template-id") + 1], "runpod-torch-v280")
                self.assertEqual(args[args.index("--ports") + 1], "22/tcp")
                self.assertEqual(args[args.index("--wait-timeout") + 1], "10m")
                if state["create_n"] == 1:
                    self.assertEqual(gpu, "NVIDIA A100-SXM4-80GB")
                    state["pods"].append({"id": "pod_stall_01"})
                    state["events"].append(("create_timeout", "pod_stall_01", gpu))
                    return SimpleNamespace(
                        returncode=1,
                        stdout="",
                        stderr='{"error":"wait_timeout: ssh port not allocated yet","podId":"pod_stall_01"}',
                    )
                # Confirm stalled pod #1 was deleted AND pod list returned empty before attempt #2!
                self.assertEqual(state["pods"], [])
                self.assertEqual(gpu, "NVIDIA H100 80GB HBM3")
                state["pods"].append({"id": "pod_ok_02"})
                state["events"].append(("create_ok", "pod_ok_02", gpu))
                return SimpleNamespace(returncode=0, stdout=json.dumps({"id": "pod_ok_02"}), stderr="")
            if args[:2] == ["pod", "delete"]:
                pid = args[2]
                state["events"].append(("delete", pid))
                state["pods"] = [p for p in state["pods"] if p["id"] != pid]
                return SimpleNamespace(returncode=0, stdout="deleted", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = self._make_fake_home(root)
            out = root / "out"
            rep = self.s20.run_cloud_driver(
                output_dir=out,
                env={},
                home_dir=home,
                use_decimal_gb=True,
                max_checkpoint_gb=5.0,
                runpod_cli=rp_retry_then_ok,
                hf_api=_FakeHf(),
                remote_runner=lambda pid, _cmd: {"pod_id": pid, "final_checkpoint_bytes": int(4.5034 * gb_dec)},
            )
            self.assertEqual(rep["status"], "COMPLETED")
            self.assertEqual(rep["selected_gpu"]["gpu_id"], "NVIDIA H100 80GB HBM3")
            self.assertEqual(rep["pods_provisioned"], 2)
            self.assertEqual(rep["delete_attempts"], 2)
            self.assertTrue(rep["pod_deleted"])
            self.assertEqual(rep["remaining_pods_after_teardown"], 0)
            self.assertEqual(state["pods"], [])
            self.assertEqual(len(rep["create_attempts"]), 2)
            self.assertTrue(rep["create_attempts"][0]["deleted"])
            self.assertEqual(rep["create_attempts"][0]["remaining_pods_after_delete"], 0)
            self.assertEqual(
                state["events"],
                [
                    ("list", 0),
                    ("create_timeout", "pod_stall_01", "NVIDIA A100-SXM4-80GB"),
                    ("delete", "pod_stall_01"),
                    ("list", 0),
                    ("create_ok", "pod_ok_02", "NVIDIA H100 80GB HBM3"),
                    ("delete", "pod_ok_02"),
                    ("list", 0),
                ],
            )
            self.assertTrue(rep["secret_scan_clean"])

    def test_low_stock_not_retried_and_failed_delete_blocks_retry(self) -> None:
        # Case A: High SKU #1 times out, only remaining SKU #2 is Low -> skip SKU #2 and promote 03 fallback
        cat_high_low = [
            {
                "gpuId": "NVIDIA A100-SXM4-80GB",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 2.19,
                "stockStatus": "High",
                "dataCenterAvailability": [{"dataCenterId": "US-MD-1", "stockStatus": "High"}],
            },
            {
                "gpuId": "NVIDIA H100 PCIe",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 2.89,
                "stockStatus": "Low",
                "dataCenterAvailability": [{"dataCenterId": "US-KS-2", "stockStatus": "Low"}],
            },
        ]
        state_a: dict = {"pods": [], "creates": 0}

        def rp_a(args, env=None):
            if args[:2] == ["gpu", "list"]:
                return SimpleNamespace(returncode=0, stdout=json.dumps(cat_high_low), stderr="")
            if args[:2] == ["pod", "list"]:
                return SimpleNamespace(returncode=0, stdout=json.dumps(state_a["pods"]), stderr="")
            if args[:2] == ["pod", "create"]:
                state_a["creates"] += 1
                state_a["pods"].append({"id": "pod_stall_a1"})
                return SimpleNamespace(returncode=1, stdout="", stderr='{"error":"wait_timeout","podId":"pod_stall_a1"}')
            if args[:2] == ["pod", "delete"]:
                state_a["pods"] = []
                return SimpleNamespace(returncode=0, stdout="deleted", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = self._make_fake_home(root)
            out = root / "out_a"
            with self.assertRaisesRegex(RuntimeError, "cascade"):
                self.s20.run_cloud_driver(
                    output_dir=out, env={}, home_dir=home, use_decimal_gb=True,
                    max_checkpoint_gb=5.0, runpod_cli=rp_a, hf_api=_FakeHf(),
                )
            self.assertEqual(state_a["creates"], 1)
            rep_a = json.loads((out / "v080_cloud_driver_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_a["status"], "FAILED_CLOUD_HALT")
            self.assertTrue(rep_a["pod_deleted"])
            self.assertEqual(rep_a["remaining_pods_after_teardown"], 0)
            self.assertEqual(rep_a["create_attempts"][1]["skipped_reason"], "low_stock_not_eligible_for_retry")
            self.assertTrue(rep_a["queue_continuity_plan"]["promote_next_task"])
            self.assertTrue(rep_a["queue_continuity_plan"]["local_fallback_mode"])

        # Case B: Delete verification fails after attempt #1 -> MUST NOT retry SKU #2 or promote 03
        cat_two_high = [
            cat_high_low[0],
            {
                "gpuId": "NVIDIA H100 80GB HBM3",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 4.39,
                "stockStatus": "High",
                "dataCenterAvailability": [{"dataCenterId": "US-NE-1", "stockStatus": "High"}],
            },
        ]
        state_b: dict = {"pods": [], "creates": 0}

        def rp_b(args, env=None):
            if args[:2] == ["gpu", "list"]:
                return SimpleNamespace(returncode=0, stdout=json.dumps(cat_two_high), stderr="")
            if args[:2] == ["pod", "list"]:
                return SimpleNamespace(returncode=0, stdout=json.dumps(state_b["pods"]), stderr="")
            if args[:2] == ["pod", "create"]:
                state_b["creates"] += 1
                state_b["pods"].append({"id": "pod_stuck_b1"})
                return SimpleNamespace(returncode=1, stdout="", stderr='{"error":"wait_timeout","podId":"pod_stuck_b1"}')
            if args[:2] == ["pod", "delete"]:
                return SimpleNamespace(returncode=1, stdout="", stderr="api error")
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = self._make_fake_home(root)
            out = root / "out_b"
            with self.assertRaisesRegex(RuntimeError, "delete verification failed"):
                self.s20.run_cloud_driver(
                    output_dir=out, env={}, home_dir=home, use_decimal_gb=True,
                    max_checkpoint_gb=5.0, runpod_cli=rp_b, hf_api=_FakeHf(),
                )
            self.assertEqual(state_b["creates"], 1)
            rep_b = json.loads((out / "v080_cloud_driver_report.json").read_text(encoding="utf-8"))
            self.assertFalse(rep_b["pod_deleted"])
            self.assertTrue(rep_b["queue_continuity_plan"]["halt_unsafe_active_pod"])
            self.assertFalse(rep_b["queue_continuity_plan"]["promote_next_task"])

    def test_queue_continuity_plan_and_cli_dry_run(self) -> None:
        p_ok = self.s20.build_queue_continuity_plan(
            task_id="TASK-20261225-02B",
            status="COMPLETED",
            pod_deleted=True,
            remaining_pods=0,
            commit_sha="abc1234",
            timestamp_utc="2026-12-26T06:00:00Z",
        )
        self.assertTrue(p_ok["promote_next_task"])
        self.assertFalse(p_ok["local_fallback_mode"])
        self.assertTrue(p_ok["task_status"].startswith("COMPLETED"))

        p_halt = self.s20.build_queue_continuity_plan(
            task_id="TASK-20261225-02B",
            status="FAILED_CLOUD_HALT",
            pod_deleted=True,
            remaining_pods=0,
            reason="exhausted_2_skus",
            timestamp_utc="2026-12-26T06:00:00Z",
        )
        self.assertTrue(p_halt["task_status"].startswith("FAILED_CLOUD_HALT"))
        self.assertNotIn("PENDING", p_halt["task_status"])
        self.assertTrue(p_halt["promote_next_task"])
        self.assertTrue(p_halt["local_fallback_mode"])
        self.assertIn("LOCAL_FALLBACK_MODE: true", p_halt["next_task_status"])

        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [VENV_PYTHON, str(SCRIPT_20), "--dry-run", "--output-dir", td],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            rep = json.loads((Path(td) / "v080_cloud_driver_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["template_id"], "runpod-torch-v280")
            self.assertEqual(rep["ports"], "22/tcp")
            self.assertEqual(rep["wait_timeout"], "10m")
            self.assertGreaterEqual(rep["container_disk_gb"], 140)
            self.assertLessEqual(rep["remaining_cost_cap_usd"], 18.0)
            self.assertEqual(rep["max_create_attempts"], 2)
            self.assertEqual(rep["pods_provisioned"], 0)
            self.assertTrue(rep["pod_deleted"])
            self.assertTrue(rep["secret_scan_clean"])
            self.assertIn("--template-id", rep["pod_create_cmd_preview"])
            self.assertIn("22/tcp", rep["pod_create_cmd_preview"])


if __name__ == "__main__":
    unittest.main()
