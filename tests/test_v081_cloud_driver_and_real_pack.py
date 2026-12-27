"""Tests for Project Armstrong v0.8.1: real packed checkpoint flow, sub-5.15 GB hub4 codec,
symmetric Public AGI baseline, and unattended RunPod lifecycle driver."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.compression_resilience import (
    DEFAULT_PACK_GROUP_SIZE,
    MAX_HUB4_ACTIVE_FRAC,
    MAX_HUB4_SLOTS_40L,
    REFERENCE_40L_BRODMANN_ACTIVE_EXPERTS,
    REFERENCE_40L_BRODMANN_LOCKED_EXPERTS,
    VALID_PACK_FORMATS,
    project_22p89b_checkpoint_gb,
    select_hub_precision_buckets,
)
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.substrate import CorticalSubstrate

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python") if (REPO_ROOT / ".venv" / "bin" / "python").is_file() else sys.executable
SCRIPT_16 = REPO_ROOT / "scripts" / "16_launch_cloud_connectome_pure_rsi.sh"
SCRIPT_18 = REPO_ROOT / "scripts" / "18_run_v080_neuromorphic_hyper_rsi.py"
SCRIPT_20 = REPO_ROOT / "scripts" / "20_runpod_v080_edge_cloud_driver.py"
SCRIPT_AUTH = REPO_ROOT / "scripts" / "configure_local_cloud_auth.sh"
SCRIPT_LOCK = REPO_ROOT / "scripts" / "run_queue_tick_lock.sh"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestSub515GbHub4Codec(unittest.TestCase):
    def test_40l_brodmann_hub4_and_mixed2p5_stay_under_5p15_gb(self) -> None:
        self.assertIn("hybrid_hub4_uint8", VALID_PACK_FORMATS)
        self.assertIn("mixed2p5_uint8", VALID_PACK_FORMATS)
        self.assertIn("ternary_uint8", VALID_PACK_FORMATS)

        s18 = _load_mod(SCRIPT_18, "armstrong_s18_unit_test")
        t_bpw, _ = s18._compute_brodmann_projected_bpw("ternary_uint8", group_size=DEFAULT_PACK_GROUP_SIZE, routed_retention=0.58)
        t_gb = project_22p89b_checkpoint_gb(t_bpw, routed_retention=0.58)
        self.assertLessEqual(t_gb, 4.90)

        for fmt in ("mixed2p5_uint8", "hybrid_hub4_uint8"):
            bpw, counts = s18._compute_brodmann_projected_bpw(fmt, group_size=DEFAULT_PACK_GROUP_SIZE, routed_retention=0.58)
            gb = project_22p89b_checkpoint_gb(bpw, routed_retention=0.58)
            self.assertLessEqual(counts["hub4_slots"], MAX_HUB4_SLOTS_40L)
            self.assertLessEqual(counts["hub4_slots"] / counts["surviving_slots"], MAX_HUB4_ACTIVE_FRAC + 1e-6)
            self.assertLessEqual(gb, 5.15, msg=f"{fmt} projected {gb:.4f} GB > 5.15 GB")

    def test_select_hub_buckets_reserves_4bit_strictly_for_locked_hubs(self) -> None:
        layers = {
            l_idx: LayerMaskSpec(
                layer_idx=l_idx,
                active_experts=list(range(150)),
                super_experts=list(range(13)),
                outlier_experts=list(range(13, 18)),
                ghost_fact_experts=[],
                ghost_calc_experts=[],
                ghost_dormant_experts=[],
                chap_scores=[1.0 - (e / 200.0) for e in range(256)],
            )
            for l_idx in range(40)
        }
        mask = BrodmannLaminarMask(model_id="test-40l", num_layers=40, num_experts_per_layer=256, layers=layers)
        layer_active = {l_idx: list(range(88)) for l_idx in range(40)}
        alloc, stats = select_hub_precision_buckets(layer_active, mask, pack_format="hybrid_hub4_uint8")
        self.assertLessEqual(stats["hub4_slots"], 720)
        self.assertLessEqual(stats["hub4_slots"] / stats["total_slots"], 0.05 + 1e-6)
        for l_idx, b_map in alloc.items():
            for pos in b_map.get("b4", []):
                self.assertLess(pos, 18, msg=f"Layer {l_idx} unlocked expert {pos} leaked into b4!")
            for pos in b_map.get("b2", []):
                self.assertLess(pos, 18, msg=f"Layer {l_idx} unlocked expert {pos} leaked into b2!")
            for pos in b_map.get("b_tern", []):
                self.assertGreaterEqual(pos, 18, msg=f"Layer {l_idx} locked hub {pos} demoted to ternary!")


class TestRealPackedCheckpointPipeline(unittest.TestCase):
    def _build_real_packed_4l_qwen35_checkpoint(self, root: Path) -> Path:
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        torch.manual_seed(1969)
        cfg = Qwen3_5MoeTextConfig(
            vocab_size=4096,
            hidden_size=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_experts=16,
            num_experts_per_tok=2,
            full_attention_interval=4,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
        )
        model = Qwen3_5MoeForCausalLM(cfg)
        sub = CorticalSubstrate(model, CorticalSubstrate.from_pruned_checkpoint.__globals__["SubstrateConfig"](
            num_hidden_layers=4,
            hidden_size=128,
            num_experts=16,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            full_attention_interval=4,
            vocab_size=4096,
        ))
        layers = {
            i: LayerMaskSpec(
                layer_idx=i,
                active_experts=list(range(12)),
                super_experts=[0],
                outlier_experts=[1],
                ghost_fact_experts=[12, 13],
                ghost_calc_experts=[14, 15],
                ghost_dormant_experts=[],
                chap_scores=[1.0 - (e / 16.0) for e in range(16)],
            )
            for i in range(4)
        }
        mask = BrodmannLaminarMask(model_id="test-qwen35-4l-16e", num_layers=4, num_experts_per_layer=16, layers=layers)
        ckpt_dir = root / "packed_qwen35_4l"
        packer = CheckpointSurgicalPacker(mask, surgery_generation=1, pack_format=None)
        packer.pack_in_memory_substrate(sub, ckpt_dir, raw_config=cfg.to_dict())
        (ckpt_dir / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "SyntheticTextTokenizer", "vocab_size": 4096}, indent=2),
            encoding="utf-8",
        )
        return ckpt_dir

    def test_script_18_loads_real_packed_checkpoint_exports_uint8_and_reloads(self) -> None:
        with tempfile.TemporaryDirectory(prefix="armstrong_v081_real_") as td:
            root = Path(td)
            ckpt_dir = self._build_real_packed_4l_qwen35_checkpoint(root)
            out_dir = root / "run_out"

            proc = subprocess.run(
                [
                    VENV_PYTHON,
                    str(SCRIPT_18),
                    "--checkpoint-dir",
                    str(ckpt_dir),
                    "--pack-format",
                    "hybrid_hub4_uint8",
                    "--structural-cut",
                    "gen3",
                    "--generations",
                    "4",
                    "--per-track",
                    "4",
                    "--warmstart-steps",
                    "2",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
            rep = json.loads((out_dir / "v080_hyper_compact_report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["overall_passed"], msg=json.dumps({k: rep[k] for k in ("mode", "overall_passed", "public_gen0_in_expected_range")}, indent=2))
            self.assertEqual(rep["mode"], "packed_checkpoint_cpu")
            self.assertTrue(rep["warmstart_gspo_r3"]["passed"])
            self.assertEqual(rep["warmstart_gspo_r3"]["obs_max_abs_grad"], 0.0)
            self.assertLessEqual(rep["warmstart_gspo_r3"]["max_approx_kl"], 0.15)
            self.assertTrue(rep["physical_bitpack"]["all_passed"])
            fmt_info = rep["physical_bitpack"]["formats"]["hybrid_hub4_uint8"]
            self.assertTrue(fmt_info["reload_logits_finite"])
            self.assertTrue(fmt_info["ghost_receptors_intact"])
            self.assertTrue(fmt_info["gdn_replay_ssm_rollback_exact"])
            self.assertLessEqual(fmt_info["projected_gen3_cut_22p89b_gb"], 5.15)
            self.assertEqual(fmt_info["bitpack_installed_modules"], 4)

            final_dir = out_dir / "final_checkpoint"
            for req in (
                "model.safetensors.index.json",
                "ghost_receptors.safetensors",
                "armstrong_laminar_mask.json",
                "bitpack_manifest.json",
                "config.json",
                "tokenizer_config.json",
            ):
                self.assertTrue((final_dir / req).is_file(), msg=f"Missing {req} in final_checkpoint")

            pub_v = rep["hyper_rsi_campaign"]["public_agi_vault"]
            self.assertEqual(pub_v["eval_mode"], "real_autoregressive")
            self.assertLess(pub_v["score_before"], 0.95)
            self.assertGreater(pub_v["generation_calls_before"], 0)
            self.assertGreater(pub_v["generation_calls_after"], 0)
            self.assertTrue(pub_v["zero_track_regression"])
            self.assertTrue(pub_v["symmetric_eval_config"]["real_autoregressive_only"])


class TestRunPodCloudDriver(unittest.TestCase):
    def setUp(self) -> None:
        self.s20 = _load_mod(SCRIPT_20, "armstrong_s20_unit_test")

    def _make_fake_home(self, root: Path, *, mode: int = 0o600) -> Path:
        home = root / "home"
        sec = home / ".config" / "armstrong"
        sec.mkdir(parents=True, exist_ok=True)
        env_file = sec / "cloud_secrets.env"
        env_file.write_text(
            "RUNPOD_API_KEY=rpa_testsecretvalue1234567890\n"
            "HF_TOKEN=hf_testsecretvalue1234567890abc\n",
            encoding="utf-8",
        )
        os.chmod(env_file, mode)
        return home

    def test_credential_resolution_and_secret_scan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = self._make_fake_home(Path(td), mode=0o600)
            creds = self.s20.resolve_cloud_credentials(env={}, home_dir=home, include_secret_values=False)
            self.assertTrue(creds["both_configured"])
            self.assertTrue(creds["secrets_file_mode_ok"])
            self.assertEqual(creds["runpod_source"], "file:cloud_secrets.env")
            self.assertEqual(self.s20.scan_text_for_secrets(json.dumps(creds)), [])

            # Secret scanner catches leaked token
            leaked = self.s20.scan_text_for_secrets("oops hf_testsecretvalue1234567890abc")
            self.assertTrue(len(leaked) >= 1)

    def _make_mock_hf(self, used_gb: float = 89.6, remote_gb: float = 4.95):
        gib = 1024 ** 3

        class FakeHfApi:
            def list_models(self, author: str):
                return [SimpleNamespace(id=f"{author}/existing-priv", private=True)]

            def list_repo_tree(self, repo_id: str, repo_type: str = "model", recursive: bool = True):
                if "existing-priv" in repo_id:
                    return [SimpleNamespace(path="model.safetensors", size=int(used_gb * gib))]
                return [
                    SimpleNamespace(path="model.safetensors", size=int((remote_gb - 0.05) * gib)),
                    SimpleNamespace(path="config.json", size=4096),
                ]

        return FakeHfApi()

    def _make_mock_runpod(self, initial_pods: list):
        state = {"pods": list(initial_pods), "calls": []}

        def rp(args, env=None):
            state["calls"].append(list(args))
            if args[:2] == ["pod", "list"]:
                return SimpleNamespace(returncode=0, stdout=json.dumps(state["pods"]), stderr="")
            if args[:2] == ["pod", "create"]:
                pid = "pod_mock_001"
                state["pods"].append({"id": pid})
                return SimpleNamespace(returncode=0, stdout=json.dumps({"id": pid}), stderr="")
            if args[:2] == ["pod", "delete"]:
                pid = args[2]
                state["pods"] = [p for p in state["pods"] if p.get("id") != pid]
                return SimpleNamespace(returncode=0, stdout="deleted", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="unknown")

        return rp, state

    def test_dry_run_success_exception_teardown_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = self._make_fake_home(root)
            out = root / "out"

            # 1. Dry-run
            dry = self.s20.run_cloud_driver(dry_run=True, output_dir=out, env={}, home_dir=home)
            self.assertEqual(dry["pods_provisioned"], 0)
            self.assertTrue(dry["secret_scan_clean"])
            self.assertTrue(dry["pod_deleted"])

            # 2. Success path deletes pod unconditionally & verifies HF repo bytes
            rp, state = self._make_mock_runpod([])
            rep = self.s20.run_cloud_driver(
                output_dir=out,
                env={},
                home_dir=home,
                runpod_cli=rp,
                hf_api=self._make_mock_hf(used_gb=89.6, remote_gb=4.95),
                remote_runner=lambda pid, _cmd: {"pod_id": pid, "final_checkpoint_bytes": int(4.95 * (1024 ** 3))},
            )
            self.assertEqual(rep["status"], "COMPLETED")
            self.assertTrue(rep["pod_deleted"])
            self.assertEqual(state["pods"], [])
            self.assertTrue(rep["secret_scan_clean"])

            # 3. Mid-run exception STILL deletes pod & writes FAILED_CLOUD_HALT
            rp2, state2 = self._make_mock_runpod([])
            with self.assertRaisesRegex(RuntimeError, "simulated_oom"):
                self.s20.run_cloud_driver(
                    output_dir=out,
                    env={},
                    home_dir=home,
                    runpod_cli=rp2,
                    hf_api=self._make_mock_hf(used_gb=89.6, remote_gb=4.95),
                    remote_runner=lambda _pid, _cmd: (_ for _ in ()).throw(RuntimeError("simulated_oom")),
                )
            self.assertEqual(state2["pods"], [])
            fail_rep = json.loads((out / "v080_cloud_driver_report.json").read_text(encoding="utf-8"))
            self.assertEqual(fail_rep["status"], "FAILED_CLOUD_HALT")
            self.assertTrue(fail_rep["pod_deleted"])
            self.assertTrue(fail_rep["secret_scan_clean"])

            # 4. Existing pod blocks provisioning (<= 1 pod guard)
            rp3, _state3 = self._make_mock_runpod([{"id": "already_running"}])
            with self.assertRaisesRegex(RuntimeError, "Hard <=1 pod guard"):
                self.s20.run_cloud_driver(
                    output_dir=out,
                    env={},
                    home_dir=home,
                    runpod_cli=rp3,
                    hf_api=self._make_mock_hf(used_gb=89.6),
                )

            # 5. HF quota guard blocks provisioning before pod create
            rp4, state4 = self._make_mock_runpod([])
            with self.assertRaisesRegex(RuntimeError, "quota guard"):
                self.s20.run_cloud_driver(
                    output_dir=out,
                    env={},
                    home_dir=home,
                    runpod_cli=rp4,
                    hf_api=self._make_mock_hf(used_gb=96.0),
                )
            self.assertEqual(state4["calls"], [])

            # 6. Oversized > 5.50 GB remote checkpoint fails & deletes pod
            rp5, state5 = self._make_mock_runpod([])
            with self.assertRaisesRegex(RuntimeError, "exceeded 5.5 GB"):
                self.s20.run_cloud_driver(
                    output_dir=out,
                    env={},
                    home_dir=home,
                    runpod_cli=rp5,
                    hf_api=self._make_mock_hf(used_gb=89.6, remote_gb=5.8),
                    remote_runner=lambda pid, _cmd: {"pod_id": pid, "final_checkpoint_bytes": int(5.8 * (1024 ** 3))},
                )
            self.assertEqual(state5["pods"], [])

    def test_shell_scripts_syntax_and_script_16_cloud_dry_run(self) -> None:
        for sc in (SCRIPT_16, SCRIPT_AUTH, SCRIPT_LOCK):
            chk = subprocess.run(["bash", "-n", str(sc)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, msg=f"bash -n failed for {sc}: {chk.stderr}")

        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [
                    "bash",
                    str(SCRIPT_16),
                    "--cloud-runpod-v080",
                    "--v080-pack-format",
                    "hybrid_hub4_uint8",
                    "--output-dir",
                    td,
                    "--dry-run",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}")
            self.assertIn("DRY_RUN_OK", res.stdout)
            self.assertIn('"secret_scan_clean": true', res.stdout)


if __name__ == "__main__":
    unittest.main()
