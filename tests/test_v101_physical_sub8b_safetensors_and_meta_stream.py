"""
Tests for Project Armstrong v1.0.1 (TASK-20261225-03 expanded delta):
  - Physical `< 8.0B` Sub-MoE + CS-MoE `.safetensors` serialization & Option-A `uint8` packing
  - Tying the Loop (arXiv:2606.16825) & MoRE (arXiv:2609.18176) structural guards:
      * 2+2 untied prelude/coda (L0-L1 & L38-L39 on 40L; first/last on miniature < 8L)
      * 1/sqrt(g) shared-basis gradient scaling
      * Pre-router depth embeddings d_l (h(x_l + d_l))
      * Early GDN heavy merging (218 exp/layer regime in L0-L11) + deep r=32 deltas
  - Zero-inflation `torch.device("meta")` + `safe_open` streaming cold reload
  - Scripts 18 & 19 v1.0.1 gate wiring (health audit, GhostPrefillHijackGuard, OPD, canary)
  - Script 20 US-locality tie-break & container-init readiness diagnostics (--dry-run only)
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from safetensors import safe_open
import torch
import torch.nn as nn

from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.compression_resilience import GdnRecurrentStateGuard
from armstrong.cortex.sub8b_merger import (
    PreRouterDepthEmbedding,
    Sub8BBudgetConfig,
    Sub8BStructuralMerger,
    SubMoeFactorizedExperts3D,
    build_40l_physical_shard_manifest,
    compute_layer_merge_schedule,
    compute_sub8b_parameter_budget,
    register_shared_basis_grad_scaler,
    resolve_untied_prelude_coda_layers,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.real_token_canary import run_untrained_random_model_canary
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python") if (REPO_ROOT / ".venv" / "bin" / "python").is_file() else sys.executable
SCRIPT_18 = REPO_ROOT / "scripts" / "18_run_v080_neuromorphic_hyper_rsi.py"
SCRIPT_19 = REPO_ROOT / "scripts" / "19_run_local_22b_wake_sleep_rsi.py"
SCRIPT_20 = REPO_ROOT / "scripts" / "20_runpod_v080_edge_cloud_driver.py"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestV101StructuralGuardsAnd40LManifest(unittest.TestCase):
    def test_prelude_coda_schedule_grad_scaler_and_depth_embedding(self) -> None:
        p40, c40 = resolve_untied_prelude_coda_layers(40)
        self.assertEqual(p40, [0, 1])
        self.assertEqual(c40, [38, 39])
        p4, c4 = resolve_untied_prelude_coda_layers(4)
        self.assertEqual(p4, [0])
        self.assertEqual(c4, [3])

        sch40 = compute_layer_merge_schedule(40, base_cluster_ratio=0.50, early_cluster_ratio=0.35, base_submoe_rank=24, deep_submoe_rank=32)
        self.assertTrue(sch40[0]["untied_guard"])
        self.assertTrue(sch40[1]["untied_guard"])
        self.assertTrue(sch40[38]["untied_guard"])
        self.assertTrue(sch40[39]["untied_guard"])
        self.assertFalse(sch40[2]["csmoe_eligible"] is False)
        self.assertLess(sch40[4]["cluster_ratio"], sch40[16]["cluster_ratio"])
        self.assertEqual(sch40[30]["submoe_delta_rank"], 32)
        self.assertEqual(sch40[16]["submoe_delta_rank"], 24)

        # 1 / sqrt(g) backward gradient scaling exact numerical check
        w = nn.Parameter(torch.ones((4, 4), dtype=torch.float32))
        h = register_shared_basis_grad_scaler(w, group_size=9)
        assert h is not None
        (w * 2.0).sum().backward()
        assert w.grad is not None
        expected = torch.full((4, 4), 2.0 / math.sqrt(9.0))
        self.assertTrue(torch.allclose(w.grad, expected, atol=1e-6))
        h.remove()

        # PreRouterDepthEmbedding applies h(x_l + d_l)
        gate = nn.Linear(8, 4, bias=False)
        with torch.no_grad():
            gate.weight.fill_(1.0)
        d_emb = torch.full((8,), 0.5)
        wrapped = PreRouterDepthEmbedding(gate, 8, init_emb=d_emb)
        x = torch.zeros((2, 8))
        out = wrapped(x)
        self.assertTrue(torch.allclose(out, torch.full((2, 4), 4.0)))

    def test_40l_physical_shard_manifest_under_7p6b_and_2p3_gib(self) -> None:
        cfg = Sub8BBudgetConfig()
        budget = compute_sub8b_parameter_budget(cfg)
        manifest = build_40l_physical_shard_manifest(cfg)
        self.assertTrue(manifest["is_analytical_projection_only"])
        self.assertEqual(manifest["evidence_class"], "projection")
        self.assertTrue(manifest["under_7p6b"])
        self.assertTrue(manifest["under_8p0b"])
        self.assertTrue(manifest["fits_2p3_gib_guard"])
        self.assertLessEqual(manifest["total_manifest_params"], 7_600_000_000)
        self.assertLess(manifest["total_manifest_params"], 8_000_000_000)
        self.assertLessEqual(manifest["projected_option_a_gib"], 2.30)
        self.assertEqual(budget["untied_prelude_layers"], [0, 1])
        self.assertEqual(budget["untied_coda_layers"], [38, 39])
        self.assertEqual(budget["deep_submoe_delta_rank"], 32)
        self.assertEqual(budget["early_gdn_triplet_target_experts"], 218)
        self.assertEqual(budget["shared_basis_grad_scale_rule"], "1/sqrt(g)")


class TestV101PhysicalSub8BSafetensorsAndMetaStream(unittest.TestCase):
    def test_physical_sub8b_export_option_a_and_meta_stream_cold_reload(self) -> None:
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        s19 = _load_mod(SCRIPT_19, "armstrong_s19_v101_test")
        torch.manual_seed(1969)
        cfg = Qwen3_5MoeTextConfig(
            vocab_size=512,
            hidden_size=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_experts=24,
            num_experts_per_tok=2,
            full_attention_interval=4,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            tie_word_embeddings=False,
        )
        wrapped = s19.MetaSafeQwen35NextnVit(Qwen3_5MoeForCausalLM(cfg).to(dtype=torch.bfloat16))
        sub_cfg = CorticalSubstrate.from_pruned_checkpoint.__globals__["SubstrateConfig"](
            num_hidden_layers=8, hidden_size=128, num_experts=24, num_experts_per_tok=2,
            moe_intermediate_size=64, shared_expert_intermediate_size=64,
            full_attention_interval=4, vocab_size=512,
        )
        sub = CorticalSubstrate(wrapped, sub_cfg)
        merger = Sub8BStructuralMerger(
            calibration_seed=1969,
            reap_keep_fraction=0.50,
            cluster_ratio=0.50,
            submoe_rank=8,
            csmoe_adapter_rank=4,
        )

        with tempfile.TemporaryDirectory(prefix="armstrong_v101_phys_") as td:
            out_dir = Path(td) / "sub8b_opt_a_multishard"
            pack_rep = merger.materialize_and_export_checkpoint(
                sub,
                out_dir,
                raw_config=cfg.to_dict(),
                pack_format="hybrid_hub4_uint8",
                pack_profile="option_a",
                max_shard_bytes=262_144,
            )
            self.assertTrue(pack_rep["sub8b_enabled"])
            self.assertGreaterEqual(pack_rep["shard_count"], 2)
            self.assertGreaterEqual(pack_rep["param_reduction_pct"], 50.0, msg=json.dumps(pack_rep, indent=2))
            self.assertGreaterEqual(pack_rep["routed_param_reduction_pct"], 50.0)
            self.assertGreaterEqual(pack_rep["csmoe_bases_deduplicated"], 1)
            self.assertEqual(pack_rep["untied_prelude_layers"], [0, 1])
            self.assertEqual(pack_rep["untied_coda_layers"], [6, 7])
            self.assertTrue((out_dir / "sub8b_manifest.json").is_file())
            self.assertTrue((out_dir / "bitpack_manifest.json").is_file())
            self.assertTrue((out_dir / "ghost_receptors.safetensors").is_file())

            # Confirm unmerged dense routed expert weights are completely gone from all shards!
            idx_data = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            wm = idx_data["weight_map"]
            self.assertFalse(any(k.endswith(".mlp.experts.gate_up_proj") for k in wm))
            self.assertFalse(any(k.endswith(".mlp.experts.down_proj") for k in wm))
            self.assertTrue(any(".submoe.g0.gu_base_packed" in k for k in wm))
            self.assertTrue(any(".csmoe.g0.gu_ad_a_packed" in k for k in wm))
            self.assertTrue(any(k.endswith(".router_depth_emb") for k in wm))

            # Cold-reload strictly via torch.device("meta") + safetensors.safe_open streaming
            reloaded = CorticalSubstrate.from_pruned_checkpoint(
                out_dir,
                device_map="cpu",
                dtype=torch.float32,
                model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
                stream_shards=True,
                factory_on_meta=True,
            )
            st = reloaded.shard_streaming_stats
            self.assertTrue(st["built_on_meta"])
            self.assertTrue(st["stream_shards_used"])
            self.assertGreaterEqual(st["num_shards_streamed"], 2)
            self.assertTrue(reloaded.sub8b_enabled)
            self.assertEqual(reloaded.sub8b_installed_layers, 8)
            self.assertGreaterEqual(reloaded.sub8b_csmoe_refs_bound, 1)
            self.assertEqual(reloaded.sub8b_depth_embeddings_installed, 8)
            self.assertEqual(len(reloaded.ghost_router_weights), 8)
            self.assertIsInstance(reloaded.model.model.layers[0].mlp.experts, SubMoeFactorizedExperts3D)
            self.assertIsInstance(reloaded.model.model.layers[0].mlp.gate, PreRouterDepthEmbedding)

            # Forward pass emits finite logits + exact ReplaySSM rollback + random canary <= 0.05
            ids = torch.tensor([[1, 7, 19, 42, 63, 127]], dtype=torch.long)
            with torch.no_grad():
                out = reloaded.model(ids)
            self.assertTrue(torch.isfinite(out["logits"]).all().item())
            self.assertTrue(torch.isfinite(out["mtp_logits"]).all().item())

            guard = GdnRecurrentStateGuard(min_dtype=torch.float32)
            gen = torch.Generator().manual_seed(1969)
            fake_cache = {0: {"recurrent_state": torch.randn((1, 2, 8, 8), generator=gen), "k": torch.randn((1, 5, 8), generator=gen)}}
            orig_s = fake_cache[0]["recurrent_state"].clone()
            ckpt = guard.checkpoint_state(fake_cache, step_seq_len=5)
            fake_cache[0]["recurrent_state"].add_(42.0)
            guard.rollback_on_mtp_reject(fake_cache, ckpt, accepted_prefix_len=5)
            self.assertTrue(torch.equal(fake_cache[0]["recurrent_state"], orig_s))

            canary = run_untrained_random_model_canary(reloaded.model, seed=2027, per_track=2, max_new_tokens=12)
            self.assertLessEqual(canary.core_canary_mean, 0.05)

            # Verify peak RSS well under 8 GiB
            self.assertLess(st["peak_rss_mb"] / 1024.0, 8.0)


class TestV101Scripts18And19And20Wiring(unittest.TestCase):
    def test_script_20_us_locality_tiebreak_and_init_diagnostics(self) -> None:
        s20 = _load_mod(SCRIPT_20, "armstrong_s20_v101_test")
        # AP-IN-1 has High DC stock, US-NE-1 has Medium DC stock on same global High tier -> US-NE-1 must win!
        catalog = [
            {
                "gpuId": "NVIDIA H100 80GB HBM3",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 4.39,
                "stockStatus": "High",
                "dataCenterAvailability": [
                    {"dataCenterId": "AP-IN-1", "stockStatus": "High"},
                    {"dataCenterId": "US-NE-1", "stockStatus": "Medium"},
                ],
            },
            {
                "gpuId": "NVIDIA A100-SXM4-80GB",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 2.19,
                "stockStatus": "High",
                "dataCenterAvailability": [
                    {"dataCenterId": "AP-IN-1", "stockStatus": "High"},
                ],
            },
        ]
        ranked = s20.select_gpu_cascade_candidates(
            lambda _args, env=None: SimpleNamespace(returncode=0, stdout=json.dumps(catalog), stderr=""),
            env={},
        )
        self.assertEqual(ranked[0]["gpu_id"], "NVIDIA H100 80GB HBM3")
        self.assertEqual(ranked[0]["preferred_dc"], "US-NE-1")
        self.assertTrue(ranked[0]["is_us_locality"])
        self.assertEqual(ranked[1]["preferred_dc"], "AP-IN-1")
        self.assertFalse(ranked[1]["is_us_locality"])

        d1 = s20.diagnose_container_init_readiness("", "initializing: no container reported yet", elapsed_sec=12.5, poll_count=3)
        self.assertEqual(d1["phase"], "initializing_no_container")
        self.assertTrue(d1["is_transient"])
        d2 = s20.diagnose_container_init_readiness("", "wait_timeout: ssh port not allocated", elapsed_sec=240.0, poll_count=10)
        self.assertEqual(d2["phase"], "port_not_allocated")
        self.assertTrue(d2["is_transient"])
        d3 = s20.diagnose_container_init_readiness("", "401 Unauthorized", elapsed_sec=1.0, poll_count=1)
        self.assertEqual(d3["phase"], "auth_or_api_error")
        self.assertFalse(d3["is_transient"])

        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [VENV_PYTHON, str(SCRIPT_20), "--dry-run", "--output-dir", td],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            rep = json.loads((Path(td) / "v080_cloud_driver_report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["us_locality_tiebreak_enabled"])
            self.assertEqual(rep["container_init_diagnostics"]["phase"], "initializing_no_container")
            self.assertEqual(rep["pods_provisioned"], 0)
            self.assertTrue(rep["secret_scan_clean"])

    def test_script_18_and_19_v101_gates_wired(self) -> None:
        s18 = _load_mod(SCRIPT_18, "armstrong_s18_v101_test")
        from armstrong.rsi.experimental.meta_ignition import build_miniature_qwen35_12l_32e

        bundle = build_miniature_qwen35_12l_32e(seed=2027, num_layers=4, num_experts=16, calibration_seed=1969)
        g18 = s18.run_v101_pipeline_gates(bundle.substrate, per_track=2)
        self.assertTrue(g18["passed"], msg=json.dumps(g18, indent=2)[:2000])
        self.assertTrue(g18["checkpoint_health_audit"]["v070_hard_rollback_triggered"])
        self.assertTrue(g18["ghost_prefill_hijack_guard"]["passed"])
        self.assertLessEqual(g18["ghost_prefill_hijack_guard"]["post_trip_far"], 0.05)
        self.assertTrue(g18["disagreement_opd"]["passed"])
        self.assertEqual(g18["disagreement_opd"]["obs_max_abs_grad"], 0.0)
        self.assertLessEqual(g18["real_autoregressive_canary"]["core_canary_mean"], 0.05)
        self.assertTrue(g18["sub8b_physical_export"]["passed"])
        self.assertGreaterEqual(g18["sub8b_physical_export"]["routed_param_reduction_pct"], 50.0)

        # Ring-0 & Ring-1 AST firewall intact
        digests = verify_integrity(REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=REPO_ROOT)
        self.assertEqual(len(digests), len(RING0_PROTECTED_FILES))
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())


if __name__ == "__main__":
    unittest.main()
