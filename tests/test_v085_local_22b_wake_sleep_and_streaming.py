"""Tests for Project Armstrong v0.8.5: zero-inflation meta-skeleton shard streaming
and local Wake-Sleep SWR RSI fallback benchmark runner (scripts/19)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from safetensors.torch import save_file
import torch

from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.compression_resilience import BitPackedEmbedding, BitPackedExperts3D, BitPackedLinear
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_19 = REPO_ROOT / "scripts" / "19_run_local_22b_wake_sleep_rsi.py"


def _load_s19():
    spec = importlib.util.spec_from_file_location("armstrong_s19_test", str(SCRIPT_19))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["armstrong_s19_test"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestZeroInflationShardStreamingV085(unittest.TestCase):
    def _make_hf_4l_ckpt(self, root: Path, *, max_shard_bytes: int = 200_000) -> Path:
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        torch.manual_seed(1969)
        cfg = Qwen3_5MoeTextConfig(
            vocab_size=2048,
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
            tie_word_embeddings=False,
        )
        model = Qwen3_5MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
        sub_cfg = CorticalSubstrate.from_pruned_checkpoint.__globals__["SubstrateConfig"](
            num_hidden_layers=4,
            hidden_size=128,
            num_experts=16,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            full_attention_interval=4,
            vocab_size=2048,
        )
        sub = CorticalSubstrate(model, sub_cfg)
        sub.preserved_mtp_state_dict = {
            "mtp.layers.0.mlp.experts.gate_up_proj": torch.randn((8, 128, 128), dtype=torch.bfloat16) * 0.02,
            "mtp.layers.0.mlp.experts.down_proj": torch.randn((8, 128, 64), dtype=torch.bfloat16) * 0.02,
            "mtp.norm.weight": torch.ones((128,), dtype=torch.bfloat16),
        }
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
        mask = BrodmannLaminarMask(model_id="test-stream-hf-4l", num_layers=4, num_experts_per_layer=16, layers=layers)
        ckpt_dir = root / "hf_opt_a_multishard"
        CheckpointSurgicalPacker(
            mask,
            surgery_generation=2,
            pack_format="hybrid_hub4_uint8",
            pack_profile="option_a",
            pack_group_size=128,
        ).pack_in_memory_substrate(sub, ckpt_dir, raw_config=cfg.to_dict(), max_shard_bytes=max_shard_bytes)
        return ckpt_dir

    def test_meta_skeleton_streaming_parity_and_preserved_mtp(self) -> None:
        with tempfile.TemporaryDirectory(prefix="armstrong_v085_stream_") as td:
            ckpt_dir = self._make_hf_4l_ckpt(Path(td), max_shard_bytes=200_000)
            shards = [p for p in ckpt_dir.glob("*.safetensors") if p.name != "ghost_receptors.safetensors"]
            self.assertGreaterEqual(len(shards), 2)

            sub_stream = CorticalSubstrate.from_pruned_checkpoint(
                ckpt_dir, device_map="cpu", dtype=torch.float32, stream_shards=True
            )
            sub_legacy = CorticalSubstrate.from_pruned_checkpoint(
                ckpt_dir, device_map="cpu", dtype=torch.float32, stream_shards=False
            )

            st = sub_stream.shard_streaming_stats
            self.assertTrue(st["stream_shards_used"])
            self.assertTrue(st["built_on_meta"])
            self.assertGreaterEqual(st["num_shards_streamed"], 2)
            self.assertGreater(st["tensors_streamed"], 0)
            self.assertTrue(sub_stream.bitpack_enabled)
            self.assertEqual(sub_stream.bitpack_installed_routed_modules, 4)
            self.assertGreater(sub_stream.bitpack_installed_non_routed_modules, 20)
            self.assertIsInstance(sub_stream.model.model.embed_tokens, BitPackedEmbedding)
            self.assertIsInstance(sub_stream.model.lm_head, BitPackedLinear)
            self.assertIsInstance(sub_stream.model.model.layers[0].mlp.experts, BitPackedExperts3D)
            self.assertIn("mtp.norm.weight", sub_stream.preserved_mtp_state_dict)
            self.assertIn("mtp.layers.0.mlp.experts.b_tern_gu_packed", sub_stream.preserved_mtp_state_dict)
            self.assertEqual(
                set(sub_stream.preserved_mtp_state_dict.keys()),
                set(sub_legacy.preserved_mtp_state_dict.keys()),
            )
            self.assertEqual(len(sub_stream.ghost_router_weights), 4)

            ids = torch.tensor([[1, 42, 99, 7, 13, 255]], dtype=torch.long)
            with torch.no_grad():
                out_s = sub_stream.model(ids).logits
                out_l = sub_legacy.model(ids).logits
            self.assertTrue(torch.isfinite(out_s).all().item())
            max_err = float((out_s - out_l).abs().max().item())
            self.assertLessEqual(max_err, 1e-5, msg=f"Stream vs legacy logit mismatch: {max_err}")

    def test_cross_shard_bitpack_entry_and_unexpected_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="armstrong_v085_split_") as td:
            root = Path(td)
            ckpt_dir = self._make_hf_4l_ckpt(root, max_shard_bytes=10_000)
            idx_path = ckpt_dir / "model.safetensors.index.json"
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = idx_data["weight_map"]
            # Confirm at least one BitPackedExperts3D or BitPackedLinear entry spans 2 shards
            key_prefix_shards: dict[str, set[str]] = {}
            for k, sname in wm.items():
                if ".mlp.experts." in k:
                    pref = k.rsplit(".", 1)[0]
                    key_prefix_shards.setdefault(pref, set()).add(sname)
            self.assertTrue(
                any(len(s) >= 2 for s in key_prefix_shards.values()),
                msg="Expected at least one experts entry split across >=2 shards",
            )
            sub_split = CorticalSubstrate.from_pruned_checkpoint(
                ckpt_dir, device_map="cpu", dtype=torch.float32, stream_shards=True
            )
            self.assertTrue(sub_split.bitpack_enabled)
            self.assertTrue(sub_split.shard_streaming_stats["stream_shards_used"])

            # Inject an unexpected non-MTP key into an extra shard and confirm RuntimeError
            bad_shard = ckpt_dir / "model-99999-extra.safetensors"
            save_file({"bogus_unexpected.weight": torch.zeros((4, 4))}, str(bad_shard))
            wm["bogus_unexpected.weight"] = bad_shard.name
            idx_path.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                CorticalSubstrate.from_pruned_checkpoint(
                    ckpt_dir, device_map="cpu", dtype=torch.float32, stream_shards=True
                )


class TestScript19LocalFallbackWakeSleepV085(unittest.TestCase):
    def test_script_19_fallback_smoke_and_gates(self) -> None:
        s19 = _load_s19()
        with tempfile.TemporaryDirectory(prefix="armstrong_v085_s19_") as td:
            out_dir = Path(td)
            rep = s19.run_local_22b_wake_sleep_campaign(
                checkpoint_dir=out_dir / "nonexistent_v080",
                pull_if_missing=False,
                allow_fallback=True,
                cycles=4,
                pack_format="hybrid_hub4_uint8",
                pack_profile="option_a",
                per_track=8,
                max_shard_bytes=262_144,
                output_dir=out_dir,
                synthetic_smoke=True,
                eval_mode="legacy_proxy_opt_in",
            )
            self.assertTrue(rep["overall_passed"], msg=json.dumps({
                k: rep.get(k) for k in ("overall_passed", "cycles_promoted", "shard_streaming", "wake_sleep_summary", "sealed_accept_2030", "internal_gauntlet_vault_2029", "public_agi_vault_2029")
            }, indent=2)[:2000])
            self.assertTrue(rep["local_fallback_mode"])
            self.assertFalse(rep["real_22b_checkpoint_loaded"])
            self.assertTrue(rep["shard_streaming"]["initial_load"]["built_on_meta"])
            self.assertTrue(rep["shard_streaming"]["initial_load"]["stream_shards_used"])
            self.assertGreaterEqual(rep["shard_streaming"]["initial_load"]["num_shards_streamed"], 2)
            self.assertTrue(rep["shard_streaming"]["final_cold_reload"]["built_on_meta"])
            self.assertTrue(rep["shard_streaming"]["final_cold_reload"]["stream_shards_used"])
            self.assertLess(rep["shard_streaming"]["peak_host_ram_gib"], 8.0)
            self.assertLessEqual(rep["runtime_benchmarks"]["ghost_quorum_audit_seed2026"]["reason_false_alarm_rate"], 0.05)
            self.assertTrue(rep["runtime_benchmarks"]["gdn_replay_ssm_rollback_exact"])
            self.assertTrue(rep["runtime_benchmarks"]["untrained_random_model_canary"]["passed"])
            self.assertLessEqual(rep["runtime_benchmarks"]["untrained_random_model_canary"]["core_canary_mean"], 0.05)
            self.assertGreaterEqual(rep["cycles_promoted"], 2)
            self.assertLess(rep["wake_sleep_summary"]["cumulative_byte_delta"], 0)
            self.assertLess(rep["wake_sleep_summary"]["physical_byte_delta"], 0)
            self.assertEqual(rep["final_checkpoint"]["protected_shared_mtp_max_delta"], 0.0)
            self.assertTrue(rep["final_checkpoint"]["ghost_receptors_intact"])
            self.assertGreater(rep["sealed_accept_2030"]["n01"], rep["sealed_accept_2030"]["n10"])
            self.assertTrue(rep["sealed_accept_2030"]["zero_track_regression"])
            self.assertGreater(rep["internal_gauntlet_vault_2029"]["n01"], rep["internal_gauntlet_vault_2029"]["n10"])
            self.assertGreater(rep["public_agi_vault_2029"]["n01"], rep["public_agi_vault_2029"]["n10"])
            self.assertEqual(rep["secret_scan"], "SECRET_SCAN_CLEAN")
            self.assertTrue((out_dir / "v085_local_edge_report.json").is_file())
            self.assertTrue((out_dir / "v085_local_edge_summary.md").is_file())

        digests = verify_integrity(REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=REPO_ROOT)
        self.assertEqual(len(digests), len(RING0_PROTECTED_FILES))
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, msg=fw.summary())


if __name__ == "__main__":
    unittest.main()
