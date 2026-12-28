"""Tests for REAM SwiGLU neuron alignment, non-centroid gate slicing, and MR75+Loop2+F2L2 merger."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from armstrong.config import SubstrateConfig
from armstrong.cortex.sub8b_merger import (
    Sub8BBudgetConfig,
    Sub8BStructuralMerger,
    SubMoeFactorizedExperts3D,
    align_cluster_swiglu_ream,
    apply_swiglu_neuron_permutation,
    build_40l_physical_shard_manifest,
    compute_ream_neuron_permutation,
    compute_sub8b_parameter_budget,
    recalibrate_router_kl,
    resolve_meta_expert_loop2_pools,
    slice_non_centroid_gate_rows,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV108ReamAndMr75Loop2Merger(unittest.TestCase):
    def test_ream_neuron_permutation_and_non_centroid_gate_slicing(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(1969)
        h, inter = 64, 32
        ref_gu = torch.randn((2 * inter, h), generator=gen) * 0.2
        ref_dn = torch.randn((h, inter), generator=gen) * 0.2
        true_perm = torch.randperm(inter, generator=gen)
        cand_gu, cand_dn = apply_swiglu_neuron_permutation(ref_gu, ref_dn, true_perm)

        perm_rec, cos_b, cos_a = compute_ream_neuron_permutation(ref_gu, ref_dn, cand_gu, cand_dn)
        self.assertGreater(cos_a, cos_b)
        self.assertGreater(cos_a, 0.999)
        rec_gu, rec_dn = apply_swiglu_neuron_permutation(cand_gu, cand_dn, perm_rec)
        self.assertLess(float((rec_gu - ref_gu).abs().max().item()), 1e-5)
        self.assertLess(float((rec_dn - ref_dn).abs().max().item()), 1e-5)

        x_eval = torch.randn((16, h), generator=torch.Generator(device="cpu").manual_seed(2027))
        gu_w = {
            0: cand_gu + 0.01 * torch.randn((2 * inter, h), generator=gen),
            1: ref_gu.clone(),
            2: cand_gu + 0.015 * torch.randn((2 * inter, h), generator=gen),
        }
        dn_w = {
            0: cand_dn + 0.01 * torch.randn((h, inter), generator=gen),
            1: ref_dn.clone(),
            2: cand_dn + 0.015 * torch.randn((h, inter), generator=gen),
        }
        c_eid, _al_gu, _al_dn, stats = align_cluster_swiglu_ream(
            gu_w, dn_w, {0: 1.0, 1: 5.5, 2: 2.0}, h_in=x_eval
        )
        self.assertEqual(c_eid, 1)
        self.assertGreater(stats["ream_mean_cosine_after"], stats["ream_mean_cosine_before"])
        self.assertLess(stats["swiglu_invariance_max_abs_err"], 1e-4)

        w_orig = torch.randn((6, h), generator=gen) * 0.4
        clusters = [[0, 1, 2], [3, 4, 5]]
        centroids = [1, 4]
        w_sliced, g_stats = slice_non_centroid_gate_rows(w_orig, clusters, centroids, hidden_states=x_eval)
        self.assertTrue(torch.equal(w_sliced, w_orig[centroids]))
        self.assertEqual(g_stats["centroid_gate_max_abs_drift"], 0.0)
        self.assertGreater(g_stats["kl_sliced_vs_unmerged_cluster_sum"], 0.0)
        self.assertLess(g_stats["kl_mean_gate_vs_centroid"], g_stats["kl_logit_sum_vs_centroid"])

        _wm, r_stats = recalibrate_router_kl(x_eval, w_orig, clusters, centroid_ids=centroids, steps=30, lr=0.05)
        self.assertLessEqual(r_stats["kl_after"], r_stats["kl_before"])

    def test_mr75_loop2_f2l2_pools_and_projection_budget(self) -> None:
        pools = resolve_meta_expert_loop2_pools(40, gdn_only=True)
        self.assertEqual(pools["untied_prelude_layers"], [0, 1])
        self.assertEqual(pools["untied_coda_layers"], [38, 39])
        self.assertEqual(pools["local_only_layers_f2l2"], [0, 1, 38, 39])
        self.assertEqual(len(pools["interior_layers"]), 27)
        self.assertEqual(pools["loop_pools"], 2)
        for p_ids in pools["pools"].values():
            for a, b in zip(p_ids, p_ids[1:]):
                self.assertGreaterEqual(b - a, 2)

        b_v108 = compute_sub8b_parameter_budget(Sub8BBudgetConfig(csmoe_topology="mr75_loop2_f2l2"))
        b_v101 = compute_sub8b_parameter_budget(Sub8BBudgetConfig(csmoe_topology="uniform_triplet_v101"))
        m_v108 = build_40l_physical_shard_manifest(Sub8BBudgetConfig(csmoe_topology="mr75_loop2_f2l2"))

        self.assertTrue(m_v108["is_analytical_projection_only"])
        self.assertEqual(m_v108["evidence_class"], "projection")
        self.assertFalse(m_v108["is_pass_gate"])
        self.assertLess(b_v108["total_physical_params"], b_v101["total_physical_params"])
        self.assertLess(b_v108["projected_option_a_gib"], b_v101["projected_option_a_gib"])
        self.assertEqual(b_v108["csmoe_topology"], "mr75_loop2_f2l2")
        self.assertEqual(b_v108["meta_ratio"], 0.75)
        self.assertEqual(b_v108["local_ratio"], 0.25)

    def test_v108_physical_export_meta_reload_beats_v101_uniform_triplet(self) -> None:
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        def _make_sub():
            torch.manual_seed(2027)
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
            model = Qwen3_5MoeForCausalLM(cfg).to(dtype=torch.float32)
            sub_cfg = SubstrateConfig(
                num_hidden_layers=8, hidden_size=128, num_experts=24, num_experts_per_tok=2,
                moe_intermediate_size=64, shared_expert_intermediate_size=64,
                full_attention_interval=4, vocab_size=512,
            )
            return CorticalSubstrate(model, sub_cfg), cfg

        def _meta_factory(cfg_dict):
            return Qwen3_5MoeForCausalLM(Qwen3_5MoeTextConfig(**{
                k: v for k, v in cfg_dict.items() if k in Qwen3_5MoeTextConfig().to_dict()
            }))

        sub_a, q_cfg = _make_sub()
        sub_b, _ = _make_sub()
        ids = torch.randint(0, 512, (2, 10), generator=torch.Generator(device="cpu").manual_seed(2027))
        with torch.no_grad():
            ref_logits = sub_a.model(ids)["logits"].detach().float()

        m_v101 = Sub8BStructuralMerger(
            calibration_seed=1969, reap_keep_fraction=0.50, cluster_ratio=0.50,
            submoe_rank=8, csmoe_adapter_rank=4,
            csmoe_topology="uniform_triplet_v101", enable_ream_alignment=False, enable_non_centroid_gate_slicing=False,
        )
        m_v108 = Sub8BStructuralMerger(
            calibration_seed=1969, reap_keep_fraction=0.50, cluster_ratio=0.50,
            submoe_rank=8, csmoe_adapter_rank=4,
            csmoe_topology="mr75_loop2_f2l2", enable_ream_alignment=True, enable_non_centroid_gate_slicing=True,
        )
        rep1 = m_v101.merge_substrate(sub_a, calibration_tokens=20)
        rep8 = m_v108.merge_substrate(sub_b, calibration_tokens=20)
        self.assertLessEqual(rep8.extra["csmoe_group_mean_rel_mse"], rep1.extra["csmoe_group_mean_rel_mse"])
        self.assertLessEqual(rep8.extra["csmoe_group_mean_kl"], rep1.extra["csmoe_group_mean_kl"])
        self.assertTrue(rep8.submoe_beats_hcsmoe)

        with tempfile.TemporaryDirectory(prefix="armstrong_v108_phys_") as td:
            d1 = Path(td) / "v101"
            d8 = Path(td) / "v108"
            p1 = m_v101.materialize_and_export_checkpoint(sub_a, d1, raw_config=q_cfg.to_dict(), pack_format="hybrid_hub4_uint8", pack_profile="option_a", max_shard_bytes=262_144)
            p8 = m_v108.materialize_and_export_checkpoint(sub_b, d8, raw_config=q_cfg.to_dict(), pack_format="hybrid_hub4_uint8", pack_profile="option_a", max_shard_bytes=262_144)
            self.assertEqual(p8["csmoe_topology"], "mr75_loop2_f2l2")
            self.assertGreater(p8["csmoe_bases_deduplicated"], p1["csmoe_bases_deduplicated"])
            self.assertLess(p8["logical_params_after"], p1["logical_params_after"])

            man = json.loads((d8 / "sub8b_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["csmoe_topology"], "mr75_loop2_f2l2")
            self.assertEqual(man["layers"]["2"]["gate_row_slicing_mode"], "ream_non_centroid_sliced")
            self.assertEqual(man["layers"]["2"]["groups"]["g0"]["group_role"], "meta_shared")

            r1 = CorticalSubstrate.from_pruned_checkpoint(
                d1, device_map="cpu", dtype=torch.float32,
                model_factory=_meta_factory,
                stream_shards=True, factory_on_meta=True,
            )
            r8 = CorticalSubstrate.from_pruned_checkpoint(
                d8, device_map="cpu", dtype=torch.float32,
                model_factory=_meta_factory,
                stream_shards=True, factory_on_meta=True,
            )
            self.assertTrue(r8.shard_streaming_stats["built_on_meta"])
            self.assertTrue(r8.shard_streaming_stats["stream_shards_used"])
            self.assertIsInstance(r8.model.model.layers[2].mlp.experts, SubMoeFactorizedExperts3D)
            self.assertGreaterEqual(r8.sub8b_csmoe_refs_bound, 2)

            with torch.no_grad():
                l1 = r1.model(ids)["logits"].float()
                l8 = r8.model(ids)["logits"].float()
            self.assertTrue(torch.isfinite(l8).all().item())
            p_ref = F.softmax(ref_logits, dim=-1).clamp_min(1e-12)
            kl1 = float((p_ref * (p_ref.log() - F.log_softmax(l1, dim=-1))).sum(dim=-1).mean().item())
            kl8 = float((p_ref * (p_ref.log() - F.log_softmax(l8, dim=-1))).sum(dim=-1).mean().item())
            self.assertLessEqual(kl8, kl1)

    def test_ring0_and_ring1_ast_firewall_intact(self) -> None:
        hashes = verify_integrity(REPO_ROOT / "artifacts/ring0_sha256_manifest.json", repo_root=REPO_ROOT)
        self.assertEqual(len(hashes), len(RING0_PROTECTED_FILES))
        ast_rep = audit_ring1_tree(REPO_ROOT / "src/armstrong")
        self.assertTrue(ast_rep.passed, msg=ast_rep.summary())


if __name__ == "__main__":
    unittest.main()
