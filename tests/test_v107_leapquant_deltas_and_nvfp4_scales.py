"""Unit & integration tests for TASK-20261226-09 (v1.0.7 LeapQuant, DeltaS CarrierKV & Minima NVFP4)."""

from __future__ import annotations

from pathlib import Path
import unittest

import torch

from armstrong.cortex.fused_bitpack_kernels import (
    evaluate_minima_nvfp4_gate_parity,
    export_calibrated_nvfp4_kv_scales,
    harmonize_paired_gemm_nvfp4,
    pack_nvfp4_e2m1_block16,
    unpack_nvfp4_e2m1_block16,
)
from armstrong.cortex.state_and_kv_quant import (
    GdnLeapQuantStateQuantizer,
    WindowedGdnReplayBuffer,
    _pack_signed_6bit_4per_3bytes,
    _unpack_signed_6bit_4per_3bytes,
    compute_deltas_chunk_scores,
    evaluate_deltas_vs_recency_needle_recall,
    evaluate_gdn_leapquant_vs_lrb_bdr_64step,
)
from armstrong.rsi.ring0_evaluator import audit_ring1_tree, verify_integrity

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestLeapQuantGdnCompensators(unittest.TestCase):
    def test_6bit_bitpack_roundtrip_is_exact(self) -> None:
        vals = torch.arange(-31, 32, dtype=torch.float32)
        packed, n = _pack_signed_6bit_4per_3bytes(vals)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(n, 63)
        self.assertEqual(int(packed.numel()), 48)  # 64 padded * 3 / 4 = 48 bytes
        rec = _unpack_signed_6bit_4per_3bytes(packed, n)
        self.assertTrue(torch.equal(vals, rec))

    def test_leapquant_64step_reduces_drift_over_50pct_at_ge_4p5x(self) -> None:
        rep32 = evaluate_gdn_leapquant_vs_lrb_bdr_64step(
            num_layers=30, num_heads=4, state_dim=32, steps=64, window_size=8, seed=2027, compensator_rank=1, boundary_bits=6
        )
        self.assertTrue(rep32["meets_50pct_drift_reduction_gate"], msg=str(rep32))
        self.assertTrue(rep32["meets_4p5x_compression_gate"], msg=str(rep32))
        self.assertGreaterEqual(rep32["rel_l2_reduction_vs_lrb_bdr_pct"], 50.0)
        self.assertGreaterEqual(rep32["leapquant_ratio_vs_fp32"], 4.5)
        self.assertGreater(rep32["leapquant_full_mean_cosine"], rep32["lrb_bdr_mean_cosine"])

        rep64 = evaluate_gdn_leapquant_vs_lrb_bdr_64step(
            num_layers=30, num_heads=4, state_dim=64, steps=64, window_size=8, seed=2027, compensator_rank=2, boundary_bits=6
        )
        self.assertTrue(rep64["meets_50pct_drift_reduction_gate"], msg=str(rep64))
        self.assertTrue(rep64["meets_4p5x_compression_gate"], msg=str(rep64))
        self.assertLess(rep64["leapquant_full_mean_rel_l2"], rep64["leapquant_no_comp_mean_rel_l2"])

    def test_windowed_replay_buffer_leapquant_exact_rollback_and_compensator_tokens(self) -> None:
        buf = WindowedGdnReplayBuffer(window_size=6, use_leapquant=True, boundary_bits=6, compensator_rank=1)
        gen = torch.Generator(device="cpu").manual_seed(2027 + 5)
        saved_rec = {}
        saved_conv = {}
        for s in range(16):
            rec = {l: torch.randn((4, 32, 32), generator=gen) * 0.25 for l in range(2)}
            conv = {l: torch.randn((2, 4, 8), generator=gen) * 0.2 for l in range(2)}
            if s == 12:
                saved_rec = {l: v.clone() for l, v in rec.items()}
                saved_conv = {l: v.clone() for l, v in conv.items()}
            buf.push_step(s, rec, conv)

        rb_rec, rb_conv = buf.rollback_intra_window(12)
        for l in range(2):
            self.assertTrue(torch.equal(rb_rec[l], saved_rec[l]))
            self.assertTrue(torch.equal(rb_conv[l], saved_conv[l]))

        mem = buf.memory_report()
        self.assertEqual(mem["quantizer_mode"], "leapquant")
        self.assertEqual(mem["boundary_bits"], 6)
        self.assertGreaterEqual(mem["boundary_compression_ratio"], 4.5)
        self.assertGreater(mem["compensator_tokens_total"], 0)
        b_step, b_rec, b_conv = buf.restore_boundary(0)
        self.assertEqual(b_step, 0)
        self.assertTrue(torch.isfinite(b_rec[0]).all() and torch.isfinite(b_conv[0]).all())

        q = GdnLeapQuantStateQuantizer(boundary_bits=6, compensator_rank=1)
        pk = q.quantize_pack(saved_rec[0])
        uv = q.compensator_tokens(pk)
        self.assertIsNotNone(uv)
        assert uv is not None
        self.assertEqual(tuple(uv[0].shape), (4, 1, 32))
        self.assertEqual(tuple(uv[1].shape), (4, 1, 32))

        q8 = GdnLeapQuantStateQuantizer(boundary_bits=8, compensator_rank=1)
        pk8 = q8.quantize_pack(saved_rec[0])
        self.assertEqual(pk8.boundary_bits, 8)
        self.assertTrue(torch.isfinite(q8.dequantize(pk8)).all())


class TestDeltaSCarrierKVEviction(unittest.TestCase):
    def test_deltas_scores_detect_state_jump(self) -> None:
        s0 = torch.ones((2, 16, 16))
        s1 = s0 + 0.01
        s2 = s1 + torch.eye(16).unsqueeze(0) * 5.0
        scores = compute_deltas_chunk_scores([s0, s1, s2])
        self.assertEqual(len(scores), 3)
        self.assertGreater(scores[2], scores[1] * 20.0)

    def test_deltas_outperforms_recency_on_needle_recall_under_2p5pct_overhead(self) -> None:
        rep = evaluate_deltas_vs_recency_needle_recall(
            num_heads=4,
            head_dim=64,
            num_pages=32,
            page_size=16,
            needle_pages=(3, 7, 11, 16),
            keep_hot_frac=0.3125,
            sink_pages=1,
            recent_pages=2,
            calibration_seed=1969,
            eval_seed=2027,
        )
        self.assertTrue(rep["same_hot_dram_bytes"], msg=str(rep))
        self.assertTrue(rep["outperforms_recency"], msg=str(rep))
        self.assertGreater(rep["deltas_needle_recall"], rep["recency_needle_recall"])
        self.assertGreater(rep["deltas_retrieval_cosine"], rep["recency_retrieval_cosine"])
        self.assertTrue(rep["meets_overhead_2p5pct_gate"], msg=str(rep))


class TestMinimaNvfp4ScaleHarmonizer(unittest.TestCase):
    def test_nvfp4_block16_pack_and_seed_hygiene(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(1969)
        w = torch.randn((32, 64), generator=gen)
        pk = pack_nvfp4_e2m1_block16(w, block_size=16)
        self.assertEqual(pk.packed_q.dtype, torch.uint8)
        self.assertEqual(pk.block_scales_e4m3_u8.dtype, torch.uint8)
        self.assertGreater(pk.compression_ratio_vs_bf16(), 3.0)
        rec = unpack_nvfp4_e2m1_block16(pk)
        self.assertEqual(tuple(rec.shape), (32, 64))
        self.assertTrue(torch.isfinite(rec).all())

        # Calibration seed guard must strictly reject eval/vault seeds
        with self.assertRaises(ValueError):
            harmonize_paired_gemm_nvfp4(w[:16], w[16:], calibration_seed=2027)
        with self.assertRaises(ValueError):
            export_calibrated_nvfp4_kv_scales(w, w, calibration_seed=2029)

    def test_minima_gate_parity_and_ring0_ast(self) -> None:
        rep = evaluate_minima_nvfp4_gate_parity(calib_seed=1969, eval_seed=2027)
        self.assertTrue(rep["passed"], msg=str(rep))
        self.assertLess(rep["minima_z_silu_max_drift"], rep["naive_z_silu_max_drift"])
        self.assertLess(rep["minima_b_sigmoid_max_drift"], rep["naive_b_sigmoid_max_drift"])
        self.assertGreater(rep["z_drift_reduction_pct"], 0.0)
        self.assertGreater(rep["b_drift_reduction_pct"], 0.0)

        hashes = verify_integrity(REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=REPO_ROOT)
        self.assertEqual(len(hashes), 6)
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertEqual(len(fw.violations), 0)


if __name__ == "__main__":
    unittest.main()
