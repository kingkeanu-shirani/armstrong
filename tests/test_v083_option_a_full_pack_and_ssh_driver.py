"""Tests for Project Armstrong v0.8.3: Option A ~4.19 GiB full-model physical bitpack
and RunPod CLI v3.2 80 GB GPU cascade + secure OpenSSH/SCP driver."""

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

import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.compression_resilience import (
    BitPackedEmbedding,
    BitPackedExperts3D,
    BitPackedLinear,
    BitPackedSafetensorsCodec,
    DEFAULT_PACK_GROUP_SIZE,
    ExpertPrecisionLedger,
    GdnRecurrentStateGuard,
    capture_pre_compression_reference,
    classify_option_a_tensor,
    heal_compressed_moe_and_mtp,
    pack_8bit_1per_byte,
    unpack_8bit_1per_byte,
)
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.substrate import CorticalSubstrate

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python") if (REPO_ROOT / ".venv" / "bin" / "python").is_file() else sys.executable


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeMtpExperts3D(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_size, hidden_size) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_size, inter_size) * 0.02)

    def forward(self, h: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(h)
        for eid in range(min(self.num_experts, 1)):
            gu = F.linear(h, self.gate_up_proj[eid])
            g, u = gu.chunk(2, dim=-1)
            out = out + F.linear(F.silu(g) * u, self.down_proj[eid]) * top_k_weights[:, :1]
        return out


class _FakeMtpBlock(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int, num_experts: int) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.mlp.experts = _FakeMtpExperts3D(num_experts, hidden_size, inter_size)
        self.norm = nn.LayerNorm(hidden_size)


class _FakeVisualTower(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, hidden_size, kernel_size=2, stride=2)
        self.fc1 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.norm = nn.LayerNorm(hidden_size)


class _Qwen35WithNextnAndVit(nn.Module):
    """Multi-component Qwen3_5MoeForCausalLM + NEXTN MTP routed experts + ViT tower."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        cfg = base_model.config
        hs = int(cfg.hidden_size)
        vs = int(cfg.vocab_size)
        inter = int(cfg.moe_intermediate_size)
        self.config = cfg
        self.visual = _FakeVisualTower(hs)
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList([_FakeMtpBlock(hs, inter, num_experts=8)])
        self.mtp_proj = nn.Linear(hs, hs, bias=False)
        self.mtp_head = nn.Linear(hs, vs, bias=False)
        with torch.no_grad():
            self.mtp_head.weight.copy_(base_model.lm_head.weight)

    @property
    def model(self) -> nn.Module:
        return self.base_model.model

    @property
    def lm_head(self) -> nn.Module:
        return self.base_model.lm_head

    def forward(self, input_ids: torch.Tensor, **kwargs):
        out = self.base_model.model(input_ids=input_ids, **kwargs)
        h = out.last_hidden_state
        logits = self.base_model.lm_head(h)
        flat_h = h.reshape(-1, h.shape[-1])
        tk_i = torch.zeros((flat_h.shape[0], 1), dtype=torch.long, device=flat_h.device)
        tk_w = torch.ones((flat_h.shape[0], 1), dtype=flat_h.dtype, device=flat_h.device)
        mtp_exp_out = self.mtp.layers[0].mlp.experts(flat_h, tk_i, tk_w).reshape_as(h)
        mtp_h = self.mtp.layers[0].norm(h + 0.01 * mtp_exp_out)
        mtp_logits = self.mtp_head(h + 0.01 * self.mtp_proj(mtp_h))
        return {"logits": logits, "mtp_logits": mtp_logits, "hidden_states": h}



class TestOptionACodecsAndModules(unittest.TestCase):
    def test_int8_roundtrip_and_bitpacked_embedding_rowwise_exactness(self) -> None:
        gen = torch.Generator().manual_seed(1969 + 11)
        w = torch.randn((64, 128), generator=gen)
        pk, sc, meta = pack_8bit_1per_byte(w, group_size=128, use_hadamard=False)
        self.assertEqual(pk.dtype, torch.uint8)
        self.assertEqual(sc.dtype, torch.float16)
        rec = unpack_8bit_1per_byte(pk, sc, meta)
        cos = F.cosine_similarity(w.reshape(-1), rec.reshape(-1), dim=0).item()
        self.assertGreater(cos, 0.999)
        ratio = (w.numel() * 2) / float(pk.numel() + sc.numel() * 2)
        self.assertGreater(ratio, 1.95)

        emb_w = torch.randn((256, 128), generator=gen)
        from armstrong.cortex.compression_resilience import pack_4bit_2per_byte

        epk, esc, emeta = pack_4bit_2per_byte(emb_w, group_size=128, use_hadamard=True, hadamard_seed=1969)
        emb_mod = BitPackedEmbedding(epk, esc, emeta, output_dtype=torch.float32)
        ids = torch.tensor([[3, 17, 200, 3], [0, 42, 255, 17]], dtype=torch.long)
        fast_out = emb_mod(ids)
        ref_out = F.embedding(ids, emb_mod.dequantize_weight(torch.float32))
        self.assertTrue(torch.allclose(fast_out, ref_out, atol=1e-5, rtol=1e-5))

    def test_option_a_classifier_preserves_bf16_invariants(self) -> None:
        t2 = torch.zeros((64, 128))
        t3 = torch.zeros((8, 128, 64))
        t1 = torch.zeros((128,))
        self.assertEqual(classify_option_a_tensor("model.layers.0.mlp.experts.gate_up_proj", t3), "lm_routed_experts")
        self.assertEqual(classify_option_a_tensor("mtp.layers.0.mlp.experts.down_proj", t3), "mtp_routed_experts")
        self.assertEqual(classify_option_a_tensor("model.layers.0.linear_attn.in_proj_qkv.weight", t2), "gdn_mixers")
        self.assertEqual(classify_option_a_tensor("model.layers.3.self_attn.q_proj.weight", t2), "full_attn_mixers")
        self.assertEqual(classify_option_a_tensor("model.visual.blocks.0.attn.qkv.weight", t2), "visual_vit")
        self.assertEqual(classify_option_a_tensor("model.embed_tokens.weight", t2), "embed_tokens")
        self.assertEqual(classify_option_a_tensor("lm_head.weight", t2), "lm_head")
        self.assertEqual(classify_option_a_tensor("model.layers.0.mlp.shared_expert.down_proj.weight", t2), "shared_expert")
        # Must remain untouched BF16
        for k, t in (
            ("model.layers.0.mlp.gate.weight", t2),
            ("model.layers.0.mlp.shared_expert_gate.weight", torch.zeros((1, 128))),
            ("model.layers.0.input_layernorm.weight", t1),
            ("model.layers.0.linear_attn.A_log", t1),
            ("model.layers.0.linear_attn.dt_bias", t1),
            ("model.layers.0.linear_attn.conv1d.weight", torch.zeros((64, 1, 4))),
            ("mtp_head.weight", t2),
            ("mtp.norm.weight", t1),
            ("visual.patch_embed.weight", torch.zeros((128, 3, 2, 2))),
        ):
            self.assertEqual(classify_option_a_tensor(k, t), "keep_bf16", msg=f"Failed keep_bf16 for {k}")


class TestOptionARealMultiComponentCheckpoint(unittest.TestCase):
    def _make_cfg(self):
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

        return Qwen3_5MoeTextConfig(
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
            tie_word_embeddings=False,
        )

    def test_option_a_full_pack_reload_ridge_heal_mtp_and_replayssm(self) -> None:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        torch.manual_seed(1969)
        cfg = self._make_cfg()
        base = Qwen3_5MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
        wrapped = _Qwen35WithNextnAndVit(base).to(dtype=torch.bfloat16)
        sub = CorticalSubstrate(
            wrapped,
            CorticalSubstrate.from_pruned_checkpoint.__globals__["SubstrateConfig"](
                num_hidden_layers=4,
                hidden_size=128,
                num_experts=16,
                num_experts_per_tok=2,
                moe_intermediate_size=64,
                shared_expert_intermediate_size=64,
                full_attention_interval=4,
                vocab_size=4096,
            ),
        )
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
        mask = BrodmannLaminarMask(model_id="test-opt-a-4l", num_layers=4, num_experts_per_layer=16, layers=layers)
        d_reason = [torch.randint(0, 4096, (1, 8), dtype=torch.long), torch.randint(0, 4096, (1, 8), dtype=torch.long)]
        ref_snap = capture_pre_compression_reference(sub, d_reason)

        keep_before = {
            k: v.detach().cpu().clone()
            for k, v in wrapped.state_dict().items()
            if classify_option_a_tensor(k, v) == "keep_bf16" and ".mlp.gate." not in k
        }

        def _factory(raw_cfg: dict) -> nn.Module:
            from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

            clean = {k: v for k, v in raw_cfg.items() if k != "armstrong_surgery"}
            return _Qwen35WithNextnAndVit(Qwen3_5MoeForCausalLM(Qwen3_5MoeTextConfig.from_dict(clean)))

        with tempfile.TemporaryDirectory(prefix="armstrong_opt_a_") as td:
            root = Path(td)
            bf16_dir = root / "bf16"
            opt_a_dir = root / "opt_a"
            CheckpointSurgicalPacker(mask, surgery_generation=3, pack_format=None).pack_in_memory_substrate(
                sub, bf16_dir, raw_config=cfg.to_dict()
            )
            rep = CheckpointSurgicalPacker(
                mask, surgery_generation=3, pack_format="hybrid_hub4_uint8", pack_profile="option_a", pack_group_size=128
            ).pack_in_memory_substrate(sub, opt_a_dir, raw_config=cfg.to_dict())

            # Every component compacted physically on disk (tiny 4L fixture carries large BF16 mtp_head)
            self.assertLess(rep["physical_model_safetensors_bytes"], rep["bytes_before_bitpack"] * 0.40)
            c_before = rep["bitpack_stats"]["component_bytes_before"]
            c_after = rep["bitpack_stats"]["component_bytes_after"]
            for grp in ("lm_routed_experts", "mtp_routed_experts", "gdn_mixers", "full_attn_mixers", "visual_vit", "embed_tokens", "lm_head", "shared_expert"):
                self.assertIn(grp, c_after, msg=f"Missing packed group {grp}")
                self.assertLess(c_after[grp], c_before[grp], msg=f"{grp} did not shrink!")

            # Cold reload installs BitPackedExperts3D, BitPackedEmbedding, and BitPackedLinear across components
            reloaded = CorticalSubstrate.from_pruned_checkpoint(
                opt_a_dir, device_map="cpu", dtype=torch.float32, model_factory=_factory
            )
            self.assertTrue(reloaded.bitpack_enabled)
            self.assertEqual(reloaded.bitpack_profile, "option_a")
            self.assertEqual(reloaded.bitpack_installed_routed_modules, 4)
            self.assertGreater(reloaded.bitpack_installed_non_routed_modules, 20)
            self.assertIsInstance(reloaded.model.model.embed_tokens, BitPackedEmbedding)
            self.assertIsInstance(reloaded.model.lm_head, BitPackedLinear)
            self.assertIsInstance(reloaded.model.visual.fc1, BitPackedLinear)
            self.assertIsInstance(reloaded.model.mtp.layers[0].mlp.experts, BitPackedExperts3D)
            self.assertIsInstance(reloaded.model.model.layers[0].mlp.shared_expert.down_proj, BitPackedLinear)
            self.assertEqual(reloaded.model.model.layers[0].mlp.shared_expert.down_proj.meta["codec"], "int8_1per_byte")

            # Verify untouched BF16 tensors (norms, A_log, dt_bias, conv1d, mtp_other) have 0.0 drift
            rel_sd = reloaded.model.state_dict()
            for k, t_ref in keep_before.items():
                if k in rel_sd:
                    diff = float((rel_sd[k].detach().cpu().float() - t_ref.float()).abs().max().item())
                    self.assertEqual(diff, 0.0, msg=f"Untouched BF16 tensor mutated: {k} (diff={diff})")

            # Closed-form FP64 ridge healing runs directly on INT8 BitPackedLinear shared_expert.down_proj
            heal_rep = heal_compressed_moe_and_mtp(reloaded, ref_snap, d_reason, mtp_alpha_align=0.99)
            self.assertEqual(heal_rep["layers_healed"], 4)
            self.assertLessEqual(heal_rep["logit_kl_after"], heal_rep["logit_kl_before"] + 1e-6)
            self.assertGreaterEqual(heal_rep["mtp_top1_agreement_after"], 0.90)
            self.assertLessEqual(heal_rep["mtp_kl_after"] - heal_rep["mtp_kl_before"], 0.05)

            # Forward finite + ReplaySSM exact rollback
            with torch.no_grad():
                out = reloaded.model(d_reason[0])
                self.assertTrue(torch.isfinite(out["logits"]).all().item())
                self.assertTrue(torch.isfinite(out["mtp_logits"]).all().item())
            guard = GdnRecurrentStateGuard(min_dtype=torch.float32)
            cache = {0: {"recurrent_state": torch.randn((1, 2, 8, 8)), "k": torch.randn((1, 6, 8)), "v": torch.randn((1, 6, 8))}}
            orig_r = cache[0]["recurrent_state"].clone()
            ck = guard.checkpoint_state(cache, step_seq_len=6)
            cache[0]["recurrent_state"].add_(42.0)
            cache[0]["k"] = torch.cat([cache[0]["k"], torch.zeros((1, 2, 8))], dim=1)
            guard.rollback_on_mtp_reject(cache, ck, accepted_prefix_len=6)
            self.assertTrue(torch.equal(cache[0]["recurrent_state"], orig_r))
            self.assertEqual(int(cache[0]["k"].shape[1]), 6)





if __name__ == "__main__":
    unittest.main()
