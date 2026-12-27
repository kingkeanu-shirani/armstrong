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
    V070_RSI_EXACT_COMPONENT_BYTES,
    capture_pre_compression_reference,
    classify_option_a_tensor,
    heal_compressed_moe_and_mtp,
    pack_8bit_1per_byte,
    project_22p89b_checkpoint_breakdown,
    project_22p89b_checkpoint_gb,
    unpack_8bit_1per_byte,
)
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.substrate import CorticalSubstrate

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python") if (REPO_ROOT / ".venv" / "bin" / "python").is_file() else sys.executable
SCRIPT_18 = REPO_ROOT / "scripts" / "18_run_v080_neuromorphic_hyper_rsi.py"
SCRIPT_20 = REPO_ROOT / "scripts" / "20_runpod_v080_edge_cloud_driver.py"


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


class TestOptionAByteModel(unittest.TestCase):
    def test_exact_26_shard_v070_rsi_byte_projections(self) -> None:
        s18 = _load_mod(SCRIPT_18, "armstrong_s18_v083_test")
        # Non-routed + ghost BF16 floor matches exact 26-shard measurement
        non_routed_b = sum(v for k, v in V070_RSI_EXACT_COMPONENT_BYTES.items() if k != "lm_routed_experts")
        self.assertAlmostEqual(non_routed_b / (1024 ** 3), 6.9887, places=4)

        t_bpw, _ = s18._compute_brodmann_projected_bpw("ternary_uint8", group_size=128, routed_retention=0.58)
        t_opt_a = project_22p89b_checkpoint_breakdown(t_bpw, routed_retention=0.58, pack_profile="option_a")
        self.assertLessEqual(t_opt_a["total_gib"], 4.05)
        self.assertLessEqual(t_opt_a["total_gb_decimal"], 4.35)
        self.assertAlmostEqual(t_opt_a["total_gib"], 3.9683, places=3)

        h_bpw, counts = s18._compute_brodmann_projected_bpw("hybrid_hub4_uint8", group_size=128, routed_retention=0.58)
        h_opt_a = project_22p89b_checkpoint_breakdown(h_bpw, routed_retention=0.58, pack_profile="option_a")
        self.assertLessEqual(counts["hub4_slots"], 720)
        self.assertLessEqual(h_opt_a["total_gib"], 4.35)
        self.assertLessEqual(h_opt_a["total_gb_decimal"], 4.70)
        self.assertAlmostEqual(h_opt_a["total_gib"], 4.1941, places=3)
        self.assertAlmostEqual(h_opt_a["total_gb_decimal"], 4.5034, places=3)

        # Routed-only BF16 honestly exposes the ~9.22-9.45 GiB BF16 floor (legacy 5.2% bug removed)
        t_bf16 = project_22p89b_checkpoint_breakdown(t_bpw, routed_retention=0.58, pack_profile="routed_only_bf16")
        h_bf16 = project_22p89b_checkpoint_breakdown(h_bpw, routed_retention=0.58, pack_profile="routed_only_bf16")
        self.assertAlmostEqual(t_bf16["total_gib"], 9.2208, places=3)
        self.assertAlmostEqual(h_bf16["total_gib"], 9.4466, places=3)

        # ExpertPrecisionLedger delegates to exact model
        ledger = ExpertPrecisionLedger(profile_name="test", group_size=128)
        self.assertAlmostEqual(
            ledger.projected_22p89b_gb(),
            project_22p89b_checkpoint_gb(ledger.effective_routed_bpw(), routed_retention=1.0, pack_profile="option_a"),
            places=4,
        )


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

    def test_script_18_option_a_on_real_packed_4l_checkpoint_and_preserved_mtp(self) -> None:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        torch.manual_seed(1969)
        cfg = self._make_cfg()
        model = Qwen3_5MoeForCausalLM(cfg).to(dtype=torch.bfloat16)
        sub = CorticalSubstrate(
            model,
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
        # Attach HF-style preserved_mtp_state_dict containing both mtp_routed_experts & mtp_other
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
        mask = BrodmannLaminarMask(model_id="test-opt-a-hf-4l", num_layers=4, num_experts_per_layer=16, layers=layers)
        with tempfile.TemporaryDirectory(prefix="armstrong_v083_s18_") as td:
            root = Path(td)
            ckpt_dir = root / "src_ckpt"
            out_dir = root / "out"
            CheckpointSurgicalPacker(mask, surgery_generation=1, pack_format=None).pack_in_memory_substrate(
                sub, ckpt_dir, raw_config=cfg.to_dict()
            )
            (ckpt_dir / "tokenizer_config.json").write_text(
                json.dumps({"tokenizer_class": "SyntheticTextTokenizer", "vocab_size": 4096}, indent=2), encoding="utf-8"
            )
            proc = subprocess.run(
                [
                    VENV_PYTHON, str(SCRIPT_18),
                    "--checkpoint-dir", str(ckpt_dir),
                    "--pack-format", "hybrid_hub4_uint8",
                    "--pack-profile", "option_a",
                    "--structural-cut", "gen3",
                    "--generations", "4",
                    "--per-track", "4",
                    "--warmstart-steps", "2",
                    "--output-dir", str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=300,
            )
            rep_path = out_dir / "v080_hyper_compact_report.json"
            if rep_path.is_file():
                _r = json.loads(rep_path.read_text(encoding="utf-8"))
                rep_diag = json.dumps({
                    "overall_passed": _r.get("overall_passed"),
                    "bl3_passed": _r.get("brain_layout_3", {}).get("passed"),
                    "warmstart_passed": (_r.get("warmstart_gspo_r3") or {}).get("passed"),
                    "bp_all_passed": _r.get("physical_bitpack", {}).get("all_passed"),
                    "bp_fmt": _r.get("physical_bitpack", {}).get("formats", {}).get("hybrid_hub4_uint8"),
                    "rsi_promoted": _r.get("hyper_rsi_campaign", {}).get("promoted_count"),
                    "rsi_rungs": _r.get("hyper_rsi_campaign", {}).get("rungs_promoted"),
                    "rsi_byte_delta": _r.get("hyper_rsi_campaign", {}).get("byte_delta"),
                }, indent=2)
            else:
                rep_diag = "(no report)"
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1000:]}\nDIAG:\n{rep_diag}")
            rep = json.loads((out_dir / "v080_hyper_compact_report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["overall_passed"])
            fmt_info = rep["physical_bitpack"]["formats"]["hybrid_hub4_uint8"]
            self.assertEqual(fmt_info["pack_profile"], "option_a")
            self.assertEqual(fmt_info["bitpack_installed_routed_modules"], 4)
            self.assertGreater(fmt_info["bitpack_installed_non_routed_modules"], 20)
            self.assertEqual(fmt_info["mtp_other_max_abs_delta"], 0.0)
            self.assertLessEqual(fmt_info["projected_gen3_cut_22p89b_gb"], 4.35)
            self.assertLessEqual(fmt_info["projected_gen3_option_a_gb_decimal"], 4.70)
            self.assertAlmostEqual(fmt_info["projected_gen3_routed_only_bf16_gib"], 9.4466, places=3)


class TestRunPodV32CascadeAndSshDriver(unittest.TestCase):
    def setUp(self) -> None:
        self.s20 = _load_mod(SCRIPT_20, "armstrong_s20_v083_test")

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

    def _mock_catalog(self, h100_pcie_avail: bool = False):
        return [
            {
                "gpuId": "NVIDIA H100 PCIe",
                "available": h100_pcie_avail,
                "secureCloud": True,
                "securePricePerHr": 2.89,
                "stockStatus": "High" if h100_pcie_avail else "None",
                "dataCenterAvailability": [{"dataCenterId": "US-KS-2", "stockStatus": "High"}] if h100_pcie_avail else [],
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
                "gpuId": "NVIDIA A100-SXM4-80GB",
                "available": True,
                "secureCloud": True,
                "securePricePerHr": 2.19,
                "stockStatus": "High",
                "dataCenterAvailability": [{"dataCenterId": "US-MD-1", "stockStatus": "High"}],
            },
        ]

    def test_gpu_cascade_image_wait_timeout_cleanup_and_decimal_quota(self) -> None:
        gb_dec = 1_000_000_000.0

        class FakeHf:
            def __init__(self, used_gb_dec: float = 91.7127, remote_gb_dec: float = 4.5034):
                self.used_gb_dec = used_gb_dec
                self.remote_gb_dec = remote_gb_dec

            def list_models(self, author: str):
                return [SimpleNamespace(id=f"{author}/v070-rsi", private=True)]

            def list_repo_tree(self, repo_id: str, repo_type: str = "model", recursive: bool = True):
                if "v070-rsi" in repo_id:
                    return [SimpleNamespace(path="model.safetensors", size=int(self.used_gb_dec * gb_dec))]
                return [SimpleNamespace(path="model.safetensors", size=int(self.remote_gb_dec * gb_dec))]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = self._make_fake_home(root)
            out = root / "out"

            # 1. v1.0.9: High-stock A100-SXM4-80GB (US-MD-1 High) ranked above H100 80GB HBM3 (US-NE-1 Medium)
            #    using --template-id runpod-torch-v280, --ports 22/tcp, --ssh, --wait-timeout 10m
            state = {"pods": [], "calls": []}

            def rp_ok(args, env=None):
                state["calls"].append(list(args))
                if args[:2] == ["gpu", "list"]:
                    return SimpleNamespace(returncode=0, stdout=json.dumps(self._mock_catalog(False)), stderr="")
                if args[:2] == ["pod", "list"]:
                    return SimpleNamespace(returncode=0, stdout=json.dumps(state["pods"]), stderr="")
                if args[:2] == ["pod", "create"]:
                    self.assertIn("--template-id", args)
                    self.assertIn(self.s20.DEFAULT_RUNPOD_TEMPLATE_ID, args)
                    self.assertIn("--ports", args)
                    self.assertIn("22/tcp", args)
                    self.assertIn("--wait", args)
                    self.assertIn("--wait-timeout", args)
                    self.assertIn("10m", args)
                    self.assertIn("NVIDIA A100-SXM4-80GB", args)
                    state["pods"].append({"id": "pod_a100_sxm4_01"})
                    return SimpleNamespace(returncode=0, stdout=json.dumps({"id": "pod_a100_sxm4_01"}), stderr="")
                if args[:2] == ["pod", "delete"]:
                    state["pods"] = [p for p in state["pods"] if p["id"] != args[2]]
                    return SimpleNamespace(returncode=0, stdout="ok", stderr="")
                return SimpleNamespace(returncode=1, stdout="", stderr="bad")

            rep = self.s20.run_cloud_driver(
                pack_profile="option_a",
                max_checkpoint_gb=5.0,
                use_decimal_gb=True,
                output_dir=out,
                env={},
                home_dir=home,
                runpod_cli=rp_ok,
                hf_api=FakeHf(used_gb_dec=91.7127, remote_gb_dec=4.5034),
                remote_runner=lambda pid, _cmd: {"pod_id": pid, "final_checkpoint_bytes": int(4.5034 * gb_dec)},
            )
            self.assertEqual(rep["status"], "COMPLETED")
            self.assertEqual(rep["selected_gpu"]["gpu_id"], "NVIDIA A100-SXM4-80GB")
            self.assertLessEqual(rep["selected_gpu"]["max_runtime_sec"] * 2.19 / 3600.0, 15.00 + 1e-6)
            self.assertTrue(rep["pod_deleted"])
            self.assertEqual(state["pods"], [])
            self.assertTrue(rep["secret_scan_clean"])

            # 2. v0.8.4: wait_timeout deletes stalled pod #1, verifies [], retries distinct High/Medium SKU #2,
            #    deletes stalled pod #2, verifies [], then halts with FAILED_CLOUD_HALT (never PENDING)
            state_to = {"pods": [], "deleted": [], "creates": 0}

            def rp_timeout(args, env=None):
                if args[:2] == ["gpu", "list"]:
                    return SimpleNamespace(returncode=0, stdout=json.dumps(self._mock_catalog(False)), stderr="")
                if args[:2] == ["pod", "list"]:
                    return SimpleNamespace(returncode=0, stdout=json.dumps(state_to["pods"]), stderr="")
                if args[:2] == ["pod", "create"]:
                    state_to["creates"] += 1
                    pid = f"pod_wait_timeout_7{state_to['creates']}"
                    state_to["pods"].append({"id": pid})
                    return SimpleNamespace(
                        returncode=1,
                        stdout="",
                        stderr=json.dumps({"error": "wait_timeout", "podId": pid}),
                    )
                if args[:2] == ["pod", "delete"]:
                    state_to["deleted"].append(args[2])
                    state_to["pods"] = [p for p in state_to["pods"] if p["id"] != args[2]]
                    return SimpleNamespace(returncode=0, stdout="deleted", stderr="")
                return SimpleNamespace(returncode=1, stdout="", stderr="bad")

            with self.assertRaisesRegex(RuntimeError, "pod_wait_timeout_72"):
                self.s20.run_cloud_driver(
                    pack_profile="option_a",
                    max_checkpoint_gb=5.0,
                    use_decimal_gb=True,
                    output_dir=out,
                    env={},
                    home_dir=home,
                    runpod_cli=rp_timeout,
                    hf_api=FakeHf(),
                )
            self.assertEqual(state_to["creates"], 2)
            self.assertEqual(state_to["deleted"], ["pod_wait_timeout_71", "pod_wait_timeout_72"])
            self.assertEqual(state_to["pods"], [])
            fail_rep = json.loads((out / "v080_cloud_driver_report.json").read_text(encoding="utf-8"))
            self.assertEqual(fail_rep["status"], "FAILED_CLOUD_HALT")
            self.assertTrue(fail_rep["pod_deleted"])
            self.assertTrue(fail_rep["queue_continuity_plan"]["promote_next_task"])
            self.assertTrue(fail_rep["queue_continuity_plan"]["local_fallback_mode"])
            self.assertTrue(fail_rep["secret_scan_clean"])

            # 3. Decimal HF quota guard blocks 96.0 GB + 5.0 GB > 100.0 GB decimal
            with self.assertRaisesRegex(RuntimeError, "quota guard"):
                self.s20.run_cloud_driver(
                    pack_profile="option_a",
                    max_checkpoint_gb=5.0,
                    use_decimal_gb=True,
                    output_dir=out,
                    env={},
                    home_dir=home,
                    runpod_cli=rp_ok,
                    hf_api=FakeHf(used_gb_dec=96.0),
                )

    def test_live_ssh_runner_pipes_token_via_stdin_never_argv_and_pulls_reports(self) -> None:
        secret_tok = "hf_supersecretmocktoken1234567890"
        recorded: list[dict] = []

        def fake_rp(args, env=None):
            if args[:2] == ["ssh", "info"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"command": "ssh root@203.0.113.10 -p 22022 -i ~/.ssh/id_ed25519"}),
                    stderr="",
                )
            return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

        def fake_sub(cmd, input=None, capture_output=True, text=True, check=False, timeout=None):
            recorded.append({"cmd": list(cmd), "input": input, "timeout": timeout})
            # Assert secret NEVER appears in any argv token!
            for tok in cmd:
                self.assertNotIn(secret_tok, str(tok))
            if cmd[:1] == ["git"] and "bundle" in cmd:
                Path(cmd[cmd.index("create") + 1]).write_text("bundle", encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if cmd[0] == "ssh" and "bash -c" in cmd[-1]:
                return SimpleNamespace(returncode=0, stdout="FINAL_CKPT_BYTES=4503400000\n", stderr="")
            if cmd[0] == "scp" and cmd[-1].endswith(".json"):
                Path(cmd[-1]).write_text(json.dumps({"ok": True}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if cmd[0] == "scp" and cmd[-1].endswith(".md"):
                Path(cmd[-1]).write_text("# summary\n", encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            runner = self.s20.build_live_ssh_remote_runner(
                runpod_cli=fake_rp,
                sub_env={},
                hf_token=secret_tok,
                local_output_dir=Path(td),
                max_runtime_sec=4920,
                subprocess_run=fake_sub,
            )
            script = self.s20.build_remote_execution_script(
                source_repo="beyblado5/armstrong-18b-a3b-brodmann-v070-rsi",
                target_repo="beyblado5/armstrong-18b-a3b-brodmann-v080-edge-2p5b",
                pack_format="hybrid_hub4_uint8",
                pack_profile="option_a",
                generations=5,
                max_checkpoint_gb=5.0,
                use_decimal_gb=True,
            )
            res = runner("pod_ssh_01", script)
            self.assertEqual(res["final_checkpoint_bytes"], 4503400000)
            self.assertGreaterEqual(len(res["pulled_reports"]), 2)
            # Token was piped strictly once via stdin and NEVER leaked into result JSON
            stdin_tok_calls = [r for r in recorded if r["input"] and secret_tok in r["input"]]
            self.assertEqual(len(stdin_tok_calls), 1)
            self.assertEqual(self.s20.scan_text_for_secrets(json.dumps(res), extra_secrets=[secret_tok]), [])
            # Verify remote chmod 600 + rm cleanup + StrictHostKeyChecking=accept-new + BatchMode=yes
            self.assertTrue(any("chmod 600" in " ".join(r["cmd"]) for r in recorded))
            self.assertTrue(any("rm -f /root/.config/armstrong/hf_token" in " ".join(r["cmd"]) for r in recorded))
            self.assertTrue(any("StrictHostKeyChecking=accept-new" in r["cmd"] for r in recorded if r["cmd"][0] == "ssh"))


if __name__ == "__main__":
    unittest.main()
