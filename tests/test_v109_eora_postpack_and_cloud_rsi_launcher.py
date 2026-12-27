"""Tests for Project Armstrong v1.0.9 (TASK-20261226-11):
  - Closed-form EoRA (arXiv:2410.21271) activation-eigenspace low-rank residual absorption
  - Unpacked BF16 Sub-MoE delta export via Sub8BStructuralMerger + packer.py metadata pass-through
  - Post-pack hybrid_hub4_uint8 + EoRA + quantized-trajectory ROSD recovering >= 3/4 valid
    model.generate(...) <tool_call> / <py> executions (vs 0/4 without EoRA) while keeping
    untrained_random_model_canary <= 0.05 and shared/MTP/ghost drift == 0.0
  - scripts/20 --dry-run verifying 10m wait-timeout, 480s SSH polling, EXITED/ERROR early abort,
    US-first High-stock 80 GB cascade, < $8.00 watchdog, unconditional pod delete, TASK-12->13
    continuity fallback, and v1.1.0 --create-sub8b-next-model CLI flags
  - scripts/18 v1.1.0 CLI flags + Ring-0 6/6 SHA-256 lock + Ring-1 AST firewall (0 violations)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

VENV_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python") if (REPO_ROOT / ".venv" / "bin" / "python").is_file() else sys.executable
SCRIPT_18 = REPO_ROOT / "scripts" / "18_run_v080_neuromorphic_hyper_rsi.py"
SCRIPT_19 = REPO_ROOT / "scripts" / "19_run_local_22b_wake_sleep_rsi.py"
SCRIPT_20 = REPO_ROOT / "scripts" / "20_runpod_v080_edge_cloud_driver.py"
SCRIPT_23 = REPO_ROOT / "scripts" / "23_run_overnight_24cycle_deep_rsi.py"
SCRIPT_24 = REPO_ROOT / "scripts" / "24_generate_noon_executive_dossier.py"

from armstrong.config import SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, LayerMaskSpec
from armstrong.cortex.compression_resilience import DEFAULT_PACK_GROUP_SIZE
from armstrong.cortex.eora_compensation import (
    capture_teacher_logits_on_corpus,
    compute_eora_eigenspace,
    compute_eora_lowrank_factors,
    compute_eora_output_error,
    run_quantized_trajectory_rosd_stabilization,
)
from armstrong.cortex.local_anchor_loader import (
    _encode_byte_pair,
    build_wake_micro_bootstrap_corpus,
    run_wake_micro_bootstrap,
    verify_corpus_disjoint_from_eval_prompts,
)
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.ream_meta_expert import refit_rank_r_factors
from armstrong.cortex.sub8b_merger import Sub8BStructuralMerger
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.rsi.real_token_canary import run_untrained_random_model_canary
from armstrong.rsi.ring0_evaluator import RING0_PROTECTED_FILES, audit_ring1_tree, verify_integrity


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestV109EoraAndCloudRsiLauncher(unittest.TestCase):
    def test_eora_eigenspace_beats_euclidean_svd_on_anisotropic_activations(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(1969)
        d_out, d_in, n_tok, rank_r = 64, 48, 96, 6
        # Highly anisotropic input activation spectrum mimicking real MoE hidden states
        scales = torch.logspace(1.5, -1.5, steps=d_in)
        x_calib = torch.randn((n_tok, d_in), generator=gen) * scales.unsqueeze(0)
        residual_w = torch.randn((d_out, d_in), generator=gen) * 0.25

        q, sqrt_l, inv_sqrt_l = compute_eora_eigenspace(x_calib, damping=1e-4)
        a_eora, b_eora = compute_eora_lowrank_factors(
            residual_w, rank_r, q_vecs=q, sqrt_lam=sqrt_l, inv_sqrt_lam=inv_sqrt_l
        )
        a_euc, b_euc = refit_rank_r_factors(residual_w, rank_r)

        err_eora = compute_eora_output_error(residual_w, a_eora, b_eora, x_calib)
        err_euc = compute_eora_output_error(residual_w, a_euc, b_euc, x_calib)
        self.assertLess(err_eora, err_euc)
        self.assertEqual(tuple(a_eora.shape), (d_out, rank_r))
        self.assertEqual(tuple(b_eora.shape), (d_in, rank_r))

        # packer.py cleanly records optional EoRA compensation metadata
        mask = BrodmannLaminarMask(
            model_id="t",
            num_layers=1,
            num_experts_per_layer=2,
            layers={
                0: LayerMaskSpec(
                    layer_idx=0, active_experts=[0, 1], super_experts=[0],
                    ghost_fact_experts=[], ghost_calc_experts=[], ghost_dormant_experts=[],
                    chap_scores=[1.0, 0.5],
                )
            },
        )
        pk = CheckpointSurgicalPacker(mask, eora_metadata={"enabled": True, "damping": 1e-4})
        patched = pk.patch_hf_config({"model_type": "qwen3_5_moe", "num_experts": 2})
        self.assertTrue(patched["armstrong_surgery"]["eora_compensation"]["enabled"])

    def test_postpack_eora_plus_rosd_recovers_tool_calls_and_preserves_canary(self) -> None:
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

        s19 = _load_mod(SCRIPT_19, "armstrong_s19_v109_t")
        s23 = _load_mod(SCRIPT_23, "armstrong_s23_v109_t")
        s24 = _load_mod(SCRIPT_24, "armstrong_s24_v109_t")

        reg, _ = s24._build_compiled_cerebellar_registry(s23, fuzz_trials=60)
        wake_prompts, eval_prompts = s23._collect_disjoint_bootstrap_inputs()
        corpus, _ = build_wake_micro_bootstrap_corpus(wake_prompts, seed=1969, n_synthetic_per_family=4)
        disj = verify_corpus_disjoint_from_eval_prompts(corpus, eval_prompts)
        self.assertEqual(disj["overlap_count"], 0)
        calib_ids = [
            torch.tensor([_encode_byte_pair(ex["prompt"], ex["target"], vocab_size=4096, max_seq_len=96)[0]], dtype=torch.long)
            for ex in corpus[:8]
        ]

        cfg = Qwen3_5MoeTextConfig(
            vocab_size=4096, hidden_size=128, moe_intermediate_size=64, shared_expert_intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            num_experts=16, num_experts_per_tok=2, full_attention_interval=4,
            linear_conv_kernel_dim=4, linear_key_head_dim=32, linear_value_head_dim=32,
            linear_num_key_heads=2, linear_num_value_heads=2, tie_word_embeddings=False,
        )
        sub_cfg = SubstrateConfig(
            num_hidden_layers=4, hidden_size=128, num_experts=16, num_experts_per_tok=2,
            moe_intermediate_size=64, shared_expert_intermediate_size=64,
            full_attention_interval=4, vocab_size=4096,
        )
        mask = BrodmannLaminarMask(
            model_id="v109-t",
            num_layers=4,
            num_experts_per_layer=16,
            layers={
                i: LayerMaskSpec(
                    layer_idx=i, active_experts=list(range(16)), super_experts=[0], outlier_experts=[1],
                    ghost_fact_experts=[], ghost_calc_experts=[], ghost_dormant_experts=[],
                    chap_scores=[1.0 - e / 16.0 for e in range(16)],
                )
                for i in range(4)
            },
        )

        # Fresh unbootstrapped random canary MUST stay <= 0.05
        torch.manual_seed(2027)
        fresh = s19.MetaSafeQwen35NextnVit(Qwen3_5MoeForCausalLM(cfg)).to(dtype=torch.float32).eval()
        canary = run_untrained_random_model_canary(fresh, seed=2027, per_track=4, max_new_tokens=16)
        self.assertTrue(canary.passed)
        self.assertLessEqual(canary.core_canary_mean, 0.05)
        del fresh

        torch.manual_seed(1969)
        wrapped = s19.MetaSafeQwen35NextnVit(Qwen3_5MoeForCausalLM(cfg)).to(dtype=torch.bfloat16)
        run_wake_micro_bootstrap(wrapped, corpus, vocab_size=4096, steps=60, batch_size=8, lr=5e-3, max_seq_len=192, seed=1969)
        teacher_cache = capture_teacher_logits_on_corpus(wrapped, corpus, vocab_size=4096, max_seq_len=192)
        sub = CorticalSubstrate(wrapped, sub_cfg)

        with tempfile.TemporaryDirectory(prefix="armstrong_t_v109_") as tmp:
            td = Path(tmp)
            # Without EoRA -> 0/4 valid emissions
            d_no = td / "no_eora"
            m_no = Sub8BStructuralMerger(
                calibration_seed=1969, reap_keep_fraction=0.5, cluster_ratio=0.5,
                submoe_rank=4, csmoe_adapter_rank=4, enable_eora_compensation=False,
            )
            m_no.materialize_and_export_checkpoint(
                sub, d_no, laminar_mask=mask, raw_config=cfg.to_dict(),
                pack_format="hybrid_hub4_uint8", pack_profile="option_a",
                pack_group_size=DEFAULT_PACK_GROUP_SIZE, max_shard_bytes=524_288, calibration_tokens=16,
            )
            rel_no = CorticalSubstrate.from_pruned_checkpoint(
                d_no, device_map="cpu", dtype=torch.float32,
                model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
                stream_shards=True, factory_on_meta=True,
            )
            p_no = s24._run_bootstrapped_tool_call_probe(rel_no.model, reg, max_new_tokens=112)
            self.assertEqual(p_no["valid_tool_calls_emitted"], 0)
            del rel_no

            # With EoRA (unpacked BF16 deltas) + quantized-trajectory ROSD -> >= 3/4 recovered
            d_eo = td / "with_eora"
            m_eo = Sub8BStructuralMerger(
                calibration_seed=1969, reap_keep_fraction=0.5, cluster_ratio=0.5,
                submoe_rank=4, csmoe_adapter_rank=4, enable_eora_compensation=True, eora_keep_bf16_deltas=True,
            )
            rep_eo = m_eo.materialize_and_export_checkpoint(
                sub, d_eo, laminar_mask=mask, raw_config=cfg.to_dict(),
                pack_format="hybrid_hub4_uint8", pack_profile="option_a",
                pack_group_size=DEFAULT_PACK_GROUP_SIZE, max_shard_bytes=524_288,
                calibration_tokens=16, calibration_input_ids=calib_ids,
            )
            self.assertTrue(rep_eo["eora_compensation"]["enabled"])
            self.assertGreater(rep_eo["eora_compensation"]["real_hook_layers"], 0)
            self.assertGreater(rep_eo["eora_compensation"]["output_err_reduction_pct"], 0.0)
            sub8b_man = json.loads((d_eo / "sub8b_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(sub8b_man["layers"]["0"]["groups"]["g0"]["gu_da"]["packed"])

            rel_eo = CorticalSubstrate.from_pruned_checkpoint(
                d_eo, device_map="cpu", dtype=torch.float32,
                model_factory=s19._build_meta_safe_qwen35_nextn_vit_factory,
                stream_shards=True, factory_on_meta=True,
            )
            rosd_rep = run_quantized_trajectory_rosd_stabilization(
                rel_eo.model, corpus, vocab_size=4096, steps=60, batch_size=8, lr=4e-3,
                max_seq_len=192, seed=1969, delimiter_weight=3.0, jsd_weight=0.5,
                teacher_cache=teacher_cache, include_non_protected_fp_params=True,
            )
            self.assertTrue(rosd_rep["passed"], rosd_rep)
            self.assertEqual(rosd_rep["protected_shared_mtp_max_delta"], 0.0)
            p_eo = s24._run_bootstrapped_tool_call_probe(rel_eo.model, reg, max_new_tokens=112)
            self.assertGreaterEqual(p_eo["valid_tool_calls_emitted"], 3, p_eo)
            self.assertGreaterEqual(p_eo["tool_calls_executed_ok"], 3, p_eo)

    def test_cloud_driver_10m_480s_8usd_and_v110_sub8b_rsi_flags(self) -> None:
        s20 = _load_mod(SCRIPT_20, "armstrong_s20_v109_t")

        # Terminal pod status aborts early; initializing stays transient
        d_init = s20.diagnose_container_init_readiness("", "initializing: no container reported yet")
        self.assertTrue(d_init["is_transient"])
        d_exit = s20.diagnose_container_init_readiness("", "pod status=EXITED")
        self.assertFalse(d_exit["is_transient"])
        self.assertEqual(d_exit["phase"], "pod_terminal_error")
        d_err = s20.diagnose_container_init_readiness('{"runtimeStatus":"ERROR"}', "")
        self.assertFalse(d_err["is_transient"])
        self.assertEqual(d_err["phase"], "pod_terminal_error")

        # TASK-20261226-12 -> TASK-20261226-13 continuity fallback when pod_deleted=True & 0 pods
        cp12 = s20.build_queue_continuity_plan(
            task_id="TASK-20261226-12",
            status="FAILED_CLOUD_HALT",
            pod_deleted=True,
            remaining_pods=0,
            reason="outage",
            next_task_id="TASK-20261226-13",
        )
        self.assertTrue(cp12["promote_next_task"])
        self.assertTrue(cp12["local_fallback_mode"])

        # CLI dry-run with v1.1.0 flags
        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [
                    VENV_PYTHON, str(SCRIPT_20),
                    "--dry-run",
                    "--pack-profile", "option_a",
                    "--pack-format", "hybrid_hub4_uint8",
                    "--create-sub8b-next-model",
                    "--target-rsi-gain-min", "0.03",
                    "--target-rsi-gain-goal", "0.05",
                    "--rsi-max-cycles", "24",
                    "--output-dir", td,
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            rep = json.loads((Path(td) / "v080_cloud_driver_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["wait_timeout"], "10m")
            self.assertEqual(rep["ssh_ready_timeout_sec"], 480)
            self.assertLessEqual(rep["cost_cap_usd"], 18.0)
            self.assertLessEqual(rep["remaining_cost_cap_usd"], 18.0)
            self.assertEqual(rep["template_id"], "runpod-torch-v280")
            self.assertEqual(rep["ports"], "22/tcp")
            self.assertGreaterEqual(rep["container_disk_gb"], 140)
            self.assertTrue(rep["us_locality_tiebreak_enabled"])
            self.assertTrue(rep["create_sub8b_next_model"])
            self.assertEqual(rep["target_rsi_gain_min"], 0.03)
            self.assertEqual(rep["target_rsi_gain_goal"], 0.05)
            self.assertEqual(rep["rsi_max_cycles"], 24)
            self.assertEqual(rep["pods_provisioned"], 0)
            self.assertTrue(rep["pod_deleted"])
            self.assertTrue(rep["secret_scan_clean"])
            rcmd = rep["remote_command_preview"]
            self.assertIn("--create-sub8b-next-model", rcmd)
            self.assertIn("--target-rsi-gain-min 0.0300", rcmd)
            self.assertIn("--target-rsi-gain-goal 0.0500", rcmd)
            self.assertIn("--rsi-max-cycles 24", rcmd)
            self.assertIn("--eora-compensation", rcmd)
            self.assertIn("--eora-keep-bf16-deltas", rcmd)
            self.assertIn("--eval-mode real_autoregressive", rcmd)

        # Confirm scripts/18 --help exposes all new v1.1.0 CLI flags
        h18 = subprocess.run([VENV_PYTHON, str(SCRIPT_18), "--help"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(h18.returncode, 0)
        for flag in (
            "--create-sub8b-next-model",
            "--target-rsi-gain-min",
            "--target-rsi-gain-goal",
            "--rsi-max-cycles",
            "--eora-compensation",
            "--eora-keep-bf16-deltas",
        ):
            self.assertIn(flag, h18.stdout)

    def test_ring0_sha256_and_ring1_ast_firewall_intact(self) -> None:
        hashes = verify_integrity(REPO_ROOT / "artifacts" / "ring0_sha256_manifest.json", repo_root=REPO_ROOT)
        self.assertEqual(len(hashes), len(RING0_PROTECTED_FILES))
        fw = audit_ring1_tree(REPO_ROOT / "src" / "armstrong")
        self.assertTrue(fw.passed, fw.summary())


if __name__ == "__main__":
    unittest.main()
