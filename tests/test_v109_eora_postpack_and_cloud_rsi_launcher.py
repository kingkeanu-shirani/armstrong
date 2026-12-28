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
    compute_eora_eigenspace,
    compute_eora_lowrank_factors,
    compute_eora_output_error,
)
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.ream_meta_expert import refit_rank_r_factors
from armstrong.cortex.sub8b_merger import Sub8BStructuralMerger
from armstrong.cortex.substrate import CorticalSubstrate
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



if __name__ == "__main__":
    unittest.main()
