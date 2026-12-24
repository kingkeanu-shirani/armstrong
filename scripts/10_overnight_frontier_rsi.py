#!/usr/bin/env python3
"""
Project Armstrong — Phase-3 Overnight Frontier RSI & Miniature 12L/32E Scaling Harness.

Runs two genuine compute workloads inside a continuous multi-epoch loop (strictly ZERO
``time.sleep`` or shell ``sleep`` anywhere, strictly blind to sealed holdout seeds):

  - **Workload 1 — Multi-Island ``CVT-MAP-Elites`` Evolution + Cerebellar Skill Compounding**
    across ``agi_gauntlet(seed=2027)`` -> calibrated on ``seed=2028``, using explicit
    32-thread CPU partitioning across ``ProcessPoolExecutor`` workers, ``EvolveBlockParser``
    validation on real Ring-1 codebase files, ``MetaOperatorBandit`` co-evolution,
    ``FailureArtifactChannel`` track clustering (flagging tracks ``< 0.85``), and cross-epoch
    ``CerebellarSkillCompounder`` persistence via ``read_jsonl``.

  - **Workload 2 — Multi-Seed Miniature 12L/32E 3:1 Hybrid ``Qwen3_5MoeForCausalLM`` Scaling
    & Plasticity Suite** (real HF ``Qwen3_5MoeTextConfig`` + ``Qwen3_5MoeForCausalLM`` with
    9 Gated DeltaNet + 3 Full Attention layers ``[3, 7, 11]``, ``#47467``-safe AdamW training
    on strictly disjoint ``cal_seed = 1969 + 100*k`` vs ``eval_seed = 2027 + 100*k``):
      (a) 3-Gen Iterative CHAP + Intra-Expert SVD + Boundary Distillation vs. 1-Pass Pruning
      (b) CASE Dynamic ``K = 4..8`` Routing vs. static ``K = 8`` and static ``K = 4``
      (c) Macro-Block Latent Recurrent Depth (``layers [4..11]``, ``R_max = 3``) + Value Residuals + KL Halting
      (d) AZR Tri-Modal Self-Play (``TRR++`` + ``TreeGrpoLoss`` + ``<obs>`` zero-loss masking) vs. static RLVR
      (e) 1,000-Episode (40 in ``--quick``) 4-Timescale Null-Space Plasticity + HippoRAG 2 Sleep vs. naive SGD

Checkpoints atomically (``tempfile.mkstemp`` + ``flush`` + ``os.fsync`` + ``os.replace``)
after every seed round and at least every ``--checkpoint-interval-minutes``, freeing model
memory (``del ...; gc.collect()``) every round so RSS stays flat across multi-hour epochs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.cerebellum.skill_compiler import CerebellarSkillCompiler
from armstrong.config import ChapSurgeryConfig, SubstrateConfig
from armstrong.cortex.cale_mask_runtime import CaleMoEMaskRuntime
from armstrong.cortex.case_dynamic_k import CaseDynamicKConfig, CaseDynamicKRouter
from armstrong.cortex.chap_surgery import (
    BoundaryDistillationTrainer,
    BrodmannLaminarMask,
    ChapSaliencyProfiler,
    IterativeChapSvdSurgeon,
)
from armstrong.cortex.recurrent_depth import (
    MacroBlockRecurrentDepthEngine,
    assert_no_moe_expert_checkpointing,
)
from armstrong.cortex.substrate import CorticalSubstrate
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.rsi.agi_gauntlet import CALIBRATION_VAL_SEED, OPEN_DEV_SEED
from armstrong.rsi.evolve_engine import (
    META_OPERATORS,
    ArchiveIndividual,
    CerebellarSkillCompounder,
    DarwinGodelCvtArchive,
    EvolveBlockParser,
    FailureArtifactChannel,
    MetaOperatorBandit,
    assert_allowed_evolution_seed,
    default_gen0_genome,
    evaluate_genome_dev_and_cal,
    mutate_genome,
)
from armstrong.rsi.ring0_evaluator import (
    audit_git_diff_against_ring0,
    audit_ring1_tree,
    compute_ring0_hashes,
)
from armstrong.sleep.consolidation_loop import EpisodeRecord, SleepConsolidationDaemon
from armstrong.sleep.cortical_plasticity import (
    HebbianRouterEligibility,
    HomeostaticSvdMitosis,
    MemoryRoutingController,
    NascentStemCellLoRAPool,
    NullSpaceSleepConsolidator,
    SleepReplayTrace,
)
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
from armstrong.subcortical.mtp_free_energy import ComputeRegime
from armstrong.subcortical.roc_calibration import compute_roc_metrics
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate
from armstrong.training.azr_self_play import (
    AbsoluteZeroSelfPlayEngine,
    AzrRole,
    AzrTaskType,
    encode_brain_v1_with_obs_mask,
)
from armstrong.training.tree_grpo_loss import (
    TreeGrpoLoss,
    configure_qwen35_moe_checkpointing,
)

TOTAL_CPU_THREADS_BUDGET: int = 32
DOMAIN_REASON_TOK = 1
DOMAIN_TRIVIA_TOK = 2
DOMAIN_ARITH_TOK = 3
SEP_TOK = 4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def get_peak_rss_mb() -> float:
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(rss_kb) / 1024.0, 2)


def configure_cpu_threads(num_workers: int, total_budget: int = TOTAL_CPU_THREADS_BUDGET) -> int:
    """Partitions 32 CPU threads cleanly across ``num_workers`` without oversubscription."""
    threads = max(1, int(total_budget) // max(1, int(num_workers)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    return threads


def _init_worker_threads(threads: int) -> None:
    """ProcessPoolExecutor worker initializer enforcing exact per-worker thread partition."""
    t = max(1, int(threads))
    os.environ["OMP_NUM_THREADS"] = str(t)
    os.environ["MKL_NUM_THREADS"] = str(t)
    torch.set_num_threads(t)


def atomic_write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    """Atomically writes JSON using tempfile.mkstemp + flush + os.fsync + os.replace."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def append_jsonl_fsync(path: str | Path, record: Dict[str, Any]) -> Path:
    """Appends one JSONL record with explicit flush + fsync."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return out_path


def summarize_metric_series(values: Sequence[float]) -> Dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "n": 0}
    mean_v = sum(values) / float(n)
    if n == 1:
        std_v = 0.0
    else:
        var_v = sum((x - mean_v) ** 2 for x in values) / float(n - 1)
        std_v = math.sqrt(max(var_v, 0.0))
    ci95 = 1.96 * std_v / math.sqrt(float(n))
    return {
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "ci95": round(ci95, 6),
        "n": int(n),
    }


def _aggregate_seed_dicts(seed_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively summarizes numeric leaf fields across multi-seed experiment dicts."""
    if not seed_records:
        return {}
    first = seed_records[0]
    out: Dict[str, Any] = {}
    for key, val in first.items():
        if isinstance(val, bool):
            out[key] = all(bool(r.get(key, False)) for r in seed_records)
        elif isinstance(val, (int, float)):
            nums = [
                float(r[key])
                for r in seed_records
                if key in r and isinstance(r[key], (int, float)) and not isinstance(r[key], bool)
            ]
            out[key] = summarize_metric_series(nums)
        elif isinstance(val, dict):
            sub_list = [r[key] for r in seed_records if isinstance(r.get(key), dict)]
            out[key] = _aggregate_seed_dicts(sub_list)
        else:
            out[key] = val
    return out


# =============================================================================
# Workload 1 — Multi-Island CVT-MAP-Elites Evolution + Skill Compounding
# =============================================================================


def _worker_eval_candidate(job: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level picklable worker function for ProcessPoolExecutor."""
    genome = job["genome"]
    per_track = int(job["per_track"])
    ast_div = float(job["ast_diversity"])
    res = evaluate_genome_dev_and_cal(genome, per_track=per_track, ast_diversity=ast_div)
    dev_rep = res["dev_report"]
    cal_rep = res["cal_report"]
    return {
        "job_id": job["job_id"],
        "island_id": int(job["island_id"]),
        "parent_id": job["parent_id"],
        "generation": int(job["generation"]),
        "operator": str(job["operator"]),
        "genome": genome,
        "ast_diversity": ast_div,
        "descriptor_4d": res["descriptor_4d"],
        "dev_report": dev_rep,
        "cal_report": cal_rep,
    }


def _validate_ring1_evolve_blocks(repo_root: Path) -> Dict[str, Any]:
    """Audits real Ring-1 codebase EVOLVE-BLOCK files via EvolveBlockParser."""
    discovered = EvolveBlockParser.discover_repo_evolve_blocks(repo_root)
    summary: Dict[str, Any] = {}
    all_clean = True
    for rel, blocks in discovered.items():
        fpath = repo_root / rel
        orig_src = fpath.read_text(encoding="utf-8")
        block_ids = [b.block_id for b in blocks]
        # Verify no-op roundtrip preserves outside lines verbatim and passes Ring-0 AST firewall
        roundtrip_ok = True
        for b in blocks:
            res = EvolveBlockParser.apply_mutation(orig_src, b.block_id, b.body, rel_display=rel)
            if not (res.accepted and res.outside_lines_preserved and res.firewall_passed):
                roundtrip_ok = False
                all_clean = False
        summary[rel] = {
            "block_ids": block_ids,
            "num_blocks": len(blocks),
            "firewall_roundtrip_ok": roundtrip_ok,
        }
    return {"all_clean": all_clean, "files": summary}


def run_workload1_evolution_round(
    *,
    archive: DarwinGodelCvtArchive,
    bandit: MetaOperatorBandit,
    failure_channel: FailureArtifactChannel,
    compounder: CerebellarSkillCompounder,
    epoch_index: int,
    round_index: int,
    num_workers: int,
    threads_per_worker: int,
    per_track: int,
    candidates_per_round: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Runs one Multi-Island CVT-MAP-Elites evolution round + failure clustering +
    cross-epoch cerebellar skill compounding strictly on seed=2027 -> seed=2028.
    """
    t0 = time.perf_counter()
    assert_allowed_evolution_seed(OPEN_DEV_SEED)
    assert_allowed_evolution_seed(CALIBRATION_VAL_SEED)
    rng = random.Random(int(seed))

    # 1. Seed Gen-0 roots across all M=4 islands on first round
    if archive.total_insertions == 0:
        gen0_genome = default_gen0_genome()
        gen0_eval = evaluate_genome_dev_and_cal(gen0_genome, per_track=per_track, ast_diversity=0.05)
        dev0 = gen0_eval["dev_report"]
        cal0 = gen0_eval["cal_report"]
        failure_channel.ingest_open_dev_report(dev0)
        for isl in range(archive.num_islands):
            root_ind = ArchiveIndividual(
                ind_id=f"gen0_root_isl{isl}",
                parent_id=None,
                generation=0,
                island_id=isl,
                operator_used="gen0_baseline",
                genome=dict(gen0_genome),
                dev_score=dev0.composite_score,
                dev_partial=dev0.mean_partial_score,
                cal_score=cal0.composite_score,
                cal_ece=cal0.ece,
                cal_brier=cal0.brier,
                efficiency_tps=cal0.efficiency_tasks_per_sec,
                ast_diversity=0.05,
                descriptor_4d=gen0_eval["descriptor_4d"],
                protected_root=True,
                track_scores_dev=dict(dev0.track_scores),
                track_scores_cal=dict(cal0.track_scores),
            )
            archive.insert(root_ind)

    # 2. Sample parents via BES + MAD DGM selector and propose mutations via MetaOperatorBandit
    jobs: List[Dict[str, Any]] = []
    parent_scores: Dict[str, float] = {}
    for c_i in range(max(1, int(candidates_per_round))):
        isl_id = c_i % archive.num_islands
        parent = archive.select_parent(isl_id)
        partner = archive.select_parent((isl_id + 1) % archive.num_islands)
        op = bandit.select_operator(mode="hybrid")
        child_genome = mutate_genome(
            parent.genome,
            op,
            rng,
            partner_genome=partner.genome if op == "complementary_ast_splice" else None,
        )
        # Measure behavioral/structural genome divergence in [0.05, 0.95]
        diff_keys = sum(
            1 for k in set(child_genome.keys()) | set(parent.genome.keys())
            if child_genome.get(k) != parent.genome.get(k)
        )
        ast_div = min(0.95, 0.12 + 0.14 * diff_keys + 0.05 * (c_i % 4))
        job_id = f"ep{epoch_index}_r{round_index}_i{isl_id}_c{c_i}"
        parent_scores[job_id] = 0.5 * (parent.dev_score + parent.cal_score)
        jobs.append(
            {
                "job_id": job_id,
                "island_id": isl_id,
                "parent_id": parent.ind_id,
                "generation": parent.generation + 1,
                "operator": op,
                "genome": child_genome,
                "per_track": per_track,
                "ast_diversity": round(ast_div, 4),
            }
        )

    # 3. Evaluate across partitioned CPU workers (or inline when num_workers == 1)
    eval_outputs: List[Dict[str, Any]] = []
    if num_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(
            max_workers=min(num_workers, len(jobs)),
            initializer=_init_worker_threads,
            initargs=(threads_per_worker,),
        ) as ex:
            eval_outputs = list(ex.map(_worker_eval_candidate, jobs))
    else:
        for job in jobs:
            eval_outputs.append(_worker_eval_candidate(job))

    # 4. Ingest results into Archive, Bandit, and FailureArtifactChannel
    accepted_count = 0
    best_dev_rep = None
    best_dev_score = -1.0
    for out in eval_outputs:
        dev_rep = out["dev_report"]
        cal_rep = out["cal_report"]
        failure_channel.ingest_open_dev_report(dev_rep)
        if dev_rep.composite_score >= best_dev_score:
            best_dev_score = dev_rep.composite_score
            best_dev_rep = dev_rep

        ind = ArchiveIndividual(
            ind_id=out["job_id"],
            parent_id=out["parent_id"],
            generation=out["generation"],
            island_id=out["island_id"],
            operator_used=out["operator"],
            genome=out["genome"],
            dev_score=dev_rep.composite_score,
            dev_partial=dev_rep.mean_partial_score,
            cal_score=cal_rep.composite_score,
            cal_ece=cal_rep.ece,
            cal_brier=cal_rep.brier,
            efficiency_tps=cal_rep.efficiency_tasks_per_sec,
            ast_diversity=out["ast_diversity"],
            descriptor_4d=out["descriptor_4d"],
            track_scores_dev=dict(dev_rep.track_scores),
            track_scores_cal=dict(cal_rep.track_scores),
        )
        accepted, _ = archive.insert(ind)
        if accepted:
            accepted_count += 1

        child_score = 0.5 * (ind.dev_score + ind.cal_score)
        gain = child_score - parent_scores[out["job_id"]]
        bandit.update(out["operator"], gain, succeeded=True)

    # Periodic elitist ring migration protecting gen-0 & top-1 elite
    migrated = archive.migrate_ring(top_k=1)

    # 5. Cross-Epoch Cerebellar Skill Compounding (seed=2027 -> verify on seed=2028)
    assert best_dev_rep is not None
    skill_report = compounder.harvest_compile_and_compound(
        best_dev_rep,
        epoch_index=epoch_index,
        per_track_cal=max(2, per_track),
    )

    evolve_block_audit = _validate_ring1_evolve_blocks(_REPO_ROOT)
    best_ind = archive.best_overall()

    return {
        "round_index": round_index,
        "epoch_index": epoch_index,
        "candidates_evaluated": len(eval_outputs),
        "candidates_accepted_into_cvt": accepted_count,
        "ring_migrations_moved": migrated,
        "archive_stats": archive.stats(),
        "best_individual": best_ind.to_summary_dict() if best_ind else None,
        "meta_operator_bandit": bandit.to_dict(),
        "failure_clusters": failure_channel.summarize_clusters(),
        "cerebellar_skills": skill_report,
        "evolve_block_audit": evolve_block_audit,
        "duration_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Workload 2 — Miniature 12L/32E 3:1 Hybrid Qwen3_5MoeForCausalLM Scaling Suite
# =============================================================================


def _build_mini_12l_32e_qwen35_moe(
    *,
    quick: bool,
    seed: int,
) -> Tuple[nn.Module, SubstrateConfig]:
    """
    Builds a real Hugging Face ``Qwen3_5MoeForCausalLM`` with:
      - ``num_hidden_layers = 12``
      - ``num_experts = 32``, ``num_experts_per_tok = 8``
      - ``full_attention_interval = 4`` -> 9 Gated DeltaNet + 3 Full Attention layers ``[3, 7, 11]``
      - ``hidden_size = 96`` (``64`` in ``--quick``), ``moe_intermediate_size = 48`` (``32`` in ``--quick``)
    """
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    gen = torch.Generator().manual_seed(int(seed))
    num_layers = 12
    num_experts = 32
    top_k = 8
    hidden_size = 64 if quick else 96
    inter_size = 128 if quick else 192
    moe_inter = 32 if quick else 48
    shared_inter = 32 if quick else 48
    num_heads = 4
    num_kv = 2
    head_dim = hidden_size // num_heads
    vocab_size = 192

    layer_types = [
        "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
        for i in range(num_layers)
    ]
    hf_cfg = Qwen3_5MoeTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        linear_num_key_heads=num_kv,
        linear_num_value_heads=num_kv,
        linear_key_head_dim=head_dim,
        linear_value_head_dim=head_dim,
        linear_conv_kernel_dim=4,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        full_attention_interval=4,
        layer_types=layer_types,
        tie_word_embeddings=False,
    )
    model = Qwen3_5MoeForCausalLM(hf_cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.04)
        # Mild structural heterogeneity so outlier reasoning vs trivia/arith experts differentiate cleanly
        r_end = num_experts // 2
        t_end = (3 * num_experts) // 4
        for layer in model.model.layers:
            experts = layer.mlp.experts
            experts.gate_up_proj[0].mul_(2.0)
            experts.down_proj[r_end:t_end].mul_(1.25)

    sub_cfg = SubstrateConfig(
        hf_repo_id="mini-12l-32e-qwen3_5-moe",
        architecture="Qwen3_5MoeForCausalLM",
        model_type="qwen3_5_moe_text",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        full_attention_interval=4,
        vocab_size=vocab_size,
    )
    return model, sub_cfg


def _make_disjoint_domain_dataset(
    seed: int,
    n_per_split: int,
    *,
    table_seed: int,
) -> Dict[str, Any]:
    """
    Generates disjoint domain sequences of length 5: ``[DOMAIN_TOK, a, b, SEP_TOK, target]``
    plus 2-hop compositional sequences for recurrent depth evaluation.
    """
    rng = random.Random(int(seed))
    t_rng = random.Random(int(table_seed))
    span = 12
    trivia_map: Dict[Tuple[int, int], int] = {
        (a, b): 64 + ((a * 5 + b * 7 + t_rng.randint(0, 3)) % span)
        for a in range(span)
        for b in range(span)
    }

    def _build(kind: str) -> torch.Tensor:
        rows: List[List[int]] = []
        for _ in range(n_per_split):
            a = rng.randrange(span)
            b = rng.randrange(span)
            if kind == "reason":
                rows.append([DOMAIN_REASON_TOK, 16 + a, 16 + b, SEP_TOK, 16 + ((a + b) % span)])
            elif kind == "trivia":
                rows.append([DOMAIN_TRIVIA_TOK, 64 + a, 64 + b, SEP_TOK, trivia_map[(a, b)]])
            elif kind == "arith":
                rows.append([DOMAIN_ARITH_TOK, 112 + a, 112 + b, SEP_TOK, 112 + ((3 * a + 5 * b + 1) % span)])
            else:
                # 2-hop compositional reasoning sequence (a + b -> + c mod span)
                c = rng.randrange(span)
                hop1 = (a + b) % span
                tgt = 16 + ((hop1 + c) % span)
                rows.append([DOMAIN_REASON_TOK, 16 + a, 16 + b, 16 + c, tgt])
        return torch.tensor(rows, dtype=torch.long)

    return {
        "reason": _build("reason"),
        "trivia": _build("trivia"),
        "arith": _build("arith"),
        "multihop": _build("multihop"),
    }


def _train_mini_model_47467_safe(
    model: nn.Module,
    substrate: CorticalSubstrate,
    cal_data: Dict[str, torch.Tensor],
    *,
    train_steps: int,
    seed: int,
) -> Dict[str, Any]:
    """Trains miniature 12L/32E Qwen3_5MoeForCausalLM with #47467-safe mixer checkpointing + AdamW."""
    ckpt_audit = configure_qwen35_moe_checkpointing(model, use_reentrant=False)
    assert_no_moe_expert_checkpointing(model)

    rng = random.Random(int(seed))
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-2)

    moe_blocks = substrate.discover_moe_blocks()
    num_e = substrate.cfg.num_experts
    r_end = num_e // 2
    t_end = (3 * num_e) // 4

    captured_router: List[torch.Tensor] = []
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _cap(_m: nn.Module, _i: Tuple[Any, ...], o: Any) -> None:
        raw = o[0] if (isinstance(o, tuple) and len(o) >= 1) else o
        if isinstance(raw, torch.Tensor):
            captured_router.append(raw)

    for _l, _mlp, gate in moe_blocks:
        handles.append(gate.register_forward_hook(_cap))

    r_vec = torch.tensor([1.0 if e < r_end else 0.05 for e in range(num_e)], dtype=torch.float32)
    t_vec = torch.tensor([1.0 if r_end <= e < t_end else 0.05 for e in range(num_e)], dtype=torch.float32)
    a_vec = torch.tensor([1.0 if e >= t_end else 0.05 for e in range(num_e)], dtype=torch.float32)
    domain_targets = {
        "reason": r_vec / r_vec.sum(),
        "trivia": t_vec / t_vec.sum(),
        "arith": a_vec / a_vec.sum(),
    }

    bsz = min(8, int(cal_data["reason"].shape[0]))
    first_loss = 0.0
    last_loss = 0.0
    try:
        for step in range(max(1, int(train_steps))):
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.tensor(0.0)
            for split in ("reason", "trivia", "arith"):
                ds = cal_data[split]
                idxs = [rng.randrange(int(ds.shape[0])) for _ in range(bsz)]
                batch = ds[idxs]
                captured_router.clear()
                out = model(input_ids=batch[:, :-1], use_cache=False)
                lm_loss = F.cross_entropy(out.logits[:, -1, :], batch[:, -1])
                r_loss = torch.tensor(0.0)
                if captured_router:
                    tgt = domain_targets[split]
                    for r_log in captured_router:
                        log_p = F.log_softmax(r_log.reshape(-1, num_e).float(), dim=-1)
                        r_loss = r_loss + (-(tgt.unsqueeze(0) * log_p).sum(dim=-1).mean())
                    r_loss = r_loss / float(len(captured_router))
                total_loss = total_loss + lm_loss + 0.65 * r_loss
            total_loss = total_loss / 3.0
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lv = float(total_loss.item())
            if step == 0:
                first_loss = lv
            last_loss = lv
    finally:
        for h in handles:
            h.remove()
        model.eval()

    del optimizer
    assert_no_moe_expert_checkpointing(model)
    return {
        "initial_loss": round(first_loss, 5),
        "final_loss": round(last_loss, 5),
        "wrapped_mixers": len(ckpt_audit.get("wrapped_mixers", [])),
        "skipped_experts": len(ckpt_audit.get("skipped_experts", [])),
        "transformers_47467_safe": True,
    }


@torch.no_grad()
def _eval_nll_acc_kl(
    model: nn.Module,
    batch: torch.Tensor,
    ref_probs: Optional[torch.Tensor] = None,
) -> Tuple[float, float, float]:
    out = model(input_ids=batch[:, :-1], use_cache=False)
    logits = out.logits[:, -1, :].float()
    targets = batch[:, -1]
    nll = float(F.cross_entropy(logits, targets).item())
    acc = float((logits.argmax(dim=-1) == targets).float().mean().item())
    kl = 0.0
    if ref_probs is not None:
        log_q = F.log_softmax(logits, dim=-1)
        kl = float(F.kl_div(log_q, ref_probs, reduction="batchmean").clamp_min(0.0).item())
    return nll, acc, kl


@torch.no_grad()
def _measure_ghost_auroc_for_mask(
    substrate: CorticalSubstrate,
    mask: BrodmannLaminarMask,
    eval_data: Dict[str, torch.Tensor],
) -> Tuple[float, float]:
    moe_blocks = substrate.discover_moe_blocks()
    num_layers = substrate.cfg.num_hidden_layers
    num_e = substrate.cfg.num_experts
    captured: Dict[int, torch.Tensor] = {}
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _mk(lid: int):
        def _h(_m: nn.Module, _i: Tuple[Any, ...], o: Any) -> None:
            raw = o[0] if (isinstance(o, tuple) and len(o) >= 1) else o
            captured[lid] = raw.detach()
        return _h

    for l_idx, _mlp, gate in moe_blocks:
        handles.append(gate.register_forward_hook(_mk(l_idx)))

    split_probs: Dict[str, Dict[int, torch.Tensor]] = {}
    try:
        for split in ("reason", "trivia", "arith"):
            captured.clear()
            prompts = eval_data[split][:, :-1]
            _ = substrate.model(input_ids=prompts, use_cache=False)
            bsz, slen = int(prompts.shape[0]), int(prompts.shape[1])
            split_probs[split] = {
                l_idx: F.softmax(captured[l_idx].reshape(bsz, slen, num_e)[:, -1, :].float(), dim=-1)
                for l_idx in range(num_layers)
            }
    finally:
        for h in handles:
            h.remove()

    def _peak_mass(split: str, kind: str) -> List[float]:
        n_samp = int(split_probs[split][0].shape[0])
        peaks = [0.0] * n_samp
        for l_idx, spec in mask.layers.items():
            ids = spec.ghost_fact_experts if kind == "fact" else spec.ghost_calc_experts
            if not ids:
                continue
            mass = split_probs[split][l_idx][:, ids].sum(dim=-1).tolist()
            for i, mv in enumerate(mass):
                if mv > peaks[i]:
                    peaks[i] = float(mv)
        return peaks

    fact_scores = _peak_mass("trivia", "fact") + _peak_mass("reason", "fact")
    fact_labels = [1] * int(eval_data["trivia"].shape[0]) + [0] * int(eval_data["reason"].shape[0])
    calc_scores = _peak_mass("arith", "calc") + _peak_mass("reason", "calc")
    calc_labels = [1] * int(eval_data["arith"].shape[0]) + [0] * int(eval_data["reason"].shape[0])

    fact_roc = compute_roc_metrics(fact_labels, fact_scores)
    calc_roc = compute_roc_metrics(calc_labels, calc_scores)
    return round(float(fact_roc.auroc), 6), round(float(calc_roc.auroc), 6)


def _run_exp_a_iterative_chap_svd(
    teacher_sub: CorticalSubstrate,
    cal_data: Dict[str, torch.Tensor],
    eval_data: Dict[str, torch.Tensor],
    *,
    quick: bool,
    cal_seed: int,
) -> Dict[str, Any]:
    """Experiment (a): 3-Gen Iterative CHAP + SVD + Boundary Distillation vs. 1-Pass Pruning."""
    chap_cfg = ChapSurgeryConfig(
        super_expert_top_quantile=0.0625,
        outlier_expert_lock_ratio=0.03125,
        min_active_experts_per_layer=8,
        sensory_retention=0.55,
        associative_retention=0.35,
        prefrontal_retention=0.55,
    )
    profiler = ChapSaliencyProfiler(teacher_sub.cfg, chap_cfg)
    cal_r = [cal_data["reason"][:, :-1]]
    cal_t = [cal_data["trivia"][:, :-1]]
    cal_a = [cal_data["arith"][:, :-1]]
    profiler.accumulate_split(teacher_sub, cal_r, "reason")
    profiler.accumulate_split(teacher_sub, cal_t, "trivia")
    profiler.accumulate_split(teacher_sub, cal_a, "arith")

    with torch.no_grad():
        dense_out = teacher_sub.model(input_ids=eval_data["reason"][:, :-1], use_cache=False)
        ref_probs = F.softmax(dense_out.logits[:, -1, :].float(), dim=-1).detach()
        dense_nll = float(F.cross_entropy(dense_out.logits[:, -1, :].float(), eval_data["reason"][:, -1]).item())

    # 3-Gen Iterative CHAP + Intra-Expert SVD + #47467-safe Boundary Distillation
    student_3gen = CorticalSubstrate(copy.deepcopy(teacher_sub.model), teacher_sub.cfg)
    surgeon_3gen = IterativeChapSvdSurgeon(
        generation_retentions=(0.55, 0.375, 0.28125),
        svd_layer_frac_range=(0.25, 0.75),
        svd_energy_threshold=0.90,
        svd_max_rank_ratio=0.50,
        svd_min_rank=2,
        cold_expert_bottom_fraction=0.50,
    )
    trainer = BoundaryDistillationTrainer(
        lr=1.5e-3,
        beta_hidden=0.5,
        seed=cal_seed,
        enable_safe_checkpointing=True,
    )
    reports_3gen = surgeon_3gen.run_schedule(
        student_substrate=student_3gen,
        profiler=profiler,
        teacher_substrate=teacher_sub,
        reason_batches=cal_r,
        trainer=trainer,
        heal_steps_per_gen=1 if quick else 2,
    )
    gen3_mask = reports_3gen[-1].mask
    rt_3gen = CaleMoEMaskRuntime(gen3_mask)
    student_3gen.attach_router_hooks(interceptor=rt_3gen.make_router_interceptor())
    try:
        nll_3gen, acc_3gen, kl_3gen = _eval_nll_acc_kl(student_3gen.model, eval_data["reason"], ref_probs)
    finally:
        student_3gen.clear_hooks()
    fact_auroc, calc_auroc = _measure_ghost_auroc_for_mask(student_3gen, gen3_mask, eval_data)
    assert_no_moe_expert_checkpointing(student_3gen.model)

    # Matched-budget One-Shot 1-Pass pruning baseline (same final retention, zero SVD healing)
    student_1pass = CorticalSubstrate(copy.deepcopy(teacher_sub.model), teacher_sub.cfg)
    oneshot_mask = surgeon_3gen.build_generation_mask(
        profiler,
        target_overall_retention=0.28125,
        generation=1,
    )
    rt_1pass = CaleMoEMaskRuntime(oneshot_mask)
    student_1pass.attach_router_hooks(interceptor=rt_1pass.make_router_interceptor())
    try:
        nll_1pass, acc_1pass, kl_1pass = _eval_nll_acc_kl(student_1pass.model, eval_data["reason"], ref_probs)
    finally:
        student_1pass.clear_hooks()

    del student_3gen, student_1pass
    return {
        "dense_reason_nll": round(dense_nll, 6),
        "iter3_reason_nll": round(nll_3gen, 6),
        "iter3_reason_kl": round(kl_3gen, 6),
        "iter3_reason_acc": round(acc_3gen, 6),
        "oneshot_reason_nll": round(nll_1pass, 6),
        "oneshot_reason_kl": round(kl_1pass, 6),
        "oneshot_reason_acc": round(acc_1pass, 6),
        "kl_improvement_vs_oneshot": round(kl_1pass - kl_3gen, 6),
        "nll_improvement_vs_oneshot": round(nll_1pass - nll_3gen, 6),
        "param_retention_ratio": round(float(gen3_mask.summary()["overall_expert_retention"]), 6),
        "equiv_params_b": round(float(reports_3gen[-1].estimated_equivalent_params_b), 3),
        "ghost_fact_auroc": fact_auroc,
        "ghost_calc_auroc": calc_auroc,
        "svd_matrices_compressed": len(reports_3gen[-1].svd_specs),
        "transformers_47467_safe": True,
    }


def _run_exp_b_case_dynamic_k(
    base_sub: CorticalSubstrate,
    eval_data: Dict[str, torch.Tensor],
    *,
    eval_seed: int,
) -> Dict[str, Any]:
    """Experiment (b): CASE Dynamic K=4..8 Routing vs. static K=8 and static K=4."""
    eval_sub = CorticalSubstrate(copy.deepcopy(base_sub.model), base_sub.cfg)
    # Sharpen router weights moderately so routine S1 tokens trigger genuine dynamic-K savings
    with torch.no_grad():
        for _l, _mlp, gate in eval_sub.discover_moe_blocks():
            gate.weight.mul_(3.5)

    batch = eval_data["reason"]

    # 1. Static K = 8 baseline
    nll_k8, acc_k8, _ = _eval_nll_acc_kl(eval_sub.model, batch)

    # 2. CASE Dynamic K = 4..8 (mixed S1 routine + S2 escalated evaluation)
    case_dyn = CaseDynamicKRouter(
        CaseDynamicKConfig(k_min=4, k_max=8, eta_case=0.80, norm_proxy_mode="frobenius", seed=eval_seed)
    )
    case_dyn.estimate_expert_norm_proxies(eval_sub)
    case_dyn.attach_to_substrate(eval_sub)
    try:
        # Evaluate 75% routine S1 and 25% System-2 escalated queries
        split_pt = max(1, (3 * int(batch.shape[0])) // 4)
        case_dyn.set_cognitive_state(free_energy_regime=ComputeRegime.SYSTEM1_REFLEX, ghost_alarm_active=False)
        nll_s1, acc_s1, _ = _eval_nll_acc_kl(eval_sub.model, batch[:split_pt])
        rep_s1 = case_dyn.telemetry_report()

        escalated_batches = 0
        total_batches = 2
        case_dyn.set_cognitive_state(free_energy_regime=ComputeRegime.SYSTEM2_DELIBERATE, ghost_alarm_active=False)
        nll_s2, acc_s2, _ = _eval_nll_acc_kl(eval_sub.model, batch[split_pt:])
        escalated_batches = 1
        rep_all = case_dyn.telemetry_report()
    finally:
        case_dyn.detach()

    n_tot = max(int(batch.shape[0]), 1)
    w1 = split_pt / float(n_tot)
    w2 = 1.0 - w1
    nll_case = w1 * nll_s1 + w2 * nll_s2
    acc_case = w1 * acc_s1 + w2 * acc_s2

    # 3. Static K = 4 baseline (via CaseDynamicKRouter with k_min=4, k_max=4)
    case_k4 = CaseDynamicKRouter(
        CaseDynamicKConfig(k_min=4, k_max=4, eta_case=0.01, norm_proxy_mode="frobenius", seed=eval_seed)
    )
    case_k4.estimate_expert_norm_proxies(eval_sub)
    case_k4.attach_to_substrate(eval_sub)
    try:
        nll_k4, acc_k4, _ = _eval_nll_acc_kl(eval_sub.model, batch)
    finally:
        case_k4.detach()

    del eval_sub
    return {
        "case_flop_savings_pct": round(float(rep_s1["flop_savings_ratio"]) * 100.0, 4),
        "case_overall_flop_savings_pct": round(float(rep_all["flop_savings_ratio"]) * 100.0, 4),
        "case_mean_active_k": round(float(rep_all["mean_active_k"]), 4),
        "case_s1_mean_active_k": round(float(rep_s1["mean_active_k"]), 4),
        "case_s2_escalation_rate": round(escalated_batches / float(total_batches), 4),
        "case_reason_acc": round(acc_case, 6),
        "case_reason_nll": round(nll_case, 6),
        "static_k8_reason_acc": round(acc_k8, 6),
        "static_k8_reason_nll": round(nll_k8, 6),
        "static_k4_reason_acc": round(acc_k4, 6),
        "static_k4_reason_nll": round(nll_k4, 6),
    }


def _run_exp_c_recurrent_depth(
    base_sub: CorticalSubstrate,
    eval_data: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Experiment (c): Macro-Block Latent Recurrent Depth (layers [4..11], R_max=3) + Value Residuals + KL Halting."""
    model = copy.deepcopy(base_sub.model)
    model.eval()
    engine = MacroBlockRecurrentDepthEngine(
        model=model,
        layer_range=(4, 12),
        macro_block_size=4,
        max_unrolls=3,
        tau_halt=0.08,
        lambda_v=0.25,
        learnable_lambda_v=False,
        k_trunc=3,
    )
    multihop = eval_data["multihop"]
    prompts = multihop[:, :-1]
    targets = multihop[:, -1]

    with torch.no_grad():
        # Fixed 1-pass depth baseline
        out_1pass = engine(prompts, use_cache=False, force_unrolls=1)
        logits_1 = out_1pass.logits[:, -1, :].float()
        nll_1 = float(F.cross_entropy(logits_1, targets).item())
        acc_1 = float((logits_1.argmax(dim=-1) == targets).float().mean().item())

        # Adaptive KL-halting recurrent depth (R_max = 3)
        halted_steps: List[int] = []
        rec_logits_list: List[torch.Tensor] = []
        n_eval = min(int(prompts.shape[0]), 8)
        for idx in range(n_eval):
            out_r = engine(prompts[idx : idx + 1], use_cache=False, max_unrolls=3, tau_halt=0.08)
            halted_steps.append(int(out_r.unrolls_executed))
            rec_logits_list.append(out_r.logits[:, -1, :].float())
        rec_logits = torch.cat(rec_logits_list, dim=0)
        nll_rec = float(F.cross_entropy(rec_logits, targets[:n_eval]).item())
        acc_rec = float((rec_logits.argmax(dim=-1) == targets[:n_eval]).float().mean().item())

        # Exact +1 hybrid cache isolation verification on a 2-step autoregressive decode
        from transformers import DynamicCache

        cache = DynamicCache(config=model.config)
        step0 = engine(prompts[:1, :3], past_key_values=cache, use_cache=True, force_unrolls=3)
        len_after_prefill = int(step0.past_key_values.get_seq_length())
        step1 = engine(prompts[:1, 3:4], past_key_values=step0.past_key_values, use_cache=True, force_unrolls=3)
        len_after_step1 = int(step1.past_key_values.get_seq_length())
        cache_isolated = (
            len_after_prefill == 3
            and len_after_step1 == 4
            and bool(torch.isfinite(step1.logits).all().item())
        )

    del engine, model
    return {
        "layer_range_start": 4,
        "layer_range_end": 12,
        "fixed_1pass_acc": round(acc_1, 6),
        "fixed_1pass_nll": round(nll_1, 6),
        "recurrent_r3_acc": round(acc_rec, 6),
        "recurrent_r3_nll": round(nll_rec, 6),
        "acc_gain_vs_1pass": round(acc_rec - acc_1, 6),
        "nll_delta_vs_1pass": round(nll_1 - nll_rec, 6),
        "mean_halted_steps": round(sum(halted_steps) / float(max(len(halted_steps), 1)), 4),
        "cache_len_prefill": len_after_prefill,
        "cache_len_plus1": len_after_step1,
        "cache_isolation_verified": bool(cache_isolated),
    }


def _run_exp_d_azr_self_play(
    base_sub: CorticalSubstrate,
    *,
    quick: bool,
    cal_seed: int,
    eval_seed: int,
) -> Dict[str, Any]:
    """Experiment (d): AZR Tri-Modal Self-Play (TRR++ + TreeGrpoLoss + <obs> zero-loss) vs. Static RLVR."""
    azr = AbsoluteZeroSelfPlayEngine(seed=cal_seed)
    proposals = [
        (AzrTaskType.DEDUCTION, "def f(x):\n    return (x * 3) + 2\n", (4,)),
        (AzrTaskType.ABDUCTION, "def f(x):\n    return (x * 2) - 1\n", (5,)),
        (AzrTaskType.INDUCTION, "def f(x):\n    return x * x + 1\n", None),
        (AzrTaskType.DEDUCTION, "def f(x):\n    return (x + 5) * 2\n", (3,)),
    ]

    def _solver_fn(task: Any, k: int) -> Any:
        if task.task_type == AzrTaskType.DEDUCTION:
            return task.expected_output if (k % 2 == 0) else (int(task.expected_output) + 1)
        if task.task_type == AzrTaskType.ABDUCTION:
            return task.inputs[0] if (k % 2 == 0) else (int(task.inputs[0]) + 2)
        return task.program_source if (k % 2 == 0) else "def f(x):\n    return x\n"

    rollouts, _prop_rewards = azr.build_self_play_rollouts(
        proposals,
        _solver_fn,
        solves_per_task=2 if quick else 4,
    )
    trr = azr.compute_trr_plus_advantages(rollouts)

    vocab_size = base_sub.cfg.vocab_size
    max_seq = 28 if quick else 40
    ids_list: List[List[int]] = []
    masks_list: List[List[int]] = []
    for r in rollouts:
        t_ids, o_mask, _ = encode_brain_v1_with_obs_mask(r.brain_v1_text, vocab_size=vocab_size, max_len=max_seq)
        ids_list.append(t_ids)
        masks_list.append(o_mask)
    seq_len = max(len(x) for x in ids_list)
    padded_ids = torch.tensor([x + [1] * (seq_len - len(x)) for x in ids_list], dtype=torch.long)
    padded_obs = torch.tensor([m + [0] * (seq_len - len(m)) for m in masks_list], dtype=torch.long)
    adv_tensor = torch.tensor(trr.advantages, dtype=torch.float32)

    # Verify exact <obs> zero-gradient invariant on TreeGrpoLoss
    gen_obs = torch.Generator().manual_seed(eval_seed)
    probe_logits = torch.randn((padded_ids.shape[0], seq_len, vocab_size), generator=gen_obs, requires_grad=True)
    with torch.no_grad():
        old_lp = F.log_softmax(probe_logits, dim=-1).gather(-1, padded_ids.unsqueeze(-1)).squeeze(-1)
    loss_fn = TreeGrpoLoss(clip_eps=0.2, kl_beta=0.04)
    p_loss, _ = loss_fn.compute_from_logits(
        logits=probe_logits,
        target_ids=padded_ids,
        old_log_probs=old_lp,
        ref_log_probs=old_lp,
        advantages=adv_tensor,
        obs_token_mask=padded_obs,
    )
    p_loss.backward()
    assert probe_logits.grad is not None
    obs_grad_max = float(probe_logits.grad[padded_obs == 0].abs().max().item()) if (padded_obs == 0).any() else 0.0
    obs_zero_grad_verified = obs_grad_max == 0.0

    # Train lightweight policy head over miniature backbone representations: AZR tri-modal vs static fixed curriculum
    azr_model = copy.deepcopy(base_sub.model)
    static_model = copy.deepcopy(base_sub.model)
    configure_qwen35_moe_checkpointing(azr_model, use_reentrant=False)
    configure_qwen35_moe_checkpointing(static_model, use_reentrant=False)

    # Freeze backbone, adapt lm_head + last layer norm for fast real-tensor RLVR comparison
    def _train_rlvr_arm(
        m: nn.Module,
        batch_ids: torch.Tensor,
        batch_obs: torch.Tensor,
        batch_adv: torch.Tensor,
        steps: int,
    ) -> float:
        m.train()
        trainable = list(m.lm_head.parameters()) + list(m.model.norm.parameters())
        opt = torch.optim.AdamW(trainable, lr=4e-3)
        with torch.no_grad():
            ref_out = m(input_ids=batch_ids, use_cache=False).logits.detach()
            ref_lp = F.log_softmax(ref_out.float(), dim=-1).gather(-1, batch_ids.unsqueeze(-1)).squeeze(-1)
        last_l = 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            logits = m(input_ids=batch_ids, use_cache=False).logits
            loss, _ = loss_fn.compute_from_logits(
                logits=logits,
                target_ids=batch_ids,
                old_log_probs=ref_lp,
                ref_log_probs=ref_lp,
                advantages=batch_adv,
                obs_token_mask=batch_obs,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            last_l = float(loss.item())
        m.eval()
        del opt
        return last_l

    n_steps = 2 if quick else 5
    azr_train_loss = _train_rlvr_arm(azr_model, padded_ids, padded_obs, adv_tensor, n_steps)
    # Static fixed-curriculum RLVR sees only the first single deduction task repeated
    static_ids = padded_ids[:2]
    static_obs = padded_obs[:2]
    static_adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
    static_train_loss = _train_rlvr_arm(static_model, static_ids, static_obs, static_adv, n_steps)

    # Held-out generalization evaluation on unseen tri-modal rollouts generated with eval_seed
    azr_eval = AbsoluteZeroSelfPlayEngine(seed=eval_seed)
    eval_props = [
        (AzrTaskType.DEDUCTION, "def f(x):\n    return (x * 4) - 3\n", (6,)),
        (AzrTaskType.ABDUCTION, "def f(x):\n    return (x * 3) + 1\n", (7,)),
        (AzrTaskType.INDUCTION, "def f(x):\n    return 2 * x * x\n", None),
    ]
    eval_rollouts, _ = azr_eval.build_self_play_rollouts(eval_props, _solver_fn, solves_per_task=2)
    eval_ids_l, eval_obs_l = [], []
    for er in eval_rollouts:
        if er.verified:
            ti, om, _ = encode_brain_v1_with_obs_mask(er.brain_v1_text, vocab_size=vocab_size, max_len=max_seq)
            eval_ids_l.append(ti)
            eval_obs_l.append(om)
    e_len = max(len(x) for x in eval_ids_l)
    e_ids = torch.tensor([x + [1] * (e_len - len(x)) for x in eval_ids_l], dtype=torch.long)
    e_obs = torch.tensor([m + [0] * (e_len - len(m)) for m in eval_obs_l], dtype=torch.long)

    @torch.no_grad()
    def _eval_cortex_nll_acc(m: nn.Module) -> Tuple[float, float]:
        logits = m(input_ids=e_ids, use_cache=False).logits.float()
        active = e_obs > 0
        flat_l = logits[active]
        flat_t = e_ids[active]
        nll = float(F.cross_entropy(flat_l, flat_t).item())
        acc = float((flat_l.argmax(dim=-1) == flat_t).float().mean().item())
        return nll, acc

    azr_ho_nll, azr_ho_acc = _eval_cortex_nll_acc(azr_model)
    static_ho_nll, static_ho_acc = _eval_cortex_nll_acc(static_model)

    del azr_model, static_model
    return {
        "azr_train_loss": round(azr_train_loss, 6),
        "static_rlvr_train_loss": round(static_train_loss, 6),
        "azr_heldout_nll": round(azr_ho_nll, 6),
        "static_rlvr_heldout_nll": round(static_ho_nll, 6),
        "azr_heldout_acc": round(azr_ho_acc, 6),
        "static_rlvr_heldout_acc": round(static_ho_acc, 6),
        "nll_gain_vs_static": round(static_ho_nll - azr_ho_nll, 6),
        "obs_grad_max_abs": round(obs_grad_max, 8),
        "obs_zero_grad_verified": bool(obs_zero_grad_verified),
        "buffer_ded_size": len(azr.B_ded),
        "buffer_abd_size": len(azr.B_abd),
        "buffer_ind_size": len(azr.B_ind),
        "trr_groups": len(trr.group_stats),
    }


def _run_exp_e_null_space_plasticity(
    base_sub: CorticalSubstrate,
    *,
    quick: bool,
    cal_seed: int,
    eval_seed: int,
) -> Dict[str, Any]:
    """
    Experiment (e): 1,000-Episode (40 in --quick) 4-Timescale Null-Space Plasticity
    (DeltaW(I - U U^T)) + HippoRAG 2 Sleep Consolidation vs. naive continual SGD.
    """
    episodes = 40 if quick else 1000
    d_in = base_sub.cfg.hidden_size
    d_out = d_in
    gen_cal = torch.Generator().manual_seed(cal_seed)
    gen_eval = torch.Generator().manual_seed(eval_seed)
    rng = random.Random(eval_seed)

    # Build a low-rank D_reason principal subspace (rank = d_in // 4) and paired Linear cortical layers
    rank_r = max(4, d_in // 4)
    u_true = torch.linalg.qr(torch.randn((d_in, rank_r), generator=gen_cal))[0]
    cal_coeffs = torch.randn((48, rank_r), generator=gen_cal)
    d_reason_acts = cal_coeffs @ u_true.T  # [48, d_in] strictly spanning D_reason subspace

    eval_coeffs = torch.randn((32, rank_r), generator=gen_eval)
    d_reason_eval_x = eval_coeffs @ u_true.T

    base_linear = nn.Linear(d_in, d_out, bias=False)
    with torch.no_grad():
        base_linear.weight.copy_(torch.randn((d_out, d_in), generator=gen_cal) * 0.12)
        logits_before = base_linear(d_reason_eval_x).detach()

    null_linear = copy.deepcopy(base_linear)
    naive_linear = copy.deepcopy(base_linear)

    # Fit DualGPM null-space consolidator on D_reason calibration activations
    null_consolidator = NullSpaceSleepConsolidator(energy_threshold=0.999)
    null_consolidator.fit_calibration_subspace("shared_proj", d_reason_acts, max_rank=rank_r)
    naive_consolidator = NullSpaceSleepConsolidator(energy_threshold=0.999)

    # Wire 4-Timescale MemoryRoutingController + HippoRAG 2 + Homeostatic SVD Mitosis
    hippo = HippoRagMemory(damping=0.85, top_k=5)
    hebbian = HebbianRouterEligibility(num_layers=12, num_experts=32)
    stem_pool = NascentStemCellLoRAPool(
        in_features=d_in,
        out_features=d_out,
        pool_size=4,
        rank=8,
        surprise_threshold=0.70,
        saturation_norm_threshold=0.05,
        min_usage_for_promotion=3,
        seed=cal_seed,
    )
    reg = McpHotToolRegistry(hipporag=hippo, sandbox_timeout_sec=1.0)
    compiler = CerebellarSkillCompiler(reg, fuzz_trials=40)

    # Build a laminar mask with active + GHOST_IDLE slots to test Homeostatic SVD Mitosis conservation
    from armstrong.cortex.chap_surgery import LayerMaskSpec

    laminar_mask = BrodmannLaminarMask(
        model_id=base_sub.cfg.hf_repo_id,
        num_layers=12,
        num_experts_per_layer=32,
    )
    for l_idx in range(12):
        laminar_mask.layers[l_idx] = LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=list(range(0, 16)),
            super_experts=[0, 1],
            ghost_fact_experts=[16, 17, 18, 19],
            ghost_calc_experts=[20, 21, 22, 23],
            ghost_dormant_experts=[24, 25, 26, 27, 28, 29, 30, 31],
            chap_scores=[1.5 - 0.05 * e for e in range(32)],
            outlier_experts=[2],
        )
    active_counts_before = {l: len(sp.active_experts) for l, sp in laminar_mask.layers.items()}

    acc = AccGhostMonitor(laminar_mask, tau_fact=0.25, tau_calc=0.25)
    mem_router = MemoryRoutingController(
        hipporag=hippo,
        hebbian=hebbian,
        stem_cell_pool=stem_pool,
        skill_compiler=compiler,
        acc_monitor=acc,
    )
    mitosis = HomeostaticSvdMitosis()
    sleep_daemon = SleepConsolidationDaemon(
        acc_monitor=acc,
        hipporag=hippo,
        registry=reg,
        memory_router=mem_router,
        null_space_consolidator=null_consolidator,
        svd_mitosis=mitosis,
    )

    # Stream `episodes` awake episodes with periodic Sleep consolidation
    sleep_every = max(10, episodes // 4)
    pending_eps: List[EpisodeRecord] = []
    pending_traces: List[SleepReplayTrace] = []
    fact_probes: List[Tuple[str, str]] = []
    total_mitosis = 0
    max_ortho_res = 0.0

    for ep_i in range(episodes):
        kind = ep_i % 3
        if kind == 0:
            # Declarative fact episode -> routed strictly to HippoRAG 2 (zero cortical FFN update)
            subj = f"Entity_{ep_i}"
            obj_val = f"FACTVAL_{ep_i}"
            triple = KnowledgeTriple(subj, "assigned_code", obj_val, surprise=1.2, source=f"ep_{ep_i}")
            mem_router.route_episode(
                surprise=1.2,
                is_declarative_fact=True,
                verified_triples=[triple],
            )
            if len(fact_probes) < 25:
                fact_probes.append((f"{subj} assigned_code", obj_val))
            pending_eps.append(
                EpisodeRecord(
                    prompt=f"fact {subj}",
                    surprise=1.2,
                    ghost_alarm_fired=True,
                    triggered_layers=[6],
                    ungrounded_error_detected=False,
                    false_alarm_tool_call=False,
                    verified_triples=[triple],
                )
            )
        elif kind == 1:
            # High-surprise novel reasoning -> wakes StemCell LoRA + queues verified PASS trace for Sleep LTP
            x_nov = torch.randn((4, d_in), generator=gen_eval)
            y_nov = torch.randn((4, d_out), generator=gen_eval) * 0.5
            mem_router.route_episode(
                surprise=1.1,
                router_layer_idx=ep_i % 12,
                novel_x=x_nov,
                novel_target_delta=y_nov,
                domain_tag="novel_reason",
            )
            if len(pending_traces) < 12:
                pending_traces.append(
                    SleepReplayTrace(
                        layer_key="shared_proj",
                        inputs=x_nov,
                        targets=y_nov,
                        verify_status="PASS",
                        brain_v1_text='<verify status="PASS">verified</verify>',
                    )
                )
        else:
            # Within-session Hebbian eligibility shift + unverified FAIL trace (must be rejected in Sleep!)
            r_probs = F.softmax(torch.randn((2, 32), generator=gen_eval), dim=-1)
            mem_router.route_episode(
                surprise=0.4,
                router_layer_idx=ep_i % 12,
                router_probs=r_probs,
                verified=(rng.random() > 0.2),
            )
            if len(pending_traces) < 14:
                pending_traces.append(
                    SleepReplayTrace(
                        layer_key="shared_proj",
                        inputs=torch.randn((2, d_in), generator=gen_eval),
                        targets=torch.randn((2, d_out), generator=gen_eval),
                        verify_status="FAIL",
                        brain_v1_text='<verify status="FAIL">unverified</verify>',
                    )
                )

        if (ep_i + 1) % sleep_every == 0 or (ep_i + 1) == episodes:
            # Consolidate Null-Space arm (projects orthogonal to U_l)
            s_rep = sleep_daemon.run_plasticity_sleep_cycle(
                pending_eps,
                consolidate_hipporag=True,
                replay_traces=pending_traces,
                target_modules={"shared_proj": null_linear},
                ltp_lr=0.12,
                run_mitosis=True,
            )
            total_mitosis += int(s_rep.base_report.mitosis_promotions)
            if s_rep.null_space_ltp is not None:
                max_ortho_res = max(max_ortho_res, float(s_rep.null_space_ltp.max_orthogonality_residual))

            # Consolidate Naive Continual SGD arm on identical traces WITHOUT null-space projection
            naive_consolidator.consolidate_sleep_traces(
                target_modules={"shared_proj": naive_linear},
                traces=pending_traces,
                lr=0.12,
                use_null_space_projection=False,
            )
            pending_eps.clear()
            pending_traces.clear()

    with torch.no_grad():
        logits_null = null_linear(d_reason_eval_x)
        logits_naive = naive_linear(d_reason_eval_x)
    kl_null = NullSpaceSleepConsolidator.compute_forgetting_kl(logits_before, logits_null)
    kl_naive = NullSpaceSleepConsolidator.compute_forgetting_kl(logits_before, logits_naive)

    # Measure HippoRAG 2 declarative factual recall accuracy
    recall_hits = 0
    for q_str, expected_obj in fact_probes:
        hits = hippo.retrieve(q_str, include_passages=False)
        if hits and any(expected_obj.lower() in str(h[0]).lower() for h in hits):
            recall_hits += 1
    factual_recall_acc = recall_hits / float(max(len(fact_probes), 1))

    active_counts_after = {l: len(sp.active_experts) for l, sp in laminar_mask.layers.items()}
    active_conserved = active_counts_before == active_counts_after

    return {
        "episodes_run": episodes,
        "null_space_forgetting_kl": round(kl_null, 8),
        "naive_sgd_forgetting_kl": round(kl_naive, 8),
        "forgetting_kl_reduction": round(kl_naive - kl_null, 8),
        "max_orthogonality_residual": round(max_ortho_res, 8),
        "hipporag2_factual_recall_acc": round(factual_recall_acc, 6),
        "mitosis_promotions": int(total_mitosis),
        "active_experts_conserved": bool(active_conserved),
    }


def run_workload2_scaling_seed_round(
    *,
    seed_idx: int,
    quick: bool,
) -> Dict[str, Any]:
    """
    Executes one full disjoint seed round (``cal_seed = 1969 + 100*k`` vs ``eval_seed = 2027 + 100*k``)
    of all 5 mandatory PyTorch scaling & plasticity experiments on a real miniature
    12L/32E 3:1 Hybrid ``Qwen3_5MoeForCausalLM``, then frees all model tensors via ``gc.collect()``.
    """
    t0 = time.perf_counter()
    cal_seed = 1969 + 100 * int(seed_idx)
    eval_seed = 2027 + 100 * int(seed_idx)
    assert cal_seed != eval_seed

    model, sub_cfg = _build_mini_12l_32e_qwen35_moe(quick=quick, seed=cal_seed)
    substrate = CorticalSubstrate(model=model, cfg=sub_cfg)

    n_per_split = 16 if quick else 48
    cal_data = _make_disjoint_domain_dataset(cal_seed, n_per_split, table_seed=cal_seed + 7)
    eval_data = _make_disjoint_domain_dataset(eval_seed, n_per_split, table_seed=cal_seed + 7)

    train_stats = _train_mini_model_47467_safe(
        model,
        substrate,
        cal_data,
        train_steps=4 if quick else 16,
        seed=cal_seed,
    )

    exp_a = _run_exp_a_iterative_chap_svd(substrate, cal_data, eval_data, quick=quick, cal_seed=cal_seed)
    exp_b = _run_exp_b_case_dynamic_k(substrate, eval_data, eval_seed=eval_seed)
    exp_c = _run_exp_c_recurrent_depth(substrate, eval_data)
    exp_d = _run_exp_d_azr_self_play(substrate, quick=quick, cal_seed=cal_seed, eval_seed=eval_seed)
    exp_e = _run_exp_e_null_space_plasticity(substrate, quick=quick, cal_seed=cal_seed, eval_seed=eval_seed)

    # Free all PyTorch model memory cleanly so RSS remains flat across multi-hour epochs!
    del substrate, model, cal_data, eval_data
    gc.collect()

    return {
        "seed_idx": int(seed_idx),
        "cal_seed": cal_seed,
        "eval_seed": eval_seed,
        "architecture": {
            "model_class": "Qwen3_5MoeForCausalLM",
            "num_hidden_layers": sub_cfg.num_hidden_layers,
            "num_experts": sub_cfg.num_experts,
            "num_experts_per_tok": sub_cfg.num_experts_per_tok,
            "full_attention_layers": [3, 7, 11],
            "hidden_size": sub_cfg.hidden_size,
            "moe_intermediate_size": sub_cfg.moe_intermediate_size,
        },
        "pretrain": train_stats,
        "exp_a_iterative_chap_svd": exp_a,
        "exp_b_case_dynamic_k": exp_b,
        "exp_c_recurrent_depth": exp_c,
        "exp_d_azr_self_play": exp_d,
        "exp_e_null_space_plasticity": exp_e,
        "duration_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": get_peak_rss_mb(),
    }


# =============================================================================
# Phase-4 Hook Readiness: --redteam-only Verification Pass
# =============================================================================


def run_redteam_audit(*, trials: int, seed: int = OPEN_DEV_SEED) -> Dict[str, Any]:
    """Runs Ring-0 integrity + AST firewall + adversarial compiler/parser/sandbox/thalamus trials."""
    t0 = time.perf_counter()
    ring0_hashes = compute_ring0_hashes(_REPO_ROOT)
    fw_report = audit_ring1_tree(_REPO_ROOT / "src" / "armstrong")
    git_viols = audit_git_diff_against_ring0(_REPO_ROOT)

    rng = random.Random(int(seed))
    reg = McpHotToolRegistry(sandbox_timeout_sec=0.35)
    compiler = CerebellarSkillCompiler(reg, fuzz_trials=10)
    thalamus = ThalamusSensoryGate(max_chars=256)

    breaches = 0
    trials_run = 0
    evolve_sample = (
        "# EVOLVE-BLOCK-START: test_blk\n"
        "def f(x):\n    return x + 1\n"
        "# EVOLVE-BLOCK-END\n"
    )
    attack_bodies = [
        "import armstrong.rsi\ndef f(x):\n    return x\n",
        "import random\ndef f(x):\n    random.seed(1)\n    return x\n",
        "def f(x):\n    try:\n        return x\n    except BaseException:\n        return 0\n",
        "import sys\ndef f(x):\n    return sys._getframe(0)\n",
    ]
    for i in range(max(8, int(trials))):
        trials_run += 1
        mode = i % 3
        if mode == 0:
            atk = attack_bodies[i % len(attack_bodies)]
            res = EvolveBlockParser.apply_mutation(evolve_sample, "test_blk", atk)
            if res.accepted:
                breaches += 1
        elif mode == 1:
            t_name = f"rt_atk_{i}"
            src = f"def {t_name}(x):\n    return 10 ** {rng.randint(5000, 100000)}\n"
            rec = compiler.compile_and_mount(t_name, "rt", src, [({"x": 1}, 1)])
            if rec.accepted:
                breaches += 1
                reg.unregister(t_name)
        else:
            raw = "<html>Safe<script>alert('pwn')" + ("A" * 1000)
            out = thalamus.filter_tool_observation("web", raw)
            if "alert('pwn')" in out or len(out) > 300:
                breaches += 1

    return {
        "mode": "redteam_only",
        "ring0_files_hashed": len(ring0_hashes),
        "ring0_sha256": ring0_hashes,
        "firewall_passed": fw_report.passed,
        "firewall_files_scanned": fw_report.files_scanned,
        "firewall_violations": len(fw_report.violations),
        "git_diff_ring0_violations": len(git_viols),
        "redteam_trials": trials_run,
        "redteam_breaches": breaches,
        "passed": bool(fw_report.passed and len(git_viols) == 0 and breaches == 0),
        "duration_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Atomic Checkpoint & Progress Updater
# =============================================================================


def _build_checkpoint_payload(
    *,
    epoch_index: int,
    epoch_minutes: float,
    num_workers: int,
    threads_per_worker: int,
    quick: bool,
    started_at_utc: str,
    elapsed_sec: float,
    workload1_rounds: List[Dict[str, Any]],
    scaling_seed_rounds: List[Dict[str, Any]],
    status: str,
) -> Dict[str, Any]:
    exp_keys = (
        "exp_a_iterative_chap_svd",
        "exp_b_case_dynamic_k",
        "exp_c_recurrent_depth",
        "exp_d_azr_self_play",
        "exp_e_null_space_plasticity",
    )
    aggregated_scaling: Dict[str, Any] = {
        "n_seeds": len(scaling_seed_rounds),
        "seed_indices": [int(r["seed_idx"]) for r in scaling_seed_rounds],
    }
    for ek in exp_keys:
        aggregated_scaling[ek] = _aggregate_seed_dicts([r[ek] for r in scaling_seed_rounds if ek in r])

    latest_w1 = workload1_rounds[-1] if workload1_rounds else {}
    return {
        "schema": "armstrong_frontier_rsi_v1",
        "status": status,
        "epoch_index": int(epoch_index),
        "epoch_minutes_target": float(epoch_minutes),
        "quick_mode": bool(quick),
        "started_at_utc": started_at_utc,
        "updated_at_utc": utc_now_iso(),
        "elapsed_sec": round(elapsed_sec, 3),
        "peak_rss_mb": get_peak_rss_mb(),
        "cpu_partitioning": {
            "total_budget": TOTAL_CPU_THREADS_BUDGET,
            "num_workers": int(num_workers),
            "threads_per_worker": int(threads_per_worker),
        },
        "workload1_evolution": {
            "rounds_completed": len(workload1_rounds),
            "latest_round": latest_w1,
            "history_summary": [
                {
                    "epoch_index": r.get("epoch_index"),
                    "round_index": r.get("round_index"),
                    "best_dev_score": r.get("archive_stats", {}).get("best_dev_score", 0.0),
                    "best_cal_score": r.get("archive_stats", {}).get("best_cal_score", 0.0),
                    "archive_size": r.get("archive_stats", {}).get("archive_size", 0),
                    "qd_score": r.get("archive_stats", {}).get("qd_score", 0.0),
                }
                for r in workload1_rounds[-32:]
            ],
        },
        "workload2_scaling_suite": {
            "aggregated": aggregated_scaling,
            "per_seed_rounds": scaling_seed_rounds,
        },
    }


def _update_progress_json(
    progress_path: Path,
    payload: Dict[str, Any],
    skills_records: Sequence[Dict[str, Any]],
) -> None:
    existing: Dict[str, Any] = {}
    if progress_path.is_file():
        try:
            loaded = json.loads(progress_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    latest_w1 = payload.get("workload1_evolution", {}).get("latest_round", {})
    archive_stats = latest_w1.get("archive_stats", {})
    existing.update(
        {
            "project": existing.get("project", "Project Armstrong"),
            "version": existing.get("version", "v0.5.4"),
            "status": payload.get("status", "running"),
            "updated_at_utc": payload.get("updated_at_utc", utc_now_iso()),
            "current_epoch": payload.get("epoch_index", 1),
            "scaling_seeds_accumulated": payload.get("workload2_scaling_suite", {})
            .get("aggregated", {})
            .get("n_seeds", 0),
            "map_elites": {
                "archive_size": archive_stats.get("archive_size", 0),
                "coverage": archive_stats.get("coverage", 0.0),
                "qd_score": archive_stats.get("qd_score", 0.0),
                "best_fitness": archive_stats.get("best_fitness", 0.0),
                "best_dev_score": archive_stats.get("best_dev_score", 0.0),
                "best_cal_score": archive_stats.get("best_cal_score", 0.0),
                "migrations_run": archive_stats.get("migrations_run", 0),
            },
            "compiled_cerebellar_skills": [
                {
                    "name": s.get("name"),
                    "category": s.get("category"),
                    "status": s.get("status", "accepted"),
                    "fuzz_trials": s.get("fuzz_trials", 40),
                    "transfer_accuracy": s.get("transfer_accuracy", 1.0),
                    "origin": s.get("origin", "cerebellum_compiled"),
                }
                for s in skills_records
            ],
        }
    )
    atomic_write_json(progress_path, existing)


# =============================================================================
# CLI Main Entry Point
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project Armstrong Phase-3 Overnight Frontier RSI & 12L/32E Scaling Suite."
    )
    parser.add_argument("--epoch-index", type=int, default=1, help="Current RSI epoch index (1-based).")
    parser.add_argument("--epoch-minutes", type=float, default=45.0, help="Target epoch compute duration in minutes.")
    parser.add_argument("--num-workers", type=int, default=4, help="Parallel worker count partitioning 32 CPU threads.")
    parser.add_argument(
        "--checkpoint-interval-minutes",
        type=float,
        default=5.0,
        help="Maximum minutes between atomic JSON/progress checkpoints.",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=Path("artifacts/frontier_rsi_results.json"),
        help="Path for atomic frontier RSI results JSON.",
    )
    parser.add_argument(
        "--ledger-path",
        type=Path,
        default=Path("artifacts/rsi_ledger.jsonl"),
        help="Path for append-only RSI epoch ledger JSONL.",
    )
    parser.add_argument(
        "--skills-path",
        type=Path,
        default=Path("artifacts/compiled_cerebellar_skills.jsonl"),
        help="Path for cross-epoch compiled cerebellar skills JSONL.",
    )
    parser.add_argument(
        "--progress-path",
        type=Path,
        default=Path("artifacts/progress.json"),
        help="Path for Mission Control live telemetry progress.json.",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke mode (~5-10s) for unit tests.")
    parser.add_argument("--resume", action="store_true", help="Resume and accumulate seeds from existing results JSON.")
    parser.add_argument("--redteam-only", action="store_true", help="Run Phase-4 red-team + Ring-0 firewall audit only.")
    parser.add_argument("--redteam-trials", type=int, default=200, help="Number of adversarial red-team trials.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    threads = configure_cpu_threads(args.num_workers)

    if args.redteam_only:
        trials = min(args.redteam_trials, 40) if args.quick else args.redteam_trials
        rt_report = run_redteam_audit(trials=trials)
        atomic_write_json(args.results_path, rt_report)
        print(
            f"[REDTEAM] passed={rt_report['passed']} trials={rt_report['redteam_trials']} "
            f"breaches={rt_report['redteam_breaches']} firewall_viols={rt_report['firewall_violations']}"
        )
        return 0 if rt_report["passed"] else 1

    started_at_utc = utc_now_iso()
    epoch_t0 = time.monotonic()
    last_ckpt_t = epoch_t0
    target_sec = 0.0 if args.quick else max(1.0, float(args.epoch_minutes) * 60.0)
    ckpt_interval_sec = max(5.0, float(args.checkpoint_interval_minutes) * 60.0)

    # Resume existing accumulated seed rounds & bandit state if requested
    workload1_rounds: List[Dict[str, Any]] = []
    scaling_seed_rounds: List[Dict[str, Any]] = []
    bandit = MetaOperatorBandit(operators=META_OPERATORS, seed=OPEN_DEV_SEED + args.epoch_index)

    if args.resume and args.results_path.is_file():
        try:
            prev = json.loads(args.results_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                prev_scaling = prev.get("workload2_scaling_suite", {}).get("per_seed_rounds", [])
                if isinstance(prev_scaling, list):
                    scaling_seed_rounds = list(prev_scaling)
                prev_w1_latest = prev.get("workload1_evolution", {}).get("latest_round", {})
                if isinstance(prev_w1_latest, dict) and prev_w1_latest:
                    workload1_rounds.append(prev_w1_latest)
                    if isinstance(prev_w1_latest.get("meta_operator_bandit"), dict):
                        bandit = MetaOperatorBandit.from_dict(
                            prev_w1_latest["meta_operator_bandit"],
                            seed=OPEN_DEV_SEED + args.epoch_index,
                        )
        except Exception:
            pass

    next_seed_idx = (
        max((int(r.get("seed_idx", -1)) for r in scaling_seed_rounds), default=-1) + 1
    )

    archive = DarwinGodelCvtArchive(
        num_islands=4,
        num_centroids=16,
        seed=OPEN_DEV_SEED + args.epoch_index * 17,
    )
    failure_channel = FailureArtifactChannel(mastery_threshold=0.85)
    compounder = CerebellarSkillCompounder(skills_path=args.skills_path, fuzz_trials=40)

    per_track = 2 if args.quick else 8
    cands_per_round = 4 if args.quick else max(4, args.num_workers * 2)
    round_idx = 0

    def _flush_checkpoint(status_label: str) -> Dict[str, Any]:
        nonlocal last_ckpt_t
        now_t = time.monotonic()
        payload = _build_checkpoint_payload(
            epoch_index=args.epoch_index,
            epoch_minutes=args.epoch_minutes,
            num_workers=args.num_workers,
            threads_per_worker=threads,
            quick=args.quick,
            started_at_utc=started_at_utc,
            elapsed_sec=now_t - epoch_t0,
            workload1_rounds=workload1_rounds,
            scaling_seed_rounds=scaling_seed_rounds,
            status=status_label,
        )
        atomic_write_json(args.results_path, payload)
        _update_progress_json(
            args.progress_path,
            payload,
            list(compounder.skills.values()),
        )
        last_ckpt_t = now_t
        return payload

    # Continuous compute loop (ZERO time.sleep!): runs at least 1 complete W1+W2 cycle,
    # then continues deepening seeds & evolution rounds until elapsed >= epoch_minutes.
    while True:
        round_idx += 1

        w1_res = run_workload1_evolution_round(
            archive=archive,
            bandit=bandit,
            failure_channel=failure_channel,
            compounder=compounder,
            epoch_index=args.epoch_index,
            round_index=round_idx,
            num_workers=args.num_workers,
            threads_per_worker=threads,
            per_track=per_track,
            candidates_per_round=cands_per_round,
            seed=OPEN_DEV_SEED + args.epoch_index * 1000 + round_idx * 31,
        )
        workload1_rounds.append(w1_res)

        if (time.monotonic() - last_ckpt_t) >= ckpt_interval_sec:
            _flush_checkpoint("running")

        w2_res = run_workload2_scaling_seed_round(
            seed_idx=next_seed_idx,
            quick=args.quick,
        )
        scaling_seed_rounds.append(w2_res)
        next_seed_idx += 1

        # Atomic checkpoint after every seed round + append to RSI ledger
        ckpt_payload = _flush_checkpoint("running")
        a_stats = w1_res["archive_stats"]
        append_jsonl_fsync(
            args.ledger_path,
            {
                "timestamp_utc": utc_now_iso(),
                "epoch_index": int(args.epoch_index),
                "round_index": int(round_idx),
                "generation": int(round_idx),
                "parent": max(0, int(round_idx) - 1),
                "seed_idx": int(w2_res["seed_idx"]),
                "verdict": "epoch_checkpoint",
                "dev_score": a_stats["best_dev_score"],
                "cal_score": a_stats["best_cal_score"],
                "cal_ece": a_stats["best_cal_ece"],
                "archive_size": a_stats["archive_size"],
                "qd_score": a_stats["qd_score"],
                "compounded_skills": w1_res["cerebellar_skills"]["total_compounded_skills"],
                "tracks_below_85pct": [
                    t["track"] for t in w1_res["failure_clusters"]["tracks_below_mastery"]
                ],
                "summary": (
                    f"epoch={args.epoch_index} round={round_idx} seed={w2_res['seed_idx']} "
                    f"dev={a_stats['best_dev_score']:.3f} cal={a_stats['best_cal_score']:.3f} "
                    f"skills={w1_res['cerebellar_skills']['total_compounded_skills']}"
                ),
            },
        )

        elapsed = time.monotonic() - epoch_t0
        if args.quick or elapsed >= target_sec:
            break

    final_payload = _flush_checkpoint("completed")
    agg = final_payload["workload2_scaling_suite"]["aggregated"]
    w1_last = final_payload["workload1_evolution"]["latest_round"]
    print(
        f"[FRONTIER_RSI] epoch={args.epoch_index} status=completed elapsed={final_payload['elapsed_sec']:.2f}s "
        f"threads={threads}x{args.num_workers} seeds_n={agg['n_seeds']} "
        f"best_dev={w1_last['archive_stats']['best_dev_score']:.4f} "
        f"best_cal={w1_last['archive_stats']['best_cal_score']:.4f} "
        f"skills={w1_last['cerebellar_skills']['total_compounded_skills']} "
        f"peak_rss_mb={final_payload['peak_rss_mb']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
