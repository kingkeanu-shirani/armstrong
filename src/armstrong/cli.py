from __future__ import annotations

import argparse
from pathlib import Path
import torch
from rich.console import Console
from rich.table import Table

from armstrong.config import ArmstrongConfig, SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, ChapSaliencyProfiler
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.memory.hipporag_graph import KnowledgeTriple
from armstrong.probes import write_probes_jsonl
from armstrong.runtime.orchestrator import ArmstrongBrainOrchestrator
from armstrong.sleep.consolidation_loop import EpisodeRecord, SleepConsolidationDaemon

console = Console()


def cmd_build_probes() -> None:
    parser = argparse.ArgumentParser(description="Generate Armstrong CHAP contrastive calibration probes.")
    parser.add_argument("--out-dir", default="probes", help="Output directory for D_reason/D_trivia/D_arith JSONL.")
    parser.add_argument("--count", type=int, default=200, help="Sequences per split.")
    args = parser.parse_args()
    paths = write_probes_jsonl(args.out_dir, count_per_split=args.count)
    for split, p in paths.items():
        console.print(f"[green]Wrote[/green] {split}: {p}")


def cmd_profile_chap() -> None:
    parser = argparse.ArgumentParser(description="Run CHAP developmental saliency profiling.")
    parser.add_argument("--config", default="configs/armstrong_5090.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Run on miniature synthetic Qwen3.6 replica.")
    parser.add_argument("--out-mask", default="artifacts/brodmann_chap_mask.json")
    args = parser.parse_args()

    cfg = ArmstrongConfig.from_yaml(args.config)
    if args.synthetic:
        cfg.substrate = SubstrateConfig(
            num_hidden_layers=8, hidden_size=128, num_experts=32, num_experts_per_tok=4,
            moe_intermediate_size=64, shared_expert_intermediate_size=64, vocab_size=512,
        )
        substrate = CorticalSubstrate(SyntheticQwen36MoE(cfg.substrate), cfg.substrate)
    else:
        substrate = CorticalSubstrate.from_pretrained_5090(cfg.substrate)

    profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
    g = torch.Generator().manual_seed(cfg.seed)
    for split, lo, hi in [("reason", 10, 160), ("trivia", 161, 320), ("arith", 321, 480)]:
        batches = [torch.randint(lo, hi, (2, 16), generator=g) for _ in range(4)]
        profiler.accumulate_split(substrate, batches, split)

    mask = profiler.build_brodmann_mask()
    mask.save_json(args.out_mask)
    console.print(f"[bold cyan]Saved Brodmann Laminar Mask[/bold cyan] -> {args.out_mask}")
    console.print(mask.summary())


def cmd_pack_checkpoint() -> None:
    parser = argparse.ArgumentParser(description="Physically excise pruned MoE experts & save Ghost Receptors.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    mask = BrodmannLaminarMask.load_json(args.mask)
    packer = CheckpointSurgicalPacker(mask)
    stats = packer.pack_directory(Path(args.model_dir), Path(args.out_dir))
    console.print("[bold green]Checkpoint surgery complete:[/bold green]", stats)


def cmd_demo_agent() -> None:
    """End-to-end miniature demonstration of the full Armstrong Neuromorphic Loop."""
    torch.manual_seed(1969)
    cfg = ArmstrongConfig()
    cfg.substrate = SubstrateConfig(
        hf_repo_id="Qwen/Qwen3.6-35B-A3B-SyntheticReplica",
        num_hidden_layers=8,
        hidden_size=128,
        num_experts=32,
        num_experts_per_tok=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        vocab_size=512,
    )
    cfg.chap.min_active_experts_per_layer = 8

    model = SyntheticQwen36MoE(cfg.substrate)
    # Specialize synthetic router embeddings so token bands distinctly stimulate reason vs trivia vs arith experts
    with torch.no_grad():
        model.embed_tokens.weight[10:150, :40] += 2.5     # Reasoning band
        model.embed_tokens.weight[150:300, 40:85] += 2.5  # Trivia band
        model.embed_tokens.weight[300:450, 85:] += 2.5    # Arithmetic band
        for layer in model.layers:
            gate = layer["mlp"].gate
            gate.weight[:12, :40] += 1.8
            gate.weight[12:22, 40:85] += 2.2
            gate.weight[22:, 85:] += 2.2

    substrate = CorticalSubstrate(model, cfg.substrate)
    profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
    profiler.accumulate_split(substrate, [torch.randint(10, 149, (4, 16))], "reason")
    profiler.accumulate_split(substrate, [torch.randint(150, 299, (4, 16))], "trivia")
    profiler.accumulate_split(substrate, [torch.randint(300, 449, (4, 16))], "arith")
    laminar_mask = profiler.build_brodmann_mask()

    brain = ArmstrongBrainOrchestrator(cfg=cfg, substrate=substrate, laminar_mask=laminar_mask)
    brain.hipporag.ingest_triple(
        KnowledgeTriple("Apollo 11 Lunar Module Eagle", "landed_at_utc", "20:17:40 UTC on July 20, 1969")
    )

    # Compile a Cerebellar skill dynamically
    receipt = brain.compiler.compile_and_mount(
        tool_name="vis_viva_orbital_speed_sq",
        description="Computes v^2 = mu * (2/r - 1/a) for orbital mechanics.",
        python_fn_source=(
            "def vis_viva_orbital_speed_sq(mu: float, r: float, a: float) -> float:\n"
            "    return float(mu) * (2.0 / float(r) - 1.0 / float(a))\n"
        ),
        golden_io_cases=[({"mu": 398600.0, "r": 7000.0, "a": 7000.0}, 398600.0 / 7000.0)],
        numeric_fuzz_arg_ranges={"mu": (1000.0, 500000.0), "r": (6500.0, 42000.0), "a": (7000.0, 50000.0)},
        invariant_checker=lambda kw, out: isinstance(out, float) and not torch.isnan(torch.tensor(out)),
    )

    trace_calc = brain.step(
        torch.randint(300, 449, (1, 12)),
        query_text="Apollo 11 Lunar Module",
        calc_expression="(4819 * 9372) + 1969",
    )

    daemon = SleepConsolidationDaemon(brain.acc, brain.hipporag, brain.registry)
    sleep_report = daemon.run_sleep_cycle([
        EpisodeRecord(
            prompt="Compute trajectory delta-v for Eagle landing",
            surprise=1.4,
            ghost_alarm_fired=trace_calc.alarm.kind != trace_calc.alarm.kind.NONE,
            triggered_layers=trace_calc.alarm.trigger_layers,
            ungrounded_error_detected=False,
            false_alarm_tool_call=False,
            verified_triples=[KnowledgeTriple("Project Armstrong", "excises", "rote trivia & arithmetic experts")],
        )
    ])

    table = Table(title="Project Armstrong — Neuromorphic Smoke Test Summary")
    table.add_column("Subsystem", style="cyan", no_wrap=True)
    table.add_column("Observed Metrics", style="white")
    s = laminar_mask.summary()
    table.add_row(
        "Cortex (CHAP Surgery)",
        f"Retained {int(s['retained_routed_experts'])}/{int(s['total_routed_experts'])} experts "
        f"({s['overall_expert_retention']*100:.1f}%) | GHOST_FACT={int(s['excised_ghost_fact'])}, "
        f"GHOST_CALC={int(s['excised_ghost_calc'])}",
    )
    table.add_row(
        "ACC Ghost Nociception",
        f"Alarm={trace_calc.alarm.kind.value} | Peak Calc Mass={trace_calc.alarm.peak_calc_mass:.3f} "
        f"on layers {trace_calc.alarm.trigger_layers}",
    )
    table.add_row(
        "Basal Ganglia & MCP",
        f"Action={trace_calc.routing_action.mode.value} | Obs={trace_calc.tool_observations}",
    )
    table.add_row(
        "Cerebellum Foundry",
        f"Skill `{receipt.tool_name}` accepted={receipt.accepted} ({receipt.fuzz_trials_run} fuzz trials)",
    )
    table.add_row(
        "Titans & Sleep Daemon",
        f"Titans writes={brain.titans.write_events} | Consolidated triples={sleep_report.triples_consolidated}",
    )
    console.print(table)
