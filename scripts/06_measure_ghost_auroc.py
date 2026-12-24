#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple
import torch

from armstrong.config import ArmstrongConfig, SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, ChapSaliencyProfiler
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.probes import (
    build_real_hf_contrastive_probes,
    generate_structured_synthetic_probes,
    read_jsonl,
)
from armstrong.subcortical.roc_calibration import (
    CALIBRATION_SEED,
    DEFAULT_EVAL_SEED,
    GhostAurocCalibrator,
    validate_eval_seed,
)

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None


def _make_progress_bar(
    split: str, total_batches: int
) -> Tuple[Callable[[int, int, int], None], Callable[[], None]]:
    start_t = time.perf_counter()
    state = {"tokens": 0, "last_log": start_t}
    pbar = (
        _tqdm(
            total=total_batches,
            desc=f"[Armstrong] AUROC {split}",
            unit="batch",
            mininterval=2.0,
        )
        if _tqdm is not None
        else None
    )

    def _cb(batch_done: int, total: int, batch_tokens: int) -> None:
        state["tokens"] += int(batch_tokens)
        now = time.perf_counter()
        elapsed = max(now - start_t, 1e-6)
        tok_s = state["tokens"] / elapsed
        peak_vram_gb = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        if pbar is not None:
            pbar.set_postfix(
                tok_s=f"{tok_s:.0f}",
                peak_vram_gb=f"{peak_vram_gb:.2f}",
                refresh=False,
            )
            delta = batch_done - pbar.n
            if delta > 0:
                pbar.update(delta)
        elif (now - state["last_log"]) >= 2.0 or batch_done >= total:
            state["last_log"] = now
            eta_s = elapsed * max(total - batch_done, 0) / max(batch_done, 1)
            print(
                f"[Armstrong] AUROC {split}: {batch_done}/{total} | "
                f"{tok_s:.0f} tok/s | ETA {eta_s:.1f}s | peak_vram_gb={peak_vram_gb:.2f}"
            )

    def _close() -> None:
        if pbar is not None:
            pbar.close()

    return _cb, _close


def _load_or_generate_probe_rows(
    probes_dir: Optional[str],
    count_per_split: int,
    seed: int,
    real_hf: bool = False,
) -> Dict[str, List[Dict[str, str]]]:
    if probes_dir:
        pdir = Path(probes_dir)
        expected = {s: pdir / f"D_{s}.jsonl" for s in ("reason", "trivia", "arith")}
        if all(p.exists() for p in expected.values()):
            loaded: Dict[str, List[Dict[str, str]]] = {}
            limit = count_per_split if count_per_split > 0 else None
            for split, path in expected.items():
                loaded[split] = read_jsonl(path, limit=limit)
            return loaded

    if real_hf:
        return build_real_hf_contrastive_probes(count_per_split=count_per_split, seed=seed)
    return generate_structured_synthetic_probes(count_per_split=count_per_split, seed=seed)


def _tokenize_split_rows(
    rows: List[Dict[str, str]],
    tokenizer,
    batch_size: int = 4,
    max_len: int = 512,
    device: str = "cuda",
    token_pooling: str = "last",
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    batches: List[torch.Tensor] = []
    masks: List[torch.Tensor] = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        if token_pooling == "last":
            # Evaluate on prompt right before answer emission (where ACC GhostMonitor fires)
            texts = [r.get("prompt") or r["text"] for r in chunk]
            enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            t_mask = enc["attention_mask"].float()
        else:
            texts = [r["text"] for r in chunk]
            prompts = [r.get("prompt", "") for r in chunk]
            enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            t_mask = torch.zeros_like(enc["attention_mask"], dtype=torch.float32)
            for b_row, p_str in enumerate(prompts):
                valid_len = int(enc["attention_mask"][b_row].sum().item())
                pad_offset = (
                    int((enc["attention_mask"][b_row] == 0).sum().item())
                    if enc["attention_mask"][b_row, 0] == 0
                    else 0
                )
                if p_str:
                    p_len = len(
                        tokenizer(p_str, truncation=True, max_length=max_len, add_special_tokens=True)["input_ids"]
                    )
                    start_target = min(pad_offset + p_len, pad_offset + valid_len)
                    if start_target < pad_offset + valid_len:
                        t_mask[b_row, start_target : pad_offset + valid_len] = 1.0
                    else:
                        t_mask[b_row, pad_offset : pad_offset + valid_len] = 1.0
                else:
                    t_mask[b_row, pad_offset : pad_offset + valid_len] = 1.0

        batches.append(enc["input_ids"].to(device))
        masks.append(t_mask.to(device))
    return batches, masks


def _build_synthetic_substrate_and_mask(
    mask_path: Optional[str],
    seed: int,
    count_per_split: int,
    batch_size: int,
) -> Tuple[CorticalSubstrate, BrodmannLaminarMask, Dict[str, List[torch.Tensor]]]:
    """
    Fast CPU smoke fixture with domain-specialized synthetic MoE routing:
      - Calibrates Brodmann mask with seed=1969 (if no mask file supplied)
      - Evaluates on strictly disjoint held-out synthetic token sequences drawn with `seed`
    """
    existing_mask: Optional[BrodmannLaminarMask] = None
    if mask_path and Path(mask_path).exists():
        existing_mask = BrodmannLaminarMask.load_json(mask_path)

    num_layers = existing_mask.num_layers if existing_mask is not None else 10
    num_experts = existing_mask.num_experts_per_layer if existing_mask is not None else 32
    top_k = min(4, num_experts)

    torch.manual_seed(CALIBRATION_SEED)
    cfg = ArmstrongConfig()
    cfg.substrate = SubstrateConfig(
        hf_repo_id="synthetic/Qwen3.6-35B-A3B-smoke",
        num_hidden_layers=num_layers,
        hidden_size=64,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        vocab_size=300,
    )
    cfg.chap.min_active_experts_per_layer = min(8, num_experts)

    model = SyntheticQwen36MoE(cfg.substrate)
    e_reason = max(1, (num_experts * 3) // 8)
    e_trivia_end = max(e_reason + 1, (num_experts * 11) // 16)
    with torch.no_grad():
        model.embed_tokens.weight.normal_(mean=0.0, std=0.05)
        model.embed_tokens.weight[10:100, 0:20] += 2.0
        model.embed_tokens.weight[100:200, 20:42] += 2.0
        model.embed_tokens.weight[200:290, 42:64] += 2.0
        for layer in model.layers:
            g = layer["mlp"].gate
            g.weight.normal_(mean=0.0, std=0.05)
            g.weight[0:e_reason, 0:20] += 2.5
            g.weight[e_reason:e_trivia_end, 20:42] += 2.5
            g.weight[e_trivia_end:num_experts, 42:64] += 2.5

    model.eval()
    substrate = CorticalSubstrate(model, cfg.substrate)

    if existing_mask is not None:
        mask = existing_mask
    else:
        profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
        profiler.accumulate_split(substrate, [torch.arange(10, 42).reshape(2, 16)], "reason")
        profiler.accumulate_split(substrate, [torch.arange(100, 132).reshape(2, 16)], "trivia")
        profiler.accumulate_split(substrate, [torch.arange(200, 232).reshape(2, 16)], "arith")
        mask = profiler.build_brodmann_mask()

    # Disjoint held-out synthetic token sequences sampled with `seed` (strictly != 1969)
    gen = torch.Generator().manual_seed(seed)
    seq_len = 12
    ranges = {
        "reason": (42, 100),
        "trivia": (132, 200),
        "arith": (232, 290),
    }
    split_batches: Dict[str, List[torch.Tensor]] = {}
    for split, (lo, hi) in ranges.items():
        all_seqs = torch.randint(lo, hi, (count_per_split, seq_len), generator=gen, dtype=torch.long)
        split_batches[split] = [
            all_seqs[i : i + batch_size] for i in range(0, count_per_split, batch_size)
        ]

    return substrate, mask, split_batches


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Proof-1 Ghost-Receptor AUROC Evaluator & Per-Layer ACC Threshold Calibrator."
    )
    parser.add_argument("--config", default="configs/armstrong_5090.yaml")
    parser.add_argument("--mask", default="artifacts/brodmann_chap_mask.json")
    parser.add_argument(
        "--probes-dir",
        default=None,
        help="Directory with held-out D_reason/D_trivia/D_arith JSONL probes; auto-generates if omitted.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_EVAL_SEED,
        help="Held-out evaluation seed (must be != 1969).",
    )
    parser.add_argument("--count-per-split", type=int, default=200)
    parser.add_argument("--quant-mode", default="fp8", choices=["fp8", "bf16_auto"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--target-tpr", type=float, default=0.85)
    parser.add_argument("--max-fpr", type=float, default=0.10)
    parser.add_argument("--token-pooling", default="last", choices=["last", "mean", "max"])
    parser.add_argument("--real-hf", action="store_true", help="Auto-generate held-out probes from HF datasets.")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Optional local checkpoint directory (live or packed) to evaluate instead of HF repo.",
    )
    parser.add_argument(
        "--ghost-receptors",
        default=None,
        help="Optional path to ghost_receptors.safetensors for evaluating physically packed checkpoints.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run fast CPU smoke evaluation with SyntheticQwen36MoE (no 70GB download).",
    )
    parser.add_argument("--out-report", default="artifacts/ghost_auroc_report.json")
    parser.add_argument("--out-thresholds", default="artifacts/calibrated_ghost_thresholds.json")
    args = parser.parse_args()

    validate_eval_seed(args.seed)

    ghost_receptors_path: Optional[str] = args.ghost_receptors
    if args.synthetic:
        count = max(args.count_per_split, 4)
        substrate, mask, split_batches = _build_synthetic_substrate_and_mask(
            mask_path=args.mask if args.mask and Path(args.mask).exists() else None,
            seed=args.seed,
            count_per_split=count,
            batch_size=max(args.batch_size, 1),
        )
        split_masks = None
    else:
        import transformers

        cfg = ArmstrongConfig.from_yaml(args.config)
        mask = BrodmannLaminarMask.load_json(args.mask)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        model_source = args.model_dir or cfg.substrate.hf_repo_id
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)
        if args.model_dir:
            model_dir_path = Path(args.model_dir)
            cfg_file = model_dir_path / "config.json"
            is_pruned_ckpt = False
            if cfg_file.exists():
                try:
                    raw_ckpt_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                    is_pruned_ckpt = isinstance(raw_ckpt_cfg, dict) and "armstrong_surgery" in raw_ckpt_cfg
                except json.JSONDecodeError:
                    is_pruned_ckpt = False
            if is_pruned_ckpt:
                substrate = CorticalSubstrate.from_pruned_checkpoint(
                    model_dir_path,
                    device_map="auto" if device == "cuda" else "cpu",
                    dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                )
            else:
                loader_cls = getattr(transformers, "AutoModelForMultimodalLM", transformers.AutoModelForCausalLM)
                model = loader_cls.from_pretrained(
                    args.model_dir,
                    torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                    device_map="auto" if device == "cuda" else None,
                    trust_remote_code=True,
                )
                model.eval()
                substrate = CorticalSubstrate(model=model, cfg=cfg.substrate)
            candidate_ghost = model_dir_path / "ghost_receptors.safetensors"
            if ghost_receptors_path is None and candidate_ghost.exists():
                ghost_receptors_path = str(candidate_ghost)
        else:
            substrate = CorticalSubstrate.from_pretrained_5090(cfg.substrate, quant_mode=args.quant_mode)

        probe_rows = _load_or_generate_probe_rows(
            probes_dir=args.probes_dir,
            count_per_split=args.count_per_split,
            seed=args.seed,
            real_hf=args.real_hf,
        )
        split_batches = {}
        split_masks = {}
        for split in ("reason", "trivia", "arith"):
            b_list, m_list = _tokenize_split_rows(
                probe_rows[split],
                tokenizer=tokenizer,
                batch_size=args.batch_size,
                max_len=args.max_len,
                device=device,
                token_pooling=args.token_pooling,
            )
            split_batches[split] = b_list
            split_masks[split] = m_list

    calibrator = GhostAurocCalibrator(
        mask=mask,
        seed=args.seed,
        target_tpr=args.target_tpr,
        max_fpr=args.max_fpr,
        token_pooling=args.token_pooling,
        ghost_router_weights=ghost_receptors_path,
    )
    calibrator.reset()
    for split in ("reason", "trivia", "arith"):
        batches_s = split_batches[split]
        masks_s = split_masks.get(split) if split_masks is not None else None
        progress_cb, close_cb = _make_progress_bar(split, len(batches_s))
        try:
            calibrator.collect_split_scores(
                substrate,
                batches_s,
                split,
                token_masks=masks_s,
                progress_callback=progress_cb,
            )
        finally:
            close_cb()
    report = calibrator.build_report()
    rep_path, thr_path = report.save(report_path=args.out_report, thresholds_path=args.out_thresholds)

    summary = report.to_report_dict()
    print(f"[Armstrong] Saved Ghost AUROC Report -> {rep_path}")
    print(f"[Armstrong] Saved Calibrated Thresholds -> {thr_path}")
    print(
        json.dumps(
            {
                "seed": summary["seed"],
                "mode": summary["mode"],
                "split_counts": summary["split_counts"],
                "overall": summary["overall"],
                "associative_middle": summary["macro_blocks"].get("associative_middle"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
