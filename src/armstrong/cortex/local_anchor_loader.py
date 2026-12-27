"""
Project Armstrong — Local Pretrained Anchor Resolver & Wake-Only Micro-Bootstrap (v1.0.5).

Ring-1 module (zero ``armstrong.rsi`` imports, zero network calls, zero RunPod APIs,
zero paid APIs) implementing two capabilities for offline/local ``$0.00`` execution:

  1. ``probe_local_pretrained_anchors(...)``:
     Scans local Hugging Face / WSL2 / project checkpoint directories for *complete*
     local weight shard sets (verifying real ``.safetensors`` / ``.bin`` files exist,
     never mistaking metadata-only caches for loaded weights). Probes CUDA ``sm_120``
     availability honestly and selects:
       - ``local_pretrained_40l_cuda`` (only when GPU + complete 40L clean base shards exist)
       - ``local_pretrained_compact``  (complete compact local weight shards <= 8 GiB)
       - ``offline_wake_micro_bootstrap`` (CPU-only or no complete local shards)

  2. ``build_wake_micro_bootstrap_corpus(...)`` + ``run_wake_micro_bootstrap(...)``:
     Deterministic Wake-only tokenizer-aligned micro-pretraining bootstrap executed
     *before* ``Sub8BStructuralMerger`` export so Gen-0 starts from non-random syntactic
     and ``<tool_call>`` formatting priors rather than pure uniform random logits.
     Strict separation invariant: fresh unbootstrapped random weights are always kept
     separate for mandatory Canary Gate verification (``<= 0.05``), and
     ``verify_corpus_disjoint_from_eval_prompts(...)`` enforces ``overlap_count == 0``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CACHE_DIRS: Tuple[str, ...] = (
    "~/armstrong_recovery/models",
    "~/armstrong_recovery/checkpoints",
    "~/.cache/huggingface/hub",
    "/tmp/hf_nvme",
    "checkpoints",
)
_WEIGHT_EXTS: Tuple[str, ...] = (".safetensors", ".bin")
_NON_MODEL_WEIGHT_NAMES = frozenset({"ghost_receptors.safetensors"})
_MODEL_DIR_KEYWORDS: Tuple[str, ...] = ("qwen3", "qwen3.5", "qwen3_5", "qwen3.6", "qwen3_6", "armstrong")
_SPACE_RE = re.compile(r"\s+")


def _norm_text_sha256(text: str) -> str:
    norm = _SPACE_RE.sub(" ", str(text).strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _probe_cuda_status() -> Dict[str, Any]:
    cuda_ok = bool(torch.cuda.is_available())
    device_name: Optional[str] = None
    sm_tag: Optional[str] = None
    total_vram_gib: float = 0.0
    if cuda_ok:
        try:
            props = torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            sm_tag = f"sm_{props.major}{props.minor}"
            total_vram_gib = round(float(props.total_memory) / float(1024 ** 3), 3)
        except (RuntimeError, AssertionError, ValueError):
            pass
    return {
        "cuda_available": cuda_ok,
        "device_name": device_name,
        "compute_capability": sm_tag,
        "is_blackwell_sm120": sm_tag == "sm_120",
        "total_vram_gib": total_vram_gib,
        "nvidia_dev_present": Path("/dev/nvidia0").exists(),
    }


def _inspect_candidate_model_dir(cand_dir: Path) -> Optional[Dict[str, Any]]:
    if not cand_dir.is_dir():
        return None
    name_low = cand_dir.name.lower()
    # Ignore HF dataset caches
    if name_low.startswith("datasets--"):
        return None

    # Resolve HF hub snapshot directory if present
    scan_dirs: List[Path] = [cand_dir]
    snap_root = cand_dir / "snapshots"
    if snap_root.is_dir():
        snaps = sorted((p for p in snap_root.iterdir() if p.is_dir()), key=lambda p: p.name)
        if snaps:
            scan_dirs = [snaps[-1]]

    active_dir = scan_dirs[0]
    cfg_path = active_dir / "config.json"
    idx_path = active_dir / "model.safetensors.index.json"
    if not cfg_path.is_file() and not idx_path.is_file():
        return None

    weight_files: List[Path] = []
    for ext in _WEIGHT_EXTS:
        for p in active_dir.glob(f"*{ext}"):
            if p.name in _NON_MODEL_WEIGHT_NAMES:
                continue
            if p.is_file() or p.is_symlink():
                try:
                    if p.stat().st_size > 0:
                        weight_files.append(p)
                except OSError:
                    continue

    expected_shards = 0
    if idx_path.is_file():
        try:
            idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx_obj.get("weight_map", {})
            if isinstance(wmap, dict) and wmap:
                expected_shards = len(set(str(v) for v in wmap.values()))
        except (OSError, json.JSONDecodeError, ValueError):
            expected_shards = 0

    total_bytes = 0
    for wf in weight_files:
        try:
            total_bytes += int(wf.stat().st_size)
        except OSError:
            continue

    num_layers: Optional[int] = None
    model_type: Optional[str] = None
    if cfg_path.is_file():
        try:
            cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
            model_type = str(cfg_obj.get("model_type", "")) or None
            tcfg = cfg_obj.get("text_config", cfg_obj)
            if isinstance(tcfg, dict) and tcfg.get("num_hidden_layers") is not None:
                num_layers = int(tcfg["num_hidden_layers"])
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    shard_count = len(weight_files)
    is_complete = shard_count > 0 and (expected_shards == 0 or shard_count >= expected_shards)
    return {
        "name": cand_dir.name,
        "path": str(active_dir),
        "model_type": model_type,
        "num_layers": num_layers,
        "expected_shards": expected_shards,
        "present_weight_shards": shard_count,
        "total_weight_bytes": total_bytes,
        "total_weight_gib": round(total_bytes / float(1024 ** 3), 4),
        "is_complete_weights": is_complete,
        "metadata_only": shard_count == 0,
    }


@dataclass
class LocalAnchorProbe:
    """Result of probing local caches for pretrained Qwen3 / Qwen3.5 anchor weights."""

    selected_mode: str
    selected_path: Optional[str]
    selected_reason: str
    cuda_status: Dict[str, Any]
    roots_probed: List[str]
    candidates_found: List[Dict[str, Any]] = field(default_factory=list)
    requires_wake_micro_bootstrap: bool = True
    cloud_api_called: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def probe_local_pretrained_anchors(
    *,
    repo_root: Optional[Path] = None,
    extra_dirs: Sequence[Path | str] = (),
    compact_max_gib: float = 8.0,
) -> LocalAnchorProbe:
    """
    Probes local Hugging Face / WSL2 / project checkpoint directories for complete
    cached pretrained Qwen3 / Qwen3.5 causal or MoE anchors without any network access.
    """
    base_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    cuda_status = _probe_cuda_status()

    raw_roots: List[Path] = []
    for entry in DEFAULT_CACHE_DIRS:
        p = Path(os.path.expanduser(entry))
        if not p.is_absolute():
            p = base_root / p
        raw_roots.append(p)
    for entry in extra_dirs:
        raw_roots.append(Path(os.path.expanduser(str(entry))))

    seen_roots: set[str] = set()
    roots_probed: List[str] = []
    candidates: List[Dict[str, Any]] = []

    for r in raw_roots:
        r_str = str(r)
        if r_str in seen_roots:
            continue
        seen_roots.add(r_str)
        roots_probed.append(r_str)
        if not r.is_dir():
            continue
        # Check if root itself is a checkpoint dir
        self_info = _inspect_candidate_model_dir(r)
        if self_info is not None:
            candidates.append(self_info)
            continue
        for child in sorted(r.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            low = child.name.lower()
            if not any(kw in low for kw in _MODEL_DIR_KEYWORDS):
                continue
            info = _inspect_candidate_model_dir(child)
            if info is not None:
                candidates.append(info)

    complete = [c for c in candidates if c["is_complete_weights"]]
    # Prefer 40L clean base on CUDA sm_120 (or large VRAM GPU), else compact CPU-runnable anchor
    if cuda_status["cuda_available"] and cuda_status["total_vram_gib"] >= 15.0:
        large_40l = [
            c for c in complete
            if (c.get("num_layers") or 0) >= 40
            and ("v070" not in c["name"].lower())
        ]
        if large_40l:
            pick = large_40l[0]
            mode = "local_pretrained_40l_cuda" if cuda_status["is_blackwell_sm120"] else "local_pretrained_40l_gpu"
            return LocalAnchorProbe(
                selected_mode=mode,
                selected_path=pick["path"],
                selected_reason=f"Complete local 40L clean anchor verified ({pick['present_weight_shards']} shards, {pick['total_weight_gib']} GiB).",
                cuda_status=cuda_status,
                roots_probed=roots_probed,
                candidates_found=candidates,
                requires_wake_micro_bootstrap=False,
            )

    compact = sorted(
        (c for c in complete if float(c["total_weight_gib"]) <= float(compact_max_gib)),
        key=lambda c: float(c["total_weight_gib"]),
    )
    if compact:
        pick = compact[0]
        return LocalAnchorProbe(
            selected_mode="local_pretrained_compact",
            selected_path=pick["path"],
            selected_reason=f"Complete compact local anchor verified ({pick['present_weight_shards']} shards, {pick['total_weight_gib']} GiB <= {compact_max_gib} GiB).",
            cuda_status=cuda_status,
            roots_probed=roots_probed,
            candidates_found=candidates,
            requires_wake_micro_bootstrap=False,
        )

    meta_only_cnt = sum(1 for c in candidates if c["metadata_only"])
    host_tag = f"cuda={cuda_status['cuda_available']}" + (
        f"/{cuda_status['compute_capability']}" if cuda_status["compute_capability"] else "/cpu_only"
    )
    reason = (
        f"no_complete_local_weight_shards_found (metadata_only_dirs={meta_only_cnt}, {host_tag}); "
        "engaging deterministic Wake-only micro-pretraining bootstrap"
    )
    return LocalAnchorProbe(
        selected_mode="offline_wake_micro_bootstrap",
        selected_path=None,
        selected_reason=reason,
        cuda_status=cuda_status,
        roots_probed=roots_probed,
        candidates_found=candidates,
        requires_wake_micro_bootstrap=True,
    )


def build_wake_micro_bootstrap_corpus(
    wake_prompts: Sequence[str] = (),
    *,
    seed: int = 1969,
    n_synthetic_per_family: int = 8,
    include_wake_prompts: int = 6,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """
    Builds a deterministic, strictly disjoint Wake-only formatting & tool-call
    micro-bootstrap corpus (zero eval/vault answers).

    Uses ``SYN_BOOT_*`` synthetic prompt markers and isolated ``random.Random(seed)``
    so examples never collide with evaluation splits.
    """
    rng = random.Random(int(seed) + 91_337)
    examples: List[Dict[str, str]] = []
    n_fam = max(2, int(n_synthetic_per_family))

    # Family 1: Structured JSON <tool_call> for arithmetic (python_arith)
    for idx in range(n_fam):
        a = rng.randint(2, 19)
        b = rng.randint(2, 13)
        c = rng.randint(1, 29)
        op = "+" if (idx % 2 == 0) else "-"
        expr = f"({a} * {b}) {op} {c}"
        examples.append(
            {
                "family": "tool_call_json_arith",
                "prompt": f"SYN_BOOT_ARITH[{idx}]: evaluate ({a} * {b}) {op} {c}\nANSWER:",
                "target": f'<tool_call>{{"tool":"python_arith","args":{{"expr":"{expr}"}}}}</tool_call>',
            }
        )

    # Family 2: Structured JSON <tool_call> for compiled Cerebellar DAG skill
    for idx in range(n_fam):
        x = rng.randint(1, 25)
        a = rng.randint(2, 7)
        b = rng.randint(1, 9)
        m = rng.choice([7, 11, 13, 17, 19])
        examples.append(
            {
                "family": "tool_call_json_dag_skill",
                "prompt": f"SYN_BOOT_DAG[{idx}]: ws_mod_affine_residue x={x} a={a} b={b} m={m}\nANSWER:",
                "target": (
                    f'<tool_call>{{"tool":"ws_mod_affine_residue","args":'
                    f'{{"x":{x},"a":{a},"b":{b},"m":{m}}}}}</tool_call>'
                ),
            }
        )

    # Family 3: Legacy <py>...</py> arithmetic tags
    for idx in range(max(2, n_fam // 2)):
        a = rng.randint(3, 15)
        b = rng.randint(2, 11)
        examples.append(
            {
                "family": "py_tag_arith",
                "prompt": f"SYN_BOOT_PY[{idx}]: compute {a} * {b} + {idx}\nANSWER:",
                "target": f"<py>({a} * {b}) + {idx}</py>",
            }
        )

    # Family 4: Code synthesis fence formatting
    code_templates = (
        ("syn_add_one", "n", "return n + 1"),
        ("syn_double", "n", "return n + n"),
        ("syn_square", "n", "return n * n"),
        ("syn_clip_pos", "n", "return n if n > 0 else 0"),
    )
    for idx in range(max(2, n_fam // 2)):
        fn_name, arg_name, body = code_templates[idx % len(code_templates)]
        examples.append(
            {
                "family": "code_fence_syntax",
                "prompt": f"SYN_BOOT_CODE[{idx}]: write def {fn_name}({arg_name})\nANSWER:",
                "target": f"```python\ndef {fn_name}({arg_name}):\n    {body}\n```",
            }
        )

    # Family 5: Grid JSON & Abstention formatting
    for idx in range(max(2, n_fam // 2)):
        v0 = rng.randint(1, 5)
        v1 = rng.randint(0, 4)
        examples.append(
            {
                "family": "arc_grid_json",
                "prompt": f"SYN_BOOT_GRID[{idx}]: mirror [[{v0},{v1}]]\nOUTPUT_GRID=",
                "target": f"[[{v1},{v0}]]",
            }
        )
        examples.append(
            {
                "family": "abstention_syntax",
                "prompt": f"SYN_BOOT_ABS[{idx}]: unrecorded appendix omitted; cannot infer value\nANSWER:",
                "target": "<ABSTAIN> CONFIDENCE=0.90",
            }
        )

    # Optional Wake-split prompt-only formatting reinforcement (zero ground truth!)
    wake_used = 0
    for w_prompt in list(wake_prompts)[: max(0, int(include_wake_prompts))]:
        cleaned = str(w_prompt).strip().replace("\n", " ")
        if not cleaned:
            continue
        if "TEST_IN=" in cleaned:
            head, tail = cleaned.split("TEST_IN=", 1)
            snippet = f"{head.strip()[:120]} TEST_IN={tail.strip()[:160]}"
        else:
            snippet = cleaned[:240]
        examples.append(
            {
                "family": "wake_prompt_format",
                "prompt": f"{snippet}\nANSWER:",
                "target": "<ABSTAIN> CONFIDENCE=0.50",
            }
        )
        wake_used += 1

    family_counts: Dict[str, int] = {}
    for ex in examples:
        fam = ex["family"]
        family_counts[fam] = family_counts.get(fam, 0) + 1

    meta = {
        "total_examples": len(examples),
        "wake_prompts_included": wake_used,
        "family_counts": family_counts,
        "seed": int(seed),
        "contains_eval_answers": False,
    }
    return examples, meta


def verify_corpus_disjoint_from_eval_prompts(
    corpus_examples: Sequence[Dict[str, str]],
    eval_prompts: Sequence[str],
) -> Dict[str, Any]:
    """
    Strictly verifies zero exact/normalized prompt overlap between bootstrap examples
    and caller-provided evaluation prompts. Raises ``ValueError`` if overlap > 0.
    """
    corpus_hashes = {_norm_text_sha256(ex["prompt"].split("\nANSWER:")[0].split("\nOUTPUT_GRID=")[0]) for ex in corpus_examples}
    eval_hashes = {_norm_text_sha256(p) for p in eval_prompts if str(p).strip()}
    # Also check raw full prompt strings
    raw_corpus_hashes = {_norm_text_sha256(ex["prompt"]) for ex in corpus_examples}
    overlap = (corpus_hashes | raw_corpus_hashes) & eval_hashes
    result = {
        "corpus_unique_prompts": len(corpus_hashes),
        "eval_unique_prompts": len(eval_hashes),
        "overlap_count": len(overlap),
        "passed": len(overlap) == 0,
    }
    if overlap:
        raise ValueError(
            f"Wake micro-bootstrap corpus leaked {len(overlap)} overlapping prompt(s) into eval split!"
        )
    return result


def _encode_byte_pair(prompt: str, target: str, *, vocab_size: int, max_seq_len: int, bos_id: int = 1, eos_id: int = 2) -> Tuple[List[int], List[int]]:
    p_bytes = [b % vocab_size for b in prompt.encode("utf-8", errors="ignore")]
    t_bytes = [b % vocab_size for b in target.encode("utf-8", errors="ignore")] + [eos_id % vocab_size]
    # Reserve room for target + BOS so target supervision is never truncated away
    max_p = max(1, int(max_seq_len) - 1 - len(t_bytes))
    if len(p_bytes) > max_p:
        p_bytes = p_bytes[-max_p:]
    seq = [bos_id % vocab_size] + p_bytes + t_bytes
    if len(seq) > int(max_seq_len):
        seq = seq[-int(max_seq_len):]
    prefix_len = max(1, len(seq) - len(t_bytes))
    labels = [-100] * prefix_len + seq[prefix_len:]
    return seq, labels


def _extract_model_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, dict):
        for key in ("logits", "lm_logits"):
            val = out.get(key)
            if isinstance(val, torch.Tensor):
                return val
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unsupported model output type during Wake bootstrap: {type(out).__name__}")


def _make_batched_tensors(
    encoded: Sequence[Tuple[List[int], List[int]]],
    *,
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s, _ in encoded)
    inp_rows: List[List[int]] = []
    lbl_rows: List[List[int]] = []
    for seq, lbl in encoded:
        pad_n = max_len - len(seq)
        inp_rows.append(list(seq) + [pad_id] * pad_n)
        lbl_rows.append(list(lbl) + [-100] * pad_n)
    return (
        torch.tensor(inp_rows, dtype=torch.long, device=device),
        torch.tensor(lbl_rows, dtype=torch.long, device=device),
    )


def _compute_causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def run_wake_micro_bootstrap(
    model: nn.Module,
    corpus_examples: Sequence[Dict[str, str]],
    *,
    vocab_size: Optional[int] = None,
    steps: int = 24,
    batch_size: int = 4,
    lr: float = 3e-3,
    max_seq_len: int = 192,
    seed: int = 1969,
    max_grad_norm: float = 1.0,
) -> Dict[str, Any]:
    """
    Executes a deterministic Wake-only byte-tokenizer next-token CE micro-bootstrap
    on ``model`` (intended strictly BEFORE ``Sub8BStructuralMerger`` export).

    Uses an isolated ``torch.Generator`` (never mutates global RNG state).
    Returns telemetry with ``loss_before``, ``loss_after``, ``loss_reduced``, and timing.
    """
    t0 = time.perf_counter()
    if not corpus_examples:
        raise ValueError("corpus_examples must be non-empty for Wake micro-bootstrap.")

    try:
        param_iter = next(model.parameters())
        device = param_iter.device
    except StopIteration:
        device = torch.device("cpu")

    if vocab_size is None:
        cfg = getattr(model, "config", None)
        eff_vocab = int(getattr(cfg, "vocab_size", 256)) if cfg is not None else 256
    else:
        eff_vocab = int(vocab_size)
    eff_vocab = max(256, eff_vocab)

    encoded = [
        _encode_byte_pair(
            ex["prompt"],
            ex["target"],
            vocab_size=eff_vocab,
            max_seq_len=max_seq_len,
        )
        for ex in corpus_examples
    ]
    # Keep fixed eval slice over tool_call examples for clean before/after loss measurement
    all_inp, all_lbl = _make_batched_tensors(encoded[: min(8, len(encoded))], pad_id=0, device=device)

    was_training = model.training
    prev_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    prev_dtypes: Dict[str, torch.dtype] = {}
    trainable_params: List[nn.Parameter] = []
    # Train floating-point parameters in FP32 for numerical stability on CPU BF16 stubs
    for n, p in model.named_parameters():
        if p.is_floating_point():
            if p.dtype != torch.float32:
                prev_dtypes[n] = p.dtype
                p.data = p.data.to(dtype=torch.float32)
            p.requires_grad_(True)
            trainable_params.append(p)
        else:
            p.requires_grad_(False)

    if not trainable_params:
        return {
            "passed": False,
            "reason": "no_floating_point_trainable_parameters",
            "steps": 0,
            "loss_before": 0.0,
            "loss_after": 0.0,
            "loss_reduced": False,
        }

    # Measure pre-bootstrap CE loss
    model.eval()
    with torch.no_grad():
        loss_before = float(_compute_causal_lm_loss(_extract_model_logits(model(input_ids=all_inp)), all_lbl).item())

    model.train()
    opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7_717)
    n_ex = len(encoded)
    eff_bs = max(1, min(int(batch_size), n_ex))
    eff_steps = max(1, int(steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_steps, eta_min=float(lr) * 0.1)
    loss_curve: List[float] = []

    for step_i in range(eff_steps):
        perm = torch.randperm(n_ex, generator=gen)[:eff_bs].tolist()
        batch_enc = [encoded[idx] for idx in perm]
        b_inp, b_lbl = _make_batched_tensors(batch_enc, pad_id=0, device=device)
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=b_inp)
        loss = _compute_causal_lm_loss(_extract_model_logits(out), b_lbl)
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm))
        opt.step()
        sched.step()
        if step_i == 0 or step_i == eff_steps - 1 or (step_i + 1) % max(1, eff_steps // 4) == 0:
            loss_curve.append(round(float(loss.item()), 6))

    model.eval()
    with torch.no_grad():
        loss_after = float(_compute_causal_lm_loss(_extract_model_logits(model(input_ids=all_inp)), all_lbl).item())

    # Restore original parameter dtypes / requires_grad flags
    for n, p in model.named_parameters():
        if n in prev_dtypes:
            p.data = p.data.to(dtype=prev_dtypes[n])
        if n in prev_requires:
            p.requires_grad_(prev_requires[n])
    if not was_training:
        model.eval()

    reduced = bool(torch.isfinite(torch.tensor(loss_after)) and loss_after < loss_before)
    return {
        "passed": reduced,
        "steps": eff_steps,
        "batch_size": eff_bs,
        "lr": float(lr),
        "examples_count": n_ex,
        "vocab_size": eff_vocab,
        "trainable_params": sum(int(p.numel()) for p in trainable_params),
        "loss_before": round(loss_before, 6),
        "loss_after": round(loss_after, 6),
        "loss_reduction_pct": round(((loss_before - loss_after) / max(loss_before, 1e-9)) * 100.0, 3),
        "loss_reduced": reduced,
        "loss_curve_sample": loss_curve,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "seed": int(seed),
    }


__all__ = [
    "DEFAULT_CACHE_DIRS",
    "LocalAnchorProbe",
    "build_wake_micro_bootstrap_corpus",
    "probe_local_pretrained_anchors",
    "run_wake_micro_bootstrap",
    "verify_corpus_disjoint_from_eval_prompts",
]
