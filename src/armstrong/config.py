from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Uses PyYAML if installed; otherwise parses nested key: value / list YAML configs."""
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text)
    except ImportError:
        root_dict: Dict[str, Any] = {}
        stack: list[tuple[int, Dict[str, Any]]] = [(-1, root_dict)]
        for raw_line in text.splitlines():
            line_no_comment = raw_line.split("#", 1)[0].rstrip()
            if not line_no_comment.strip():
                continue
            indent = len(line_no_comment) - len(line_no_comment.lstrip(" "))
            stripped = line_no_comment.strip()
            if ":" not in stripped:
                continue
            key, val_str = stripped.split(":", 1)
            key = key.strip()
            val_str = val_str.strip()
            while len(stack) > 1 and indent <= stack[-1][0]:
                stack.pop()
            parent = stack[-1][1]
            if val_str == "":
                child: Dict[str, Any] = {}
                parent[key] = child
                stack.append((indent, child))
            else:
                parent[key] = _coerce_scalar(val_str)
        return root_dict


def _coerce_scalar(val: str) -> Any:
    if val.startswith('"') and val.endswith('"'):
        return val[1:-1]
    if val.startswith("'") and val.endswith("'"):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [_coerce_scalar(x.strip()) for x in inner.split(",")] if inner else []
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        if "." in val or "e" in low:
            return float(val)
        return int(val)
    except ValueError:
        return val


@dataclass
class SubstrateConfig:
    hf_repo_id: str = "Qwen/Qwen3.6-35B-A3B"
    nvfp4_repo_id: str = "nvidia/Qwen3.6-35B-A3B-NVFP4"
    fp8_repo_id: str = "Qwen/Qwen3.6-35B-A3B-FP8"
    architecture: str = "Qwen3_5MoeForConditionalGeneration"
    model_type: str = "qwen3_5_moe"
    num_hidden_layers: int = 40
    hidden_size: int = 2048
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    full_attention_interval: int = 4
    mtp_num_hidden_layers: int = 1
    max_position_embeddings: int = 262144
    vocab_size: int = 248320

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.full_attention_interval == 0


@dataclass
class ChapSurgeryConfig:
    """Pruning saliency configuration.

    Default (Issue 3.2): non-contrastive REAP saliency (`use_contrastive_chap=False`,
    `lambda_trivia=0.0`, `lambda_arith=0.0`) with the 85/38/75 laminar schedule.
    Contrastive CHAP subtraction requires explicitly setting `use_contrastive_chap=True`.
    """

    use_contrastive_chap: bool = False
    lambda_trivia: float = 0.0
    lambda_arith: float = 0.0
    super_expert_top_quantile: float = 0.05
    min_active_experts_per_layer: int = 16
    sensory_retention: float = 0.85      # Layers 0..11
    associative_retention: float = 0.38  # Layers 12..31
    prefrontal_retention: float = 0.75   # Layers 32..39
    activation_norm_mode: Literal["exact_swiglu", "weight_frobenius"] = "exact_swiglu"
    renormalize_topk_gates: bool = True
    average_over_active_tokens: bool = True
    active_count_smoothing: float = 1.0
    outlier_expert_lock_ratio: float = 0.02

    @property
    def super_expert_lock_ratio(self) -> float:
        return self.super_expert_top_quantile

    def target_retention_for_layer(self, layer_idx: int, total_layers: int = 40) -> float:
        frac = layer_idx / max(total_layers, 1)
        if frac < 0.30:
            return self.sensory_retention
        elif frac < 0.80:
            return self.associative_retention
        return self.prefrontal_retention


@dataclass
class SubcorticalConfig:
    acc_ghost_enabled: bool = False
    acc_ghost_thresholds_path: Optional[str] = None
    tau_fact_default: float = 0.22
    tau_calc_default: float = 0.18
    consecutive_spike_tokens: int = 2
    kl_ignition_threshold: float = 0.85
    entropy_spike_threshold: float = 3.4
    max_observation_tokens: int = 512
    enable_late_layer_prefill_skip: bool = False
    prefill_skip_layer_range: Tuple[int, int] = (24, 36)


@dataclass
class MemoryConfig:
    ppr_damping: float = 0.85
    top_k_nodes: int = 8


@dataclass
class CerebellumConfig:
    min_verified_steps_to_compile: int = 4
    fuzz_examples: int = 40
    tool_timeout_sec: float = 4.0


@dataclass
class BrainLayout4Config:
    """Opt-in subcortical modules (Dentate Gyrus, Amygdala, Astrocyte); disabled by default."""

    enable_brain_layout_4: bool = False
    dg_expansion_factor: int = 6
    dg_sparsity_k: int = 16
    amygdala_escalation_threshold: float = 0.55
    astrocyte_futility_threshold: float = 0.56
    astrocyte_min_persist_steps: int = 2


@dataclass
class ArmstrongConfig:
    seed: int = 1969
    substrate: SubstrateConfig = field(default_factory=SubstrateConfig)
    chap: ChapSurgeryConfig = field(default_factory=ChapSurgeryConfig)
    subcortical: SubcorticalConfig = field(default_factory=SubcorticalConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    cerebellum: CerebellumConfig = field(default_factory=CerebellumConfig)
    brain4: BrainLayout4Config = field(default_factory=BrainLayout4Config)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ArmstrongConfig":
        raw: Dict[str, Any] = _parse_simple_yaml(Path(path).read_text(encoding="utf-8"))
        sub_raw = raw.get("substrate", {})
        chap_raw = raw.get("chap_surgery", {})
        lam = chap_raw.get("laminar_retention", {})
        sc_raw = raw.get("subcortical", {})
        acc_raw = sc_raw.get("acc_ghost_monitor", {})
        mtp_raw = sc_raw.get("mtp_free_energy", {})
        thal_raw = sc_raw.get("thalamus_gate", {})
        mem_raw = raw.get("memory", {})
        hippo_raw = mem_raw.get("hipporag", {})
        cer_raw = raw.get("cerebellum", {})
        brain4_raw = raw.get("brain4", {}) or {}

        substrate = SubstrateConfig(
            **{k: v for k, v in sub_raw.items() if k in SubstrateConfig.__dataclass_fields__}
        )
        norm_mode_raw = str(chap_raw.get("activation_norm_mode", "exact_swiglu"))
        if norm_mode_raw not in ("exact_swiglu", "weight_frobenius"):
            raise ValueError(
                f"Invalid chap_surgery.activation_norm_mode '{norm_mode_raw}'. "
                "Expected 'exact_swiglu' or 'weight_frobenius'."
            )
        activation_norm_mode: Literal["exact_swiglu", "weight_frobenius"] = norm_mode_raw  # type: ignore[assignment]
        use_contrastive = bool(chap_raw.get("use_contrastive_chap", False))
        chap = ChapSurgeryConfig(
            use_contrastive_chap=use_contrastive,
            lambda_trivia=float(chap_raw.get("lambda_trivia", 0.0)),
            lambda_arith=float(chap_raw.get("lambda_arith", 0.0)),
            super_expert_top_quantile=float(
                chap_raw.get("super_expert_top_quantile", chap_raw.get("super_expert_lock_ratio", 0.05))
            ),
            min_active_experts_per_layer=int(chap_raw.get("min_active_experts_per_layer", 16)),
            sensory_retention=float(lam.get("sensory_syntactic_layers_0_11", 0.85)),
            associative_retention=float(lam.get("associative_memory_layers_12_31", 0.38)),
            prefrontal_retention=float(lam.get("prefrontal_exec_layers_32_39", 0.75)),
            activation_norm_mode=activation_norm_mode,
            renormalize_topk_gates=bool(chap_raw.get("renormalize_topk_gates", True)),
            average_over_active_tokens=bool(chap_raw.get("average_over_active_tokens", True)),
            active_count_smoothing=float(chap_raw.get("active_count_smoothing", 1.0)),
            outlier_expert_lock_ratio=float(chap_raw.get("outlier_expert_lock_ratio", 0.02)),
        )
        skip_range = list(thal_raw.get("prefill_skip_layer_range", [24, 36]))
        raw_thresh_path = acc_raw.get("acc_ghost_thresholds_path", sc_raw.get("acc_ghost_thresholds_path"))
        subcortical = SubcorticalConfig(
            acc_ghost_enabled=bool(acc_raw.get("acc_ghost_enabled", sc_raw.get("acc_ghost_enabled", False))),
            acc_ghost_thresholds_path=None if raw_thresh_path is None else str(raw_thresh_path),
            tau_fact_default=float(acc_raw.get("tau_fact_default", 0.22)),
            tau_calc_default=float(acc_raw.get("tau_calc_default", 0.18)),
            consecutive_spike_tokens=int(acc_raw.get("consecutive_spike_tokens", 2)),
            kl_ignition_threshold=float(mtp_raw.get("kl_ignition_threshold", 0.85)),
            entropy_spike_threshold=float(mtp_raw.get("entropy_spike_threshold", 3.4)),
            max_observation_tokens=int(thal_raw.get("max_observation_tokens", 512)),
            enable_late_layer_prefill_skip=bool(thal_raw.get("enable_late_layer_prefill_skip", False)),
            prefill_skip_layer_range=(int(skip_range[0]), int(skip_range[1])),
        )
        memory = MemoryConfig(
            ppr_damping=float(hippo_raw.get("ppr_damping", 0.85)),
            top_k_nodes=int(hippo_raw.get("top_k_nodes", 8)),
        )
        cerebellum = CerebellumConfig(
            min_verified_steps_to_compile=int(cer_raw.get("min_verified_steps_to_compile", 4)),
            fuzz_examples=int(cer_raw.get("fuzz_examples", 40)),
            tool_timeout_sec=float(cer_raw.get("tool_timeout_sec", 4.0)),
        )
        brain4 = BrainLayout4Config(
            enable_brain_layout_4=bool(brain4_raw.get("enable_brain_layout_4", False)),
            dg_expansion_factor=int(brain4_raw.get("dg_expansion_factor", 6)),
            dg_sparsity_k=int(brain4_raw.get("dg_sparsity_k", 16)),
            amygdala_escalation_threshold=float(brain4_raw.get("amygdala_escalation_threshold", 0.55)),
            astrocyte_futility_threshold=float(brain4_raw.get("astrocyte_futility_threshold", 0.56)),
            astrocyte_min_persist_steps=int(brain4_raw.get("astrocyte_min_persist_steps", 2)),
        )
        return cls(
            seed=int(raw.get("project", {}).get("seed", 1969)),
            substrate=substrate,
            chap=chap,
            subcortical=subcortical,
            memory=memory,
            cerebellum=cerebellum,
            brain4=brain4,
        )
