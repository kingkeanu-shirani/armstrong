from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Tuple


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
    lambda_trivia: float = 1.15
    lambda_arith: float = 1.25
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
    tau_fact_default: float = 0.22
    tau_calc_default: float = 0.18
    consecutive_spike_tokens: int = 2
    kl_ignition_threshold: float = 0.85
    entropy_spike_threshold: float = 3.4
    max_observation_tokens: int = 512
    enable_late_layer_prefill_skip: bool = True
    prefill_skip_layer_range: Tuple[int, int] = (24, 36)


@dataclass
class MemoryConfig:
    adapter_rank: int = 16
    surprise_write_threshold: float = 0.70
    base_forgetting_decay: float = 0.985
    fast_lr: float = 0.015
    ppr_damping: float = 0.85
    top_k_nodes: int = 8


@dataclass
class CerebellumConfig:
    min_verified_steps_to_compile: int = 4
    fuzz_examples: int = 40
    tool_timeout_sec: float = 4.0


@dataclass
class OmegaConfig:
    """Opt-in Phase-2 Omega frontier extensions (all default False for v0.4.5 backward compatibility)."""

    enable_omega: bool = False
    enable_cognitive_grammar: bool = False
    enable_case_dynamic_k: bool = False
    case_k_min: int = 4
    case_k_max: int = 8
    case_eta: float = 0.90
    enable_recurrent_depth: bool = False
    recurrent_layer_range: Tuple[int, int] = (24, 36)
    recurrent_max_steps: int = 3
    recurrent_halt_kl: float = 0.05
    enable_ephemeral_ttt: bool = False
    enable_null_space_plasticity: bool = False
    enable_conformal_epistemic: bool = False
    enable_varentropy_deepconf: bool = False


@dataclass
class ConnectomeConfig:
    """Opt-in v0.7.0 3D Connectome, TRN gain, Matryoshka slicing, and closed-form ridge compensation."""

    enable_connectome_3d: bool = False
    default_thalamic_mode: str = "BALANCED"  # BALANCED | MATRIX_PROPOSER | CORE_AUDITOR
    trn_beta_core: float = 0.90
    trn_beta_matrix: float = 0.10
    tau_core: float = 0.78
    tau_matrix: float = 1.25
    enable_matryoshka_slicing: bool = False
    default_slice_tier: str = "SLICE_FULL_22P9B"
    enable_ridge_compensation: bool = False
    ridge_lambda: float = 1e-2


@dataclass
class EndogenousRsiConfig:
    """Opt-in v0.7.0 endogenous RSI loop and statistical promotion gate settings."""

    enable_endogenous_rsi: bool = False
    airgap_enforced: bool = True
    accept_alpha_mid_p: float = 0.05
    max_nullspace_kl: float = 1e-5
    max_mtp_kl_spike: float = 0.05
    generations_per_epoch: int = 5


@dataclass
class BrainLayout4Config:
    """Opt-in v1.0.2 Brain Layout 4.0 subcortical closure (Dentate Gyrus, Amygdala, Astrocyte)."""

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
    omega: OmegaConfig = field(default_factory=OmegaConfig)
    connectome: ConnectomeConfig = field(default_factory=ConnectomeConfig)
    endogenous_rsi: EndogenousRsiConfig = field(default_factory=EndogenousRsiConfig)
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
        titans_raw = mem_raw.get("titans", {})
        hippo_raw = mem_raw.get("hipporag", {})
        cer_raw = raw.get("cerebellum", {})
        omega_raw = raw.get("omega", {}) or {}
        conn_raw = raw.get("connectome", {}) or {}
        ersi_raw = raw.get("endogenous_rsi", {}) or {}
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
        chap = ChapSurgeryConfig(
            lambda_trivia=float(chap_raw.get("lambda_trivia", 1.15)),
            lambda_arith=float(chap_raw.get("lambda_arith", 1.25)),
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
        subcortical = SubcorticalConfig(
            tau_fact_default=float(acc_raw.get("tau_fact_default", 0.22)),
            tau_calc_default=float(acc_raw.get("tau_calc_default", 0.18)),
            consecutive_spike_tokens=int(acc_raw.get("consecutive_spike_tokens", 2)),
            kl_ignition_threshold=float(mtp_raw.get("kl_ignition_threshold", 0.85)),
            entropy_spike_threshold=float(mtp_raw.get("entropy_spike_threshold", 3.4)),
            max_observation_tokens=int(thal_raw.get("max_observation_tokens", 512)),
            enable_late_layer_prefill_skip=bool(thal_raw.get("enable_late_layer_prefill_skip", True)),
            prefill_skip_layer_range=(int(skip_range[0]), int(skip_range[1])),
        )
        memory = MemoryConfig(
            adapter_rank=int(titans_raw.get("adapter_rank", 16)),
            surprise_write_threshold=float(titans_raw.get("surprise_write_threshold", 0.70)),
            base_forgetting_decay=float(titans_raw.get("base_forgetting_decay", 0.985)),
            fast_lr=float(titans_raw.get("fast_lr", 0.015)),
            ppr_damping=float(hippo_raw.get("ppr_damping", 0.85)),
            top_k_nodes=int(hippo_raw.get("top_k_nodes", 8)),
        )
        cerebellum = CerebellumConfig(
            min_verified_steps_to_compile=int(cer_raw.get("min_verified_steps_to_compile", 4)),
            fuzz_examples=int(cer_raw.get("fuzz_examples", 40)),
            tool_timeout_sec=float(cer_raw.get("tool_timeout_sec", 4.0)),
        )
        rec_range = list(omega_raw.get("recurrent_layer_range", [24, 36]))
        omega = OmegaConfig(
            enable_omega=bool(omega_raw.get("enable_omega", False)),
            enable_cognitive_grammar=bool(omega_raw.get("enable_cognitive_grammar", False)),
            enable_case_dynamic_k=bool(omega_raw.get("enable_case_dynamic_k", False)),
            case_k_min=int(omega_raw.get("case_k_min", 4)),
            case_k_max=int(omega_raw.get("case_k_max", 8)),
            case_eta=float(omega_raw.get("case_eta", 0.90)),
            enable_recurrent_depth=bool(omega_raw.get("enable_recurrent_depth", False)),
            recurrent_layer_range=(int(rec_range[0]), int(rec_range[1])),
            recurrent_max_steps=int(omega_raw.get("recurrent_max_steps", 3)),
            recurrent_halt_kl=float(omega_raw.get("recurrent_halt_kl", 0.05)),
            enable_ephemeral_ttt=bool(omega_raw.get("enable_ephemeral_ttt", False)),
            enable_null_space_plasticity=bool(omega_raw.get("enable_null_space_plasticity", False)),
            enable_conformal_epistemic=bool(omega_raw.get("enable_conformal_epistemic", False)),
            enable_varentropy_deepconf=bool(omega_raw.get("enable_varentropy_deepconf", False)),
        )
        connectome = ConnectomeConfig(
            enable_connectome_3d=bool(conn_raw.get("enable_connectome_3d", False)),
            default_thalamic_mode=str(conn_raw.get("default_thalamic_mode", "BALANCED")),
            trn_beta_core=float(conn_raw.get("trn_beta_core", 0.90)),
            trn_beta_matrix=float(conn_raw.get("trn_beta_matrix", 0.10)),
            tau_core=float(conn_raw.get("tau_core", 0.78)),
            tau_matrix=float(conn_raw.get("tau_matrix", 1.25)),
            enable_matryoshka_slicing=bool(conn_raw.get("enable_matryoshka_slicing", False)),
            default_slice_tier=str(conn_raw.get("default_slice_tier", "SLICE_FULL_22P9B")),
            enable_ridge_compensation=bool(conn_raw.get("enable_ridge_compensation", False)),
            ridge_lambda=float(conn_raw.get("ridge_lambda", 1e-2)),
        )
        endogenous_rsi = EndogenousRsiConfig(
            enable_endogenous_rsi=bool(ersi_raw.get("enable_endogenous_rsi", False)),
            airgap_enforced=bool(ersi_raw.get("airgap_enforced", True)),
            accept_alpha_mid_p=float(ersi_raw.get("accept_alpha_mid_p", 0.05)),
            max_nullspace_kl=float(ersi_raw.get("max_nullspace_kl", 1e-5)),
            max_mtp_kl_spike=float(ersi_raw.get("max_mtp_kl_spike", 0.05)),
            generations_per_epoch=int(ersi_raw.get("generations_per_epoch", 5)),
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
            omega=omega,
            connectome=connectome,
            endogenous_rsi=endogenous_rsi,
            brain4=brain4,
        )
