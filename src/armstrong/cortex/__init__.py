from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CorticalSubstrate": (".substrate", "CorticalSubstrate"),
    "SyntheticQwen36MoE": (".substrate", "SyntheticQwen36MoE"),
    "ChapSaliencyProfiler": (".chap_surgery", "ChapSaliencyProfiler"),
    "BrodmannLaminarMask": (".chap_surgery", "BrodmannLaminarMask"),
    "LayerMaskSpec": (".chap_surgery", "LayerMaskSpec"),
    "GhostType": (".chap_surgery", "GhostType"),
    "SvdExpertCompressionSpec": (".chap_surgery", "SvdExpertCompressionSpec"),
    "BoundaryDistillationResult": (".chap_surgery", "BoundaryDistillationResult"),
    "BoundaryDistillationTrainer": (".chap_surgery", "BoundaryDistillationTrainer"),
    "GenerationSurgeryReport": (".chap_surgery", "GenerationSurgeryReport"),
    "IterativeChapSvdSurgeon": (".chap_surgery", "IterativeChapSvdSurgeon"),
    "CaleMoEMaskRuntime": (".cale_mask_runtime", "CaleMoEMaskRuntime"),
    "CheckpointSurgicalPacker": (".packer", "CheckpointSurgicalPacker"),
    "validate_calibration_seed": (".ridge_compensation", "validate_calibration_seed"),
    "RidgeCompensationConfig": (".ridge_compensation", "RidgeCompensationConfig"),
    "LayerRidgeHealReport": (".ridge_compensation", "LayerRidgeHealReport"),
    "ModelRidgeHealReport": (".ridge_compensation", "ModelRidgeHealReport"),
    "solve_ridge_delta_down_proj": (".ridge_compensation", "solve_ridge_delta_down_proj"),
    "ClosedFormRidgeCompensator": (".ridge_compensation", "ClosedFormRidgeCompensator"),
    "ExpertPrecisionEntry": (".compression_resilience", "ExpertPrecisionEntry"),
    "ExpertPrecisionLedger": (".compression_resilience", "ExpertPrecisionLedger"),
    "GdnRecurrentStateGuard": (".compression_resilience", "GdnRecurrentStateGuard"),
    "GdnStateCheckpoint": (".compression_resilience", "GdnStateCheckpoint"),
    "HybridMoeMixedPrecisionCompressor": (".compression_resilience", "HybridMoeMixedPrecisionCompressor"),
    "capture_pre_compression_reference": (".compression_resilience", "capture_pre_compression_reference"),
    "estimate_tensor_compressed_bytes": (".compression_resilience", "estimate_tensor_compressed_bytes"),
    "fwht_blockwise": (".compression_resilience", "fwht_blockwise"),
    "heal_compressed_moe_and_mtp": (".compression_resilience", "heal_compressed_moe_and_mtp"),
    "ifwht_blockwise": (".compression_resilience", "ifwht_blockwise"),
    "quantize_tensor_lowbit": (".compression_resilience", "quantize_tensor_lowbit"),
    "DEFAULT_PACK_GROUP_SIZE": (".compression_resilience", "DEFAULT_PACK_GROUP_SIZE"),
    "VALID_PACK_FORMATS": (".compression_resilience", "VALID_PACK_FORMATS"),
    "VALID_PACK_PROFILES": (".compression_resilience", "VALID_PACK_PROFILES"),
    "classify_option_a_tensor": (".compression_resilience", "classify_option_a_tensor"),
    "BitPackedLinear": (".compression_resilience", "BitPackedLinear"),
    "BitPackedEmbedding": (".compression_resilience", "BitPackedEmbedding"),
    "BitPackedExperts3D": (".compression_resilience", "BitPackedExperts3D"),
    "BitPackedSafetensorsCodec": (".compression_resilience", "BitPackedSafetensorsCodec"),
    "pack_ternary_5per_byte": (".compression_resilience", "pack_ternary_5per_byte"),
    "unpack_ternary_5per_byte": (".compression_resilience", "unpack_ternary_5per_byte"),
    "pack_2bit_4per_byte": (".compression_resilience", "pack_2bit_4per_byte"),
    "unpack_2bit_4per_byte": (".compression_resilience", "unpack_2bit_4per_byte"),
    "pack_4bit_2per_byte": (".compression_resilience", "pack_4bit_2per_byte"),
    "unpack_4bit_2per_byte": (".compression_resilience", "unpack_4bit_2per_byte"),
    "pack_8bit_1per_byte": (".compression_resilience", "pack_8bit_1per_byte"),
    "unpack_8bit_1per_byte": (".compression_resilience", "unpack_8bit_1per_byte"),
    "PreRouterDepthEmbedding": (".sub8b_merger", "PreRouterDepthEmbedding"),
    "Sub8BBudgetConfig": (".sub8b_merger", "Sub8BBudgetConfig"),
    "Sub8BStructuralMerger": (".sub8b_merger", "Sub8BStructuralMerger"),
    "SubMoeFactorizedExperts3D": (".sub8b_merger", "SubMoeFactorizedExperts3D"),
    "align_cluster_swiglu_ream": (".sub8b_merger", "align_cluster_swiglu_ream"),
    "apply_swiglu_neuron_permutation": (".sub8b_merger", "apply_swiglu_neuron_permutation"),
    "build_40l_physical_shard_manifest": (".sub8b_merger", "build_40l_physical_shard_manifest"),
    "compute_ream_neuron_permutation": (".sub8b_merger", "compute_ream_neuron_permutation"),
    "compute_sub8b_parameter_budget": (".sub8b_merger", "compute_sub8b_parameter_budget"),
    "resolve_meta_expert_loop2_pools": (".sub8b_merger", "resolve_meta_expert_loop2_pools"),
    "slice_non_centroid_gate_rows": (".sub8b_merger", "slice_non_centroid_gate_rows"),
    "DEFAULT_CACHE_DIRS": (".local_anchor_loader", "DEFAULT_CACHE_DIRS"),
    "LocalAnchorProbe": (".local_anchor_loader", "LocalAnchorProbe"),
    "probe_local_pretrained_anchors": (".local_anchor_loader", "probe_local_pretrained_anchors"),
    "verify_corpus_disjoint_from_eval_prompts": (".local_anchor_loader", "verify_corpus_disjoint_from_eval_prompts"),
    "collect_layer_calibration_activations": (".eora_compensation", "collect_layer_calibration_activations"),
    "compute_eora_eigenspace": (".eora_compensation", "compute_eora_eigenspace"),
    "compute_eora_lowrank_factors": (".eora_compensation", "compute_eora_lowrank_factors"),
    "compute_eora_output_error": (".eora_compensation", "compute_eora_output_error"),
    "count_nonzero_grad_trainable_params": (".eora_compensation", "count_nonzero_grad_trainable_params"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
