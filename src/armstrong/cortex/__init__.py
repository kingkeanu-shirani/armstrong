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
    "CaseDynamicKConfig": (".case_dynamic_k", "CaseDynamicKConfig"),
    "CaseRoutingDecision": (".case_dynamic_k", "CaseRoutingDecision"),
    "CaseTelemetry": (".case_dynamic_k", "CaseTelemetry"),
    "CaseDynamicKRouter": (".case_dynamic_k", "CaseDynamicKRouter"),
    "assert_no_moe_expert_checkpointing": (".recurrent_depth", "assert_no_moe_expert_checkpointing"),
    "configure_safe_gradient_checkpointing": (".recurrent_depth", "configure_safe_gradient_checkpointing"),
    "snapshot_hybrid_cache": (".recurrent_depth", "snapshot_hybrid_cache"),
    "commit_hybrid_cache_inplace": (".recurrent_depth", "commit_hybrid_cache_inplace"),
    "clamp_swiglu_rms_spikes": (".recurrent_depth", "clamp_swiglu_rms_spikes"),
    "RecurrentDepthOutput": (".recurrent_depth", "RecurrentDepthOutput"),
    "resolve_macro_block_range": (".recurrent_depth", "resolve_macro_block_range"),
    "MacroBlockRecurrentDepthEngine": (".recurrent_depth", "MacroBlockRecurrentDepthEngine"),
    "FunctionalLobe": (".connectome_3d", "FunctionalLobe"),
    "PLASTIC_LOBES": (".connectome_3d", "PLASTIC_LOBES"),
    "ExpertCoord3D": (".connectome_3d", "ExpertCoord3D"),
    "Connectome3DTopology": (".connectome_3d", "Connectome3DTopology"),
    "ThalamicGainMode": (".connectome_3d", "ThalamicGainMode"),
    "ThalamicGainConfig": (".connectome_3d", "ThalamicGainConfig"),
    "ThalamicReticularController": (".connectome_3d", "ThalamicReticularController"),
    "measure_cross_lobe_drift": (".connectome_3d", "measure_cross_lobe_drift"),
    "validate_calibration_seed": (".ridge_compensation", "validate_calibration_seed"),
    "RidgeCompensationConfig": (".ridge_compensation", "RidgeCompensationConfig"),
    "LayerRidgeHealReport": (".ridge_compensation", "LayerRidgeHealReport"),
    "ModelRidgeHealReport": (".ridge_compensation", "ModelRidgeHealReport"),
    "solve_ridge_delta_down_proj": (".ridge_compensation", "solve_ridge_delta_down_proj"),
    "ClosedFormRidgeCompensator": (".ridge_compensation", "ClosedFormRidgeCompensator"),
    "MatryoshkaSliceTier": (".matryoshka_slicing", "MatryoshkaSliceTier"),
    "MatryoshkaSliceSpec": (".matryoshka_slicing", "MatryoshkaSliceSpec"),
    "MatryoshkaTelemetry": (".matryoshka_slicing", "MatryoshkaTelemetry"),
    "compute_razor_consensus_salience": (".matryoshka_slicing", "compute_razor_consensus_salience"),
    "build_nested_order": (".matryoshka_slicing", "build_nested_order"),
    "MatryoshkaSliceRuntime": (".matryoshka_slicing", "MatryoshkaSliceRuntime"),
    "ExpertPrecisionEntry": (".compression_resilience", "ExpertPrecisionEntry"),
    "ExpertPrecisionLedger": (".compression_resilience", "ExpertPrecisionLedger"),
    "GdnRecurrentStateGuard": (".compression_resilience", "GdnRecurrentStateGuard"),
    "GdnStateCheckpoint": (".compression_resilience", "GdnStateCheckpoint"),
    "HybridMoeMixedPrecisionCompressor": (".compression_resilience", "HybridMoeMixedPrecisionCompressor"),
    "apply_isobyte_precision_swap": (".compression_resilience", "apply_isobyte_precision_swap"),
    "apply_structural_gen_cut": (".compression_resilience", "apply_structural_gen_cut"),
    "capture_pre_compression_reference": (".compression_resilience", "capture_pre_compression_reference"),
    "estimate_tensor_compressed_bytes": (".compression_resilience", "estimate_tensor_compressed_bytes"),
    "fwht_blockwise": (".compression_resilience", "fwht_blockwise"),
    "heal_compressed_moe_and_mtp": (".compression_resilience", "heal_compressed_moe_and_mtp"),
    "ifwht_blockwise": (".compression_resilience", "ifwht_blockwise"),
    "quantize_tensor_lowbit": (".compression_resilience", "quantize_tensor_lowbit"),
    "DEFAULT_PACK_GROUP_SIZE": (".compression_resilience", "DEFAULT_PACK_GROUP_SIZE"),
    "VALID_PACK_FORMATS": (".compression_resilience", "VALID_PACK_FORMATS"),
    "VALID_PACK_PROFILES": (".compression_resilience", "VALID_PACK_PROFILES"),
    "V070_RSI_EXACT_COMPONENT_BYTES": (".compression_resilience", "V070_RSI_EXACT_COMPONENT_BYTES"),
    "classify_option_a_tensor": (".compression_resilience", "classify_option_a_tensor"),
    "project_22p89b_checkpoint_breakdown": (".compression_resilience", "project_22p89b_checkpoint_breakdown"),
    "project_22p89b_checkpoint_gb": (".compression_resilience", "project_22p89b_checkpoint_gb"),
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
    "PrefrontalWorldModel": (".prefrontal_world_model", "PrefrontalWorldModel"),
    "RolloutScore": (".prefrontal_world_model", "RolloutScore"),
    "TransitionStats": (".prefrontal_world_model", "TransitionStats"),
    "FusedKernelBenchmarkReport": (".fused_bitpack_kernels", "FusedKernelBenchmarkReport"),
    "FusedSubMoeKernelRuntime": (".fused_bitpack_kernels", "FusedSubMoeKernelRuntime"),
    "SharedExpertCatsMaskedFold": (".fused_bitpack_kernels", "SharedExpertCatsMaskedFold"),
    "benchmark_fused_submoe_vs_naive": (".fused_bitpack_kernels", "benchmark_fused_submoe_vs_naive"),
    "build_synthetic_packed_submoe_runtime": (".fused_bitpack_kernels", "build_synthetic_packed_submoe_runtime"),
    "detect_fused_kernel_backend": (".fused_bitpack_kernels", "detect_fused_kernel_backend"),
    "unpack_active_expert_slice_lut": (".fused_bitpack_kernels", "unpack_active_expert_slice_lut"),
    "unpack_tensor_lut": (".fused_bitpack_kernels", "unpack_tensor_lut"),
    "CarrierKVPage": (".state_and_kv_quant", "CarrierKVPage"),
    "GdnLrbBdrStateQuantizer": (".state_and_kv_quant", "GdnLrbBdrStateQuantizer"),
    "LrbBdrPackedState": (".state_and_kv_quant", "LrbBdrPackedState"),
    "NextnMtpDraftKVCache": (".state_and_kv_quant", "NextnMtpDraftKVCache"),
    "PreRopeCarrierKVPager": (".state_and_kv_quant", "PreRopeCarrierKVPager"),
    "WindowedGdnReplayBuffer": (".state_and_kv_quant", "WindowedGdnReplayBuffer"),
    "evaluate_gdn_lrb_bdr_multi_step_drift": (".state_and_kv_quant", "evaluate_gdn_lrb_bdr_multi_step_drift"),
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
