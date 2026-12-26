from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "DistillationTrajectoryRewriter": (".distill_rewriter", "DistillationTrajectoryRewriter"),
    "RewrittenToolCall": (".distill_rewriter", "RewrittenToolCall"),
    "RewrittenTrajectory": (".distill_rewriter", "RewrittenTrajectory"),
    "extract_obs_char_spans": (".distill_rewriter", "extract_obs_char_spans"),
    "GigpoAdvantageResult": (".tree_grpo_loss", "GigpoAdvantageResult"),
    "TreeBranchSample": (".tree_grpo_loss", "TreeBranchSample"),
    "TreeGrpoLoss": (".tree_grpo_loss", "TreeGrpoLoss"),
    "build_token_advantage_tensor": (".tree_grpo_loss", "build_token_advantage_tensor"),
    "build_brain_v1_obs_mask": (".tree_grpo_loss", "build_brain_v1_obs_mask"),
    "compute_gigpo_advantages": (".tree_grpo_loss", "compute_gigpo_advantages"),
    "configure_qwen35_moe_checkpointing": (".tree_grpo_loss", "configure_qwen35_moe_checkpointing"),
    "AzrTaskType": (".azr_self_play", "AzrTaskType"),
    "AzrRole": (".azr_self_play", "AzrRole"),
    "AzrTask": (".azr_self_play", "AzrTask"),
    "AzrRollout": (".azr_self_play", "AzrRollout"),
    "TrrPlusResult": (".azr_self_play", "TrrPlusResult"),
    "AzrStepReport": (".azr_self_play", "AzrStepReport"),
    "audit_azr_program_ast": (".azr_self_play", "audit_azr_program_ast"),
    "format_brain_v1_episode": (".azr_self_play", "format_brain_v1_episode"),
    "encode_brain_v1_with_obs_mask": (".azr_self_play", "encode_brain_v1_with_obs_mask"),
    "AbsoluteZeroSelfPlayEngine": (".azr_self_play", "AbsoluteZeroSelfPlayEngine"),
    "MoeRlvrPolicyConfig": (".moe_rlvr_stabilizer", "MoeRlvrPolicyConfig"),
    "MoeRlvrStabilizer": (".moe_rlvr_stabilizer", "MoeRlvrStabilizer"),
    "R3RoutingReplayLock": (".moe_rlvr_stabilizer", "R3RoutingReplayLock"),
    "is_1d_rmsnorm_param": (".moe_rlvr_stabilizer", "is_1d_rmsnorm_param"),
    "is_router_gate_param": (".moe_rlvr_stabilizer", "is_router_gate_param"),
    "resolve_moe_rlvr_policy": (".moe_rlvr_stabilizer", "resolve_moe_rlvr_policy"),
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
