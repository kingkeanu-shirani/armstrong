---
trigger: model_decision
description: Load when editing MoE CHAP pruning, router hooks, Ghost Receptors, or safetensors checkpoint packing in src/armstrong/cortex or scripts.
---
# Cortical Surgery & Ghost-Receptor Invariants
- Never delete the original 256-expert router vectors (`[256, 2048]` per layer). Always export intact router matrices to `ghost_receptors.safetensors` so `AccGhostMonitor` preserves `GHOST_FACT` and `GHOST_CALC` nociception.
- Preserve all 40 shared experts, top-5% universal `SUPER` experts, Gated DeltaNet/Attention weights, ViT vision weights, and `NEXTN` MTP heads (`mtp.*`) untouched.
- During non-destructive runtime surgery, `AccGhostMonitor` must observe raw pre-mask router logits *before* `CaleMoEMaskRuntime` applies `-inf` masking and closed-form top-$k$ router renormalization.
- When packing multi-shard `.safetensors`, rebuild `model.safetensors.index.json` so no deleted expert keys remain in `weight_map`, patch `config.json` accurately, and copy tokenizer/processor assets.
- Upstream `transformers` `Qwen3_5MoeExperts` `gradient_checkpointing_enable()` bug (Hugging Face `transformers#47467`): Phase 4/5 LoRA/GRPO training scripts MUST only enable gradient checkpointing on attention and Gated DeltaNet token-mixer sublayers, NEVER on routed `Qwen3_5MoeExperts` blocks (full-model `gradient_checkpointing_enable()` corrupts/breaks backward through 3D fused routed expert dispatch).
