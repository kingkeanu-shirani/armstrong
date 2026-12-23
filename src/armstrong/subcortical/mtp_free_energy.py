from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import torch
import torch.nn.functional as F


class ComputeRegime(str, Enum):
    SYSTEM1_REFLEX = "SYSTEM1_REFLEX"         # Fast speculative MTP streaming
    SYSTEM2_DELIBERATE = "SYSTEM2_DELIBERATE" # Parallel tree rollout + sandbox verification


@dataclass
class FreeEnergyReading:
    kl_divergence: float
    cortical_entropy: float
    variational_surprise: float
    regime: ComputeRegime


class MtpFreeEnergyMonitor:
    """
    Predictive-Coding Free-Energy Monitor leveraging Qwen3.6-35B-A3B's native `NEXTN` MTP head.

    Measures variational surprise as a blend of:
      1. Cortical next-token Shannon entropy, and
      2. Distributional divergence between the MTP draft prediction at step (t-1 -> t+1)
         and the verified main cortical distribution at step t.
    """

    def __init__(self, kl_threshold: float = 0.85, entropy_threshold: float = 3.4) -> None:
        self.kl_threshold = kl_threshold
        self.entropy_threshold = entropy_threshold

    @torch.no_grad()
    def measure(
        self,
        main_logits_t: torch.Tensor,
        prev_mtp_draft_logits_for_t: torch.Tensor | None = None,
    ) -> FreeEnergyReading:
        p_log = F.log_softmax(main_logits_t.reshape(-1, main_logits_t.shape[-1])[-1].float(), dim=-1)
        p = p_log.exp()
        entropy = float(-(p * p_log).sum().item())

        if prev_mtp_draft_logits_for_t is not None:
            q_log = F.log_softmax(
                prev_mtp_draft_logits_for_t.reshape(-1, prev_mtp_draft_logits_for_t.shape[-1])[-1].float(),
                dim=-1,
            )
            # KL(P_main || Q_mtp_draft): how surprised the verified cortex is relative to its prior draft
            kl = float(F.kl_div(q_log, p, reduction="sum").clamp_min(0.0).item())
        else:
            kl = 0.0

        # Normalized surprise metric in [0, 1+] for Titans memory write gating & System 2 ignition
        surprise = 0.6 * (kl / max(self.kl_threshold, 1e-6)) + 0.4 * (entropy / max(self.entropy_threshold, 1e-6))
        ignite_sys2 = (kl >= self.kl_threshold) or (entropy >= self.entropy_threshold)

        return FreeEnergyReading(
            kl_divergence=kl,
            cortical_entropy=entropy,
            variational_surprise=surprise,
            regime=ComputeRegime.SYSTEM2_DELIBERATE if ignite_sys2 else ComputeRegime.SYSTEM1_REFLEX,
        )
