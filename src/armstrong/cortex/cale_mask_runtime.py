from __future__ import annotations

from typing import Callable, Dict, Optional
import torch
import torch.nn.functional as F

from armstrong.cortex.chap_surgery import BrodmannLaminarMask
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor


class CaleMoEMaskRuntime:
    """
    Cale-inspired non-destructive runtime mask + REAP closed-form router renormalization.
    Lets an RTX 5090 hot-swap retention masks in milliseconds while simultaneously
    feeding pre-mask router probability mass into the ACC Ghost-Receptor Monitor.
    """

    def __init__(
        self,
        laminar_mask: BrodmannLaminarMask,
        acc_monitor: Optional[AccGhostMonitor] = None,
    ) -> None:
        self.laminar_mask = laminar_mask
        self.acc_monitor = acc_monitor
        self._additive_masks: Dict[int, torch.Tensor] = {}
        self._build_masks()

    def _build_masks(self) -> None:
        E = self.laminar_mask.num_experts_per_layer
        for l_idx, spec in self.laminar_mask.layers.items():
            m = torch.full((E,), float("-inf"), dtype=torch.float32)
            m[spec.active_experts] = 0.0
            self._additive_masks[l_idx] = m

    def make_router_interceptor(self) -> Callable[[int, torch.Tensor], torch.Tensor]:
        """
        Returns a forward-hook interceptor for `CorticalSubstrate.attach_router_hooks(...)`:
          1. Sends raw pre-mask router logits to ACC Ghost-Receptor Nociception.
          2. Masks excised experts to -inf and applies closed-form log-mass compensation
             so surviving top-k softmax gates preserve normalized activation scale.
        """
        def _intercept(layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
            if self.acc_monitor is not None:
                self.acc_monitor.observe_layer_logits(layer_idx, router_logits)

            mask = self._additive_masks.get(layer_idx)
            if mask is None:
                return router_logits

            dev_mask = mask.to(device=router_logits.device, dtype=torch.float32)
            f_logits = router_logits.float()

            # Closed-form surviving probability renormalization in logit space:
            # shifting surviving logits by -log(sum_{active} p_j) keeps pre/post probability ratio exact.
            full_log_probs = F.log_softmax(f_logits, dim=-1)
            masked_log_probs = full_log_probs + dev_mask.unsqueeze(0)
            surviving_log_mass = torch.logsumexp(masked_log_probs, dim=-1, keepdim=True)
            renorm_logits = masked_log_probs - surviving_log_mass
            return renorm_logits.to(dtype=router_logits.dtype)

        return _intercept
