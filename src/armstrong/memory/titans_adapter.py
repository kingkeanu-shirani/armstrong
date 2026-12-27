from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TitansSurpriseMemory(nn.Module):
    """
    Titans-inspired Surprise-Gated Test-Time Fast-Weight Memory Adapter.

    Updates a compact low-rank associative fast-weight matrix M = A @ B^T *at inference time*
    only when variational surprise exceeds `surprise_threshold`, modulated by momentum
    and an adaptive weight-decay forgetting gate so long horizons do not saturate memory.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        rank: int = 16,
        surprise_threshold: float = 0.70,
        base_decay: float = 0.985,
        fast_lr: float = 0.015,
        residual_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.surprise_threshold = surprise_threshold
        self.base_decay = base_decay
        self.fast_lr = fast_lr
        # Default-off gated residual (alpha=0.0) until validated on real-weight perplexity (Issue 7.7)
        self.residual_alpha: float = float(residual_alpha)

        self.key_proj = nn.Linear(hidden_size, rank, bias=False)
        self.val_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.register_buffer("fast_M", torch.zeros(rank, hidden_size))
        self.register_buffer("momentum_S", torch.zeros(rank, hidden_size))
        self.write_events: int = 0

    def read(self, h: torch.Tensor) -> torch.Tensor:
        """Reads associative context delta from fast weights given cortical hidden state `h`."""
        k = F.normalize(self.key_proj(h), dim=-1)  # [..., R]
        return torch.matmul(k, self.fast_M.to(k.dtype))

    def apply_gated_residual(self, h: torch.Tensor) -> torch.Tensor:
        """Computes ``h + residual_alpha * read(h)`` (exact identity when ``residual_alpha == 0.0``)."""
        if self.residual_alpha == 0.0:
            return h
        return h + float(self.residual_alpha) * self.read(h)

    @torch.no_grad()
    def surprise_gated_write(
        self,
        query_state: torch.Tensor,
        verified_target_state: torch.Tensor,
        surprise_score: float,
    ) -> bool:
        """
        Associatively binds `query_state -> verified_target_state` at test time
        proportional to surprise magnitude without running full cortical backprop.
        """
        if surprise_score < self.surprise_threshold:
            return False

        q = F.normalize(self.key_proj(query_state.reshape(-1, self.hidden_size)[-1].float()), dim=-1)  # [R]
        v_target = self.val_proj(verified_target_state.reshape(-1, self.hidden_size)[-1].float())       # [H]
        v_pred = torch.matmul(q, self.fast_M.float())
        assoc_error = v_target - v_pred  # Prediction error in associative space

        gain = min(surprise_score, 3.0) * self.fast_lr
        outer_grad = torch.outer(q, assoc_error)  # [R, H]

        self.momentum_S.mul_(0.85).add_(outer_grad, alpha=gain)
        # Adaptive decay slightly increases when surprise is huge to clear stale conflicting context
        adaptive_alpha = max(0.90, self.base_decay - 0.01 * min(surprise_score, 3.0))
        self.fast_M.mul_(adaptive_alpha).add_(self.momentum_S)
        self.write_events += 1
        return True
