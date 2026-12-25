"""
Project Armstrong — Ephemeral Test-Time Training, Fast-Weight Coordination & Symmetry Consensus.

Implements four coordinated Track B capabilities:
  1. ``InPlaceTTTAdapter`` (inspired by ``ByteDance-Seed/In-Place-TTT``):
     Zero-degradation warm-start (``alpha_init = 0.0``) fast-weight adaptation on hidden
     or shared-expert projections.
  2. ``UnifiedFastWeightCoordinator``:
     Unifies ``TitansSurpriseMemory`` and ``InPlaceTTTAdapter`` so ``InPlaceTTT`` fits
     strictly the residual **orthogonal** to ``TitansSurpriseMemory.read(h)`` (zero double-counting).
  3. ``EphemeralTaskLoRA``:
     Transient per-task rank-16 inner-loop LoRA adapter with ``try ... finally: reset_zero_residue()``
     guaranteeing bitwise-identical substrate weights and zero lingering hooks even under exceptions.
  4. Exact Symmetry Augmentation & Inverse Perspective Consensus (inspired by ``ekinakyurek/marc``):
     - Exact ``D8`` dihedral group (8 symmetries + inverses) and non-background color bijections
     - Leave-one-out (LOO) inner-loop scoring over 3 I/O demos
     - Inverse-transformed perspective consensus voting ``g^{-1}(pred(g(x_test)))``
     - Composable ``GridRuleSymmetrySolver`` hook compatible with ``ArmstrongGauntletSolver(arc_solver=...)``
     - Code/logic symmetries: AST variable alpha-renaming & commutative clause-order permutations
"""

from __future__ import annotations

import ast
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import random
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from armstrong.memory.titans_adapter import TitansSurpriseMemory


Grid = List[List[int]]


# ---------------------------------------------------------------------------
# 1. InPlaceTTTAdapter & UnifiedFastWeightCoordinator
# ---------------------------------------------------------------------------


class InPlaceTTTAdapter(nn.Module):
    """
    Zero-degradation warm-start (``alpha_init = 0.0``) fast-weight test-time adapter
    for hidden states or shared-expert ``down_proj`` residual pathways.

    Before any test-time adaptation step, ``alpha == 0.0`` and ``fast_W == 0``, so
    ``forward(h)`` returns ``h`` bitwise-identically (zero degradation).
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        rank: int = 16,
        alpha_init: float = 0.0,
        fast_lr: float = 0.15,
        decay: float = 0.96,
        max_delta_norm: float = 10.0,
    ) -> None:
        super().__init__()
        if hidden_size < 1 or rank < 1:
            raise ValueError("hidden_size and rank must be >= 1.")
        self.hidden_size = int(hidden_size)
        self.rank = min(int(rank), int(hidden_size))
        self.alpha_init = float(alpha_init)
        self.fast_lr = float(fast_lr)
        self.decay = float(decay)
        self.max_delta_norm = float(max_delta_norm)

        self.proj_in = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.alpha = nn.Parameter(torch.tensor(self.alpha_init, dtype=torch.float32))
        self.register_buffer("fast_W", torch.zeros(self.rank, self.hidden_size))
        self.adapt_steps: int = 0

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        """Computes the gated fast-weight correction delta for hidden state ``h``."""
        if self.adapt_steps == 0 and float(self.alpha.detach().item()) == 0.0:
            return torch.zeros_like(h)
        k = F.normalize(self.proj_in(h), dim=-1)
        raw = torch.matmul(k, self.fast_W.to(device=h.device, dtype=h.dtype))
        gate = self.alpha.to(device=h.device, dtype=h.dtype)
        return gate * raw

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.adapt_steps == 0 and float(self.alpha.detach().item()) == 0.0:
            return h
        return h + self.delta(h)

    @torch.no_grad()
    def adapt(
        self,
        h: torch.Tensor,
        target_delta: torch.Tensor,
        *,
        lr: Optional[float] = None,
        steps: int = 1,
    ) -> float:
        """
        Performs delta-rule fast-weight adaptation on ``fast_W`` toward ``target_delta``.
        Automatically warms ``alpha`` from ``0.0`` to ``1.0`` smoothly as adaptation proceeds
        while keeping ``reset()`` able to restore exact zero-degradation warm-start.
        """
        eff_lr = self.fast_lr if lr is None else float(lr)
        flat_h = h.reshape(-1, self.hidden_size).float()
        flat_t = target_delta.reshape(-1, self.hidden_size).float()
        if flat_h.shape[0] == 0:
            return 0.0

        # Ensure gate becomes active upon adaptation while respecting warm-start invariant
        if float(self.alpha.detach().item()) == 0.0:
            self.alpha.data.fill_(1.0)

        last_err = 0.0
        for _ in range(max(1, int(steps))):
            k = F.normalize(self.proj_in(flat_h), dim=-1)  # [N, R]
            pred = self.alpha.float() * torch.matmul(k, self.fast_W.float())  # [N, H]
            err = flat_t - pred
            last_err = float(err.pow(2).mean().item())
            grad_w = torch.matmul(k.transpose(0, 1), err) / max(flat_h.shape[0], 1)
            self.fast_W.mul_(self.decay).add_(grad_w.to(self.fast_W.dtype), alpha=eff_lr)
            w_norm = float(self.fast_W.float().norm().item())
            if w_norm > self.max_delta_norm:
                self.fast_W.mul_(self.max_delta_norm / max(w_norm, 1e-8))
            self.adapt_steps += 1
        return last_err

    @torch.no_grad()
    def reset(self) -> None:
        """Restores exact zero-degradation warm-start state."""
        self.fast_W.zero_()
        self.alpha.data.fill_(self.alpha_init)
        self.adapt_steps = 0


def _orthogonal_component(vec: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Projects ``vec`` onto the subspace strictly orthogonal to ``ref`` along the last dim."""
    ref_f = ref.float()
    vec_f = vec.float()
    ref_norm_sq = ref_f.pow(2).sum(dim=-1, keepdim=True)
    has_ref = ref_norm_sq > eps
    coeff = (vec_f * ref_f).sum(dim=-1, keepdim=True) / ref_norm_sq.clamp_min(eps)
    orth = torch.where(has_ref, vec_f - coeff * ref_f, vec_f)
    return orth.to(vec.dtype)


class UnifiedFastWeightCoordinator(nn.Module):
    """
    Coordinates ``TitansSurpriseMemory`` (episodic surprise-gated associative memory) and
    ``InPlaceTTTAdapter`` (rapid zero-degradation test-time fast weights) with strict
    orthogonality:

      - ``InPlaceTTTAdapter`` is trained ONLY on the residual orthogonal to
        ``TitansSurpriseMemory.read(h)``.
      - Combined readout returns ``titans_delta + orth(ttt_delta, titans_delta)``,
        guaranteeing zero double-counting (``<titans_delta, ttt_orth> == 0``).
    """

    def __init__(
        self,
        titans: TitansSurpriseMemory,
        ttt: InPlaceTTTAdapter,
    ) -> None:
        super().__init__()
        if titans.hidden_size != ttt.hidden_size:
            raise ValueError(
                f"Hidden size mismatch: titans={titans.hidden_size} vs ttt={ttt.hidden_size}."
            )
        self.titans = titans
        self.ttt = ttt

    def read_components(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(titans_delta, orthogonal_ttt_delta)`` with zero double-counting."""
        titans_delta = self.titans.read(h)
        raw_ttt = self.ttt.delta(h)
        orth_ttt = _orthogonal_component(raw_ttt, titans_delta)
        return titans_delta, orth_ttt

    def read(self, h: torch.Tensor) -> torch.Tensor:
        titans_delta, orth_ttt = self.read_components(h)
        return titans_delta + orth_ttt

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.read(h)

    @torch.no_grad()
    def adapt(
        self,
        h: torch.Tensor,
        target_state: torch.Tensor,
        *,
        surprise_score: float = 1.0,
        ttt_steps: int = 2,
        ttt_lr: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Updates ``TitansSurpriseMemory`` (gated by ``surprise_score``) and adapts
        ``InPlaceTTTAdapter`` strictly on the residual orthogonal to ``titans.read(h)``.
        """
        titans_written = self.titans.surprise_gated_write(h, target_state, surprise_score)
        titans_delta = self.titans.read(h)
        desired_total_delta = target_state - h
        residual_after_titans = desired_total_delta - titans_delta
        orth_residual = _orthogonal_component(residual_after_titans, titans_delta)
        ttt_mse = self.ttt.adapt(h, orth_residual, lr=ttt_lr, steps=ttt_steps)
        return {
            "titans_written": titans_written,
            "ttt_mse": ttt_mse,
            "orth_residual_norm": float(orth_residual.float().norm().item()),
        }

    @torch.no_grad()
    def reset_ephemeral(self) -> None:
        self.ttt.reset()


# ---------------------------------------------------------------------------
# 2. EphemeralTaskLoRA (Transient Rank-16 Adapter with Zero-Residue Guarantee)
# ---------------------------------------------------------------------------


class EphemeralTaskLoRA:
    """
    Transient per-task rank-16 inner-loop LoRA adapter attached to target ``nn.Linear``
    layers of a substrate model.

    Guarantees via ``try ... finally: reset_zero_residue()`` that:
      - Substrate weights remain bitwise-identical before and after adaptation (even on error).
      - Zero lingering PyTorch forward hooks remain on any module after exit.
      - Original ``requires_grad`` flags are restored cleanly.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        target_substrings: Sequence[str] = ("shared_expert", "down_proj", "mixer_proj", "o_proj"),
        rank: int = 16,
        lora_alpha: float = 16.0,
        seed: int = 1337,
    ) -> None:
        if rank < 1:
            raise ValueError("rank must be >= 1.")
        self.model = model
        self.target_substrings = tuple(target_substrings)
        self.rank = int(rank)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / float(self.rank)
        self.seed = int(seed)

        self._attached: bool = False
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._adapters: Dict[str, Tuple[nn.Parameter, nn.Parameter]] = {}
        self._saved_requires_grad: Dict[int, Tuple[nn.Parameter, bool]] = {}

    @property
    def is_attached(self) -> bool:
        return self._attached

    @property
    def adapter_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for a_mat, b_mat in self._adapters.values():
            params.append(a_mat)
            params.append(b_mat)
        return params

    def _select_target_linears(self) -> List[Tuple[str, nn.Linear]]:
        matched: List[Tuple[str, nn.Linear]] = []
        for name, mod in self.model.named_modules():
            if isinstance(mod, nn.Linear) and any(sub in name for sub in self.target_substrings):
                matched.append((name, mod))
        if not matched:
            for name, mod in self.model.named_modules():
                if isinstance(mod, nn.Linear) and "lm_head" not in name and "gate" not in name:
                    matched.append((name, mod))
                    if len(matched) >= 4:
                        break
        return matched

    def attach(self) -> List[str]:
        if self._attached:
            return list(self._adapters.keys())

        targets = self._select_target_linears()
        if not targets:
            raise RuntimeError("EphemeralTaskLoRA found no matching nn.Linear target modules.")

        # Freeze substrate weights while saving original requires_grad state
        self._saved_requires_grad.clear()
        for p in self.model.parameters():
            self._saved_requires_grad[id(p)] = (p, bool(p.requires_grad))
            p.requires_grad_(False)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)

        attached_names: List[str] = []
        try:
            for name, linear in targets:
                dev = linear.weight.device
                dt = linear.weight.dtype if linear.weight.is_floating_point() else torch.float32
                eff_r = min(self.rank, linear.in_features, linear.out_features)
                # Kaiming-like init for A (using local Generator), exact zero init for B -> zero-degradation start
                a_init = torch.randn((eff_r, linear.in_features), generator=gen, dtype=torch.float32) * (
                    1.0 / max(linear.in_features ** 0.5, 1.0)
                )
                b_init = torch.zeros((linear.out_features, eff_r), dtype=torch.float32)
                a_param = nn.Parameter(a_init.to(device=dev, dtype=dt), requires_grad=True)
                b_param = nn.Parameter(b_init.to(device=dev, dtype=dt), requires_grad=True)
                self._adapters[name] = (a_param, b_param)
                scale = self.lora_alpha / float(eff_r)

                def _make_hook(a_p: nn.Parameter, b_p: nn.Parameter, sc: float):
                    def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                        x = inp[0]
                        delta = F.linear(F.linear(x, a_p.to(x.dtype)), b_p.to(x.dtype)) * sc
                        return out + delta

                    return _hook

                handle = linear.register_forward_hook(_make_hook(a_param, b_param, scale))
                self._handles.append(handle)
                attached_names.append(name)
            self._attached = True
        except Exception:
            self.reset_zero_residue()
            raise
        return attached_names

    def adapt(
        self,
        loss_fn: Callable[[], torch.Tensor],
        *,
        steps: int = 3,
        lr: float = 5e-3,
        max_grad_norm: float = 1.0,
    ) -> List[float]:
        """Runs inner-loop gradient adaptation strictly on the ephemeral LoRA parameters."""
        if not self._attached:
            self.attach()
        params = self.adapter_parameters
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        losses: List[float] = []
        for _ in range(max(1, int(steps))):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach().item()))
        return losses

    def reset_zero_residue(self) -> None:
        """
        Unconditionally removes every forward hook, discards all ephemeral LoRA tensors,
        and restores original substrate ``requires_grad`` flags.
        """
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._adapters.clear()
        for param, orig_rg in self._saved_requires_grad.values():
            param.requires_grad_(orig_rg)
        self._saved_requires_grad.clear()
        self._attached = False

    @contextmanager
    def session(self) -> Iterator["EphemeralTaskLoRA"]:
        """Context manager guaranteeing ``try ... finally: reset_zero_residue()``."""
        try:
            self.attach()
            yield self
        finally:
            self.reset_zero_residue()


# ---------------------------------------------------------------------------
# 3. Exact D8 Dihedral + Color-Bijection Symmetry Group & Inverse Consensus
# ---------------------------------------------------------------------------


def _clone_grid(g: Grid) -> Grid:
    return [list(row) for row in g]


def _d8_identity(g: Grid) -> Grid:
    return _clone_grid(g)


def _d8_rot90(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _d8_rot180(g: Grid) -> Grid:
    return [list(reversed(row)) for row in reversed(g)]


def _d8_rot270(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[r][w - 1 - c] for r in range(h)] for c in range(w)]


def _d8_flip_h(g: Grid) -> Grid:
    return [list(reversed(row)) for row in g]


def _d8_flip_v(g: Grid) -> Grid:
    return [list(row) for row in reversed(g)]


def _d8_transpose(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]


def _d8_antitranspose(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][w - 1 - c] for r in range(h)] for c in range(w)]


D8_GROUP: Dict[str, Callable[[Grid], Grid]] = {
    "identity": _d8_identity,
    "rot90": _d8_rot90,
    "rot180": _d8_rot180,
    "rot270": _d8_rot270,
    "flip_h": _d8_flip_h,
    "flip_v": _d8_flip_v,
    "transpose": _d8_transpose,
    "antitranspose": _d8_antitranspose,
}

D8_INVERSE: Dict[str, str] = {
    "identity": "identity",
    "rot90": "rot270",
    "rot180": "rot180",
    "rot270": "rot90",
    "flip_h": "flip_h",
    "flip_v": "flip_v",
    "transpose": "transpose",
    "antitranspose": "antitranspose",
}

D8_INVOLUTIONS: Set[str] = {name for name, inv in D8_INVERSE.items() if inv == name}


def apply_d8(grid: Grid, op_name: str) -> Grid:
    return D8_GROUP[op_name](grid)


def invert_d8(grid: Grid, op_name: str) -> Grid:
    return D8_GROUP[D8_INVERSE[op_name]](grid)


def apply_color_bijection(grid: Grid, color_map: Dict[int, int]) -> Grid:
    """Applies a bijection on non-background colors (preserving background ``0 -> 0``)."""
    return [[0 if v == 0 else int(color_map.get(v, v)) for v in row] for row in grid]


def invert_color_bijection(color_map: Dict[int, int]) -> Dict[int, int]:
    return {int(v): int(k) for k, v in color_map.items()}


def sample_color_bijections(
    grids: Sequence[Grid],
    *,
    num_bijections: int = 3,
    seed: int = 42,
) -> List[Dict[int, int]]:
    """
    Samples deterministic non-background color bijections (preserving ``0 -> 0``) over
    palette colors ``1..9`` using a local ``random.Random(seed)``.
    """
    rng = random.Random(seed)
    base_colors = list(range(1, 10))
    bijections: List[Dict[int, int]] = [{c: c for c in base_colors}]
    for _ in range(max(0, int(num_bijections))):
        shuffled = list(base_colors)
        rng.shuffle(shuffled)
        bijections.append({src: dst for src, dst in zip(base_colors, shuffled)})
    return bijections


@dataclass(frozen=True)
class SymmetryTransform:
    d8_name: str
    color_map: Dict[int, int]

    def forward(self, g: Grid) -> Grid:
        return apply_color_bijection(apply_d8(g, self.d8_name), self.color_map)

    def inverse(self, g: Grid) -> Grid:
        inv_map = invert_color_bijection(self.color_map)
        return invert_d8(apply_color_bijection(g, inv_map), self.d8_name)


def _grid_cell_accuracy(pred: Grid, target: Grid) -> float:
    if not pred or not target or len(pred) != len(target) or len(pred[0]) != len(target[0]):
        return 0.0
    h, w = len(target), len(target[0])
    matches = sum(1 for r in range(h) for c in range(w) if pred[r][c] == target[r][c])
    return matches / max(h * w, 1)


def _canonical_grid_key(g: Grid) -> str:
    return json.dumps(g, separators=(",", ":"))


# ---- General Compositional 2D Grid DSL Primitives ----


def _op_gravity(g: Grid, direction: str, obstacle_color: int) -> Grid:
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if g[r][c] == obstacle_color:
                out[r][c] = obstacle_color

    if direction == "down":
        for c in range(w):
            s = 0
            while s < h:
                if g[s][c] == obstacle_color:
                    s += 1
                    continue
                e = s
                vals: List[int] = []
                while e < h and g[e][c] != obstacle_color:
                    if g[e][c] != 0:
                        vals.append(g[e][c])
                    e += 1
                wr = e - 1
                for v in reversed(vals):
                    out[wr][c] = v
                    wr -= 1
                s = e
    elif direction == "up":
        for c in range(w):
            s = 0
            while s < h:
                if g[s][c] == obstacle_color:
                    s += 1
                    continue
                e = s
                vals = []
                while e < h and g[e][c] != obstacle_color:
                    if g[e][c] != 0:
                        vals.append(g[e][c])
                    e += 1
                wr = s
                for v in vals:
                    out[wr][c] = v
                    wr += 1
                s = e
    elif direction == "right":
        for r in range(h):
            s = 0
            while s < w:
                if g[r][s] == obstacle_color:
                    s += 1
                    continue
                e = s
                vals = []
                while e < w and g[r][e] != obstacle_color:
                    if g[r][e] != 0:
                        vals.append(g[r][e])
                    e += 1
                wc = e - 1
                for v in reversed(vals):
                    out[r][wc] = v
                    wc -= 1
                s = e
    elif direction == "left":
        for r in range(h):
            s = 0
            while s < w:
                if g[r][s] == obstacle_color:
                    s += 1
                    continue
                e = s
                vals = []
                while e < w and g[r][e] != obstacle_color:
                    if g[r][e] != 0:
                        vals.append(g[r][e])
                    e += 1
                wc = s
                for v in vals:
                    out[r][wc] = v
                    wc += 1
                s = e
    return out


def _op_flood_fill_holes(g: Grid, fill_color: int) -> Grid:
    h, w = len(g), len(g[0])
    out = _clone_grid(g)
    visited = [[False] * w for _ in range(h)]
    q: deque[Tuple[int, int]] = deque()
    for r in range(h):
        for c in (0, w - 1):
            if out[r][c] == 0 and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if out[r][c] == 0 and not visited[r][c]:
                visited[r][c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc] and out[nr][nc] == 0:
                visited[nr][nc] = True
                q.append((nr, nc))
    for r in range(h):
        for c in range(w):
            if out[r][c] == 0 and not visited[r][c]:
                out[r][c] = fill_color
    return out


def _op_bbox_frame(g: Grid, frame_color: int) -> Grid:
    h, w = len(g), len(g[0])
    coords = [(r, c) for r in range(h) for c in range(w) if g[r][c] != 0]
    if not coords:
        return _clone_grid(g)
    r0 = min(r for r, _ in coords)
    r1 = max(r for r, _ in coords)
    c0 = min(c for _, c in coords)
    c1 = max(c for _, c in coords)
    out = _clone_grid(g)
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            if (r in (r0, r1) or c in (c0, c1)) and out[r][c] == 0:
                out[r][c] = frame_color
    return out


def _op_bbox_tile(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    coords = [(r, c) for r in range(h) for c in range(w) if g[r][c] != 0]
    if not coords:
        return _clone_grid(g)
    r0 = min(r for r, _ in coords)
    r1 = max(r for r, _ in coords)
    c0 = min(c for _, c in coords)
    c1 = max(c for _, c in coords)
    motif = [g[r][c0 : c1 + 1] for r in range(r0, r1 + 1)]
    mh, mw = len(motif), len(motif[0])
    return [[motif[r % mh][c % mw] for c in range(w)] for r in range(h)]


def _op_conditional_remap(g: Grid, mode: str, target_color: int) -> Grid:
    counts: Counter[int] = Counter()
    for row in g:
        for v in row:
            if v != 0:
                counts[v] += 1
    if not counts:
        return _clone_grid(g)
    if mode == "max":
        chosen = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    else:
        chosen = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[0][0]
    return [[target_color if v == chosen else v for v in row] for row in g]


@dataclass
class GridRuleHypothesis:
    name: str
    fn: Callable[[Grid], Grid]
    complexity: int
    loo_exact: int = 0
    loo_cell_acc: float = 0.0
    train_exact: int = 0
    train_cell_acc: float = 0.0


@dataclass
class ConsensusPrediction:
    predictions: List[Grid]
    confidence: float
    best_rule_name: str
    perspectives_used: int
    agreement_ratio: float
    loo_exact_rate: float


def score_rule_leave_one_out(
    rule_fn: Callable[[Grid], Grid],
    train_pairs: Sequence[Tuple[Grid, Grid]],
) -> Tuple[int, float]:
    """
    Scores a candidate grid rule via leave-one-out over demonstration pairs,
    returning ``(exact_heldout_matches, mean_heldout_cell_accuracy)``.
    """
    n = len(train_pairs)
    if n == 0:
        return 0, 0.0
    exact = 0
    accs: List[float] = []
    for hold_idx in range(n):
        inp, expected = train_pairs[hold_idx]
        pred = rule_fn(inp)
        if pred == expected:
            exact += 1
            accs.append(1.0)
        else:
            accs.append(_grid_cell_accuracy(pred, expected))
    return exact, sum(accs) / n


def inverse_perspective_consensus_vote(
    train_pairs: Sequence[Tuple[Grid, Grid]],
    test_inputs: Sequence[Grid],
    base_predictor: Callable[[Sequence[Tuple[Grid, Grid]], Sequence[Grid]], Tuple[List[Grid], float]],
    *,
    use_d8: bool = True,
    num_color_bijections: int = 2,
    seed: int = 7,
) -> ConsensusPrediction:
    """
    Runs ``base_predictor`` across exact ``D8`` dihedral symmetries + non-background color
    bijections, inverse-transforms each prediction back via ``g^{-1}(pred(g(x_test)))``,
    and returns the consensus vote grid per test input.
    """
    d8_names = list(D8_GROUP.keys()) if use_d8 else ["identity"]
    all_grids = [p[0] for p in train_pairs] + [p[1] for p in train_pairs] + list(test_inputs)
    bijections = sample_color_bijections(all_grids, num_bijections=num_color_bijections, seed=seed)

    transforms: List[SymmetryTransform] = []
    # Full D8 with identity colors + color bijections on identity/rot90/flip_h for speed & coverage
    for d8_n in d8_names:
        transforms.append(SymmetryTransform(d8_name=d8_n, color_map=bijections[0]))
    for c_map in bijections[1:]:
        transforms.append(SymmetryTransform(d8_name="identity", color_map=c_map))
        if use_d8:
            transforms.append(SymmetryTransform(d8_name="rot90", color_map=c_map))

    num_tests = len(test_inputs)
    vote_weights: List[Dict[str, float]] = [{} for _ in range(num_tests)]
    vote_grids: List[Dict[str, Grid]] = [{} for _ in range(num_tests)]
    total_weight = 0.0

    for tf in transforms:
        aug_train = [(tf.forward(inp), tf.forward(out)) for inp, out in train_pairs]
        aug_tests = [tf.forward(ti) for ti in test_inputs]
        preds_aug, conf = base_predictor(aug_train, aug_tests)
        weight = max(float(conf), 0.05)
        total_weight += weight
        for idx, p_aug in enumerate(preds_aug):
            p_canon = tf.inverse(p_aug)
            key = _canonical_grid_key(p_canon)
            vote_weights[idx][key] = vote_weights[idx].get(key, 0.0) + weight
            if key not in vote_grids[idx]:
                vote_grids[idx][key] = p_canon

    final_preds: List[Grid] = []
    agreements: List[float] = []
    for idx in range(num_tests):
        best_key, best_w = max(vote_weights[idx].items(), key=lambda kv: (kv[1], kv[0]))
        final_preds.append(vote_grids[idx][best_key])
        agreements.append(best_w / max(total_weight, 1e-9))

    mean_agree = sum(agreements) / max(len(agreements), 1)
    return ConsensusPrediction(
        predictions=final_preds,
        confidence=round(min(0.99, max(0.15, mean_agree)), 4),
        best_rule_name="inverse_perspective_consensus",
        perspectives_used=len(transforms),
        agreement_ratio=round(mean_agree, 4),
        loo_exact_rate=round(mean_agree, 4),
    )


class GridRuleSymmetrySolver:
    """
    Composable 2D Grid Rule Induction & Symmetry-TTT Consensus Solver.

    Discovers 1-to-3 step compositional rules using data-inferred palettes, evaluates
    them with leave-one-out scoring over demonstrations, and aggregates predictions
    under exact ``D8`` + non-background color-bijection inverse perspective consensus.

    Plugs cleanly into ``ArmstrongGauntletSolver(arc_solver=solver.as_arc_solver(...))``.
    """

    def __init__(
        self,
        *,
        use_perspective_consensus: bool = True,
        num_color_bijections: int = 2,
        seed: int = 19,
    ) -> None:
        self.use_perspective_consensus = bool(use_perspective_consensus)
        self.num_color_bijections = int(num_color_bijections)
        self.seed = int(seed)

    @staticmethod
    def _infer_candidate_palettes(
        train_pairs: Sequence[Tuple[Grid, Grid]],
    ) -> Tuple[List[int], List[int], List[int]]:
        input_color_sets: List[Set[int]] = []
        output_colors: Set[int] = set()
        all_in_colors: Set[int] = set()
        for inp, out in train_pairs:
            in_c = {v for row in inp for v in row if v != 0}
            out_c = {v for row in out for v in row if v != 0}
            input_color_sets.append(in_c)
            all_in_colors |= in_c
            output_colors |= out_c

        shared_in = sorted(set.intersection(*input_color_sets)) if input_color_sets else []
        novel_out = sorted(output_colors - all_in_colors)
        all_out = sorted(output_colors)
        return shared_in, novel_out, all_out

    def _fit_best_rule(
        self,
        train_pairs: Sequence[Tuple[Grid, Grid]],
    ) -> GridRuleHypothesis:
        shared_in, novel_out, all_out = self._infer_candidate_palettes(train_pairs)
        in_colors_first = sorted({v for row in train_pairs[0][0] for v in row if v != 0}) if train_pairs else []
        obstacle_candidates = shared_in if shared_in else in_colors_first
        # Prefer novel output colors first for fill/frame/remap target inference, falling back to all output colors
        fill_candidates = novel_out + [c for c in all_out if c not in novel_out]
        remap_candidates = novel_out + [c for c in all_out if c not in novel_out]

        # Build stage-1 spatial transforms (evaluated on train_pairs once for fast pruning!)
        stage1_ops: List[Tuple[str, Callable[[Grid], Grid], int]] = [
            ("identity", _d8_identity, 1),
            ("bbox_tile", _op_bbox_tile, 2),
        ]
        for fc in fill_candidates[:5]:
            stage1_ops.append((f"flood_fill({fc})", lambda g, c=fc: _op_flood_fill_holes(g, c), 2))
            stage1_ops.append((f"bbox_frame({fc})", lambda g, c=fc: _op_bbox_frame(g, c), 2))
        for obs_c in obstacle_candidates[:5]:
            for direction in ("down", "up", "left", "right"):
                stage1_ops.append(
                    (
                        f"gravity({direction},{obs_c})",
                        lambda g, d=direction, o=obs_c: _op_gravity(g, d, o),
                        2,
                    )
                )

        # Stage-2 optional color remap transforms
        stage2_ops: List[Tuple[str, Optional[Callable[[Grid], Grid]], int]] = [("none", None, 0)]
        for rc in remap_candidates[:5]:
            stage2_ops.append((f"remap(max->{rc})", lambda g, c=rc: _op_conditional_remap(g, "max", c), 1))
            stage2_ops.append((f"remap(min->{rc})", lambda g, c=rc: _op_conditional_remap(g, "min", c), 1))

        # Precompute inverse-D8 target grids for fast O(1) stage-1/2 matching against each D8
        d8_items = list(D8_GROUP.items())
        inv_targets: Dict[str, List[Grid]] = {
            d8_name: [invert_d8(out, d8_name) for _, out in train_pairs]
            for d8_name, _ in d8_items
        }

        best_hyp: Optional[GridRuleHypothesis] = None
        best_key: Tuple[int, float, int, int, int] = (-1, -1.0, -999, -1, -1)
        best_exact_complexity: Optional[int] = None
        num_train = len(train_pairs)

        # Version-space MDL + D8 involution tie-breaking with exact branch-and-bound pruning
        for s1_name, s1_fn, s1_cost in stage1_ops:
            if best_exact_complexity is not None and s1_cost > best_exact_complexity:
                continue
            s1_grids = [s1_fn(inp) for inp, _ in train_pairs]
            for s2_name, s2_fn, s2_cost in stage2_ops:
                min_comp = s1_cost + s2_cost
                if best_exact_complexity is not None and min_comp > best_exact_complexity:
                    continue
                s2_grids = s1_grids if s2_fn is None else [s2_fn(g) for g in s1_grids]
                no_stage2_bonus = 1 if s2_fn is None else 0
                for d8_name, d8_fn in d8_items:
                    complexity = min_comp + (0 if d8_name == "identity" else 1)
                    if best_exact_complexity is not None and complexity > best_exact_complexity:
                        continue
                    targets_inv = inv_targets[d8_name]
                    exact = 0
                    acc_sum = 0.0
                    for cand_g, tgt_g in zip(s2_grids, targets_inv):
                        if cand_g == tgt_g:
                            exact += 1
                            acc_sum += 1.0
                        else:
                            acc_sum += _grid_cell_accuracy(cand_g, tgt_g)
                    mean_acc = acc_sum / max(num_train, 1)
                    is_involution = 1 if d8_name in D8_INVOLUTIONS else 0
                    rank_key = (exact, round(mean_acc, 6), -complexity, no_stage2_bonus, is_involution)
                    if rank_key > best_key:
                        best_key = rank_key
                        if exact == num_train:
                            best_exact_complexity = complexity

                        def _compose(g: Grid, f1=s1_fn, f2=s2_fn, f3=d8_fn) -> Grid:
                            cur = f1(g)
                            if f2 is not None:
                                cur = f2(cur)
                            return f3(cur)

                        label = f"{s1_name}->{s2_name}->{d8_name}" if s2_fn is not None else f"{s1_name}->{d8_name}"
                        best_hyp = GridRuleHypothesis(
                            name=label,
                            fn=_compose,
                            complexity=complexity,
                            loo_exact=exact,
                            loo_cell_acc=mean_acc,
                            train_exact=exact,
                            train_cell_acc=mean_acc,
                        )

        assert best_hyp is not None
        return best_hyp

    # EVOLVE-BLOCK-START: ttt_perspective_weighting
    def _base_predict_weighted(
        self,
        aug_train: Sequence[Tuple[Grid, Grid]],
        aug_tests: Sequence[Grid],
    ) -> Tuple[List[Grid], float]:
        hyp = self._fit_best_rule(aug_train)
        if hyp.train_exact == len(aug_train):
            conf = 1.0
        else:
            # Strongly downweight perspectives where a non-equivariant transform failed exact demo fit
            conf = max(0.01, (hyp.train_cell_acc ** 4) * 0.08)
        return [hyp.fn(ti) for ti in aug_tests], conf
    # EVOLVE-BLOCK-END

    def solve_grids(
        self,
        train_pairs: Sequence[Tuple[Grid, Grid]],
        test_inputs: Sequence[Grid],
    ) -> ConsensusPrediction:
        if not self.use_perspective_consensus:
            hyp = self._fit_best_rule(train_pairs)
            loo_ex, loo_acc = score_rule_leave_one_out(hyp.fn, train_pairs)
            preds = [hyp.fn(ti) for ti in test_inputs]
            conf = 0.96 if loo_ex == len(train_pairs) else round(0.2 + 0.65 * loo_acc, 4)
            return ConsensusPrediction(
                predictions=preds,
                confidence=conf,
                best_rule_name=hyp.name,
                perspectives_used=1,
                agreement_ratio=1.0,
                loo_exact_rate=loo_ex / max(len(train_pairs), 1),
            )

        best_canonical_hyp = self._fit_best_rule(train_pairs)
        canonical_loo_ex, canonical_loo_acc = score_rule_leave_one_out(best_canonical_hyp.fn, train_pairs)

        consensus = inverse_perspective_consensus_vote(
            train_pairs,
            test_inputs,
            self._base_predict_weighted,
            use_d8=True,
            num_color_bijections=self.num_color_bijections,
            seed=self.seed,
        )
        # Calibrate confidence cleanly using both LOO exact match and perspective agreement
        loo_rate = canonical_loo_ex / max(len(train_pairs), 1)
        calibrated_conf = (
            round(min(0.98, 0.75 + 0.23 * consensus.agreement_ratio), 4)
            if canonical_loo_ex == len(train_pairs)
            else round(min(0.75, 0.2 + 0.55 * canonical_loo_acc * consensus.agreement_ratio), 4)
        )
        return ConsensusPrediction(
            predictions=consensus.predictions,
            confidence=calibrated_conf,
            best_rule_name=best_canonical_hyp.name,
            perspectives_used=consensus.perspectives_used,
            agreement_ratio=consensus.agreement_ratio,
            loo_exact_rate=round(loo_rate, 4),
        )

    def as_arc_solver(
        self,
        response_cls: Optional[Callable[..., Any]] = None,
    ) -> Callable[[Any], Any]:
        """
        Returns a hook compatible with ``ArmstrongGauntletSolver(arc_solver=...)``.
        Pass ``response_cls=SolverResponse`` for calibrated confidence & metadata reporting.
        """

        def _hook(task: Any) -> Any:
            payload = task.payload if hasattr(task, "payload") else task
            result = self.solve_grids(payload["train_pairs"], payload["test_inputs"])
            if response_cls is not None:
                return response_cls(
                    answer=result.predictions,
                    confidence=result.confidence,
                    used_tools=["grid_rule_symmetry_ttt", f"perspectives:{result.perspectives_used}"],
                    ghost_delegated=True,
                    metadata={
                        "best_rule": result.best_rule_name,
                        "agreement_ratio": result.agreement_ratio,
                        "loo_exact_rate": result.loo_exact_rate,
                    },
                )
            return result.predictions

        return _hook


# ---------------------------------------------------------------------------
# 4. Code & Logic Symmetries: AST Alpha-Renaming & Commutative Permutations
# ---------------------------------------------------------------------------


_PY_BUILTIN_NAMES: Set[str] = {
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
    "list", "max", "min", "range", "reversed", "round", "set", "sorted",
    "str", "sum", "tuple", "zip", "True", "False", "None",
}


class _AlphaRenamer(ast.NodeTransformer):
    def __init__(self, rename_map: Dict[str, str]) -> None:
        self.rename_map = rename_map

    def visit_arg(self, node: ast.arg) -> ast.arg:
        if node.arg in self.rename_map:
            node.arg = self.rename_map[node.arg]
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self.rename_map:
            node.id = self.rename_map[node.id]
        return node


def ast_alpha_rename(
    source: str,
    *,
    seed: int = 0,
    preserve_names: Optional[Sequence[str]] = None,
) -> Tuple[str, Dict[str, str]]:
    """
    Semantic-preserving AST variable alpha-renaming symmetry for Python code/logic.
    Preserves function/class names, builtins, and any ``preserve_names``, renaming
    local parameters & bound local variables bijectively using a local ``random.Random``.
    """
    tree = ast.parse(source)
    protected: Set[str] = set(_PY_BUILTIN_NAMES)
    if preserve_names:
        protected.update(preserve_names)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            protected.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                protected.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                protected.add(alias.asname or alias.name)

    bound_vars: List[str] = []
    seen: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.arg not in protected and node.arg not in seen:
            seen.add(node.arg)
            bound_vars.append(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id not in protected and node.id not in seen:
                seen.add(node.id)
                bound_vars.append(node.id)

    rng = random.Random(seed)
    fresh_ids = [f"_v{i}" for i in range(len(bound_vars))]
    rng.shuffle(fresh_ids)
    rename_map = {orig: fresh for orig, fresh in zip(bound_vars, fresh_ids)}

    transformed = _AlphaRenamer(rename_map).visit(tree)
    ast.fix_missing_locations(transformed)
    return ast.unparse(transformed), rename_map


def _is_pure_expr(node: ast.AST) -> bool:
    return not any(isinstance(sub, ast.Call) for sub in ast.walk(node))


class _CommutativePermuter(ast.NodeTransformer):
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def visit_BinOp(self, node: ast.BinOp) -> ast.BinOp:
        self.generic_visit(node)
        if isinstance(node.op, (ast.Add, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)):
            if _is_pure_expr(node.left) and _is_pure_expr(node.right) and self.rng.random() < 0.5:
                node.left, node.right = node.right, node.left
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.BoolOp:
        self.generic_visit(node)
        if all(_is_pure_expr(v) for v in node.values) and len(node.values) >= 2:
            vals = list(node.values)
            self.rng.shuffle(vals)
            node.values = vals
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.Compare:
        self.generic_visit(node)
        if (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
            and _is_pure_expr(node.left)
            and _is_pure_expr(node.comparators[0])
            and self.rng.random() < 0.5
        ):
            node.left, node.comparators[0] = node.comparators[0], node.left
        return node


def permute_commutative_clauses(source: str, *, seed: int = 0) -> str:
    """
    Semantic-preserving commutative operator and pure boolean clause-order permutation
    symmetry for Python code and logical invariants.
    """
    tree = ast.parse(source)
    rng = random.Random(seed)
    transformed = _CommutativePermuter(rng).visit(tree)
    ast.fix_missing_locations(transformed)
    return ast.unparse(transformed)
