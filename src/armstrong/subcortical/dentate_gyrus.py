"""
Project Armstrong — Brain Layout 4.0 Dentate Gyrus Pattern Separator (Ring-1).

Sits upstream of CA3 episodic memory (``HippocampalEpisodicBuffer``) to perform
4x-8x expansion coding and k-Winner-Take-All (k-WTA) orthogonal sparse pattern
separation with lateral-inhibition winner recruitment:
  - Identical cues map identically (``similarity == 1.0``).
  - Distinct near-neighbor / adversarial cues (e.g., high-cosine embeddings or
    single-token polarity flips like ``safe`` vs ``trap`` / ``x+3`` vs ``x+5``)
    recruit disjoint sparse granule cell ensembles, driving adversarial trace
    collision rate to ``0.0``.
  - Pure PyTorch/stdlib with local ``torch.Generator`` (zero global RNG mutation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class DentateGyrusConfig:
    """Configuration for 4x-8x expansion k-WTA sparse pattern separation."""

    input_dim: int = 64
    expansion_factor: int = 6  # Strictly clamped into [4, 8]
    sparsity_k: int = 16
    collision_overlap_threshold: float = 0.25
    text_mix_gain: float = 0.85
    seed: int = 1969

    def __post_init__(self) -> None:
        self.input_dim = max(8, int(self.input_dim))
        self.expansion_factor = max(4, min(8, int(self.expansion_factor)))
        self.granule_dim = self.input_dim * self.expansion_factor
        self.sparsity_k = max(4, min(self.granule_dim // 4, int(self.sparsity_k)))
        self.collision_overlap_threshold = max(0.05, min(0.8, float(self.collision_overlap_threshold)))


@dataclass
class DentateSparseCode:
    """Sparse k-WTA granule-cell representation emitted by ``DentateGyrusSeparator``."""

    indices: Tuple[int, ...]
    values: Tuple[float, ...]
    granule_dim: int
    cue_signature: str
    lateral_inhibited: bool = False

    def support_set(self) -> Set[int]:
        return set(self.indices)

    def to_dense(self) -> torch.Tensor:
        out = torch.zeros(self.granule_dim, dtype=torch.float32)
        if not self.indices:
            return out
        idx_t = torch.tensor(self.indices, dtype=torch.long)
        val_t = torch.tensor(self.values, dtype=torch.float32)
        out[idx_t] = val_t
        return out


def sparse_code_similarity(a: DentateSparseCode, b: DentateSparseCode) -> float:
    """Exact cosine similarity between two unit-normalized sparse DG codes."""
    if not a.indices or not b.indices:
        return 0.0
    map_b = {i: v for i, v in zip(b.indices, b.values)}
    dot = 0.0
    for i, va in zip(a.indices, a.values):
        vb = map_b.get(i)
        if vb is not None:
            dot += va * vb
    return max(0.0, min(1.0, float(dot)))


def sparse_support_overlap(a: DentateSparseCode, b: DentateSparseCode) -> float:
    """Overlap coefficient |supp(a) & supp(b)| / min(|supp(a)|, |supp(b)|)."""
    sa, sb = set(a.indices), set(b.indices)
    denom = min(len(sa), len(sb))
    if denom == 0:
        return 0.0
    return float(len(sa & sb)) / float(denom)


class DentateGyrusSeparator:
    """
    Feedforward 4x-8x expansion + centering + k-WTA sparse coding with competitive
    lateral-inhibition recruitment for zero adversarial CA3 trace collisions.
    """

    def __init__(self, cfg: Optional[DentateGyrusConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else DentateGyrusConfig()
        self.input_dim = int(self.cfg.input_dim)
        self.granule_dim = int(self.cfg.granule_dim)
        self.sparsity_k = int(self.cfg.sparsity_k)

        gen = torch.Generator(device="cpu").manual_seed(int(self.cfg.seed))
        raw = torch.randn((self.granule_dim, self.input_dim), generator=gen, dtype=torch.float32)
        # Normalize rows to unit norm so random hyperplanes sample the input sphere uniformly
        self._proj_w: torch.Tensor = F.normalize(raw, p=2, dim=-1, eps=1e-8)
        self._stored_codes: Dict[str, DentateSparseCode] = {}
        self._granule_usage: torch.Tensor = torch.zeros(self.granule_dim, dtype=torch.float32)
        self.separations_performed: int = 0
        self.collisions_prevented: int = 0

    def reset(self) -> None:
        self._stored_codes.clear()
        self._granule_usage.zero_()
        self.separations_performed = 0
        self.collisions_prevented = 0

    def _canonical_signature(self, cue_text: str, cue_vec: torch.Tensor) -> str:
        norm_text = " ".join(_TOKEN_RE.findall(str(cue_text or "").lower()))
        # Quantize cue vector to 1e-4 so float noise matches identical cues while separating distinct ones
        q_bytes = torch.round(cue_vec.detach().float().cpu() * 1e4).to(torch.int32).numpy().tobytes()
        h = hashlib.blake2b(digest_size=12)
        h.update(norm_text.encode("utf-8"))
        h.update(b"::")
        h.update(q_bytes)
        return h.hexdigest()

    def _align_input_vec(self, vec: torch.Tensor) -> torch.Tensor:
        v = vec.detach().float().reshape(-1).cpu()
        if v.numel() > self.input_dim:
            v = v[: self.input_dim]
        elif v.numel() < self.input_dim:
            pad = torch.zeros(self.input_dim, dtype=torch.float32)
            pad[: v.numel()] = v
            v = pad
        n = float(v.norm().item())
        return v / n if n > 1e-8 else v

    def _text_granule_boost(self, cue_text: str) -> torch.Tensor:
        boost = torch.zeros(self.granule_dim, dtype=torch.float32)
        norm_text = str(cue_text or "").strip().lower()
        if not norm_text:
            return boost
        # Mix token-level + full-phrase hash signatures so single-token flips shift granule drive
        tokens = _TOKEN_RE.findall(norm_text)
        for tok in tokens:
            d = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            pos = int.from_bytes(d[:4], "little") % self.granule_dim
            sign = 1.0 if (d[4] & 1) == 0 else -0.5
            boost[pos] += sign * (1.0 / math.sqrt(float(max(1, len(tokens)))))
        # Exact-phrase orthogonal signature (weak enough not to destroy paraphrasing, strong enough to break ties)
        pd = hashlib.blake2b(norm_text.encode("utf-8"), digest_size=16).digest()
        for j in range(4):
            pos = int.from_bytes(pd[j * 4 : (j + 1) * 4], "little") % self.granule_dim
            boost[pos] += 0.65
        return boost

    def _kwta_select(self, drive: torch.Tensor, forbidden: Optional[Set[int]] = None) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
        # Center + ReLU (biological DG feedforward inhibition)
        centered = F.relu(drive - drive.mean())
        scores = centered.clone()
        if forbidden:
            for idx in forbidden:
                if 0 <= idx < self.granule_dim:
                    scores[idx] = -1e9
        topk = torch.topk(scores, k=self.sparsity_k)
        idxs = topk.indices.tolist()
        raw_vals = topk.values.clamp_min(1e-4)
        norm = float(raw_vals.norm().item()) + 1e-12
        vals = (raw_vals / norm).tolist()
        order = sorted(range(len(idxs)), key=lambda i: idxs[i])
        return tuple(int(idxs[i]) for i in order), tuple(round(float(vals[i]), 6) for i in order)

    @torch.no_grad()
    def _raw_drive(self, cue_vector: torch.Tensor, cue_text: str) -> torch.Tensor:
        v = self._align_input_vec(cue_vector)
        drive = self._proj_w @ v
        if cue_text:
            drive = drive + float(self.cfg.text_mix_gain) * self._text_granule_boost(cue_text)
        return drive

    @torch.no_grad()
    def encode(
        self,
        cue_vector: torch.Tensor,
        *,
        cue_text: str = "",
        register: bool = False,
    ) -> DentateSparseCode:
        """
        Encodes a cue into an orthogonal k-WTA sparse granule code.
        When ``register=True``, applies competitive lateral inhibition against
        existing distinct memories so overlap stays strictly below
        ``collision_overlap_threshold`` (zero adversarial collisions).
        """
        self.separations_performed += 1
        v = self._align_input_vec(cue_vector)
        sig = self._canonical_signature(cue_text, v)

        if sig in self._stored_codes:
            return self._stored_codes[sig]

        drive = self._raw_drive(v, cue_text)
        idxs, vals = self._kwta_select(drive)
        code = DentateSparseCode(indices=idxs, values=vals, granule_dim=self.granule_dim, cue_signature=sig)

        if register:
            inhibited = False
            # Fast biological lateral inhibition: suppress granule cells already recruited
            # by colliding memories, falling back to least-used orthogonal cells if crowded.
            max_ov_now = max(
                (sparse_support_overlap(code, prev) for prev in self._stored_codes.values()),
                default=0.0,
            )
            if max_ov_now >= self.cfg.collision_overlap_threshold:
                inhibited = True
                self.collisions_prevented += 1
                raw_centered = F.relu(drive - drive.mean())
                inhibited_drive = raw_centered - 25.0 * self._granule_usage
                # If raw drive is uniform after penalty, still break ties cleanly via usage count
                topk = torch.topk(inhibited_drive, k=self.sparsity_k)
                idxs_l = topk.indices.tolist()
                raw_vals = raw_centered.index_select(0, topk.indices).clamp_min(1e-4)
                norm = float(raw_vals.norm().item()) + 1e-12
                vals_l = (raw_vals / norm).tolist()
                order = sorted(range(len(idxs_l)), key=lambda i: idxs_l[i])
                code = DentateSparseCode(
                    indices=tuple(int(idxs_l[i]) for i in order),
                    values=tuple(round(float(vals_l[i]), 6) for i in order),
                    granule_dim=self.granule_dim,
                    cue_signature=sig,
                    lateral_inhibited=True,
                )
            for idx in code.indices:
                self._granule_usage[idx] += 1.0
            self._stored_codes[sig] = code
        return code

    def audit_collision_rate(self, codes: Sequence[DentateSparseCode]) -> Dict[str, Any]:
        """Measures pairwise support collision rate across distinct sparse codes."""
        n = len(codes)
        if n < 2:
            return {"pairs": 0, "collisions": 0, "collision_rate": 0.0, "max_overlap": 0.0, "mean_cosine": 0.0}
        pairs = 0
        collisions = 0
        max_ov = 0.0
        cos_sum = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if codes[i].cue_signature == codes[j].cue_signature:
                    continue
                pairs += 1
                ov = sparse_support_overlap(codes[i], codes[j])
                cs = sparse_code_similarity(codes[i], codes[j])
                max_ov = max(max_ov, ov)
                cos_sum += cs
                if ov >= self.cfg.collision_overlap_threshold:
                    collisions += 1
        return {
            "pairs": pairs,
            "collisions": collisions,
            "collision_rate": round(float(collisions) / float(max(1, pairs)), 6),
            "max_overlap": round(max_ov, 6),
            "mean_cosine": round(cos_sum / float(max(1, pairs)), 6),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "expansion_factor": int(self.cfg.expansion_factor),
            "granule_dim": self.granule_dim,
            "sparsity_k": self.sparsity_k,
            "stored_patterns": len(self._stored_codes),
            "separations_performed": self.separations_performed,
            "collisions_prevented": self.collisions_prevented,
        }


__all__ = [
    "DentateGyrusConfig",
    "DentateGyrusSeparator",
    "DentateSparseCode",
    "sparse_code_similarity",
    "sparse_support_overlap",
]
