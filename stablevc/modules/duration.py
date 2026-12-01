"""Content Module (plain DiT blocks encoding the disentangled content
tokens) and Duration Module (re-predicts per-token duration conditioned on
style and timbre, then expands content to the frame level)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .common import FeedForward, RMSNorm, SelfAttention


class DiTBlock(nn.Module):
    """A plain (non-DualAGC) transformer block used in the content module."""

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = SelfAttention(dim, n_heads)
        self.norm2 = RMSNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.ff(self.norm2(x))
        return x


class ContentModule(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_layers: int):
        super().__init__()
        self.blocks = nn.ModuleList([DiTBlock(dim, n_heads) for _ in range(n_layers)])

    def forward(self, content_emb: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = content_emb
        for block in self.blocks:
            x = block(x, mask)
        return x


class DurationModule(nn.Module):
    """Re-predicts, for every deduplicated content token, how many frames
    it should occupy under the *target* style/timbre, conditioned on the
    pooled style and timbre representations (not copied from the source).

    Trained with an MSE loss on log-duration (`L_dur`, matched against the
    ground-truth run-length from `deduplicate_tokens`).
    """

    def __init__(self, dim: int, style_dim: int, spk_embed_dim: int, n_layers: int, n_heads: int):
        super().__init__()
        self.cond_proj = nn.Linear(style_dim + spk_embed_dim, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, n_heads) for _ in range(n_layers)])
        self.out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

    def forward(self, content_hidden: torch.Tensor, style_repr: torch.Tensor, v_p: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        style_pooled = style_repr.mean(dim=1)  # (B, style_dim)
        cond = self.cond_proj(torch.cat([style_pooled, v_p], dim=-1))  # (B, dim)
        x = content_hidden + cond.unsqueeze(1)
        for block in self.blocks:
            x = block(x, mask)
        log_dur = self.out(x).squeeze(-1)  # (B, T')
        return log_dur


def length_regulator(hidden: torch.Tensor, durations: torch.Tensor, max_len: int | None = None):
    """Expand token-level `hidden` (B, T', C) to the frame level using
    integer `durations` (B, T'), analogous to FastSpeech2's regulator.

    Returns (expanded, out_lengths).
    """
    b, t_prime, c = hidden.shape
    out_lengths = durations.clamp(min=0).sum(dim=1)
    if max_len is None:
        max_len = int(out_lengths.max().item()) if out_lengths.numel() else 0
        max_len = max(max_len, 1)

    expanded = hidden.new_zeros(b, max_len, c)
    for i in range(b):
        pieces = []
        for j in range(t_prime):
            d = int(durations[i, j].item())
            if d > 0:
                pieces.append(hidden[i, j : j + 1].expand(d, c))
        if pieces:
            seq = torch.cat(pieces, dim=0)[:max_len]
            expanded[i, : seq.size(0)] = seq
    return expanded, out_lengths
