"""DualAGC: Dual Attention with adaptive Gate Control (Figure 3 / Eq. 1).

Each flow-matching DiT block does, in order:
  1. FiLM(timestep) on the block input.
  2. RMSNorm -> self-attention -> residual.
  3. RMSNorm -> DualAGC(content query; timbre K/V from mel+speaker-prior,
     style K/V from style repr, gated by a zero-initialized tanh(alpha))
     -> residual.
  4. RMSNorm -> feed-forward -> residual.

Eq. (1):
    O = softmax(c_q (v_p (+) p_k)^T / sqrt(d)) p_v
        + tanh(alpha) * softmax(c_q s_k^T / sqrt(d)) s_v

The paper's concatenation notation does not specify a dimension-restoring
projection. This implementation uses a projected additive prior followed
by query-key normalization: norm(W_k p + W_v vp). The nonlinear normalization
is essential: adding vp AFTER normalization would cancel under softmax.
This is an explicit implementation choice, not the literal concatenation.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .common import FeedForward, FiLM, RMSNorm, SelfAttention, qk_norm


class DualAGCAttention(nn.Module):
    def __init__(self, dim: int, style_dim: int, mel_dim: int, spk_embed_dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_timbre_prior = True
        self.use_style_gate = True

        self.q_proj = nn.Linear(dim, dim)

        # Timbre branch (K/V from reference mel `p`, prior from `v_p`)
        self.timbre_kv_proj = nn.Linear(mel_dim, dim * 2)
        self.vp_proj = nn.Linear(spk_embed_dim, dim)

        # Style branch (K/V from style representation `s`)
        self.style_kv_proj = nn.Linear(style_dim, dim * 2)

        # Adaptive gate, zero-initialized so style is injected gradually
        # without perturbing timbre modeling early in training.
        self.alpha = nn.Parameter(torch.zeros(1))

        self.out_proj = nn.Linear(dim, dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, Dh)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, h, n, d = x.shape
        return x.transpose(1, 2).reshape(b, n, h * d)

    def forward(self, content_hidden: torch.Tensor, style_repr: torch.Tensor,
                mel_ref: torch.Tensor, v_p: torch.Tensor,
                style_mask: torch.Tensor | None = None,
                mel_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self._split_heads(self.q_proj(content_hidden))
        q = qk_norm(q)  # c_bar_q

        # --- Timbre attention ---
        p_k, p_v = self.timbre_kv_proj(mel_ref).chunk(2, dim=-1)
        p_k, p_v = self._split_heads(p_k), self._split_heads(p_v)
        vp = self.vp_proj(v_p)  # (B, dim)
        vp = vp.view(vp.size(0), self.n_heads, 1, self.head_dim)
        # Normalize AFTER conditioning: adding the same vector to normalized
        # keys cancels under softmax. This nonlinear fusion makes vp effective.
        timbre_key = qk_norm(p_k + vp) if self.use_timbre_prior else qk_norm(p_k)

        scale = self.head_dim ** -0.5
        timbre_logits = torch.matmul(q, timbre_key.transpose(-1, -2)) * scale
        if mel_mask is not None:
            timbre_logits = timbre_logits.masked_fill(~mel_mask[:, None, None, :], float("-inf"))
        timbre_attn = torch.softmax(timbre_logits, dim=-1)
        timbre_out = torch.matmul(timbre_attn, p_v)

        # --- Style attention (gated) ---
        s_k, s_v = self.style_kv_proj(style_repr).chunk(2, dim=-1)
        s_k, s_v = self._split_heads(s_k), self._split_heads(s_v)
        s_k = qk_norm(s_k)
        style_logits = torch.matmul(q, s_k.transpose(-1, -2)) * scale
        if style_mask is not None:
            style_logits = style_logits.masked_fill(~style_mask[:, None, None, :], float("-inf"))
        style_attn = torch.softmax(style_logits, dim=-1)
        style_out = torch.matmul(style_attn, s_v)

        gate = torch.tanh(self.alpha) if self.use_style_gate else 1.0
        out = timbre_out + gate * style_out
        out = self._merge_heads(out)
        return self.out_proj(out)


class DualAGCBlock(nn.Module):
    def __init__(self, dim: int, style_dim: int, mel_dim: int, spk_embed_dim: int,
                 n_heads: int, ffn_mult: int = 4, time_cond_dim: int | None = None):
        super().__init__()
        time_cond_dim = time_cond_dim or dim
        self.film = FiLM(dim, time_cond_dim)
        self.norm1 = RMSNorm(dim)
        self.self_attn = SelfAttention(dim, n_heads)
        self.norm2 = RMSNorm(dim)
        self.dual_agc = DualAGCAttention(dim, style_dim, mel_dim, spk_embed_dim, n_heads)
        self.norm3 = RMSNorm(dim)
        self.ff = FeedForward(dim, mult=ffn_mult)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, style_repr: torch.Tensor,
                mel_ref: torch.Tensor, v_p: torch.Tensor,
                x_mask: torch.Tensor | None = None,
                style_mask: torch.Tensor | None = None,
                mel_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.film(x, t_emb)
        x = x + self.self_attn(self.norm1(x), x_mask)
        x = x + self.dual_agc(self.norm2(x), style_repr, mel_ref, v_p, style_mask, mel_mask)
        x = x + self.ff(self.norm3(x))
        return x
