"""Conditional Flow Matching module: a stack of DualAGC DiT blocks predicts
the vector field v_t that transports noise x0 ~ N(0, I) to the target
mel-spectrogram x1 along straight (optimal-transport) trajectories
(Eqs. 2-5). Trained with `L_CFM`; sampled at inference with `n_euler_steps`
Euler steps.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .common import SinusoidalTimestepEmbedding
from .dualagc import DualAGCBlock


class FlowMatchingModule(nn.Module):
    def __init__(self, n_mels: int, dim: int, style_dim: int, mel_dim: int, spk_embed_dim: int,
                 n_heads: int, n_layers: int, ffn_mult: int = 4, sigma_min: float = 1e-4):
        super().__init__()
        self.sigma_min = sigma_min
        self.n_mels = n_mels

        self.time_embed = SinusoidalTimestepEmbedding(dim)
        self.x_proj = nn.Linear(n_mels, dim)
        self.cond_proj = nn.Linear(dim, dim)  # fuses duration-module hidden `h_content`
        self.blocks = nn.ModuleList([
            DualAGCBlock(dim, style_dim, mel_dim, spk_embed_dim, n_heads, ffn_mult)
            for _ in range(n_layers)
        ])
        self.out_proj = nn.Linear(dim, n_mels)

    def predict_vector_field(self, x_t: torch.Tensor, t: torch.Tensor, h_content: torch.Tensor,
                              style_repr: torch.Tensor, mel_ref: torch.Tensor, v_p: torch.Tensor,
                              x_mask=None, style_mask=None, mel_mask=None) -> torch.Tensor:
        t_emb = self.time_embed(t)
        x = self.x_proj(x_t) + self.cond_proj(h_content)
        for block in self.blocks:
            x = block(x, t_emb, style_repr, mel_ref, v_p, x_mask, style_mask, mel_mask)
        return self.out_proj(x)

    # ---- Conditional flow matching: probability path + training loss ----
    def sample_conditional_path(self, x1: torch.Tensor, t: torch.Tensor):
        """Eqs. (3)-(4): linear/OT path from noise x0 to target x1.
        mu_t(x) = t * x1, sigma_t(x) = 1 - (1 - sigma_min) * t
        """
        x0 = torch.randn_like(x1)
        t_ = t.view(-1, *([1] * (x1.dim() - 1)))
        sigma_t = 1 - (1 - self.sigma_min) * t_
        x_t = sigma_t * x0 + t_ * x1
        target = x1 - (1 - self.sigma_min) * x0  # Eq. (5) regression target
        return x_t, target, x0

    def compute_cfm_loss(self, x1: torch.Tensor, h_content: torch.Tensor, style_repr: torch.Tensor,
                          mel_ref: torch.Tensor, v_p: torch.Tensor,
                          x_mask=None, style_mask=None, mel_mask=None) -> torch.Tensor:
        b = x1.size(0)
        t = torch.rand(b, device=x1.device, dtype=x1.dtype)
        x_t, target, _ = self.sample_conditional_path(x1, t)
        pred = self.predict_vector_field(x_t, t, h_content, style_repr, mel_ref, v_p,
                                          x_mask, style_mask, mel_mask)
        loss = (pred - target).pow(2)
        if x_mask is not None:
            mask = x_mask.unsqueeze(-1).to(loss.dtype)
            loss = (loss * mask).sum() / mask.sum().clamp(min=1.0) / x1.size(-1)
        else:
            loss = loss.mean()
        return loss

    # ---- Inference: Euler ODE sampler ----
    @torch.no_grad()
    def sample(self, h_content: torch.Tensor, style_repr: torch.Tensor, mel_ref: torch.Tensor,
               v_p: torch.Tensor, n_steps: int = 10, x_mask=None, style_mask=None, mel_mask=None):
        b, n_frames = h_content.shape[0], h_content.shape[1]
        x = torch.randn(b, n_frames, self.n_mels, device=h_content.device, dtype=h_content.dtype)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((b,), i * dt, device=h_content.device, dtype=h_content.dtype)
            v = self.predict_vector_field(x, t, h_content, style_repr, mel_ref, v_p,
                                           x_mask, style_mask, mel_mask)
            x = x + dt * v
        return x
