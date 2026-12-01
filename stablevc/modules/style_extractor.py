"""Style representation: frozen factorized codec (FACodec) style subspace
code -> trainable Style Encoder (temporal pooling + conv blocks) -> style
representation `s`, used as K/V in DualAGC's style attention.

A Gradient-Reversal-Layer speaker classifier (`StyleSpeakerGRL`) is attached
during training only, to discourage timbre leakage into `s` (Eq. 6).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class FrozenFACodecStyleExtractor(nn.Module):
    """Wrapper around a pretrained factorized codec's style subspace.

    As with the content backbone, a real FACodec checkpoint can be injected
    via `set_external_encoder`; otherwise a frozen random-init conv stack
    with a matching frame rate/dim stands in, so the module is runnable
    end-to-end without the external weights.
    """

    def __init__(self, style_code_dim: int, hop_length: int = 320):
        super().__init__()
        self.style_code_dim = style_code_dim
        self._external_encoder = None
        self._fallback = nn.Sequential(
            nn.Conv1d(1, style_code_dim, kernel_size=10, stride=5, padding=3),
            nn.GELU(),
            nn.Conv1d(style_code_dim, style_code_dim, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(style_code_dim, style_code_dim, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(style_code_dim, style_code_dim, kernel_size=4, stride=4, padding=1),
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def set_external_encoder(self, encoder_fn):
        self._external_encoder = encoder_fn

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if self._external_encoder is not None:
            return self._external_encoder(waveform)
        return self._fallback(waveform.unsqueeze(1)).transpose(1, 2)  # (B, T, style_code_dim)


class StyleEncoder(nn.Module):
    """Trainable encoder over the frozen FACodec style code.

    "The style encoder compresses the quantized embedding four times in the
    time dimension and captures the correlation of style information"
    (avg-pool by `pool_stride`, followed by conv blocks).
    """

    def __init__(self, style_code_dim: int, style_dim: int, pool_stride: int = 4):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel_size=pool_stride, stride=pool_stride, ceil_mode=True)
        self.net = nn.Sequential(
            nn.Conv1d(style_code_dim, style_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(style_dim, style_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(style_dim, style_dim, kernel_size=3, padding=1),
        )

    def forward(self, style_code: torch.Tensor) -> torch.Tensor:
        # style_code: (B, T, style_code_dim)
        x = style_code.transpose(1, 2)
        x = self.pool(x)
        x = self.net(x)
        return x.transpose(1, 2)  # (B, T//stride, style_dim)


class StyleSpeakerGRL(nn.Module):
    """Adversarial speaker classifier on avg(s) with a gradient-reversal
    layer, trained only to produce `L_GRL` (Eq. 6): the style encoder is
    pushed to *remove* speaker-identity information from `s`."""

    def __init__(self, style_dim: int, n_speakers: int, lambd: float = 0.1):
        super().__init__()
        self.lambd = lambd
        self.classifier = nn.Sequential(
            nn.Linear(style_dim, style_dim),
            nn.GELU(),
            nn.Linear(style_dim, n_speakers),
        )

    def forward(self, style_repr: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """style_repr: (B, T, D) -> speaker logits (B, n_speakers)."""
        if mask is not None:
            mask_f = mask.unsqueeze(-1).to(style_repr.dtype)
            pooled = (style_repr * mask_f).sum(1) / mask_f.sum(1).clamp(min=1.0)
        else:
            pooled = style_repr.mean(dim=1)
        pooled = grad_reverse(pooled, self.lambd)
        return self.classifier(pooled)
