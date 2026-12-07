"""HiFi-GAN vocoder interface: mel-spectrogram -> waveform.

Trained independently of StableVC (per the paper and Figure 2, shown with a
dotted border: "Independent training"). This wrapper lets a real pretrained
HiFi-GAN generator be injected; a frozen random-init transposed-conv stack
with a matching upsampling factor stands in otherwise, purely so the full
pipeline is runnable end-to-end without the external checkpoint.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Vocoder(nn.Module):
    def __init__(self, n_mels: int = 80, hop_length: int = 320):
        super().__init__()
        self.hop_length = hop_length
        self._external_generator = None

        # Fallback: 4 transposed-conv stages with strides multiplying to
        # `hop_length` (5*4*4*4 = 320), matching the paper's hop size.
        self._fallback = nn.Sequential(
            nn.ConvTranspose1d(n_mels, 256, kernel_size=10, stride=5, padding=3),
            nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(256, 128, kernel_size=8, stride=4, padding=2),
            nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(128, 64, kernel_size=8, stride=4, padding=2),
            nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(64, 1, kernel_size=4, stride=4, padding=0),
            nn.Tanh(),
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def set_external_generator(self, generator_fn):
        self._external_generator = generator_fn

    @torch.no_grad()
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: (B, T, n_mels) -> waveform (B, T * hop_length)."""
        if self._external_generator is not None:
            return self._external_generator(mel)
        wav = self._fallback(mel.transpose(1, 2))
        # The fallback is only a shape test stand-in. Support either acoustic
        # hop and remove transposed-convolution edge length discrepancies.
        wav = F.interpolate(wav, size=mel.size(1) * self.hop_length, mode="linear", align_corners=False)
        return wav.squeeze(1)
