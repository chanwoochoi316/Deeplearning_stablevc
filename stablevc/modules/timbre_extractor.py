"""Timbre modeling inputs: mel-spectrogram extraction from the reference
waveform(s), and a frozen speaker-verification model providing a global
speaker embedding `v_p` used as a timbre prior inside DualAGC's timbre
attention (stabilizes fine-grained timbre modeling).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio
import torch.nn.functional as F


class MelExtractor(nn.Module):
    def __init__(self, sample_rate: int = 16000, n_mels: int = 80, hop_length: int = 320,
                 win_length: int = 1280, n_fft: int = 1280, input_sample_rate: int | None = None,
                 fmin: float = 0.0, fmax: float | None = None, convention: str = "torchaudio"):
        super().__init__()
        if convention not in {"torchaudio", "hifigan"}:
            raise ValueError("Unknown mel convention")
        self.sample_rate = sample_rate
        self.input_sample_rate = input_sample_rate or sample_rate
        self.hop_length, self.n_fft, self.win_length = hop_length, n_fft, win_length
        self.convention = convention
        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer("basis", torchaudio.functional.melscale_fbanks(
            n_fft // 2 + 1, fmin, fmax or sample_rate / 2, n_mels, sample_rate,
            norm="slaney", mel_scale="slaney"))
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            power=1.0,
            f_min=fmin, f_max=fmax,
        )

    def output_lengths(self, lengths):
        lengths = lengths * self.sample_rate // self.input_sample_rate
        return lengths // self.hop_length + (1 if self.convention == "torchaudio" else 0)

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: (B, T_wav) -> log-mel (B, T_frame, n_mels)."""
        if self.sample_rate != self.input_sample_rate:
            waveform = torchaudio.functional.resample(waveform, self.input_sample_rate, self.sample_rate)
        if self.convention == "hifigan":
            padding = (self.n_fft - self.hop_length) // 2
            waveform = F.pad(waveform.unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
            spectrum = torch.stft(waveform, self.n_fft, self.hop_length, self.win_length,
                                  self.window, center=False, return_complex=True)
            magnitude = (spectrum.real.pow(2) + spectrum.imag.pow(2) + 1e-9).sqrt()
            mel = torch.matmul(self.basis.T, magnitude)
        else:
            mel = self.mel(waveform)  # (B, n_mels, T_frame)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return mel.transpose(1, 2)


class FrozenSpeakerVerificationModel(nn.Module):
    """Wrapper around a pretrained speaker-verification model (e.g. the
    WavLM-TDCNN model used for the SECS metric), producing a single global
    embedding `v_p` per utterance. A real checkpoint can be injected through
    `set_external_encoder`; a frozen random-init fallback is provided so the
    rest of the pipeline is runnable without it.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self._external_encoder = None
        self._fallback = nn.Sequential(
            nn.Conv1d(1, embed_dim, kernel_size=10, stride=5, padding=3),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def set_external_encoder(self, encoder_fn):
        self._external_encoder = encoder_fn

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: (B, T_wav) -> (B, embed_dim)."""
        if self._external_encoder is not None:
            emb = self._external_encoder(waveform)
        else:
            emb = self._fallback(waveform.unsqueeze(1)).squeeze(-1)
        return torch.nn.functional.normalize(emb, dim=-1)


class TimbreExtractor(nn.Module):
    """Bundles the mel extractor and the frozen speaker-verification prior."""

    def __init__(self, sample_rate: int, n_mels: int, hop_length: int, spk_embed_dim: int,
                 mel_config=None):
        super().__init__()
        self.mel_extractor = (MelExtractor(**mel_config) if mel_config
                              else MelExtractor(sample_rate, n_mels, hop_length))
        self.speaker_verification = FrozenSpeakerVerificationModel(spk_embed_dim)

    def forward(self, reference_waveform: torch.Tensor):
        if reference_waveform.ndim == 3:
            # (B, references, samples): extract each independently to avoid
            # spectral artifacts at waveform concatenation boundaries.
            b, r, n = reference_waveform.shape
            flat = reference_waveform.reshape(b * r, n)
            mels = self.mel_extractor(flat)
            embeddings = self.speaker_verification(flat).reshape(b, r, -1)
            return {"mel": mels.reshape(b, r * mels.size(1), -1),
                    "v_p": torch.nn.functional.normalize(embeddings.mean(1), dim=-1)}
        mel = self.mel_extractor(reference_waveform)      # p: (B, T, n_mels)
        v_p = self.speaker_verification(reference_waveform)  # (B, spk_embed_dim)
        return {"mel": mel, "v_p": v_p}
