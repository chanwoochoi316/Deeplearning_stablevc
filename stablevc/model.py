"""StableVC top-level model: wires together the three feature extractors
(content, style, timbre), the content/duration module, the DualAGC flow
matching module, and the vocoder (Figure 2).

Training (per the paper): content and style are extracted from the
*source* waveform; timbre is extracted from a different utterance of the
*same* speaker as the source (so training reconstructs the source speaker's
own voice). The duration/CFM targets are the source mel/durations.

Inference: content comes from the source speaker, style from an unseen
"style prompt" speaker, timbre from a different unseen "timbre prompt"
speaker -- any combination of the two.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import StableVCConfig
from .losses import duration_loss, grl_loss, total_loss
from .modules.content_extractor import ContentExtractor
from .modules.duration import ContentModule, DurationModule, length_regulator
from .modules.flow_matching import FlowMatchingModule
from .modules.style_extractor import FrozenFACodecStyleExtractor, StyleEncoder, StyleSpeakerGRL
from .modules.timbre_extractor import TimbreExtractor
from .modules.vocoder import Vocoder
from .utils import length_to_mask


class StableVC(nn.Module):
    def __init__(self, config: StableVCConfig | None = None):
        super().__init__()
        self.config = config or StableVCConfig()
        c = self.config

        self.content_extractor = ContentExtractor(
            hidden_dim=c.content_ssl_dim, n_clusters=c.n_kmeans_clusters,
            content_dim=c.content_dim, hop_length=c.hop_length,
        )
        self.facodec_style = FrozenFACodecStyleExtractor(c.style_code_dim, c.hop_length)
        self.style_encoder = StyleEncoder(c.style_code_dim, c.style_dim, c.style_pool_stride)
        self.style_grl = StyleSpeakerGRL(c.style_dim, c.n_speakers_for_grl, c.grl_lambda)

        self.timbre_extractor = TimbreExtractor(c.sample_rate, c.n_mels, c.hop_length, c.spk_embed_dim)

        self.content_in_proj = nn.Linear(c.content_dim, c.hidden_dim)
        self.content_module = ContentModule(c.hidden_dim, c.n_heads, c.content_n_layers)
        self.duration_module = DurationModule(
            c.hidden_dim, c.style_dim, c.spk_embed_dim, c.duration_n_layers, c.n_heads
        )

        self.flow_matching = FlowMatchingModule(
            n_mels=c.n_mels, dim=c.hidden_dim, style_dim=c.style_dim, mel_dim=c.n_mels,
            spk_embed_dim=c.spk_embed_dim, n_heads=c.n_heads, n_layers=c.flow_n_layers,
            ffn_mult=c.flow_ffn_mult, sigma_min=c.sigma_min,
        )

        self.vocoder = Vocoder(c.n_mels, c.hop_length)

    # ------------------------------------------------------------------
    def encode_content_style(self, source_waveform: torch.Tensor, source_lengths: torch.Tensor):
        content_out = self.content_extractor(source_waveform, source_lengths)
        style_code = self.facodec_style(source_waveform)
        style_repr = self.style_encoder(style_code)
        return content_out, style_repr

    def encode_timbre(self, reference_waveform: torch.Tensor):
        return self.timbre_extractor(reference_waveform)

    # ------------------------------------------------------------------
    def forward(self, source_waveform: torch.Tensor, source_lengths: torch.Tensor,
                timbre_reference_waveform: torch.Tensor, speaker_ids: torch.Tensor | None = None):
        """One training step: returns the loss dict (Eq. 7)."""
        content_out, style_repr = self.encode_content_style(source_waveform, source_lengths)
        timbre_out = self.encode_timbre(timbre_reference_waveform)
        v_p, mel_ref = timbre_out["v_p"], timbre_out["mel"]

        dedup_mask = length_to_mask(content_out["dedup_lengths"], content_out["content_emb"].size(1))
        content_hidden = self.content_module(
            self.content_in_proj(content_out["content_emb"]), dedup_mask
        )

        pred_log_dur = self.duration_module(content_hidden, style_repr, v_p, dedup_mask)
        l_dur = duration_loss(pred_log_dur, content_out["gt_durations"], dedup_mask)

        # Target mel/frame-level content hidden: ground-truth durations are
        # used to expand the token-level hidden to the frame level during
        # training (teacher forcing), matching the source mel target x1.
        h_frame, frame_lengths = length_regulator(
            content_hidden, content_out["gt_durations"], max_len=content_out["frame_lengths"].max().item()
        )
        target_mel = self.timbre_extractor.mel_extractor(source_waveform)
        min_len = min(h_frame.size(1), target_mel.size(1))
        h_frame, target_mel = h_frame[:, :min_len], target_mel[:, :min_len]
        frame_mask = length_to_mask(
            torch.minimum(frame_lengths, content_out["frame_lengths"]), min_len
        )

        l_cfm = self.flow_matching.compute_cfm_loss(
            target_mel, h_frame, style_repr, mel_ref, v_p, x_mask=frame_mask
        )

        l_grl = torch.tensor(0.0, device=source_waveform.device)
        if speaker_ids is not None:
            logits = self.style_grl(style_repr, mask=None)
            l_grl = grl_loss(logits, speaker_ids)

        loss = total_loss(l_cfm, l_dur, l_grl, self.config.grl_lambda)
        return {"loss": loss, "l_cfm": l_cfm, "l_dur": l_dur, "l_grl": l_grl}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def convert(self, source_waveform: torch.Tensor, source_lengths: torch.Tensor,
                style_reference_waveform: torch.Tensor, timbre_reference_waveform: torch.Tensor,
                n_euler_steps: int | None = None):
        """Zero-shot inference: content from `source`, style from
        `style_reference`, timbre from `timbre_reference` -- any combination
        of unseen speakers (Figure 1)."""
        content_out = self.content_extractor(source_waveform, source_lengths)
        style_code = self.facodec_style(style_reference_waveform)
        style_repr = self.style_encoder(style_code)
        timbre_out = self.encode_timbre(timbre_reference_waveform)
        v_p, mel_ref = timbre_out["v_p"], timbre_out["mel"]

        dedup_mask = length_to_mask(content_out["dedup_lengths"], content_out["content_emb"].size(1))
        content_hidden = self.content_module(
            self.content_in_proj(content_out["content_emb"]), dedup_mask
        )

        pred_log_dur = self.duration_module(content_hidden, style_repr, v_p, dedup_mask)
        durations = torch.round(torch.exp(pred_log_dur)).clamp(min=0).long()
        durations = durations * dedup_mask.long()

        h_frame, frame_lengths = length_regulator(content_hidden, durations)
        frame_mask = length_to_mask(frame_lengths, h_frame.size(1))

        mel = self.flow_matching.sample(
            h_frame, style_repr, mel_ref, v_p,
            n_steps=n_euler_steps or self.config.n_euler_steps, x_mask=frame_mask,
        )
        waveform = self.vocoder(mel)
        return {"mel": mel, "waveform": waveform, "lengths": frame_lengths}
