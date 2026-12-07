"""Linguistic content extraction: frozen WavLM -> K-means quantization
(1024 clusters) -> deduplication of adjacent repeated tokens -> embedding
lookup with the corresponding K-means centroid.

This mirrors Yao et al. 2024 as described in the StableVC paper: the content
extractor itself is frozen; only the duration re-prediction (handled in
`duration.py`) is trainable.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FrozenWavLMBackbone(nn.Module):
    """Thin wrapper around a pretrained WavLM encoder.

    A real checkpoint (e.g. microsoft/wavlm-large) can be plugged in by
    passing an `encoder_fn(waveform) -> (B, T, C)` callable; this keeps the
    rest of the architecture decoupled from the specific HF/torchaudio API.
    If no backbone is supplied, a lightweight conv stack with a matching
    output shape is used so the rest of the pipeline is runnable/testable
    without downloading the pretrained weights.
    """

    def __init__(self, hidden_dim: int, hop_length: int = 320):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hop_length = hop_length
        self._external_encoder = None

        # Fallback stand-in encoder (frozen, random init) matching WavLM's
        # ~hop_length-strided frame rate, so the module is runnable without
        # the real pretrained checkpoint.
        self._fallback = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=10, stride=5, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=4, padding=1),
            nn.GELU(),
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def set_external_encoder(self, encoder_fn):
        """Inject a real pretrained WavLM forward function."""
        self._external_encoder = encoder_fn

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: (B, T_wav) -> (B, T_frame, hidden_dim)"""
        if self._external_encoder is not None:
            return self._external_encoder(waveform)
        x = self._fallback(waveform.unsqueeze(1))
        return x.transpose(1, 2)


class KMeansQuantizer(nn.Module):
    """Frozen K-means codebook over WavLM features -> discrete token ids."""

    def __init__(self, n_clusters: int, feat_dim: int):
        super().__init__()
        self.n_clusters = n_clusters
        centroids = torch.randn(n_clusters, feat_dim)
        self.register_buffer("centroids", centroids)

    def load_centroids(self, centroids: torch.Tensor):
        assert centroids.shape == self.centroids.shape
        self.centroids.copy_(centroids)

    @torch.no_grad()
    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (B, T, C) -> token ids (B, T) via nearest centroid."""
        dist = torch.cdist(feats, self.centroids.unsqueeze(0).expand(feats.size(0), -1, -1))
        return dist.argmin(dim=-1)


def deduplicate_tokens(token_ids: torch.Tensor, lengths: torch.Tensor):
    """Merge consecutive repeated tokens.

    Args:
        token_ids: (B, T) long tensor of frame-level token ids.
        lengths: (B,) valid length per sample.

    Returns:
        dedup_ids: (B, T) padded with 0, dedup_lengths: (B,),
        gt_durations: (B, T) ground-truth run-length (number of repeated
            frames collapsed into this token) used to train the duration
            module, gt_durations padded with 0.
    """
    batch_ids, batch_durs = [], []
    max_len = 0
    for b in range(token_ids.size(0)):
        seq = token_ids[b, : lengths[b]].tolist()
        ids, durs = [], []
        for tok in seq:
            if ids and ids[-1] == tok:
                durs[-1] += 1
            else:
                ids.append(tok)
                durs.append(1)
        batch_ids.append(ids)
        batch_durs.append(durs)
        max_len = max(max_len, len(ids))

    dedup_lengths = torch.tensor([len(x) for x in batch_ids], device=token_ids.device)
    dedup_ids = token_ids.new_zeros(token_ids.size(0), max_len)
    gt_durations = token_ids.new_zeros(token_ids.size(0), max_len)
    for b, (ids, durs) in enumerate(zip(batch_ids, batch_durs)):
        if ids:
            dedup_ids[b, : len(ids)] = torch.tensor(ids, device=token_ids.device)
            gt_durations[b, : len(durs)] = torch.tensor(durs, device=token_ids.device)
    return dedup_ids, dedup_lengths, gt_durations


class ContentExtractor(nn.Module):
    """WavLM -> K-means token id -> dedup -> centroid embedding.

    Output `content_dim`-wide embeddings of the *deduplicated* token
    sequence, plus the ground-truth per-token duration (run length) that the
    duration module is trained to re-predict.
    """

    def __init__(self, hidden_dim: int, n_clusters: int, content_dim: int, hop_length: int = 320,
                 deduplicate: bool = True):
        super().__init__()
        self.backbone = FrozenWavLMBackbone(hidden_dim, hop_length)
        self.quantizer = KMeansQuantizer(n_clusters, hidden_dim)
        self.deduplicate = deduplicate
        # Embedding initialized from (and tied to, via `sync_embedding_to_centroids`)
        # the K-means centroids -- "replace them with the corresponding
        # K-means embeddings".
        self.embedding = nn.Embedding(n_clusters, content_dim)
        self.embedding.weight.requires_grad_(False)
        if content_dim == hidden_dim:
            self.sync_embedding_to_centroids()

    def sync_embedding_to_centroids(self):
        with torch.no_grad():
            self.embedding.weight.copy_(self.quantizer.centroids)

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor, wav_lengths: torch.Tensor):
        feats = self.backbone(waveform)  # (B, T, C)
        frame_lengths = (wav_lengths.float() / self.backbone.hop_length).long().clamp(max=feats.size(1))
        token_ids = self.quantizer(feats)  # (B, T)
        if self.deduplicate:
            dedup_ids, dedup_lengths, gt_durations = deduplicate_tokens(token_ids, frame_lengths)
        else:
            dedup_ids, dedup_lengths = token_ids, frame_lengths
            gt_durations = (torch.arange(token_ids.size(1), device=token_ids.device)[None]
                            < frame_lengths[:, None]).long()
        content_emb = self.embedding(dedup_ids)  # (B, T', content_dim)
        return {
            "content_emb": content_emb,
            "dedup_ids": dedup_ids,
            "dedup_lengths": dedup_lengths,
            "gt_durations": gt_durations,
            "frame_lengths": frame_lengths,
        }
