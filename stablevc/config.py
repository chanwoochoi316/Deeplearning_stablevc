from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StableVCConfig:
    # Mel / acoustic
    n_mels: int = 80
    hop_length: int = 320
    sample_rate: int = 16000
    # Input encoders always use 16 kHz. Acoustic output may match a 22.05 kHz
    # HiFi-GAN checkpoint; content hop and mel hop are independent.
    mel_sample_rate: int = 16000
    mel_hop_length: int = 320
    mel_n_fft: int = 1280
    mel_win_length: int = 1280
    mel_fmin: float = 0.0
    mel_fmax: float | None = None
    mel_convention: str = "torchaudio"

    # Content (WavLM + K-means)
    content_ssl_dim: int = 1024          # WavLM hidden size
    n_kmeans_clusters: int = 1024
    content_dim: int = 192               # dim of content token embedding

    # Style (FACodec style code + style encoder)
    style_code_dim: int = 256            # factorized codec style subspace dim
    style_dim: int = 192                 # style representation dim (s)
    style_pool_stride: int = 4           # "compresses 4 times in the time dimension"

    # Timbre (mel + speaker verification prior)
    spk_embed_dim: int = 256             # v_p, global speaker embedding from SV model

    # Shared transformer width
    hidden_dim: int = 192
    n_heads: int = 2

    # Content module (DiT blocks encoding disentangled content)
    content_n_layers: int = 6

    # Duration module
    duration_n_layers: int = 2

    # Flow matching module (DiT blocks w/ DualAGC)
    flow_n_layers: int = 12
    flow_ffn_mult: int = 4

    # Conditional flow matching
    sigma_min: float = 1e-4
    n_euler_steps: int = 10

    # Training objective
    grl_lambda: float = 0.1
    n_speakers_for_grl: int = 2500       # size of speaker classifier head

    use_timbre_prior: bool = True
    use_style_gate: bool = True
    use_duration: bool = True
    max_generated_seconds: float = 60.0
