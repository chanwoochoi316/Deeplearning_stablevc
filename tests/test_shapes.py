"""Smoke test: random waveforms through a full training step and a full
zero-shot conversion, checking shapes and that losses are finite. This does
not check audio quality -- it only verifies the architecture is wired
correctly end to end (it uses the frozen random-init fallback encoders, not
real pretrained WavLM/FACodec/speaker-verification/HiFi-GAN checkpoints).
"""
import torch

from stablevc import StableVC, StableVCConfig


def make_config():
    # Small dims so the smoke test runs fast on CPU.
    return StableVCConfig(
        n_mels=80, hop_length=320, sample_rate=16000,
        content_ssl_dim=64, n_kmeans_clusters=32, content_dim=64,
        style_code_dim=64, style_dim=64, style_pool_stride=4,
        spk_embed_dim=64, hidden_dim=64, n_heads=2,
        content_n_layers=2, duration_n_layers=1,
        flow_n_layers=2, flow_ffn_mult=2,
        n_euler_steps=2, n_speakers_for_grl=10,
    )


def test_training_step():
    torch.manual_seed(0)
    model = StableVC(make_config())
    model.train()

    b, wav_len = 2, 16000 * 2  # 2 seconds @ 16kHz
    source = torch.randn(b, wav_len)
    lengths = torch.tensor([wav_len, wav_len - 4000])
    timbre_ref = torch.randn(b, wav_len)
    speaker_ids = torch.tensor([0, 1])

    out = model(source, lengths, timbre_ref, speaker_ids)
    assert torch.isfinite(out["loss"])
    for k in ("l_cfm", "l_dur", "l_grl"):
        assert torch.isfinite(out[k]), f"{k} is not finite: {out[k]}"
    out["loss"].backward()
    print({k: v.item() for k, v in out.items()})


def test_inference():
    torch.manual_seed(0)
    model = StableVC(make_config())
    model.eval()

    b, wav_len = 1, 16000 * 2
    source = torch.randn(b, wav_len)
    lengths = torch.tensor([wav_len])
    style_ref = torch.randn(b, 16000)
    timbre_ref = torch.randn(b, 16000)

    out = model.convert(source, lengths, style_ref, timbre_ref)
    assert out["mel"].shape[-1] == model.config.n_mels
    assert out["waveform"].dim() == 2
    print("mel shape:", out["mel"].shape, "wav shape:", out["waveform"].shape)


if __name__ == "__main__":
    test_training_step()
    test_inference()
    print("OK")
