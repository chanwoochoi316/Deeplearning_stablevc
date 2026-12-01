"""GPU smoke test: run one training step and one zero-shot conversion on
CUDA to confirm the architecture runs correctly on an actual GPU (not just
CPU shape checks)."""
import time

import torch

from stablevc import StableVC, StableVCConfig


def make_config():
    return StableVCConfig(
        n_mels=80, hop_length=320, sample_rate=16000,
        content_ssl_dim=128, n_kmeans_clusters=64, content_dim=128,
        style_code_dim=128, style_dim=128, style_pool_stride=4,
        spk_embed_dim=128, hidden_dim=128, n_heads=4,
        content_n_layers=4, duration_n_layers=2,
        flow_n_layers=6, flow_ffn_mult=4,
        n_euler_steps=10, n_speakers_for_grl=100,
    )


def main():
    assert torch.cuda.is_available(), "CUDA not available"
    device = torch.device("cuda")
    print("device:", torch.cuda.get_device_name(0))

    torch.manual_seed(0)
    model = StableVC(make_config()).to(device)

    b, wav_len = 4, 16000 * 3
    source = torch.randn(b, wav_len, device=device)
    lengths = torch.full((b,), wav_len, device=device)
    timbre_ref = torch.randn(b, wav_len, device=device)
    speaker_ids = torch.randint(0, 100, (b,), device=device)

    model.train()
    t0 = time.time()
    out = model(source, lengths, timbre_ref, speaker_ids)
    out["loss"].backward()
    torch.cuda.synchronize()
    print("train step ok in %.3fs" % (time.time() - t0), {k: v.item() for k, v in out.items()})

    model.eval()
    style_ref = torch.randn(1, 16000 * 2, device=device)
    timbre_ref2 = torch.randn(1, 16000 * 2, device=device)
    source2 = torch.randn(1, 16000 * 2, device=device)
    lengths2 = torch.tensor([16000 * 2], device=device)

    t0 = time.time()
    with torch.no_grad():
        conv = model.convert(source2, lengths2, style_ref, timbre_ref2)
    torch.cuda.synchronize()
    print("convert ok in %.3fs" % (time.time() - t0), "mel:", conv["mel"].shape, "wav:", conv["waveform"].shape)
    print("max mem allocated: %.1f MiB" % (torch.cuda.max_memory_allocated() / 1024**2))
    print("OK")


if __name__ == "__main__":
    main()
