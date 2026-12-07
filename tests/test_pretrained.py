"""Frozen WavLM must fully restore legacy positional weight-norm parameters."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from stablevc.pretrained import load_wavlm_large


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Optional transformers dependency")
class WavLMLoadingTests(unittest.TestCase):
    def checkpoint(self, root):
        from transformers import WavLMConfig, WavLMModel
        config = WavLMConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, conv_dim=(8, 8), conv_stride=(2, 2), conv_kernel=(3, 3),
            num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2,
            num_buckets=8, max_bucket_distance=16)
        model = WavLMModel(config).eval()
        state = {key.replace("parametrizations.weight.original0", "weight_g")
                     .replace("parametrizations.weight.original1", "weight_v"): value
                 for key, value in model.state_dict().items()}
        directory = Path(root) / "wavlm-large"
        directory.mkdir()
        config.save_pretrained(directory)
        torch.save(state, directory / "pytorch_model.bin")
        return model, state, directory

    def test_legacy_weights_restore_identical_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            model, _, _ = self.checkpoint(root)
            waveform = torch.randn(1, 320)
            encoder = load_wavlm_large(root)
            with torch.no_grad():
                expected = model(waveform).last_hidden_state
            torch.testing.assert_close(encoder(waveform), expected, rtol=0, atol=0)

    def test_missing_weight_is_an_error(self):
        with tempfile.TemporaryDirectory() as root:
            _, state, directory = self.checkpoint(root)
            del state["feature_projection.layer_norm.weight"]
            torch.save(state, directory / "pytorch_model.bin")
            with self.assertRaises(RuntimeError):
                load_wavlm_large(root)

    def test_ctc_asr_restores_legacy_weights(self):
        from transformers import HubertConfig, HubertForCTC
        from stablevc.evaluation import load_ctc_asr
        config = HubertConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, conv_dim=(8, 8), conv_stride=(2, 2), conv_kernel=(3, 3),
            num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2, vocab_size=5)
        model = HubertForCTC(config).eval()
        state = {key.replace("parametrizations.weight.original0", "weight_g")
                     .replace("parametrizations.weight.original1", "weight_v"): value
                 for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as root:
            config.save_pretrained(root)
            torch.save(state, Path(root) / "pytorch_model.bin")
            loaded = load_ctc_asr(root, "cpu")
            waveform = torch.randn(1, 320)
            with torch.no_grad():
                torch.testing.assert_close(loaded(waveform).logits, model(waveform).logits, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
