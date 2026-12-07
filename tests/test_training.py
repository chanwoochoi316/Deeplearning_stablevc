"""Runner integration tests: real audio ingestion and exact CPU resume."""
from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from stablevc.data import ReconstructionDataset, load_crop, read_manifest
from stablevc.training import train


class TestFrozenEncoder(torch.nn.Module):
    def __init__(self, width, pooled=False):
        super().__init__()
        self.conv = torch.nn.Conv1d(1, width, kernel_size=320, stride=320)
        self.dropout = torch.nn.Dropout(0.5)
        self.pooled = pooled

    def forward(self, waveform):
        output = self.dropout(self.conv(waveform.unsqueeze(1))).transpose(1, 2)
        return output.mean(1) if self.pooled else output


def build_test_encoders(config, device, settings):
    """Synthetic frozen adapters ONLY for testing the real-data runner branch."""
    torch.manual_seed(123)
    return {name: TestFrozenEncoder(width, name == "speaker").to(device).eval().requires_grad_(False)
            for name, width in [("content", config.content_ssl_dim),
                                ("style", config.style_code_dim), ("speaker", config.spk_embed_dim)]}


def build_test_vocoder(config, device, settings):
    def generate(mel):
        return mel.mean(-1).tanh().repeat_interleave(config.mel_hop_length, dim=1)
    return generate


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_seek_matches_full_decode(self):
        with tempfile.TemporaryDirectory() as temporary:
            generator = np.random.default_rng(3)
            audio = generator.normal(0, 0.1, (160000, 2)).astype(np.float32)
            for extension in ["wav", "flac"]:
                path = str(Path(temporary) / ("audio." + extension))
                sf.write(path, audio, 16000)
                full, _ = sf.read(path, dtype="float32", always_2d=True)
                full = torch.from_numpy(full).mean(1)
                for seed in [0, 10, 300]:
                    rng = random.Random(seed)
                    start = rng.randint(0, len(full) - 32000)
                    actual = load_crop(path, 32000, 16000, random.Random(seed))
                    self.assertTrue(torch.equal(actual, full[start:start + 32000]))

    def test_resume_matches_uninterrupted_across_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = Path(__file__).resolve().parents[1] / "configs/smoke.json"
            config = json.loads(config_path.read_text())
            config["training"].update(gradient_accumulation_steps=3, validate_every=1)
            continuous = copy.deepcopy(config)
            continuous["training"]["output_dir"] = str(root / "continuous")
            full_path = train(continuous)
            staged = copy.deepcopy(config)
            staged["training"].update(output_dir=str(root / "resumed"), max_steps=2)
            staged_path = train(staged)
            staged["training"]["max_steps"] = 4
            resumed_path = train(staged, resume=staged_path)
            full = torch.load(full_path, weights_only=False)
            resumed = torch.load(resumed_path, weights_only=False)
            self.assertEqual(full["step"], resumed["step"])
            self.assertEqual(full["epoch"], resumed["epoch"])
            self.assertEqual(full["next_batch"], resumed["next_batch"])
            for name, value in full["model"].items():
                self.assertTrue(torch.equal(value, resumed["model"][name]), name)
            self.assertEqual(full["best_loss"], resumed["best_loss"])
            self.assertEqual(full["scheduler"], resumed["scheduler"])
            for state_id, state in full["optimizer"]["state"].items():
                for name, value in state.items():
                    self.assertTrue(torch.equal(value, resumed["optimizer"]["state"][state_id][name]))
            # A real gradient update reached the flow network.
            initial = copy.deepcopy(config)
            initial["training"].update(output_dir=str(root / "initial"), max_steps=1)
            initial_state = torch.load(train(initial), weights_only=False)
            self.assertFalse(torch.equal(initial_state["model"]["flow_matching.out_proj.weight"],
                                         full["model"]["flow_matching.out_proj.weight"]))
            staged["training"]["gradient_accumulation_steps"] = 1
            with self.assertRaisesRegex(ValueError, "Resume configuration"):
                train(staged, resume=resumed_path)

    def test_audio_pairing_resampling_and_short_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            # Each file has a distinct constant value, making exclusion of the
            # source and same-speaker reference selection directly observable.
            for speaker in range(2):
                for utterance in range(3):
                    name = f"{speaker}_{utterance}.wav"
                    value = 0.1 * (speaker * 3 + utterance + 1)
                    sf.write(root / name, np.full((8000, 2), value, dtype=np.float32), 8000,
                             subtype="FLOAT")
                    rows.append({"audio": name, "speaker": str(speaker)})
            manifest = root / "audio.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            dataset = ReconstructionDataset(read_manifest(manifest), {"0": 0, "1": 1},
                                            crop_seconds=0.2, reference_seconds=0.1, n_references=2)
            item = dataset[0]
            self.assertEqual(item["source"].shape, (3200,))
            self.assertEqual(item["reference"].shape, (2, 1600))
            self.assertEqual(item["speaker_ids"], 0)
            self.assertAlmostEqual(item["source"][100].item(), 0.1, places=3)
            values = sorted([item["reference"][0, 100].item(), item["reference"][1, 100].item()])
            np.testing.assert_allclose(values, [0.2, 0.3], atol=1e-3)
            self.assertTrue(torch.equal(item["reference"], dataset[0]["reference"]))
            too_long = ReconstructionDataset(read_manifest(manifest), {"0": 0, "1": 1},
                                             crop_seconds=2, reference_seconds=0.1, n_references=2)
            with self.assertRaisesRegex(ValueError, "shorter"):
                too_long[0]

    def test_manifest_kmeans_and_real_data_training_cli(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generator = np.random.default_rng(12)
            for speaker in range(2):
                directory = root / "audio" / str(speaker)
                directory.mkdir(parents=True)
                for i in range(6):
                    sf.write(directory / f"{i}.wav", generator.normal(0, 0.1, 4000), 16000)

            def cli(*args):
                result = subprocess.run([sys.executable, *args], cwd=repo, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            cli("scripts/prepare_manifest.py", "--audio-root", str(root / "audio"),
                "--output-dir", str(root / "manifests"), "--min-seconds", "0.2")
            train_rows = read_manifest(root / "manifests/train.jsonl")
            val_rows = read_manifest(root / "manifests/val.jsonl")
            self.assertFalse({r["audio"] for r in train_rows} & {r["audio"] for r in val_rows})
            config = json.loads((repo / "configs/smoke.json").read_text())
            config["smoke_test"] = False
            config["data"] = {"train_manifest": str(root / "manifests/train.jsonl"),
                              "val_manifest": str(root / "manifests/val.jsonl"),
                              "crop_seconds": 0.2, "reference_seconds": 0.1, "n_references": 2}
            config["pretrained"] = {"factory": "tests.test_training:build_test_encoders",
                                    "vocoder_factory": "tests.test_training:build_test_vocoder",
                                    "centroids": str(root / "centroids.pt")}
            config["training"].update(output_dir=str(root / "run"), max_steps=1, max_val_batches=1)
            path = root / "config.json"
            path.write_text(json.dumps(config))
            cli("scripts/fit_kmeans.py", "--config", str(path), "--max-utterances", "0",
                "--frames-per-utterance", "10", "--batch-frames", "32")
            centroid = torch.load(root / "centroids.pt", weights_only=True)
            self.assertEqual(centroid.shape, (16, 32))
            cli("scripts/experiments.py", "preflight", "--config", str(path),
                "--output-dir", str(root / "preflight"))
            cli("scripts/train.py", "--config", str(path))
            state = torch.load(root / "run/last.pt", weights_only=False)
            self.assertEqual(state["step"], 1)
            self.assertTrue(torch.equal(centroid, state["model"]["content_extractor.embedding.weight"]))
            self.assertTrue((root / "run/best.pt").is_file())
            case = {"id": "real_branch", "source": train_rows[0]["audio"],
                    "style": val_rows[0]["audio"], "timbre": [val_rows[1]["audio"]], "text": "test"}
            cases = root / "cases.jsonl"
            cases.write_text(json.dumps(case) + "\n")
            cli("scripts/experiments.py", "convert", "--checkpoint", str(root / "run/best.pt"),
                "--cases", str(cases), "--output-dir", str(root / "converted"), "--warmup", "0")
            cli("scripts/experiments.py", "score", "--results", str(root / "converted/results.jsonl"),
                "--metrics", "rtf")
            self.assertTrue((root / "converted/summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
