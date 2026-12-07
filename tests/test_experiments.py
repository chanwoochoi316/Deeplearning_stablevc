"""Regression tests for ablations, metric math, and the entire offline suite."""
from __future__ import annotations

import copy
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from stablevc import StableVC, StableVCConfig
from stablevc.data import ReconstructionDataset
from stablevc.evaluation import aligned_pitch_metrics, summarize_scores, word_errors
from stablevc.experiment_io import read_jsonl, write_jsonl
from stablevc.experiments import VARIANTS, evaluation_plan, prepare_cases, variant_config
from stablevc.modules.dualagc import DualAGCAttention
from stablevc.modules.timbre_extractor import MelExtractor
from stablevc.listening import create_pack, summarize_ratings


ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_speaker_prior_is_effective_and_ablatable(self):
        torch.manual_seed(7)
        module = DualAGCAttention(16, 16, 80, 16, 2)
        query, style, mel = torch.randn(1, 5, 16), torch.randn(1, 4, 16), torch.randn(1, 7, 80)
        first, second = torch.randn(1, 16), torch.randn(1, 16)
        a = module(query, style, mel, first)
        b = module(query, style, mel, second)
        self.assertGreater((a - b).abs().max().item(), 1e-5)
        a.sum().backward()
        self.assertGreater(module.vp_proj.weight.grad.abs().sum().item(), 1e-5)
        module.use_timbre_prior = False
        self.assertTrue(torch.equal(module(query, style, mel, first), module(query, style, mel, second)))

    def test_catalog_cli_microphone_and_transcript_matching(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "audio/p1").mkdir(parents=True)
            (root / "text/p1").mkdir(parents=True)
            for mic in [1, 2]:
                sf.write(root / f"audio/p1/p1_001_mic{mic}.flac", np.zeros(16000), 16000)
            (root / "text/p1/p1_001.txt").write_text("Hello world.")
            result = subprocess.run([sys.executable, "scripts/build_eval_catalog.py", "--audio-root",
                str(root / "audio"), "--transcripts-root", str(root / "text"), "--mic-suffix", "_mic1",
                "--speaker-prefix", "vctk:", "--require-text", "--output", str(root / "catalog.jsonl")],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = read_jsonl(root / "catalog.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["speaker"], "vctk:p1")
            self.assertEqual(rows[0]["text"], "Hello world.")

    def test_all_ablation_gradients_and_frame_rates(self):
        base = json.loads((ROOT / "configs/smoke.json").read_text())
        for name in VARIANTS:
            config = variant_config(base, name, "unused")
            config["model"].update(mel_sample_rate=22050, mel_hop_length=256,
                mel_n_fft=1024, mel_win_length=1024, mel_fmax=8000, mel_convention="hifigan")
            torch.manual_seed(1)
            model = StableVC(StableVCConfig(**config["model"]))
            source = torch.randn(2, 6400) * 0.05
            reference = source[:, None].repeat(1, 2, 1)
            out = model(source, torch.tensor([6400, 6400]), reference, torch.tensor([0, 1]))
            self.assertTrue(torch.isfinite(out["loss"]), name)
            out["loss"].backward()
            self.assertGreater(model.flow_matching.out_proj.weight.grad.abs().sum().item(), 0)
            if name == "no_grl":
                self.assertEqual(out["l_grl"].item(), 0)
            if name == "no_duration":
                self.assertEqual(out["l_dur"].item(), 0)
                content = model.content_extractor(source, torch.tensor([6400, 6400]))
                self.assertTrue(torch.equal(content["dedup_lengths"], content["frame_lengths"]))
                model.eval()
                converted = model.convert(source, torch.tensor([6400, 6400]), source, reference, 1)
                expected = model.timbre_extractor.mel_extractor.output_lengths(torch.tensor([6400, 6400]))
                self.assertTrue(torch.equal(converted["lengths"], expected))
            if name == "no_gate":
                self.assertFalse(model.flow_matching.blocks[0].dual_agc.use_style_gate)

    def test_hifigan_mel_matches_reference_frontend(self):
        import librosa
        waveform = torch.randn(1, 8000) * 0.05
        module = MelExtractor(sample_rate=22050, n_mels=80, hop_length=256,
            win_length=1024, n_fft=1024, fmax=8000, convention="hifigan")
        output = module(waveform)[0].numpy()
        padded = np.pad(waveform[0].numpy(), (384, 384), mode="reflect")
        spectrum = librosa.stft(padded, n_fft=1024, hop_length=256, win_length=1024, center=False)
        magnitude = np.sqrt(spectrum.real**2 + spectrum.imag**2 + 1e-9)
        basis = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=80, fmax=8000)
        reference = np.log(np.maximum(basis @ magnitude, 1e-5)).T
        np.testing.assert_allclose(output, reference, atol=2e-5, rtol=2e-5)

    def test_metric_math_and_missing_pitch(self):
        self.assertEqual(word_errors("Hello, brave world!", "hello world"), (1, 3))
        self.assertEqual(word_errors("a", "b c"), (2, 1))
        values = np.linspace(100, 250, 30)
        scores = aligned_pitch_metrics(values, values)
        self.assertAlmostEqual(scores["corr"], 1)
        self.assertEqual(scores["rmse_hz"], 0)
        self.assertIsNone(aligned_pitch_metrics([np.nan], values)["corr"])
        summary = summarize_scores([
            {"word_errors": 1, "reference_words": 2, "elapsed_seconds": 1, "duration_seconds": 2},
            {"word_errors": 0, "reference_words": 8, "elapsed_seconds": 1, "duration_seconds": 8}], ["wer", "rtf"])
        self.assertEqual(summary["wer_percent"], 10)
        self.assertEqual(summary["rtf"], 0.2)

    def test_source_reference_ablation_uses_exact_source(self):
        with tempfile.TemporaryDirectory() as temp:
            audio = Path(temp) / "audio.wav"
            sf.write(audio, np.random.default_rng(4).normal(0, 0.05, 16000), 16000)
            data = ReconstructionDataset([{"audio": str(audio), "speaker": "s"}], {"s": 0},
                                         crop_seconds=0.2, reference_mode="source")
            item = data[0]
            self.assertTrue(torch.equal(item["source"], item["reference"][0]))

    def test_pairing_and_listening_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ["source", "timbre1", "timbre2", "style", "train"]:
                sf.write(root / (name + ".wav"), np.zeros(3200), 16000)
            write_jsonl(root / "sources.jsonl", [{"audio": "source.wav", "speaker": "source", "text": "hello"}])
            write_jsonl(root / "timbres.jsonl", [{"audio": f"timbre{i}.wav", "speaker": "target"} for i in [1, 2]])
            write_jsonl(root / "styles.jsonl", [{"audio": "style.wav", "speaker": "style", "style": "happy"}])
            write_jsonl(root / "train.jsonl", [{"audio": "train.wav", "speaker": "train"}])
            prepare_cases(root / "sources.jsonl", root / "timbres.jsonl", root / "styles.jsonl",
                          root / "train.jsonl", root / "eval", samples=1)
            row = read_jsonl(root / "eval/main_style.jsonl")[0]
            self.assertEqual(len({row[k] for k in ["source_speaker", "style_speaker", "timbre_speaker"]}), 3)
            row["generated"] = str(root / "source.wav")
            write_jsonl(root / "results.jsonl", [row])
            ratings = create_pack({"full": root / "results.jsonl", "baseline": root / "results.jsonl"}, root / "listening", listeners=2)
            with ratings.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            for rating in rows:
                rating.update(nmos="4", smos_p="3", smos_s="5")
            with ratings.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            summary = summarize_ratings(ratings, root / "listening/PRIVATE_key.jsonl", root / "mos.json")
            self.assertEqual(len(summary), 6)
            self.assertTrue(all(row["utterances"] == 1 for row in summary))

    def test_offline_full_suite(self):
        from stablevc.experiments import train_suite, evaluate_suite
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = json.loads((ROOT / "configs/smoke.json").read_text())
            config["training"].update(max_steps=1, validate_every=1, save_every=1)
            base = root / "base.json"
            base.write_text(json.dumps(config))
            signal = np.sin(np.arange(6400) * 2 * np.pi * 180 / 16000).astype(np.float32) * 0.1
            for name in ["source", "style", "timbre"]:
                sf.write(root / (name + ".wav"), signal, 16000)
            case = {"id": "test", "source": str(root / "source.wav"), "style": str(root / "style.wav"),
                    "timbre": [str(root / "timbre.wav")], "text": "test"}
            write_jsonl(root / "cases.jsonl", [case])
            suite = {"base_config": str(base), "checkpoint_root": str(root / "checkpoints"),
                     "output_root": str(root / "results"), "device": "cpu", "warmup": 0,
                     "evaluation": {"main_vc": str(root / "cases.jsonl"), "main_style": str(root / "cases.jsonl")},
                     "metrics": ["pitch", "rtf"]}
            self.assertEqual(len(evaluation_plan(suite)), 12)
            train_suite(suite)
            rows = evaluate_suite(suite, allow_smoke=True)
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(row["smoke_test"] for row in rows))
            self.assertTrue((root / "results/tables.csv").is_file())
            # Smoke outputs must not accidentally be reported as real metrics.
            with self.assertRaisesRegex(ValueError, "smoke checkpoint"):
                evaluate_suite(suite, allow_smoke=False, overwrite=True)


if __name__ == "__main__":
    unittest.main()
