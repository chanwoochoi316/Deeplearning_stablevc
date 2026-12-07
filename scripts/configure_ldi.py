"""Configure shared model paths and the WavLM-only UniSpeech dependency path.

Run from the server project root after cloning external/UniSpeech.
No downloads, conda installation, training, or shared dataset modifications.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


def configure(project, model_root):
    for filename in ["train.json", "experiments.json", "metric_settings.json"]:
        path = project / "configs" / filename
        config = json.loads(path.read_text())
        if filename == "train.json":
            config["pretrained"]["directory"] = str(model_root)
            config["pretrained"]["centroids"] = str(model_root / "kmeans/centroids.pt")
        elif filename == "experiments.json":
            config["metric_settings"]["pretrained_directory"] = str(model_root)
        else:
            config["pretrained_directory"] = str(model_root)
        path.write_text(json.dumps(config, indent=2) + "\n")
        print(f"Configured {path}")


def patch_unispeech(path):
    marker = "# StableVC: lazy legacy backend and shared s3prl cache"
    original = path.read_text()
    if marker in original:
        print(f"Already configured: {path}")
        return
    legacy_import = "from .utils import UpstreamExpert"
    hub_load = "self.feature_extract = torch.hub.load('s3prl/s3prl', feat_type)"
    if original.count(legacy_import) != 1 or original.count(hub_load) != 1:
        raise ValueError("UniSpeech source differs from the inspected version; refusing an unsafe patch")
    replacement = '''class UpstreamExpert:
    # Only constructed by the optional legacy fairseq checkpoint backend.
    def __new__(cls, *args, **kwargs):
        from .utils import UpstreamExpert as LegacyUpstreamExpert
        return LegacyUpstreamExpert(*args, **kwargs)
'''
    loader = '''from s3prl import hub as s3prl_hub
                from s3prl.util.download import set_dir
                cache_root = __import__("os").environ.get("HF_HUB_CACHE")
                if cache_root:
                    set_dir(__import__("os").path.join(cache_root, "s3prl"))
                self.feature_extract = getattr(s3prl_hub, feat_type)()'''
    updated = marker + "\n" + original.replace(legacy_import, replacement).replace(hub_load, loader)
    ast.parse(updated)
    backup = path.with_suffix(path.suffix + ".stablevc.bak")
    if not backup.exists():
        backup.write_text(original)
    path.write_text(updated)
    print(f"Configured {path}; original backup: {backup}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path("/data1/shared/cache/huggingface/hub"))
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    project, root = args.project.resolve(), args.model_root.resolve()
    target = project / "external/UniSpeech/downstreams/speaker_verification/models/ecapa_tdnn.py"
    if not target.is_file():
        raise FileNotFoundError(f"Clone external/UniSpeech first: {target}")
    # Validate/apply the tightly scoped compatibility patch before editing configs.
    patch_unispeech(target)
    configure(project, root)


if __name__ == "__main__":
    main()
