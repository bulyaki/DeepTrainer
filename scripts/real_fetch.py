"""Explicit, opt-in acquisition of validation fixtures. Never imported by the app."""
import hashlib
import json
import os
from pathlib import Path

import requests

REPO = "EleutherAI/pythia-70m"
CHECKPOINTS = {
    143000: ("de3e4e2d6cbb3b1a51f90fe153ea51fcd8c7c852",
             "737de0ce1e32a9559925b452921cdea0b12d3932133b6b0b70b61a351b9f6272"),
    142000: ("98ed6786d8d131baeb4f687da6a06fbdb9d97bbc",
             "386bcfe7e84859ba1fa1db8cc3d70c83aaaca78742d7b4c4d155cdfe8ffa00d2"),
    141000: ("3235dc7ddba743420f14030f22dbe2d360806993",
             "a93bc7e4603ee15010b345ae0ccd2571b13d2ab1ad7464b8a122e1d68afbe550"),
}


def fetch(root):
    for step, (revision, expected) in CHECKPOINTS.items():
        folder = root / str(step)
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "model.safetensors"):
            dst = folder / name
            url = f"https://huggingface.co/{REPO}/resolve/{revision}/{name}"
            if dst.exists() and name == "model.safetensors":
                with dst.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() == expected:
                        continue
            print(step, name, flush=True)
            part = dst.with_suffix(".part")
            sha = hashlib.sha256()
            with requests.get(url, stream=True, timeout=90) as resp:
                if not resp.ok:
                    raise RuntimeError(f"HTTP {resp.status_code} for {url}")
                with part.open("wb") as out:
                    for chunk in resp.iter_content(1024**2):
                        sha.update(chunk)
                        out.write(chunk)
            if name == "model.safetensors":
                if sha.hexdigest() != expected:
                    raise ValueError(f"Snapshot digest mismatch at {dst}")
            else:
                json.loads(part.read_bytes())
            part.replace(dst)
        (folder / "provenance.json").write_text(json.dumps({
            "source": REPO, "revision": revision, "step": step,
            "licence": "apache-2.0", "licence_source": f"https://huggingface.co/{REPO}",
            "distribution": "excluded",
        }, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    fetch(Path(os.environ["DEEPTRAINER_BUILD_DIR"]) / "real")
