"""Check an offline candidate against a separately trusted build.json before copying it."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deeptrainer.common import file_sha


def verify(candidate, manifest, expected_digest, *, developer=False):
    if file_sha(manifest) != expected_digest:
        raise ValueError("Build manifest differs from the trusted digest")
    record = json.loads(manifest.read_bytes())
    if not developer and not (record["verified_signature"] and record.get("publisher")):
        raise ValueError("Public installation requires a verified publisher")
    root = candidate.resolve(strict=True)
    files = record["file_sha256"]
    if not files or root.name != record["product"]:
        raise ValueError("Unexpected product or empty inventory")
    observed = {}
    links = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            if not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"Link leaves package: {name}")
            links[name] = path.readlink().as_posix()
        elif path.is_file():
            observed[name] = file_sha(path)
    for name in set(observed) | set(files):
        if observed.get(name) != files.get(name):
            raise ValueError(f"Unexpected, changed or missing file: {name}")
    if record.get("links", {}) != links:
        raise ValueError("Bundle links differ from inventory")
    if not developer:
        from scripts.package import verify_candidate
        verify_candidate(root, record["publisher"])
    return dict(files=len(observed), links=len(links), version=record["version"],
                publisher=record.get("publisher"), source=record["source"], manifest=expected_digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--developer", action="store_true",help="Local integrity only, no publisher qualification")
    args = parser.parse_args()
    print(json.dumps(verify(args.candidate,args.manifest,args.sha256,developer=args.developer)))
