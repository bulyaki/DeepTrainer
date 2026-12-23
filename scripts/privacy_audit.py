"""Read-only private release review. Reports counts, never matching values."""
from collections import Counter
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "private_key": rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "provider_token": rb"\b(?:gh[pousr]_[\w]{30,}|github_pat_[\w]{40,}|hf_[\w]{28,}|(?:AKIA|ASIA)[0-9A-Z]{16}|sk-(?:proj-)?[\w-]{24,}|xox[baprs]-[\w-]{20,})\b",
    "credential_url": rb"(?i)\b(?:https?|ssh|postgres(?:ql)?|mysql)://[^\s/:@]+:[^\s/@]+@",
    "credential_literal": rb"""(?i)\b(?:password|passwd|api[_-]?key|secret|token|access[_-]?key|client[_-]?secret)[\"']?\s*[:=]\s*[\"'][a-z0-9+/._=-]{10,}[\"']|\bbearer +[a-z0-9._=-]{18,}""",
    "local_path": rb"(?i)(?:/(?:Users|Volumes|home)/[^/\s]+/|[a-z]:[\\/]+Users[\\/]+[^\\/\s]+[\\/])",
    "private_network": rb"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
    "host_label": rb'(?i)\b(?:hostname|computername)=["\'][^"\']+',
    "contact": rb"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
    "lfs_pointer": rb"^version https://git-lfs.github.com/spec/v1",
}
PATTERNS = {name: re.compile(expr) for name, expr in PATTERNS.items()}
MAX_BYTES = 16 * 1024 * 1024
WEIGHTS = {".safetensors", ".ckpt", ".bin", ".gguf", ".onnx", ".npy", ".pt", ".pth", ".pkl", ".npz"}
MEDIA = {".jpg", ".jpeg", ".webp", ".png", ".gif", ".wav", ".mov", ".mp4", ".pdf"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def scan(items, details):
    counts = Counter()
    for name, data in items:
        if data is None:
            flags = ["oversized_uninspected"]
            data = b""
        else:
            counts["scanned"] += 1
            flags = [k for k, pattern in PATTERNS.items() if pattern.search(data)]
        ext = Path(name).suffix.lower()
        if ext in WEIGHTS:
            flags.append("checkpoint_or_data")
        if ext in MEDIA:
            flags.append("media")
        if b"\0" in data:
            flags.append("binary")
        if ext in {".pem", ".pfx", ".key", ".p12"} or Path(name).name.startswith(".env"):
            flags.append("sensitive_filename")
        counts.update(flags)
        if details is not None and flags:
            details.append({"item": name, "flags":flags})
    return counts


def history():
    # Inspect each unique object once. Include commit/tag metadata and tree names.
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for row in git("rev-list", "--objects", "--all").splitlines():
            oid, _, name = row.partition(b" ")
            proc.stdin.write(oid + b"\n")
            proc.stdin.flush()
            _, kind, size = proc.stdout.readline().split()
            remaining = int(size)
            if remaining > MAX_BYTES:
                data = None
                while remaining:
                    chunk = proc.stdout.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise RuntimeError("Truncated Git object")
                    remaining -= len(chunk)
            else:
                data = proc.stdout.read(remaining)
                remaining -= len(data)
            if remaining or proc.stdout.read(1) != b"\n":
                raise RuntimeError("Truncated Git object")
            yield kind.decode(), (os.fsdecode(name) or oid[:12].decode(), data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Git object read failed")


def files(*args):
    for raw in git("ls-files", "-z", *args).split(b"\0"):
        if raw:
            path = ROOT / os.fsdecode(raw)
            if path.is_symlink():
                yield os.fsdecode(raw), os.fsencode(os.readlink(path))
            elif path.is_file():
                yield os.fsdecode(raw), path.read_bytes() if path.stat().st_size <= MAX_BYTES else None


def normal(name):
    return re.sub(r"[-_.]+", "-", name.lower())


def pins(filename):
    return {normal(k):v for k,v in re.findall(r"^([\w.-]+)==([^\s]+)$", (ROOT / filename).read_text(), re.M)}


def compare(expected, found):
    return {"pins":len(expected), "missing_or_different":sorted(k for k,v in expected.items() if found.get(k) != v)}


def inventory(path):
    doc = json.loads(path.read_bytes())
    deps = doc["dependencies"]
    versions = {normal(d["name"]):d["version"] for d in deps}
    rust = {(d["name"][5:],d["version"]) for d in deps if d["name"].startswith("rust/")}
    lock = tomllib.loads((ROOT / "native/Cargo.lock").read_text())
    expected = {(d["name"],d["version"]) for d in lock["package"] if d.get("source")}
    checks = failures = 0
    for dep in deps:
        for notice in dep["notices"]:
            source = (path.parent / notice["file"]).resolve()
            checks += 1
            if (not source.is_relative_to(path.parent.resolve()) or not source.is_file()
                    or sha256(source.read_bytes()).hexdigest() != notice["sha256"]):
                failures += 1
    terms = {name: (path.parent / name).is_file() and
             (path.parent / name).read_bytes() == (ROOT / name).read_bytes()
             for name in ("LICENSE", "NOTICE", "THIRD_PARTY.md")}
    return dict(terms=terms, dependencies=len(deps), locked_crates=len(expected), crate_differences=len(expected ^ rust),
                notices=checks, notice_failures=failures, missing_notices=sum(not d["notices"] for d in deps),
                unspecified_licences=sorted(d["name"] for d in deps if not d.get("licence")),
                desktop=compare(pins("requirements.txt"), versions),
                development=compare(pins("requirements-dev.txt"), versions),
                sample_matches=sha256((ROOT / "requirements/DeepTrainer-Test-Vectors.json").read_bytes()).hexdigest()==doc["sample"]["sha256"])


def optional(path):
    deps = list(metadata.distributions(path=[str(path)]))
    return dict(distributions=len(deps), pins=compare(pins("requirements-research.txt"),
                {normal(d.name):d.version for d in deps}),
                without_licence_fields=sum(not(d.metadata.get("License") or d.metadata.get("License-Expression")) for d in deps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Include local paths. Keep the output private.")
    parser.add_argument("--inventory", type=Path, help="Desktop release/inventory.json")
    parser.add_argument("--research-site", type=Path, help="Optional research site-packages directory")
    args = parser.parse_args()
    details = [] if args.details else None
    report = {"shallow":git("rev-parse","--is-shallow-repository").strip()==b"true",
              "refs":len(git("for-each-ref","--format=%(refname)").splitlines())}
    for kind, item in history():
        total = report.setdefault(kind, Counter())
        total.update(scan([item], details))
    report["worktree"] = scan(files("--cached","--others","--exclude-standard"), details)
    report["ignored"] = scan(files("--others","--ignored","--exclude-standard"), details)
    if args.inventory:
        report["distribution"] = inventory(args.inventory)
    if args.research_site:
        report["research"] = optional(args.research_site)
    if details is not None:
        report["private_paths"] = details
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
