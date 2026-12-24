"""Build a sandboxed Apple silicon app, optionally creating a signed Store installer."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import package
from deeptrainer.common import VERSION, VECTORS, digest, file_sha

BUNDLE = "com.deeptrainer.desktop"
CAPABILITIES = {
    "com.apple.security.app-sandbox": True,
    "com.apple.security.network.client": True,
    "com.apple.security.network.server": True,
    "com.apple.security.files.user-selected.read-write": True,
    "com.apple.security.files.bookmarks.app-scope": True,
}
INFO = {
    "LSApplicationCategoryType": "public.app-category.education",
    # The pinned arm64 NumPy wheel and libomp require macOS 14.
    "LSMinimumSystemVersion": "14.0",
    "NSLocalNetworkUsageDescription": (
        "Connect to computers you select for distributed model inference "
        "and accept work when you enable hosting."
    ),
    "NSBonjourServices": ["_deeptrainer._tcp"],
    "NSHighResolutionCapable": True,
    "CFBundleShortVersionString": VERSION,
}
CODESIGN = "/usr/bin/codesign"
TORCH_HELPER = "Contents/Frameworks/torch/bin/torch_shm_manager"
HELPER_GRANTS = {"com.apple.security.app-sandbox": True, "com.apple.security.inherit": True}


def profile_grants(profile, bundle):
    """Accept only an unexpired Mac distribution profile for this exact application."""
    end = profile["ExpirationDate"]
    grants = profile["Entitlements"]
    if (end.replace(tzinfo=timezone.utc) <= datetime.now(timezone.utc)
            or profile.get("ProvisionedDevices") or profile.get("ProvisionsAllDevices")
            or grants.get("com.apple.security.get-task-allow")
            or not {"OSX", "macOS"}.intersection(profile["Platform"])):
        raise ValueError("Expected a current Mac App Store distribution profile")
    team = grants.get("com.apple.developer.team-identifier")
    app_id = grants.get("com.apple.application-identifier")
    if (not team or team not in profile["TeamIdentifier"] or not app_id
            or app_id not in {f"{prefix}.{bundle}" for prefix in profile["ApplicationIdentifierPrefix"]}):
        raise ValueError("Provisioning profile does not cover the requested team and bundle")
    return {"com.apple.application-identifier": app_id, "com.apple.developer.team-identifier": team}


def signing(args, stage):
    store_only = getattr(args, "app_store_only", False)
    if not args.release:
        if args.application or args.installer or args.profile or store_only:
            raise ValueError("Signing inputs require --release")
        return CAPABILITIES.copy()
    if not args.build or not args.bundle_id or bool(args.profile) == store_only:
        raise ValueError("Release requires explicit --build, --bundle-id and either --profile or --app-store-only")
    if not (args.application or "").startswith(("Apple Distribution: ", "3rd Party Mac Developer Application: ")):
        raise ValueError("Supply the full Mac App Store application signing identity")
    if not (args.installer or "").startswith("3rd Party Mac Developer Installer: "):
        raise ValueError("Supply the full Mac App Store installer signing identity")
    if os.environ.get("DEEPTRAINER_SAMPLE_REVIEW_SHA256") != file_sha(VECTORS):
        raise ValueError("Sample redistribution review is missing or out of date")
    if store_only:
        # TN3125 permits unprofiled App Store distribution for these sandbox
        # capabilities. A new entitlement must be reviewed before using this path.
        allowed = {"com.apple.security.app-sandbox", "com.apple.security.network.client",
                   "com.apple.security.network.server", "com.apple.security.files.user-selected.read-write",
                   "com.apple.security.files.bookmarks.app-scope"}
        if CAPABILITIES != dict.fromkeys(allowed, True):
            raise ValueError("Unreviewed entitlements require a provisioning profile")
        team = re.search(r"\(([A-Z0-9]{10})\)$", args.application)
        if not team or not args.installer.endswith(team.group()):
            raise ValueError("Signing identities must belong to the same team")
        return CAPABILITIES.copy()
    target = stage / "embedded.provisionprofile"
    shutil.copyfile(args.profile, target)
    profile = plistlib.loads(subprocess.check_output(["/usr/bin/security", "cms", "-D", "-i", target]))
    grants = profile_grants(profile, args.bundle_id)
    team = grants["com.apple.developer.team-identifier"]
    if not all(name.endswith(f"({team})") for name in (args.application, args.installer)):
        raise ValueError("Both signing identities must belong to the provisioned team")
    return CAPABILITIES | grants


def collect(root, stage, identity):
    cache = stage.parent / "cache"
    env = dict(os.environ, PYINSTALLER_CONFIG_DIR=str(cache), PYTHONDONTWRITEBYTECODE="1",
               PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR="1", HF_HUB_OFFLINE="1",
               HF_HOME=str(cache / "hf"), TORCH_HOME=str(cache / "torch"),
               XDG_CACHE_HOME=str(cache), PYTHONPATH=os.pathsep.join([str(ROOT), str(root / "python")]))
    runtime, crates = package.build_native(root)
    folder = stage / "release"
    manifest = package.build_inventory(folder, bool(identity), crates)
    (folder / "INSTALL.txt").write_text(
        "DeepTrainer for macOS. Keep models in a separate, user-selected directory.\n"
        "Install updates through the Mac App Store. See inventory.json and notices/ for licenses.\n"
        "Qt and PySide are dynamically linked. Matching sources are available at\n"
        "https://download.qt.io/archive/qt/6.9/6.9.3/ and\n"
        "https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.9.3-src/\n",
        encoding="utf-8")
    for name in ("scripts/mac_store.py", "scripts/packaging/icons.py"):
        manifest["sources"][name] = file_sha(ROOT / name)
    manifest["source"] = digest(manifest["sources"])
    package.write_json(folder / "inventory.json", manifest)
    spec = stage / "DeepTrainer.spec"
    spec.write_text(package.spec_text(folder, identity, runtime, store=True), encoding="utf-8")
    # PyInstaller signs embedded binaries first. Seal the helper before the app.
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--workpath",
                    stage.parent / "work", "--distpath", stage / "out", spec],
                   cwd=stage, env=env, check=True)
    return stage / "out" / "DeepTrainer.app", manifest


def seal(app, stage, args, grants):
    from scripts.packaging.icons import write_icon

    contents = app / "Contents"
    resources = contents / "Resources"
    info = contents / "Info.plist"
    metadata = plistlib.loads(info.read_bytes())
    icons = stage / "DeepTrainer.iconset"
    icons.mkdir()
    for size in (16, 32, 128, 256, 512):
        for scale, suffix in ((1, ""), (2, "@2x")):
            write_icon(icons / f"icon_{size}x{size}{suffix}.png", size * scale, rounded=True)
    icon = resources / "DeepTrainer.icns"
    subprocess.run(["/usr/bin/iconutil", "-c", "icns", "-o", icon, icons], check=True)
    (resources / metadata["CFBundleIconFile"]).unlink()
    metadata.update(INFO, CFBundleIconFile=icon.name, CFBundleIdentifier=args.bundle_id or BUNDLE,
                    CFBundleVersion=args.build or "1")
    info.write_bytes(plistlib.dumps(metadata))
    package.write_json(resources / "DeepTrainerStore.json", {"store": "mac"})
    if args.profile:
        shutil.copyfile(stage / "embedded.provisionprofile", contents / "embedded.provisionprofile")
    entitlements = stage / "DeepTrainer.entitlements"
    entitlements.write_bytes(plistlib.dumps(grants))
    # Ad hoc signatures have no common team for hardened library validation.
    options = ["--options", "runtime"] if args.release else []
    sign = [CODESIGN, "--force", "--sign", args.application or "-", *options, "--entitlements"]
    helper = app / TORCH_HELPER
    # The wheel ships protobuf compilers for development. Only the shared
    # memory manager is needed at runtime, and it runs as a child of the app.
    for tool in helper.parent.iterdir():
        if tool.name == "protoc" or tool.name.startswith("protoc-"):
            tool.unlink()
    helper_entitlements = stage / "torch_shm_manager.entitlements"
    helper_entitlements.write_bytes(plistlib.dumps(HELPER_GRANTS))
    subprocess.run([*sign, helper_entitlements, helper], check=True)
    subprocess.run([*sign, entitlements, app], check=True)


def verify_payload(app, manifest, args):
    resources = app / "Contents/Resources"
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    expected = INFO | {"CFBundleIdentifier": args.bundle_id or BUNDLE,
                       "CFBundleVersion": args.build or "1"}
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("Store Info.plist mismatch")
    if json.loads((resources / "DeepTrainerStore.json").read_bytes()) != {"store": "mac"}:
        raise ValueError("Invalid distribution marker")
    if (resources / "addons").exists():
        raise ValueError("External interpreter adapters must be excluded")
    if file_sha(resources / "requirements" / VECTORS.name) != manifest["sample"]["sha256"]:
        raise ValueError("Invalid bundled sample")
    release = resources / "release"
    if json.loads((release / "inventory.json").read_bytes()) != manifest:
        raise ValueError("Invalid bundled inventory")
    for name in package.TERMS:
        if file_sha(release / name) != manifest["sources"][name]:
            raise ValueError(f"Invalid bundled license document {name}")
    for dep in manifest["dependencies"]:
        if args.release and not dep["notices"]:
            raise ValueError(f"Missing notices for {dep['name']}")
        for notice in dep["notices"]:
            if file_sha(release / notice["file"]) != notice["sha256"]:
                raise ValueError(f"Invalid notice for {dep['name']}")


def verify_signature(app, stage, args, grants):
    subprocess.run([CODESIGN, "--verify", "--deep", "--strict", "--all-architectures", app], check=True)
    for target, expected in ((app, grants), (app / TORCH_HELPER, HELPER_GRANTS)):
        signed = subprocess.check_output([CODESIGN, "--display", "--entitlements", "-", "--xml", target])
        if plistlib.loads(signed) != expected:
            raise ValueError(f"Unexpected signed entitlements for {target.name}")
    if args.release:
        package.verify_candidate(app, args.application)
        if args.app_store_only:
            details = subprocess.check_output([CODESIGN, "-dv", "--verbose=4", app],
                                              text=True, stderr=subprocess.STDOUT)
            team = args.application.rsplit("(", 1)[1][:-1]
            if ("TeamIdentifier=" + team not in details.splitlines()
                    or (app / "Contents/embedded.provisionprofile").exists()):
                raise ValueError("Unexpected team or embedded profile in Store-only build")
            return
        profile = plistlib.loads(subprocess.check_output(
            ["/usr/bin/security", "cms", "-D", "-i", app / "Contents/embedded.provisionprofile"]))
        subprocess.run([CODESIGN, "-d", "--extract-certificates=codesign", app], cwd=stage, check=True)
        if (stage / "codesign0").read_bytes() not in profile["DeveloperCertificates"]:
            raise ValueError("Provisioning profile does not authorize the application certificate")


def installer(app, stage, args):
    pkg = stage / f"DeepTrainer-{VERSION}-{args.build}.pkg"
    subprocess.run(["/usr/bin/productbuild", "--component", app, "/Applications",
                    "--sign", args.installer, pkg], check=True)
    report = subprocess.check_output(["/usr/sbin/pkgutil", "--check-signature", pkg], text=True)
    if not any(line.strip() == f"1. {args.installer}" for line in report.splitlines()):
        raise ValueError("Unexpected installer publisher")
    return pkg


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build_root", type=Path)
    cli.add_argument("--release", action="store_true", help="Require App Store signing and create a pkg")
    cli.add_argument("--build", help="Positive integer CFBundleVersion")
    cli.add_argument("--bundle-id", help="Registered explicit bundle identifier")
    profiles = cli.add_mutually_exclusive_group()
    profiles.add_argument("--profile", type=Path, help="Mac App Store distribution .provisionprofile")
    profiles.add_argument("--app-store-only", action="store_true",
                          help="Sign with sandbox entitlements only, unsuitable for TestFlight")
    cli.add_argument("--application", help="Full application certificate name")
    cli.add_argument("--installer", help="Full installer certificate name")
    args = cli.parse_args()
    root = args.build_root.resolve()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        cli.error("Use a native Apple silicon build environment")
    if root.is_relative_to(ROOT) or not root.is_dir():
        cli.error("Choose an existing build directory outside the source tree")
    if args.build is not None and not re.fullmatch(r"[1-9][0-9]{0,3}", args.build):
        cli.error("--build must be a positive integer up to 9999")
    if args.bundle_id is not None and not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", args.bundle_id):
        cli.error("--bundle-id must be a reverse-DNS identifier")
    base = root / "mac-store"
    base.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=base, prefix="stage-"))
    grants = signing(args, stage)
    app, manifest = collect(root, stage, args.application)
    seal(app, stage, args, grants)
    verify_payload(app, manifest, args)
    verify_signature(app, stage, args, grants)
    for name, sha in manifest["sources"].items():
        if file_sha(ROOT / name) != sha:
            raise ValueError(f"Source changed during packaging: {name}")
    if args.release:
        pkg = installer(app, stage, args)
        print("Installer:", pkg, file_sha(pkg))
    destination = app.rename(stage / app.name)
    print("Verified Store app:", destination)


if __name__ == "__main__":
    main()
