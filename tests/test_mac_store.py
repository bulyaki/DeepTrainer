"""Store packaging rejects cross-team signing and modified distribution files."""
from argparse import Namespace
from datetime import datetime, timedelta, timezone
import plistlib

import pytest

from scripts import mac_store, package


def test_distribution_profile_scope():
    profile = {
        "ExpirationDate": datetime.now(timezone.utc) + timedelta(days=1),
        "Entitlements": {
            "com.apple.developer.team-identifier": "TEAM",
            "com.apple.application-identifier": "PREFIX.com.example.research",
        },
        "TeamIdentifier": ["TEAM"],
        "ApplicationIdentifierPrefix": ["PREFIX"],
        "Platform": ["OSX"],
    }
    assert mac_store.profile_grants(profile, "com.example.research") == profile["Entitlements"]
    with pytest.raises(ValueError, match="bundle"):
        mac_store.profile_grants(profile, "com.example.other")
    for change in ({"Platform": ["iOS"]}, {"ProvisionedDevices": ["test"]},
                   {"ExpirationDate": datetime(2001, 1, 1)}, {"ProvisionsAllDevices": True},
                   {"TeamIdentifier": ["OTHER"]}):
        with pytest.raises(ValueError):
            mac_store.profile_grants(profile | change, "com.example.research")


def test_signing_cannot_downgrade_to_local(tmp_path, monkeypatch):
    args = Namespace(application=None, installer=None, profile=None, bundle_id=None, build=None, release=True)
    with pytest.raises(ValueError, match="explicit"):
        mac_store.signing(args, tmp_path)
    args.profile = tmp_path / "profile"
    args.build = "1"
    args.bundle_id = "com.example.research"
    args.application = "Developer ID Application: Example (TEAM)"
    with pytest.raises(ValueError, match="application signing"):
        mac_store.signing(args, tmp_path)
    args.application = "Apple Distribution: Example (TEAM)"
    args.installer = "3rd Party Mac Developer Installer: Example (TEAM)"
    monkeypatch.delenv("DEEPTRAINER_SAMPLE_REVIEW_SHA256", raising=False)
    with pytest.raises(ValueError, match="redistribution"):
        mac_store.signing(args, tmp_path)
    args.release = False
    with pytest.raises(ValueError, match="require --release"):
        mac_store.signing(args, tmp_path)


def test_payload_rejects_missing_or_changed_notices(tmp_path):
    args = Namespace(bundle_id=None, build=None, release=True)
    files = tmp_path / "Contents/Resources"
    release = files / "release"
    release.mkdir(parents=True)
    info = mac_store.INFO | {"CFBundleIdentifier": mac_store.BUNDLE, "CFBundleVersion": "1"}
    (files.parent / "Info.plist").write_bytes(plistlib.dumps(info))
    package.write_json(files / "DeepTrainerStore.json", {"store": "mac"})
    (files / "requirements").mkdir()
    vectors = files / "requirements" / package.VECTORS.name
    vectors.write_bytes(b"fixture")
    package.bundle_terms(release)
    (release / "notice.txt").write_bytes(b"licensed")
    notice = {"file": "notice.txt", "sha256": package.file_sha(release / "notice.txt")}
    dependency = {"name": "fixture", "notices": [notice]}
    inventory = {"dependencies": [dependency], "sample": {"sha256": package.file_sha(vectors)},
                 "sources": {name: package.file_sha(release / name) for name in package.TERMS}}
    package.write_json(release / "inventory.json", inventory)
    mac_store.verify_payload(tmp_path, inventory, args)
    (release / "notice.txt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Invalid notice"):
        mac_store.verify_payload(tmp_path, inventory, args)
    dependency["notices"] = []
    package.write_json(release / "inventory.json", inventory)
    with pytest.raises(ValueError, match="Missing notices"):
        mac_store.verify_payload(tmp_path, inventory, args)


def test_store_only_signing_requires_matching_team_and_sandbox_only(tmp_path, monkeypatch):
    args = Namespace(application="Apple Distribution: Example (ABCDE12345)",
                     installer="3rd Party Mac Developer Installer: Example (ABCDE12345)",
                     release=True, bundle_id="com.example.research", build="7",
                     profile=None, app_store_only=True)
    monkeypatch.setenv("DEEPTRAINER_SAMPLE_REVIEW_SHA256", package.file_sha(mac_store.VECTORS))
    assert mac_store.signing(args, tmp_path) == mac_store.CAPABILITIES
    args.app_store_only = False
    with pytest.raises(ValueError, match="explicit"):
        mac_store.signing(args, tmp_path)
    args.app_store_only = True
    args.installer = "3rd Party Mac Developer Installer: Other (12345ABCDE)"
    with pytest.raises(ValueError, match="team"):
        mac_store.signing(args, tmp_path)
    monkeypatch.setitem(mac_store.CAPABILITIES, "com.apple.developer.icloud-services", ["CloudKit"])
    with pytest.raises(ValueError, match="entitlements"):
        mac_store.signing(args, tmp_path)
