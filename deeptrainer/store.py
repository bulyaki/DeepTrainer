"""Distribution policy shared by the desktop, project worker and controller."""
import json
from pathlib import Path
import sys


def store_profile():
    # Never derive the distribution channel from user or project settings.
    if not getattr(sys, "frozen", False):
        return None
    binary = Path(sys.executable).resolve()
    mac = sys.platform == "darwin"
    directory = binary.parent.parent / "Resources" if mac else binary.parent
    try:
        marker = json.loads((directory / "DeepTrainerStore.json").read_bytes())
    except FileNotFoundError:
        return None
    expected = "mac" if mac else "windows"
    if marker != {"store": expected}:
        raise RuntimeError("Invalid DeepTrainer distribution marker")
    return expected


def require_direct(feature):
    if store_profile():
        raise PermissionError(f"{feature} is unavailable in the Store edition")


def permitted(operation):
    return not operation.startswith("installer.") or not store_profile()
