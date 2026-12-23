"""Required local compute extension. Each process checks the compiled interface."""
try:
    import _callmd_native as core
except ImportError as exc:
    raise ImportError(
        "Cannot load the DeepTrainer Rust core. Use the complete application bundle or "
        "build the extension with scripts/build_native.py and add its output to PYTHONPATH."
    ) from exc

if getattr(core, "ABI", None) != 1 or getattr(core, "VERSION", None) != "0.8.0":
    raise ImportError("Incompatible DeepTrainer Rust core. Rebuild or restore the matching installation.")


def runtime():
    return dict(version=core.VERSION, abi=core.ABI, os=core.OS, architecture=core.ARCH)
