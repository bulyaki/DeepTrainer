"""Offline conversion of Meta's fixed public vjepa2-ac-vitg.pt into SafeTensors.

Use a trusted local copy from https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt.
No network, external model code or general-purpose pickle input is accepted.
"""
import argparse
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deeptrainer.ac_weights import FORMAT, shapes
from deeptrainer.common import atomic_json, file_sha, file_signature

PIN = "0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b"


def prepare(source, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a new output folder")
    source = source.resolve(strict=True)
    signature = file_signature(source.stat())
    if not source.is_file() or source.stat().st_size != 11760743310 or file_sha(source) != PIN:
        raise ValueError("Expected the exact Meta vjepa2-ac-vitg.pt checkpoint")
    import torch
    from safetensors.torch import save_file
    print("Verified source. Reading encoder and predictor weights.", flush=True)
    bundle = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    parts = {name: {key.removeprefix("module.").removeprefix("backbone."): tensor
                    for key, tensor in bundle[name].items()} for name in ("encoder", "predictor")}
    entries, size = {}, 0
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".ac-") as stage:
        root = Path(stage)
        for i, (name, group) in enumerate(shapes()):
            tensors = {}
            file = f"block-{i:03d}.safetensors"
            for key, shape in group.items():
                value = parts[name].pop(key, None)
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != torch.float32:
                    raise ValueError(f"Unexpected {name} tensor {key}")
                full = name+"."+key
                tensors[full] = value.contiguous()
                entries[full] = file
                size += value.numel()*4
            save_file(tensors, str(root/file))
        if any(parts.values()) or file_signature(source.stat()) != signature:
            raise ValueError("Changed source or unexpected parameter bindings")
        atomic_json(root/"config.json", dict(model_type=FORMAT, source_sha256=PIN))
        atomic_json(root/"model.safetensors.index.json",
                    dict(weight_map=entries, metadata=dict(total_size=size)))
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Destination changed while preparing the checkpoint")
        root.rename(destination)
    print(f"Prepared {len(entries)} tensors, {size} bytes at {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
