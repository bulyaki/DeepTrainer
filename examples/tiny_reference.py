"""Reconstruct the synthetic TINY fixture independently using NumPy float64."""
import json
from pathlib import Path

import numpy as np


def reference():
    fixture = Path(__file__).resolve().parents[1] / "requirements/DeepTrainer-Test-Vectors.json"
    tiny = json.loads(fixture.read_text(encoding="utf-8"))["TINY"]
    # Count scale tensors in the one-based ordinal even though their values are constant.
    shapes = {"tokens": (16, 8), "positions": (32, 8)}
    for layer in range(2):
        for name in ("norm1", "q", "k", "v", "o", "norm2", "up", "down"):
            shape = {"up": (8, 16), "down": (16, 8)}.get(name, (8, 8))
            shapes[f"blocks.{layer}.{name}"] = (8,) if name.startswith("norm") else shape
    shapes["final_norm"] = (8,)
    assert list(shapes) == tiny["weight_order"]
    weights = {}
    for k, (name, shape) in enumerate(shapes.items(), 1):
        j = np.arange(np.prod(shape)).reshape(shape)
        weights[name] = np.ones(shape) if len(shape) == 1 else ((17*j + 13*k) % 61 - 30) / 128
        np.testing.assert_array_equal(weights[name], tiny["weights"][name])

    def norm(x):
        return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)

    ids = [1, 3, 7]
    x = weights["tokens"][ids] + weights["positions"][:len(ids)]
    outputs = {}
    for layer in range(2):
        prefix = f"blocks.{layer}."
        q, k, v = [(norm(x) @ weights[prefix + key]).reshape(3, 2, 4).transpose(1, 0, 2)
                   for key in ("q", "k", "v")]
        scores = q @ k.transpose(0, 2, 1) / 2
        scores[:, *np.triu_indices(3, 1)] = -np.inf
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        attention = exp / exp.sum(axis=-1, keepdims=True)
        heads = (attention @ v).transpose(1, 0, 2).reshape(3, 8)
        y = x + heads @ weights[prefix + "o"]
        x = y + np.maximum(norm(y) @ weights[prefix + "up"], 0) @ weights[prefix + "down"]
        outputs[prefix + "attention"] = attention
        outputs[prefix + "output"] = x
    outputs["logits"] = norm(x) @ weights["tokens"].T
    for name, output in outputs.items():
        np.testing.assert_allclose(output, tiny["expected_float64"][name], atol=1e-10, rtol=1e-10)
    print(f"Verified {sum(w.size for w in weights.values())} weights and {len(outputs)} reference arrays.")


if __name__ == "__main__":
    reference()
