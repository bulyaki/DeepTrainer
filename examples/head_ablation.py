"""Measure how each attention head affects TINY's first next-token prediction."""
import torch

from deeptrainer.common import tiny
from deeptrainer.inference import forward


def predict(config, weights, ids, omit=None):
    def intervene(name, output):
        if omit is not None and name == f"blocks.{omit[0]}.head_output":
            edited = output.clone()
            edited[:, omit[1], :, :] = 0
            return edited

    logits = forward(weights, ids, config, intervene)
    return logits[0, -1].softmax(dim=-1)


if __name__ == "__main__":
    config, weights = tiny()
    ids = torch.tensor([[1, 3, 7]])
    baseline = predict(config, weights, ids)
    token = int(baseline.argmax())
    print(f"Input {ids[0].tolist()}    Predicted token {token}")
    print(f"All heads          {baseline[token]:.4%}")
    for layer in range(config["layers"]):
        for head in range(config["heads"]):
            probs = predict(config, weights, ids, (layer, head))
            print(f"Without L{layer} H{head}      {probs[token]:.4%}    Top token {int(probs.argmax())}")
