"""Numerical reference and masking boundaries for video representation probes."""
from types import SimpleNamespace

import pytest
import torch

from deeptrainer import vjepa


def context(memory=64 << 20):
    return SimpleNamespace(memory=memory, check=lambda: None, progress=lambda *_: None)


def test_video_encoder_and_masked_prediction_match_transformers(tmp_path):
    from transformers import VJEPA2Config, VJEPA2Model
    c = VJEPA2Config(hidden_size=64, num_attention_heads=2, num_hidden_layers=3,
                     pred_hidden_size=48, pred_num_attention_heads=2, pred_num_hidden_layers=2,
                     pred_num_mask_tokens=3, crop_size=16, patch_size=4, frames_per_clip=8,
                     attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(335)
        ref = VJEPA2Model(c).eval()
        with torch.no_grad():
            ref.predictor.embeddings.mask_tokens.normal_()
        pixels = torch.randn(4, 3, 16, 16)
    ref.save_pretrained(tmp_path, max_shard_size="80KB")
    target = [29, 1, 23, 6, 15]
    visible = torch.tensor([[i for i in range(32) if i not in target]])
    with torch.inference_mode():
        full = ref.encoder(pixels[None], output_hidden_states=True, output_attentions=True)
        # The top-level HF forward masks after encoding. Evaluate the HF blocks
        # on visible positions to compare a genuine hidden-region prediction.
        x = full.hidden_states[0][:, visible[0]]
        for layer in ref.encoder.layer:
            x = layer(x, position_mask=visible)[0]
        x = ref.encoder.layernorm(x)
        padded = torch.zeros_like(full.last_hidden_state)
        padded[:, visible[0]] = x
        predicted = ref.predictor(padded, [visible], [torch.tensor([target])]).last_hidden_state
    unmasked = vjepa.encode(tmp_path, pixels, context())
    masked = vjepa.encode(tmp_path, pixels, context(), target)
    assert unmasked["grid"] == [2, 4, 4]
    assert unmasked["parameters"] == sum(p.numel() for p in ref.parameters())
    assert unmasked["predictor"] is None and unmasked["revision"] == masked["revision"]
    for observed, expected in zip(unmasked["states"], full.hidden_states, strict=True):
        torch.testing.assert_close(observed, expected[0], atol=2e-6, rtol=2e-5)
    for observed, expected in zip(unmasked["attention"], full.attentions, strict=True):
        torch.testing.assert_close(observed, expected[0].mean(0), atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(masked["states"][-1], x[0], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(masked["predictor"], predicted[0], atol=2e-6, rtol=2e-5)


def test_unseen_tubelet_never_leaks_into_prediction():
    spec = vjepa.describe("")
    pixels = torch.zeros(spec["frames"], 3, spec["size"], spec["size"])
    changed = pixels.clone()
    changed[:spec["tubelet"], :, :spec["patch"], :spec["patch"]] += 1
    result = vjepa.encode("", pixels, context(), [0])
    hidden = vjepa.encode("", changed, context(), [0])
    torch.testing.assert_close(result["predictor"], hidden["predictor"], rtol=0, atol=0)
    assert not torch.allclose(vjepa.encode("", pixels, context())["states"][-1],
                              vjepa.encode("", changed, context())["states"][-1])
    observed = vjepa.encode("", changed, context(), [1])
    baseline = vjepa.encode("", pixels, context(), [1])
    assert not torch.allclose(observed["predictor"], baseline["predictor"])
    with pytest.raises(ValueError, match="resource_exhausted"):
        vjepa.encode("", pixels, context(1))
    with pytest.raises(ValueError, match="tubelets"):
        vjepa.encode("", pixels[:-1], context())
    for bad in ([0, 0], [-1], [128], list(range(128))):
        with pytest.raises(ValueError, match="Mask"):
            vjepa.encode("", pixels, context(), bad)
