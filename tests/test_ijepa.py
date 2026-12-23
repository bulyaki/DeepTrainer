"""Independent I-JEPA comparison, visibility interventions and resource limits."""
import json
from types import SimpleNamespace

import pytest
import torch

from deeptrainer import ijepa


def context(memory=64 << 20):
    events = []
    return SimpleNamespace(memory=memory, check=lambda: None, events=events,
                           progress=lambda value, name: events.append(value))


@pytest.mark.parametrize("height,width,bias", [(16, 16, True), (20, 12, False)])
def test_encoder_matches_transformers(tmp_path, height, width, bias):
    from transformers import IJepaConfig, IJepaModel
    cfg = IJepaConfig(hidden_size=24, num_hidden_layers=3, num_attention_heads=3,
                      intermediate_size=48, image_size=16, patch_size=4, layer_norm_eps=1e-6,
                      qkv_bias=bias, attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(279)
        ref = IJepaModel(cfg).eval()
        image = torch.randn(1, 3, height, width)
    ref.save_pretrained(tmp_path, max_shard_size="18KB")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(dict(
        image_mean=[.1, .2, .3], image_std=[.2, .3, .4])))
    details = ijepa.describe(tmp_path)
    assert details["mean"] == [.1, .2, .3] and details["std"] == [.2, .3, .4]
    ctx = context()
    trace = ijepa.encode(tmp_path, image, ctx)
    assert trace["grid"] == [1, height // 4, width // 4] and trace["predictor"] is None
    assert ctx.events == sorted(ctx.events) and ctx.events[-1] == 1.
    assert details["parameters"] == trace["parameters"] == sum(p.numel() for p in ref.parameters())
    with torch.inference_mode():
        expected = ref(image, interpolate_pos_encoding=True, output_hidden_states=True, output_attentions=True)
        visible = expected.hidden_states[0][:, [i for i in range(height*width//16) if i not in (1, 3)]]
        reduced = ref.layernorm(ref.encoder(visible).last_hidden_state)
    for x, y in zip(trace["states"][:-1], expected.hidden_states[:-1], strict=True):
        torch.testing.assert_close(x, y[0], atol=1e-6, rtol=1e-5)
    for x, y in zip(trace["attention"], expected.attentions, strict=True):
        torch.testing.assert_close(x, y[0].mean(0), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(trace["states"][-1], expected.last_hidden_state[0], atol=2e-6, rtol=1e-5)
    masked = ijepa.encode(tmp_path, image, context(), masked=(3, 1))
    torch.testing.assert_close(masked["states"][-1], reduced[0], atol=2e-6, rtol=1e-5)
    assert trace["revision"] == masked["revision"]


def test_mask_excludes_only_removed_pixels():
    image = torch.zeros(1, 3, 64, 64)
    modified = image.clone()
    modified[:, :, :8, 8:16] = 1.
    a = ijepa.encode("", image, context(), masked=(1,))
    b = ijepa.encode("", modified, context(), masked=(1,))
    torch.testing.assert_close(a["states"][-1], b["states"][-1], atol=0., rtol=0.)
    assert a["grid"] == [1, 8, 8] and a["states"][-1].shape == (63, 48)
    assert not ijepa.describe()["trained"]
    full = ijepa.encode("", modified, context())
    assert not torch.allclose(a["states"][-1][0], full["states"][-1][0])


def test_invalid_mask_shape_and_memory():
    image = torch.zeros(1, 3, 16, 16)
    for mask in ((3, 3), (4,), (-1,), (0, 1, 2, 3), (True,)):
        with pytest.raises(ValueError, match="Mask"):
            ijepa.encode("", image, context(), mask)
    with pytest.raises(ValueError, match="resource_exhausted"):
        ijepa.encode("", image, context(1024))
    with pytest.raises(ValueError, match="patch grid"):
        ijepa.encode("", image[:, :, :-1], context())
    with pytest.raises(ValueError, match="Nonfinite"):
        ijepa.encode("", image.fill_(float("nan")), context())
