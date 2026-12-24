"""Independent, offline eager Transformers references for data-only CPU adapters."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from deeptrainer import graph, inference, models, pipeline, split
from deeptrainer.common import atomic_json
from tests.test_desktop import job, window


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path, memory=1 << 28, disk=1 << 28,
                           check=lambda: None, progress=lambda *_: None)


def reference(folder, name, ids):
    import transformers as hf
    options = dict(vocab_size=31, num_hidden_layers=3, hidden_size=16, intermediate_size=23,
                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                   rope_theta=7300., rms_norm_eps=1e-5, attn_implementation="eager")
    if name == "Gemma":
        options.update(head_dim=6, tie_word_embeddings=True)
    if name == "Mistral":
        options.update(sliding_window=3)
    if name == "Mixtral":
        options.update(num_local_experts=4, num_experts_per_tok=2)
    with torch.random.fork_rng():
        torch.manual_seed(39)
        cfg = getattr(hf, name + "Config")(**options)
        decoder = getattr(hf, name + "ForCausalLM")(cfg).eval()
        with torch.no_grad():
            # Exercise nonzero Qwen biases and Gemma's offset normalization.
            for key, value in decoder.named_parameters():
                if value.ndim == 1:
                    value.add_(torch.randn_like(value) * .08)
            logits = decoder(torch.tensor([ids]), use_cache=False).logits
        decoder.save_pretrained(folder, safe_serialization=True)
    return logits


@pytest.mark.parametrize("family", ["Llama", "Qwen2", "Mistral", "Gemma", "Mixtral"])
def test_exact_local_and_exported_families(ctx, family):
    ids = [1, 3, 7, 9, 2, 28, 5]
    model = str(ctx.work / "source")
    expected = reference(model, family, ids)
    info = models.inspect_model(model)
    assert info["capabilities"]["run"], info["diagnostics"]
    assert info["capabilities"]["partition"] and not info["capabilities"]["hooks"]
    nodes = graph.from_info(info, length=len(ids))
    assert {k for node in nodes.values() for k in node["bindings"]} == set(info["tensors"])
    assert nodes["blocks.0.k"]["shape"][1] == 2 and nodes["blocks.0.q"]["shape"][1] == 4
    cfg, weights = models.load_model(model)
    actual = inference.forward(weights, torch.tensor([ids]), cfg)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    result = inference.infer(dict(model=model, ids=ids, max_new_tokens=2), ctx)
    torch.testing.assert_close(torch.tensor(result["logits"]), expected[0], rtol=1e-5, atol=1e-6)
    assert result["generated"][0] == int(expected[0, -1].argmax())
    report = split.split_model(dict(model=model, nodes=3, tokens=len(ids), export=True, compare_ids=ids), ctx)
    assert [row["id"] for row in report["candidates"]] == ["pipeline"]
    assert report["plan"]["cuts"] == [1, 2]
    assert report["plan"]["overlap_bytes"] == (31*16*4 if family == "Gemma" else 0)
    comparison = report["comparison"]
    assert comparison["max_abs_error"] == 0 and comparison["equal"]
    assert comparison["observed_weight_bytes"] == comparison["estimated_weight_bytes"]
    staged = pipeline.execute(ctx.work / report["manifest"], ids, ctx)
    torch.testing.assert_close(staged, expected, rtol=1e-5, atol=1e-6)
    manifest_path = ctx.work / report["manifest"]
    manifest = json.loads(manifest_path.read_bytes())
    manifest["config"]["kv_heads"] = 1
    atomic_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="Inconsistent model configuration"):
        pipeline.execute(manifest_path, ids, ctx)
    with pytest.raises(ValueError, match="routing"):
        split.split_model(dict(model=model, sweep=True), ctx)
    with pytest.raises(ValueError, match="cache"):
        inference.infer(dict(model=model, ids=ids, cache=True), ctx)
    with pytest.raises(ValueError, match="token IDs"):
        inference.forward(weights, torch.tensor([[-1]]), cfg)


def test_inspection_only_variants_and_resource_limits(ctx):
    root = ctx.work / "input"
    reference(root, "Llama", [1, 4])
    config = root / "config.json"
    cfg = json.loads(config.read_bytes())
    for change in (dict(rope_scaling={"factor": 2}), dict(num_key_value_heads=3),
                   dict(head_dim=3), dict(architectures=["GemmaForCausalLM"]),
                   dict(hidden_act="relu"), dict(quantization_config={"bits": 8}),
                   dict(auto_map={"custom": "source.Code"}), dict(rms_norm_eps=0),
                   dict(model_type="gemma2"), dict(num_hidden_layers=2**30)):
        atomic_json(config, {**cfg, **change})
        info = models.inspect_model(root)
        assert info["capabilities"]["inspect"] and not info["capabilities"]["run"]
        assert not info["capabilities"]["partition"]
        with pytest.raises(ValueError, match="config.json"):
            models.load_model(root)
    atomic_json(config, cfg)
    cfg, weights = models.load_model(root)
    ctx.memory = models.inspect_model(root)["parameters"] * 4
    with pytest.raises(ValueError, match="resource_exhausted"):
        inference.infer(dict(model=str(root), ids=[1, 3]), ctx)
    with pytest.raises(ValueError, match="backend"):
        inference.infer(dict(model=str(root), backend="other"), ctx)
    with pytest.raises(ValueError, match="outside"):
        inference.infer(dict(model=str(root), ids=[31]), ctx)
    with pytest.raises(ValueError, match="FP32"):
        inference.forward(weights, torch.tensor([[1]]), cfg, stage=(1, 3),
                          incoming=torch.zeros((1, 1, 16), dtype=torch.float64))
    weights["model.norm.weight"] = weights["model.norm.weight"].double()
    save_file(weights, str(root / "other.safetensors"))
    assert not models.inspect_model(root / "other.safetensors")["capabilities"]["run"]
    weights["model.norm.weight"] = torch.ones(17)
    save_file(weights, str(root / "other.safetensors"))
    with pytest.raises(ValueError, match="expected shape"):
        models.inspect_model(root / "other.safetensors")


def test_gemma_desktop_prediction_and_paired_split(window, tmp_path):
    from deeptrainer import fleet
    from tests.test_network_host import client
    ids = [1, 3, 7]
    path = tmp_path / "gemma"
    expected = reference(path, "Gemma", ids)[0]
    job(window, window.submit("import_model", {"model": str(path)}))
    assert window.explorer.scene.parts and not window.explorer.run.isEnabled()
    window.configure("infer")
    window.prompt.setText("1 3 7")
    prediction = job(window, window.run())
    torch.testing.assert_close(torch.tensor(prediction["logits"]), expected, rtol=1e-5, atol=1e-6)
    window.open_planner()
    planner = window.planner
    assert not planner.profile.isEnabled()
    planner.compare_ids.setText("1 3 7")
    planner.compare.click()
    job(window, planner.job_id)
    planner.export.click()
    result = job(window, planner.job_id)
    assert result["comparison"]["equal"]
    with client(tmp_path / "host1") as first, client(tmp_path / "host2") as second:
        endpoints = [first, second]
        fleet.deploy(endpoints, planner.manifest)
        output = fleet.infer(endpoints, planner.manifest, ids)
        assert output["logits"] == prediction["logits"]
