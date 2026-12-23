"""Offline comparison against a separately implemented FP32 decoder."""
import json
import os
from pathlib import Path
import platform
import unicodedata
from types import SimpleNamespace

import pytest

from deeptrainer.common import file_sha, fixture
from deeptrainer.models import inspect_model, load_model
from deeptrainer.real import channel, forward, ledger, tokenizer


@pytest.fixture(scope="module")
def real_root():
    root = Path(os.environ.get("DEEPTRAINER_REAL_ROOT", Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "real"))
    if not (root / "143000/model.safetensors").is_file():
        pytest.skip("Pinned REAL checkpoints absent. Run scripts/real_fetch.py explicitly.")
    return root


def test_S02_T07_S05_T01_S05_T02_real(real_root):
    import torch
    import tokenizers
    import safetensors
    import transformers
    from safetensors.torch import save_file
    from transformers import GPTNeoXForCausalLM, GPTNeoXTokenizerFast
    from scripts.real_fetch import CHECKPOINTS

    ctx = SimpleNamespace(memory=1 << 30, check=lambda: None, progress=lambda *_: None)
    evidence = {"checkpoints": [], "platform": platform.platform(), "python": platform.python_version(),
                "device": "CPU FP32", "reference": "GPTNeoXForCausalLM eager eval no cache",
                "torch": torch.__version__, "transformers": transformers.__version__,
                "tokenizers": tokenizers.__version__, "safetensors": safetensors.__version__,
                "atol": 1e-4, "rtol": 1e-4}
    prompts = fixture("CHANNEL") + [{"id": "unicode", "text": "  Guitar  Guitar\n🎵 cafe\u0301  "}]
    for step, (revision, expected) in sorted(CHECKPOINTS.items()):
        path = real_root / str(step)
        info = inspect_model(path)
        assert info["files"]["model.safetensors"] == expected
        assert info["provenance"]["revision"] == revision
        assert info["capabilities"]["text"]
        cfg, weights = load_model(path, expected_revision=info["revision"])
        ref = GPTNeoXForCausalLM.from_pretrained(
            path, use_safetensors=True, local_files_only=True, attn_implementation="eager",
            dtype=torch.float32).eval()
        codec = GPTNeoXTokenizerFast.from_pretrained(path, local_files_only=True)
        assert sum(p.numel() for p in ref.parameters()) == info["parameters"] == 70_426_624
        assert {k: list(p.shape) for k, p in ref.named_parameters()} == {
            name: t["shape"] for name, t in info["tensors"].items()}
        record = {k: info[k] for k in ("provenance", "files", "revision", "parameters", "adapter", "config")}
        record["comparisons"] = []
        reference_logits = {}
        with torch.inference_mode():
            for item in prompts:
                text = item["text"]
                tokens = ledger(path, text)
                ids = [t["id"] for t in tokens]
                assert ids == codec(text).input_ids
                assert tokenizer(path).decode(ids) == unicodedata.normalize("NFC", text)
                spans = dict.fromkeys((t["start"], t["end"]) for t in tokens)
                assert b"".join(text.encode()[a:b] for a, b in spans).decode() == text
                covered = {pos for t in tokens for pos in range(t["start"], t["end"])}
                assert covered == set(range(len(text.encode("utf-8"))))
                index = torch.tensor([ids])
                reference = ref(index, use_cache=False).logits
                reference_logits[item["id"]] = reference.contiguous()
                observed = forward(weights, index, cfg)
                assert observed.shape == reference.shape == (1, len(ids), 50304)
                assert observed.isfinite().all()
                torch.testing.assert_close(observed, reference, rtol=1e-4, atol=1e-4)
                diff = (reference - observed).abs()
                coords = [int(v) for v in torch.unravel_index(diff.argmax(), diff.shape)]
                record["comparisons"].append(dict(id=item["id"], text=text, ids=ids,
                    shape=list(diff.shape), max_abs_error=float(diff.max()), coordinates=coords))
        dst = Path(os.environ["DEEPTRAINER_BUILD_DIR"]) / f"real-reference-{step}.safetensors"
        save_file(reference_logits, str(dst))
        record.update(reference_file=dst.name, reference_sha256=file_sha(dst))
        observed = channel({"model": str(path)}, ctx)
        assert observed["candidate_order"] == [" 3", " 7"]
        left, right = [codec(x).input_ids[0] for x in observed["candidate_order"]]
        for row in observed["observations"]:
            logits = reference_logits[row["id"]][0, -1]
            assert row["margin"] == pytest.approx(float(logits[left] - logits[right]), abs=1e-4)
        record["channel"] = observed
        evidence["checkpoints"].append(record)
        del ref, weights
    output = Path(os.environ["DEEPTRAINER_BUILD_DIR"]) / "real.json"
    output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
