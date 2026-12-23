"""Behavioral checks for exact sparse inference and its traffic model."""
from contextlib import ExitStack
import json

import pytest
import torch

from deeptrainer import fleet,moe,moe_model,moe_placement
from deeptrainer.common import digest
from tests.test_network_host import client


def test_reference_checkpoint_and_causality(tmp_path):
    from transformers import MixtralConfig, MixtralForCausalLM
    c = MixtralConfig(hidden_size=24,intermediate_size=36,num_attention_heads=4,
                      num_key_value_heads=2,num_hidden_layers=2,num_local_experts=4,
                      num_experts_per_tok=2,vocab_size=64,sliding_window=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(287)
        ref = MixtralForCausalLM(c).eval()
    ref.save_pretrained(tmp_path,max_shard_size="35KB")
    ids = [8,7,4,2,9,6,3]
    loaded = moe_model.load(tmp_path)
    logits,trace = moe_model.forward(loaded,ids)
    with torch.inference_mode():
        expected = ref(input_ids=torch.tensor([ids]),output_router_logits=True,use_cache=False)
    torch.testing.assert_close(logits,expected.logits[0],atol=2e-6,rtol=2e-5)
    for rows,gate in zip(trace,expected.router_logits,strict=True):
        assert [[e for e,_ in r] for r in rows]==gate.topk(2).indices.tolist()
    before,_ = moe_model.forward(loaded,ids[:4])
    torch.testing.assert_close(before,logits[:4],atol=1e-6,rtol=1e-5)
    with pytest.raises(ValueError):
        moe.study(tmp_path,ids,ids)


def test_replica_budget_and_traffic():
    # AB, BC and AC cannot all share one destination under a two-slot cap.
    trace = [[[(0,.4),(1,.6)],[(1,.3),(2,.7)],[(2,.2),(0,.8)]]*3]
    _,no_copy = moe_placement.place(trace,4,2,0)
    _,replica = moe_placement.place(trace,4,2,1,[3,2],load_factor=2)
    limited = moe_placement.traffic(no_copy,trace,8,96,2)
    after = moe_placement.traffic(replica,trace,8,96,2)
    _,capped = moe_placement.place(trace,4,2,1,[3,2],load_factor=1.5)
    assert max(moe_placement.traffic(capped,trace,8,96,2)["load"])<=14
    assert limited["tensor_bytes"]>after["tensor_bytes"]
    assert after["slots"]==[3,2]
    assert sum(after["load"])==18
    # One activation out and one back, regardless of the number of experts used.
    assert after["tensor_bytes"]==9*8*4*2
    with pytest.raises(ValueError):
        moe_placement.place(trace,4,2,2,[1,1])


def test_two_paired_clients(tmp_path):
    with ExitStack() as stack:
        endpoints = [stack.enter_context(client(tmp_path/str(i))) for i in range(2)]
        study = moe.study(endpoints=endpoints)
        assert all(e["token"] not in json.dumps(study) for e in endpoints)
        assert study["optimized"]["tensor_bytes"]<study["baseline"]["tensor_bytes"]
        assert sum(study["optimized"]["slots"])>study["layers"]*study["experts"]
        for key,result in study["live"].items():
            assert result["matched"]==study["positions"] and result["same_routes"]
            assert result["max_abs"]<1e-5
            assert result["tensor_bytes"]==study[key]["tensor_bytes"]
            assert result["body_bytes"]>result["tensor_bytes"]
            assert result["messages"]==study[key]["messages"]
        # A request for an absent expert or another revision must not use a fallback.
        missing = next(i for i,copies in enumerate(study["layout"][0]) if 0 not in copies)
        doc = dict(layer=0,revision=study["revision"],layout=digest(study["layout"]),
                   sha256=result["shards"][0]["sha256"],node=0,width=study["width"],
                   rows=[[(missing,1.)]],input=moe._packed(torch.ones(1,study["width"])))
        with pytest.raises(ValueError,match="400"):
            fleet._request(endpoints[0],"POST","/v1/moe",data=doc)
        present = next(i for i,copies in enumerate(study["layout"][0]) if 0 in copies)
        doc["rows"] = [[(present,1.)]]
        assert fleet._request(endpoints[0],"POST","/v1/moe",data=doc)["request"]==digest(doc)
        with pytest.raises(ValueError,match="400"):
            fleet._request(endpoints[0],"POST","/v1/moe",data=dict(doc,revision="f"*64))
        # Replacing a verified file must invalidate the hot-path identity cache.
        path = tmp_path/"0"/(doc["sha256"]+".safetensors")
        other = path.with_suffix(".replacement")
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        other.write_bytes(data)
        other.replace(path)
        with pytest.raises(ValueError,match="400"):
            fleet._request(endpoints[0],"POST","/v1/moe",data=doc)


def test_visual_study(tmp_path):
    from PySide6.QtWidgets import QApplication
    from PySide6.QtTest import QTest
    from deeptrainer.moe_ui import MoeDialog
    import time
    app = QApplication.instance() or QApplication([])
    dialog = MoeDialog([])
    dialog.show()
    assert not dialog.live.isEnabled()
    dialog.local.click()
    start = time.monotonic()
    while dialog.timer.isActive():
        app.processEvents()
        QTest.qWait(10)
        assert time.monotonic()-start<25
    assert dialog.report and dialog.report["live"] is None, dialog.status.text()
    assert dialog.matrix.rowCount()==8 and dialog.paths.rowCount()==24
    assert dialog.network.rowCount()==0 and dialog.compare.item(0,7).text()=="—"
    dialog.layer.setValue(2)
    dialog.matrix.setCurrentCell(1,2)
    assert "E2 × E3" in dialog.caption.text()
    assert dialog.owners.currentRow()==1
    assert dialog.grab().save(str(tmp_path/"placement.png"))
    dialog.close()


def test_reuse_with_heterogeneous_limits(tmp_path):
    path = tmp_path/"map.json"
    original = moe.study(capacity=[6,12])
    assert original["optimized"]["slots"][0]<=6
    path.write_text(json.dumps(original),encoding="utf-8")
    shifted = moe.study(validation=[12,37,6,42,4],map_path=path,capacity=[6,12])
    assert shifted["layout"]==original["layout"] and shifted["reused_map"]
    assert shifted["trace_id"]!=original["trace_id"]
    with pytest.raises(ValueError,match="limits"):
        moe.study(map_path=path,capacity=[8,8])
    original["layout"][0][0] = [0,0]
    original["layout_id"] = digest(original["layout"])
    path.write_text(json.dumps(original),encoding="utf-8")
    with pytest.raises(ValueError,match="replica"):
        moe.study(map_path=path)
