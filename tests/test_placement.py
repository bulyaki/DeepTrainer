"""Physical relay arithmetic, selection and deployment with real pinned clients."""
from contextlib import ExitStack
from itertools import combinations, permutations
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from deeptrainer import fleet, models, pipeline, placement
from tests.test_network_host import client


def profile(machine,memory,speed,delay,mbps):
    return dict(machine=machine,memory=memory,ms_per_layer_token=speed,
                latency_ms=delay,mbps=mbps,reserve=5)


def test_placement_matches_exhaustive_orders_and_intervals():
    sizes = [11,8,6,7,12,19]
    hosts = [profile("a",52,.9,1,800), profile("b",38,.1,2,1000),
             profile("c",140,1.5,8,76),profile("d",70,.7,.01,.001)]
    # Two complete evaluations of three then four input positions.
    # Each hidden row has 16 floats; final logits have 100 floats.
    hidden = 256+344
    final = 536*2
    actual = placement.solve(sizes,hosts,16,100,3,2,tied=10,scratch=3,final_scratch=6)
    for count in range(1,5):
        costs = []
        for order in permutations(hosts,count):
            for cuts in combinations(range(1,len(sizes)),count-1):
                cost = 4*max(p["latency_ms"] for p in order)
                for p,start,stop in zip(order,(0,*cuts),(*cuts,len(sizes))):
                    last = stop == len(sizes)
                    size = sum(sizes[start:stop]) - (10 if count==1 else 0)
                    if size+5+(6 if last else 3)>p["memory"]:
                        break
                    payload = (hidden if start else 0)+(final if last else hidden)
                    cost += (stop-start)*7*p["ms_per_layer_token"]
                    cost += 4*p["latency_ms"] + payload*8/(p["mbps"]*1000)
                else:
                    costs.append(cost)
        assert [r["latency_ms"] for r in actual if len(r["order"])==count] == pytest.approx(sorted(costs)[:2])
    assert 3 not in actual[0]["order"]
    assert actual[0]["wire_bytes"] == hidden*2*(len(actual[0]["order"])-1)+final


def test_no_fit_and_tied_readout():
    hosts = [profile("a",45,.1,1,50)]
    assert not placement.solve([25,25],hosts,2,10,1)
    plan = placement.solve([25,25],hosts,2,10,1,tied=10)[0]
    assert plan["stages"][0]["free_bytes"] == 0
    with pytest.raises(ValueError,match="distinct"):
        placement.solve([25,25],hosts+hosts,2,10,1)


def test_equal_cost_ties_and_planning_cancellation():
    # All transfer costs are exact binary fractions. The first two of the
    # equally good two-stage paths share host order but have different cuts.
    hosts = [profile(name,100,1.,0.,2.048) for name in ("a","b","c")]
    choices = placement.solve([5]*4,hosts,3,3,1)
    two = [(c["order"],c["cuts"]) for c in choices if len(c["order"])==2]
    assert two == [([0,1],[1]),([0,1],[2])]

    checks = []
    def cancel():
        checks.append(True)
        if len(checks)==2:
            raise InterruptedError("cancel placement")
    with pytest.raises(InterruptedError,match="cancel placement"):
        placement.solve([5]*4,hosts,3,3,1,check=cancel)
    assert len(checks)==2


def test_final_stage_reconsiders_expired_starts_and_wide_totals():
    # With scratch, only A can serve a prefix and it fits one layer. B has
    # no room until the final stage, when all three remaining layers fit.
    hosts = [profile("a",85,1.,0.,10),profile("b",65,1.,0.,10)]
    choices = placement.solve([20]*4,hosts,3,3,1,scratch=60,final_scratch=0)
    two = [c for c in choices if len(c["order"])==2]
    assert [(c["order"],c["cuts"]) for c in two] == [([0,1],[1])]
    assert [s["free_bytes"] for s in two[0]["stages"]] == [0,0]

    size = (1<<63)-1
    exact = profile("a",3*size+5,1.,0.,10)
    assert placement.solve([size]*3,[exact],3,3,1)[0]["stages"][0]["bytes"]==3*size
    exact["memory"] -= 1
    assert not placement.solve([size]*3,[exact],3,3,1)


def test_warmup_and_cancel():
    calls = []
    def generate(seq):
        calls.append(tuple(seq))
        if len(calls) == 2:
            raise RuntimeError("failed run")
        return 4,[]
    summary, _ = placement._sample(generate,[1],1,3,lambda:None,[7])
    assert summary["runs"] == summary["mismatches"] == 2
    assert summary["failures"] == 1 and summary["decode_tps"] is None
    def cancel():
        raise InterruptedError()
    with pytest.raises(InterruptedError):
        placement._sample(generate,[1],1,3,cancel)
    assert len(calls) == 4
    assert placement._summarize([],3,None)["p95_ms"] is None


def test_paired_benchmark_and_deploy(tmp_path):
    ctx = SimpleNamespace(work=tmp_path,memory=2<<30,disk=2<<30,check=lambda:None)
    info = models.inspect_model()
    path = tmp_path/pipeline.export(info,pipeline.plan(info,2,3,ctx),ctx)
    with ExitStack() as stack:
        hosts = [stack.enter_context(client(tmp_path/f"host{i}")) for i in range(2)]
        fleet.deploy(hosts,path)
        report = placement.measure(hosts,path,"",[1,3,7],steps=2,repeats=2)
        assert report["active"]["runs"]==2 and report["active"]["mismatches"]==0
        assert all(host["token"] not in json.dumps(report) for host in hosts)
        assert report["active"]["wire_bytes"] == 2*(128+172)+2*88
        assert all(p["calibration"]=="Active stage" for p in report["profiles"])
        destination = tmp_path/"published"
        destination.mkdir()
        index = next(i for i,c in enumerate(report["candidates"]) if len(c["order"])==1)
        with pytest.raises(ValueError,match="identity"):
            placement.publish(destination,"",hosts[::-1],report,index)
        subset, manifest = placement.publish(destination,"",hosts,report,index)
        assert len(subset) == 1
        assert json.loads(Path(manifest).read_bytes())["stages"][0]["bytes"] == info["parameters"]*4
        reference = fleet.infer(hosts,path,[1,3,7])["logits"]
        fleet.deploy(subset,manifest)
        assert fleet.infer(subset,manifest,[1,3,7])["logits"] == reference


def test_replay_non_minimax_partition(tmp_path):
    import torch
    local = Path(os.environ["DEEPTRAINER_BUILD_DIR"])/"real"/"143000"
    if not local.is_dir():
        pytest.skip("Pinned Pythia unavailable")
    ctx = SimpleNamespace(work=tmp_path,memory=2<<30,disk=2<<30,check=lambda:None,progress=lambda *_:None)
    info = models.import_model({"model": str(local)},ctx)
    plan = pipeline.placed_plan(info,[2],3,ctx)
    assert plan["cuts"] != pipeline.plan(info,2,3,ctx)["cuts"]
    path = tmp_path/pipeline.export(info,plan,ctx)
    output = pipeline.execute(path,[1,3,7],ctx)
    cfg,w = models.load_model(local)
    torch.testing.assert_close(output,placement.forward(w,torch.tensor([[1,3,7]]),cfg),rtol=0,atol=0)


def test_measure_choose_and_export_in_dialog(tmp_path,monkeypatch):
    import time
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtWidgets import QApplication, QFileDialog
    from deeptrainer.placement_ui import PlacementDialog
    from deeptrainer.desktop import style
    app = QApplication.instance() or QApplication([])
    style(app)

    def wait_for_job():
        deadline = time.monotonic()+30
        while dialog.job:
            app.processEvents()
            time.sleep(.01)
            assert time.monotonic() < deadline,dialog.status.text()
        app.processEvents()

    ctx = SimpleNamespace(work=tmp_path,memory=2<<30,disk=2<<30,check=lambda:None)
    info = models.inspect_model()
    path = tmp_path/pipeline.export(info,pipeline.plan(info,2,3,ctx),ctx)
    with ExitStack() as stack:
        hosts = [stack.enter_context(client(tmp_path/f"host{i}")) for i in range(2)]
        fleet.deploy(hosts,path)
        dialog = PlacementDialog(hosts,str(path))
        measurements,selected = [],[]
        dialog.measured.connect(measurements.append)
        dialog.ready.connect(lambda entries,manifest:selected.append((entries,manifest)))
        dialog.show()
        dialog.run.click()
        dialog.stop.click()
        wait_for_job()
        assert not measurements and "Stopped" in dialog.status.text()
        dialog.run.click()
        wait_for_job()
        assert measurements and measurements[0]["active"]["mismatches"]==0,dialog.status.text()
        assert dialog.results.rowCount()==2
        dialog.observed.setChecked(True)
        assert len(dialog.flow.items)==2 and "round trip" in dialog.detail.text()
        dialog.observed.setChecked(False)
        row = next(i for i,c in enumerate(dialog.report["candidates"]) if c["order"]==[1,0])
        dialog.choices.setCurrentCell(row,0)
        assert [i for i,*_ in dialog.flow.items]==[1,0]
        target = tmp_path/"export"
        target.mkdir()
        monkeypatch.setattr(QFileDialog,"getExistingDirectory",lambda *_:str(target))
        dialog.export.click()
        wait_for_job()
        assert selected == [(hosts[::-1],str(target/"pipeline"/"manifest.json"))],dialog.status.text()
