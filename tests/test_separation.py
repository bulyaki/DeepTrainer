"""Functional separation acceptance on deterministic FP32 model predictions."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from deeptrainer import dense, models, separation as study
from deeptrainer.common import digest
from deeptrainer.inference import forward


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(work=tmp_path, memory=1 << 30, disk=1 << 30, check=lambda: None,
                           progress=lambda *_: None)


def by_id(report):
    return {row["id"]: row for row in report["candidates"]}


def test_coupling_distinguishes_shared_and_independent_demand(ctx):
    demand = np.array([[[9., 0, 6, 0]], [[0., 8, 0, 5]]])
    assert study._functional_coupling(demand)["normalized_cut"] == 0
    ones = [1, 1]
    zeros = [0, 0]
    owners, _, cut, _ = study._assign_with_budgets(demand, 2, ones, ones, zeros, zeros, ctx)
    assert cut == 0 and owners[0] == {"heads": [0, 1], "neurons": [0, 1]}
    same = np.ones_like(demand)
    assert study._functional_coupling(same)["coupling_ratio"] == pytest.approx(.5)
    _, _, cut, _ = study._assign_with_budgets(same, 2, ones, ones, zeros, zeros, ctx)
    _, _, residual, _ = study._assign_with_budgets(same, 2, ones, ones, ones, ones, ctx)
    assert cut == .5 and residual == 0


def test_capacity_aware_assignments_and_boundaries(ctx):
    params = dict(capacities=[3400, 4400], overlaps=[0, 50, 100], tokens=7, mbps=10, latency_ms=2)
    report = study.separation_study(params, ctx)
    rows = by_id(report)
    assert rows["pipeline"]["host_bytes"] == [2656, 3648] and rows["pipeline"]["fits"]
    assert rows["pipeline"]["predicted_link_ms"] == pytest.approx(2 + 7*8*4*.008/10)
    assert rows["sync"]["host_bytes"] == rows["route-0"]["host_bytes"] == [3360, 4128]
    assert rows["sync"]["predicted_transfer_bytes"] == 8 * rows["pipeline"]["predicted_transfer_bytes"]
    assert rows["route-capfit"]["host_bytes"] == [3360, 4384]
    assert rows["route-capfit"]["fits"] and not rows["route-50"]["fits"]
    assert rows["route-0"]["residual_cut"] > rows["route-50"]["residual_cut"] > rows["route-100"]["residual_cut"]
    assert rows["route-100"]["max_tv"] == 0 and not rows["route-100"]["exact"]
    assert rows["route-50"]["overlap_bytes"] == rows["route-50"]["total_bytes"] - rows["sync"]["total_bytes"]
    assert report["diagnostics"]["observed_network_traffic"] == {"measured": False, "bytes": None}
    assert report["selected"] == "pipeline"
    assert report == study.separation_study(params, ctx)
    assert report == json.loads((ctx.work / "separation.json").read_bytes())


def test_blocked_capacity_and_untested_routes_refuse_export(ctx):
    report = study.separation_study(dict(capacities=[1, 2], export=True), ctx)
    assert report["selected"] is None and not report["frontier"]
    assert report["diagnostics"]["abstained"] and report["diagnostics"]["abstain_reasons"]
    assert all(not r["fits"] and not r["qualified"] for r in report["candidates"])
    report = study.separation_study(dict(calibration=["1", "2"], validation=["1 1", "1 1 1"],
                                         overlaps=[50], max_drift=1, export=True), ctx)
    assert not by_id(report)["route-50"]["covered"]
    assert report["diagnostics"]["routed_abstained"] and report["evidence"]["export_status"] == "abstained"
    assert not (ctx.work / "compact").exists()


def test_held_out_drift_matches_independent_reopen(ctx):
    import torch
    # The same held-out prompts used by the compact decoder's existing acceptance test.
    validation = [[2, 12], [15, 12], [4, 7], [8, 7]]
    report = study.separation_study(dict(validation=validation, overlaps=[50], max_drift=.05, export=True), ctx)
    saved = report["compact"]
    assert saved["candidate"] == report["selected"] == "route-50"
    route = by_id(report)["route-50"]
    assert not route["exact"] and route["on_frontier"] and route["matches"] == 4
    detail = report["diagnostics"]["candidates_detail"]["route-50"]
    assignment = json.loads((ctx.work / detail["assignment_file"]).read_bytes())
    assert digest(assignment) == detail["assignment_digest"]
    assert assignment["validation_id"] == digest(validation)
    cfg, weights = models.load_model()
    info = models.inspect_model()
    tvs = []
    for ids, expected in zip(validation, report["evidence"]["validation_routes"], strict=True):
        idx, scores, _ = dense.predict(info, ctx.work / saved["manifest"], saved["digest"], ids, ctx)
        assert idx == expected
        baseline = forward(weights, torch.tensor([ids]), cfg)[0, -1].double().softmax(-1)
        tvs.append(float((scores - baseline).abs().sum()) / 2)
    assert max(tvs) == pytest.approx(route["max_tv"])
    assert 0 < route["max_tv"] <= .05
    assert route["mean_tv"] == pytest.approx(sum(tvs) / 4)


def test_exact_baseline_is_measured_not_assumed(ctx, monkeypatch):
    def bad_projection(config, weights, ids, *args):
        logits = forward(weights, ids, config)
        logits[0, -1, 0] += 100
        return logits

    monkeypatch.setattr(study, "_sync_prediction", bad_projection)
    rows = by_id(study.separation_study(dict(overlaps=[0]), ctx))
    assert rows["pipeline"]["max_tv"] == 0
    assert rows["sync"]["max_tv"] > .1 and not rows["sync"]["qualified"]


def test_refuse_leakage_invalid_capacities_and_unmapped_models(ctx):
    from safetensors.numpy import save_file
    for params in (dict(validation=["1 3 7", "1 4"]), dict(capacities=[10]), dict(capacities=[100, .5]),
                   dict(overlaps=[-1]), dict(max_drift=float("nan")), dict(revision="changed")):
        with pytest.raises(ValueError):
            study.separation_study(params, ctx)
    path = ctx.work / "unknown.safetensors"
    save_file({"example": np.zeros(1, dtype=np.float32)}, str(path))
    with pytest.raises(ValueError, match="mapped TINY or Pythia"):
        study.separation_study({"model": str(path)}, ctx)
