from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import deeptrainer.circuits as circuits
from deeptrainer.common import file_sha


@dataclass
class DummyCtx:
    work: Path
    memory: int = 256 * 1024 * 1024
    disk: int = 256 * 1024 * 1024
    cancelled: bool = False
    capabilities: dict[str, Any] | None = None
    progress_log: list[tuple[float, str]] = field(default_factory=list)

    def check(self) -> None:
        if self.cancelled:
            raise RuntimeError("cancelled")

    def progress(self, fraction: float, message: str = "") -> None:
        assert 0.0 <= fraction <= 1.0
        self.progress_log.append((fraction, message))

    def pause(self, frame: dict[str, Any]) -> str:
        return "continue"


def test_S19_T01_candidate_graph_masks_disconnected_and_unavailable_feature(tmp_path: Path) -> None:
    ctx = DummyCtx(work=tmp_path)
    res = circuits.OPERATIONS["build_candidate_graph"](
        {
            "fixture": "ROUTE",
            "include_disconnected_control": True,
            "include_masked_future": True,
            "unavailable_features": ["missing_sae_feature"],
        },
        ctx,
    )

    assert set(res["valid_node_ids"]) == {"head_0", "head_1", "logits"}
    assert set(res["valid_edge_ids"]) == {"head_0->logits", "head_1->logits"}
    assert len(res["paths"]) == 2

    excluded_nodes = {item["id"]: item["reason"] for item in res["excluded_nodes"]}
    assert excluded_nodes["disconnected_control"] == "disconnected_from_target"
    assert excluded_nodes["future_source"] == "masked_future"
    assert excluded_nodes["missing_sae_feature"] == "unavailable_feature"

    excluded_edges = {item["id"]: item["reason"] for item in res["excluded_edges"]}
    assert excluded_edges["future_source->logits"] == "masked_future"
    assert excluded_edges["missing_sae_feature->logits"] == "incident_unavailable_node"

    cyclic_graph = {
        "nodes": [
            {"id": "a", "op": "linear"},
            {"id": "b", "op": "linear"},
        ],
        "edges": [
            {"source": "a", "target": "b"},
            {"source": "b", "target": "a"},
        ],
        "target_node": "b",
    }
    with pytest.raises(ValueError, match="cycle"):
        circuits.OPERATIONS["build_candidate_graph"]({"graph": cyclic_graph}, ctx)


def test_S19_T02_search_exhaustive_budget_limit_and_no_gradient_worker(tmp_path: Path) -> None:
    ctx = DummyCtx(work=tmp_path)

    full = circuits.OPERATIONS["search_circuits"](
        {
            "fixture": "ROUTE",
            "method": "exhaustive",
            "budget": 16,
            "seed": 7,
            "ablation_mode": "zero",
        },
        ctx,
    )
    assert full["complete"] is True
    assert full["coverage"] == pytest.approx(1.0)
    assert full["stop_reason"] == "complete"
    assert full["best_circuit"]["edges"] == ["head_0->logits"]
    assert full["best_circuit"]["score"] == pytest.approx(4.0)
    assert full["minimal_circuits"] == [["head_0->logits"]]
    assert len(full["history"]) == 4

    capped = circuits.OPERATIONS["search_circuits"](
        {
            "fixture": "ROUTE",
            "method": "exhaustive",
            "budget": 1,
            "seed": 7,
            "ablation_mode": "zero",
        },
        ctx,
    )
    assert capped["evaluations_used"] == 1
    assert capped["complete"] is False
    assert capped["coverage"] < 1.0
    assert capped["stop_reason"] == "budget_exhausted"
    assert len(capped["history"]) == 1

    greedy = circuits.OPERATIONS["search_circuits"](
        {
            "fixture": "ROUTE",
            "method": "greedy",
            "budget": 16,
            "seed": 7,
            "ablation_mode": "zero",
        },
        ctx,
    )
    assert greedy["best_circuit"]["edges"] == ["head_0->logits"]

    grad = circuits.OPERATIONS["search_circuits"](
        {
            "fixture": "ROUTE",
            "method": "gradient",
            "budget": 4,
            "seed": 7,
            "ablation_mode": "zero",
        },
        ctx,
    )
    assert grad["evidence_type"] == "estimated_gradient"
    assert grad["gradient_attributions"]["head_0->logits"] == pytest.approx(4.0)
    assert grad["gradient_attributions"]["head_1->logits"] == pytest.approx(0.0)
    assert grad["best_circuit"]["edges"] == ["head_0->logits"]

    no_grad_ctx = DummyCtx(work=tmp_path, capabilities={"gradients": False})
    caps = circuits.OPERATIONS["circuit_capabilities"]({}, no_grad_ctx)
    assert caps["methods"]["gradient"]["enabled"] is False
    assert caps["methods"]["gradient"]["code"] == "unsupported_operation"

    with pytest.raises(ValueError, match="unsupported_operation"):
        circuits.OPERATIONS["search_circuits"](
            {
                "fixture": "ROUTE",
                "method": "gradient",
                "budget": 4,
            },
            no_grad_ctx,
        )


def test_S19_T03_fork_edge_vs_whole_node_interventions(tmp_path: Path) -> None:
    ctx = DummyCtx(work=tmp_path)

    edge_res = circuits.OPERATIONS["path_intervention"](
        {
            "fixture": "FORK",
            "interventions": [
                {"scope": "edge", "target": "parent->branch_0", "action": "replace", "value": 4.0},
            ],
            "compare_whole_node": "parent",
            "replacement_value": 4.0,
        },
        ctx,
    )
    assert edge_res["intervention_kind"] == "edge"
    assert edge_res["baseline_score"] == pytest.approx(16.0)
    assert edge_res["score"] == pytest.approx(22.0)
    assert edge_res["node_values"]["parent"] == pytest.approx(2.0)
    assert edge_res["node_values"]["branch_0"] == pytest.approx(12.0)
    assert edge_res["node_values"]["branch_1"] == pytest.approx(10.0)
    assert "branch_1" in edge_res["fixed_nodes"]
    assert "branch_0" in edge_res["recomputed_nodes"]
    assert "total" in edge_res["recomputed_nodes"]

    cmp_whole = edge_res["whole_node_comparison"]
    assert cmp_whole["score"] == pytest.approx(32.0)
    assert cmp_whole["difference_from_edge"] == pytest.approx(10.0)
    assert cmp_whole["node_values"]["branch_0"] == pytest.approx(12.0)
    assert cmp_whole["node_values"]["branch_1"] == pytest.approx(20.0)
    assert "branch_0" in cmp_whole["recomputed_nodes"]
    assert "branch_1" in cmp_whole["recomputed_nodes"]

    node_res = circuits.OPERATIONS["path_intervention"](
        {
            "fixture": "FORK",
            "interventions": [
                {"scope": "node", "target": "parent", "action": "replace"},
            ],
        },
        ctx,
    )
    assert node_res["intervention_kind"] == "whole_node"
    assert node_res["score"] == pytest.approx(32.0)
    assert node_res["intervened_nodes"] == ["parent"]
    assert node_res["fixed_nodes"] == []


def test_S19_T04_route_validation_controls_and_export(tmp_path: Path) -> None:
    ctx = DummyCtx(work=tmp_path)

    val = circuits.OPERATIONS["validate_circuit"](
        {
            "fixture": "ROUTE",
            "circuit_edges": ["head_0->logits"],
            "ablation_mode": "zero",
            "seed": 7,
            "num_random_controls": 4,
            "held_out_examples": [
                {"id": "h1", "inputs": {"head_0": 3.0, "head_1": 11.0}},
                {"id": "h2", "inputs": {"head_0": -1.5, "head_1": 4.0}},
            ],
            "export_interventions_path": "exports/route_interventions.json",
        },
        ctx,
    )

    assert val["clean_score"] == pytest.approx(4.0)
    assert val["retained_score"] == pytest.approx(4.0)
    assert val["retained_fraction"] == pytest.approx(1.0)
    assert val["removal_score"] == pytest.approx(0.0)
    assert val["removal_effect"] == pytest.approx(4.0)
    assert val["size"] == 1

    per_edge = {row["edge_id"]: row for row in val["per_edge_removal"]}
    assert per_edge["head_0->logits"]["score_without"] == pytest.approx(0.0)
    assert per_edge["head_1->logits"]["score_without"] == pytest.approx(4.0)
    assert per_edge["head_1->logits"]["delta_from_clean"] == pytest.approx(0.0)

    ctrls = val["random_controls"]
    assert ctrls["count"] == 1
    assert ctrls["samples"][0]["edges"] == ["head_1->logits"]
    assert ctrls["samples"][0]["retained_score"] == pytest.approx(0.0)
    assert ctrls["circuit_beats_controls_fraction"] == pytest.approx(1.0)

    assert val["held_out"]["status"] == "evaluated"
    assert val["held_out"]["sample_count"] == 2
    assert val["held_out"]["examples"][0]["retained_score"] == pytest.approx(6.0)
    assert val["held_out"]["examples"][1]["retained_score"] == pytest.approx(-3.0)

    exp = val["exports"]["interventions"]
    exported_file = tmp_path / exp["handle"]
    assert exported_file.exists()
    assert file_sha(exported_file) == exp["sha256"]
    exported_data = json.loads(exported_file.read_text(encoding="utf-8"))
    exported_ids = {item["id"] for item in exported_data["interventions"]}
    assert {"keep_circuit_only", "remove_circuit", "remove_edge:head_0->logits", "remove_edge:head_1->logits"}.issubset(exported_ids)

    patch_b_with_a_head0 = circuits.OPERATIONS["path_intervention"](
        {
            "fixture": "ROUTE",
            "condition": "B",
            "interventions": [{"scope": "edge", "target": "head_0->logits", "action": "replace"}],
        },
        ctx,
    )
    assert patch_b_with_a_head0["baseline_score"] == pytest.approx(-4.0)
    assert patch_b_with_a_head0["score"] == pytest.approx(4.0)
    assert patch_b_with_a_head0["recovery"]["normalized_recovery"] == pytest.approx(1.0)

    zero_b_head0 = circuits.OPERATIONS["path_intervention"](
        {
            "fixture": "ROUTE",
            "condition": "B",
            "interventions": [{"scope": "edge", "target": "head_0->logits", "action": "zero"}],
        },
        ctx,
    )
    assert zero_b_head0["score"] == pytest.approx(0.0)
    assert zero_b_head0["recovery"]["normalized_recovery"] == pytest.approx(0.5)

    equal_margin = circuits.OPERATIONS["path_intervention"](
        {
            "fixture": "ROUTE",
            "condition": "A",
            "donor_inputs": {"head_0": 2.0, "head_1": 1.0},
            "interventions": [{"scope": "edge", "target": "head_0->logits", "action": "replace"}],
        },
        ctx,
    )
    assert equal_margin["recovery"]["recovery_status"] == "undefined"
    assert equal_margin["recovery"]["normalized_recovery"] is None


def test_S19_T05_redundant_single_vs_joint_deletion_and_alternatives(tmp_path: Path) -> None:
    ctx = DummyCtx(work=tmp_path)

    res = circuits.OPERATIONS["analyze_redundancy"](
        {
            "fixture": "REDUNDANT",
            "ablation_mode": "zero",
            "budget": 16,
            "seed": 7,
            "groups": {
                "remove_left": ["left->output"],
                "remove_right": ["right->output"],
                "remove_both": ["left->output", "right->output"],
            },
            "examples": [
                {"id": "both_active", "inputs": {"left": 1.0, "right": 1.0}},
                {"id": "left_only", "inputs": {"left": 1.0, "right": 0.0}},
            ],
        },
        ctx,
    )

    assert res["clean_score"] == pytest.approx(1.0)
    assert res["single_deletions"]["left->output"]["score"] == pytest.approx(1.0)
    assert res["single_deletions"]["left->output"]["preserves_behavior"] is True
    assert res["single_deletions"]["right->output"]["score"] == pytest.approx(1.0)
    assert res["single_deletions"]["right->output"]["preserves_behavior"] is True

    grouped = {row["group"]: row for row in res["grouped_ablations"]}
    assert grouped["remove_left"]["score"] == pytest.approx(1.0)
    assert grouped["remove_right"]["score"] == pytest.approx(1.0)
    assert grouped["remove_both"]["score"] == pytest.approx(0.0)
    assert grouped["remove_both"]["preserves_behavior"] is False

    assert res["has_redundancy"] is True
    assert len(res["compensating_pairs"]) == 1
    assert set(res["compensating_pairs"][0]["edges"]) == {"left->output", "right->output"}
    assert res["compensating_pairs"][0]["interaction_effect"] == pytest.approx(-1.0)

    assert res["exhaustive_complete"] is True
    assert res["alternative_circuits"] == [["left->output"], ["right->output"]]
    assert res["order_dependence"]["order_dependent"] is True
    assert res["dataset_sensitivity"]["status"] == "evaluated"
    assert res["dataset_sensitivity"]["sensitive"] is True


def test_S19_T06_export_reopen_replay_and_model_digest_guard(tmp_path: Path) -> None:
    ctx = DummyCtx(work=tmp_path)

    exported = circuits.OPERATIONS["export_circuit"](
        {
            "fixture": "ROUTE",
            "circuit_edges": ["head_0->logits"],
            "ablation_mode": "zero",
            "seed": 7,
            "filename": "bundles/route_planted.json",
        },
        ctx,
    )
    assert (tmp_path / exported["handle"]).exists()
    ev_by_id = {e["edge_id"]: e for e in exported["edge_evidence"]}
    assert ev_by_id["head_0->logits"]["evidence_type"] == "measured"
    assert ev_by_id["head_0->logits"]["value"] == pytest.approx(4.0)
    assert ev_by_id["head_0->logits"]["supporting_trials"]
    assert ev_by_id["head_1->logits"]["value"] == pytest.approx(0.0)

    replayed = circuits.OPERATIONS["replay_circuit"](
        {
            "handle": exported["handle"],
            "expected_sha256": exported["sha256"],
        },
        ctx,
    )
    assert replayed["validated"] is True
    assert replayed["reusable_as_evidence"] is True
    assert replayed["model_match"] is True
    assert replayed["scores_match"] is True
    assert replayed["max_abs_error"] == pytest.approx(0.0)
    assert replayed["replayed_scores"]["retained_score"] == pytest.approx(4.0)
    assert replayed["replayed_scores"]["removal_score"] == pytest.approx(0.0)

    mismatch = circuits.OPERATIONS["replay_circuit"](
        {
            "handle": exported["handle"],
            "current_model_digest": "0" * 64,
        },
        ctx,
    )
    assert mismatch["validated"] is False
    assert mismatch["reusable_as_evidence"] is False
    assert mismatch["model_match"] is False
    assert mismatch["status"] == "rejected_model_mismatch"
    assert mismatch["diagnostic"]["code"] == "changed_source"
    assert mismatch["replayed_scores"] is None

    bundle_path = tmp_path / exported["handle"]
    tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
    tampered["recorded_scores"]["retained_score"] = 999.0
    bundle_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity_error"):
        circuits.OPERATIONS["replay_circuit"]({"handle": exported["handle"]}, ctx)


def test_general_nonlinear_graph_and_operations_examples(tmp_path: Path) -> None:
    ctx = DummyCtx(work=tmp_path)
    custom_graph = {
        "name": "nonlinear_mlp_route",
        "nodes": [
            {"id": "x0", "kind": "token", "op": "input", "position": 0, "order": 0, "value": 3.0},
            {"id": "x1", "kind": "token", "op": "input", "position": 0, "order": 0, "value": -2.0},
            {"id": "h_pos", "kind": "ffn", "op": "relu", "position": 0, "order": 1},
            {"id": "h_neg", "kind": "ffn", "op": "relu", "position": 0, "order": 1},
            {"id": "out", "kind": "output", "op": "sum", "position": 0, "order": 2},
        ],
        "edges": [
            {"id": "x0->h_pos", "source": "x0", "target": "h_pos", "weight": 2.0},
            {"id": "x1->h_neg", "source": "x1", "target": "h_neg", "weight": 2.0},
            {"id": "h_pos->out", "source": "h_pos", "target": "out", "weight": 1.5},
            {"id": "h_neg->out", "source": "h_neg", "target": "out", "weight": 1.5},
        ],
        "target_node": "out",
        "target_position": 0,
    }
    search = circuits.OPERATIONS["search_circuits"](
        {
            "graph": custom_graph,
            "objective": {"kind": "scalar"},
            "method": "exhaustive",
            "budget": 32,
        },
        ctx,
    )
    assert search["clean_score"] == pytest.approx(9.0)
    assert search["best_circuit"]["edges"] == ["h_pos->out", "x0->h_pos"]

    assert set(circuits.OPERATIONS.keys()) == set(circuits.EXAMPLES.keys())
    for op_name, fn in circuits.OPERATIONS.items():
        out = fn(dict(circuits.EXAMPLES[op_name]), ctx)
        assert isinstance(out, dict)
        json.dumps(out)


def test_tiny_model_circuit_study_and_replay(tmp_path: Path) -> None:
    ctx = DummyCtx(work=tmp_path)
    study = circuits.OPERATIONS["model_circuit_study"](
        {
            "model": "",
            "ids": [1, 3, 7],
            "target_position": 2,
            "pos_token": 7,
            "neg_token": 3,
            "top_k": 2,
            "export_filename": "tiny_study.json",
        },
        ctx,
    )
    assert len(study["components"]) == 6
    assert len(study["selected_circuit"]) == 2
    assert math.isfinite(study["scores"]["clean_score"])
    assert study["export"] is not None

    replay = circuits.OPERATIONS["replay_circuit"](
        {
            "handle": study["export"]["handle"],
            "expected_sha256": study["export"]["sha256"],
        },
        ctx,
    )
    assert replay["validated"] is True
    assert replay["model_match"] is True
    assert replay["scores_match"] is True


def test_lazy_torch_import_and_safety_guards(tmp_path: Path) -> None:
    source = Path(circuits.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "torch"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "torch"

    ctx = DummyCtx(work=tmp_path)
    with pytest.raises(ValueError, match="invalid_bounds"):
        circuits.OPERATIONS["export_circuit"](
            {
                "fixture": "ROUTE",
                "circuit_edges": ["head_0->logits"],
                "filename": "../escape.json",
            },
            ctx,
        )

    cancel_ctx = DummyCtx(work=tmp_path, cancelled=True)
    with pytest.raises(RuntimeError, match="cancelled"):
        circuits.OPERATIONS["search_circuits"](
            {"fixture": "ROUTE", "method": "exhaustive", "budget": 4},
            cancel_ctx,
        )
