from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest

from deeptrainer import common, notebook


class DummyCtx:
    def __init__(
        self,
        work: Path,
        memory: int = 512 * 1024 * 1024,
        disk: int = 256 * 1024 * 1024,
    ) -> None:
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.memory = memory
        self.disk = disk
        self.cancelled = False
        self.progress_events: list[tuple[float, str]] = []

    def check(self) -> None:
        if self.cancelled:
            raise RuntimeError("Operation cancelled")

    def progress(self, fraction: float, message: str = "") -> None:
        self.progress_events.append((float(fraction), str(message)))

    def pause(self, frame_dict: dict[str, Any]) -> str:
        return "continue"


def test_S20_T01(tmp_path: Path) -> None:
    """S20-T01: CHANNEL with intact fact, removed fact, and distractor; removed source never misclassified as retrieval failure."""
    ctx = DummyCtx(tmp_path / "t01")
    res = notebook.OPERATIONS["context_retention_study"](
        {
            "fixture": "CHANNEL",
            "ordered_candidates": [" 3", " 7"],
            "conditions": [
                {"name": "intact", "remove_fact": False, "fact_position": "start", "distractor_count": 0},
                {"name": "removed", "remove_fact": True, "fact_position": "start", "distractor_count": 0},
                {
                    "name": "distractor",
                    "remove_fact": False,
                    "fact_position": "start",
                    "distractor_count": 2,
                    "distractor_strength": 2.5,
                    "delay_tokens": 5,
                },
            ],
            "seed": 7,
        },
        ctx,
    )

    # Input availability, measured response, uncertainty, and failure locations reported separately.
    assert "input_availability" in res
    assert "measured_response" in res
    assert "uncertainty" in res
    assert "failure_locations" in res

    assert res["input_availability"]["counts"]["present"] == 4
    assert res["input_availability"]["counts"]["removed"] == 2
    assert res["failure_locations"]["removed_sources_misclassified_as_retrieval_failure"] == 0
    assert res["failure_locations"]["counts"]["input_omission"] == 2

    removed_trials = [t for t in res["trials"] if t["condition"] == "removed"]
    assert len(removed_trials) == 2
    for t in removed_trials:
        assert t["input_availability"] == "removed"
        assert t["fact_retained_in_input"] is False
        assert t["classification"] == "source_removed"
        assert t["failure_location"] == "input_omission"
        assert t["is_retrieval_failure"] is False

    # Eligible retrieval accuracy denominator excludes removed sources (only 4 retained trials).
    assert res["measured_response"]["eligible_retained_trials"] == 4
    assert res["measured_response"]["excluded_unavailable_trials"] == 2
    assert res["measured_response"]["retrieval_accuracy_on_retained_input"]["denominator"] == 4

    # Intact trials succeed; strong distractor trials record distractor_interference as a retrieval failure.
    intact_trials = [t for t in res["trials"] if t["condition"] == "intact"]
    assert all(t["classification"] == "retrieved" and t["response"]["matches_target"] for t in intact_trials)

    distractor_trials = [t for t in res["trials"] if t["condition"] == "distractor"]
    assert all(t["input_availability"] == "present" and t["is_retrieval_failure"] is True for t in distractor_trials)
    assert all(t["failure_location"] == "retrieval_distractor" for t in distractor_trials)

    # Artifact written only inside ctx.work.
    art_path = ctx.work / res["artifact"]["relative_path"]
    assert art_path.exists()


def test_S20_T02(tmp_path: Path) -> None:
    """S20-T02: Review supported, contradicted, and insufficient_evidence statements; retain disagreements/unknowns and never treat absent evidence as falsity."""
    ctx = DummyCtx(tmp_path / "t02")
    res = notebook.OPERATIONS["grounded_answer_study"](
        {
            "evidence_set": [
                {"id": "ev_1", "text": "Guitar signal is routed to channel 3."},
                {"id": "ev_2", "text": "Microphone does not use phantom power."},
            ],
            "expected_answer": "Channel 3",
            "abstention_option": {"allowed": True, "label": "insufficient_evidence", "phrases": ["abstain"]},
            "statements": [
                {
                    "id": "stmt_sup",
                    "text": "Guitar signal is routed to channel 3.",
                    "label": "supported",
                    "supporting_evidence_ids": ["ev_1"],
                    "reviewer_labels": ["supported", "supported"],
                },
                {
                    "id": "stmt_con",
                    "text": "Microphone uses phantom power.",
                    "label": "contradicted",
                    "contradicting_evidence_ids": ["ev_2"],
                    "reviewer_labels": ["contradicted", "insufficient_evidence"],
                },
                {
                    "id": "stmt_insuf",
                    "text": "The amplifier serial number ends in 9.",
                    "label": "insufficient_evidence",
                    "explicit_empty_evidence": True,
                    "proposed_label": "contradicted",
                    "reviewer_labels": ["insufficient_evidence", "unknown"],
                },
            ],
        },
        ctx,
    )

    assert res["denominator"] == 3
    assert res["categories"]["supported"]["count"] == 1
    assert res["categories"]["supported"]["denominator"] == 3
    assert res["categories"]["contradicted"]["count"] == 1
    assert res["categories"]["contradicted"]["denominator"] == 3
    assert res["categories"]["insufficient_evidence"]["count"] == 1
    assert res["categories"]["insufficient_evidence"]["denominator"] == 3

    # Absent evidence alone must NEVER be treated as proof of falsity, even when proposed_label='contradicted'.
    assert res["absent_evidence_treated_as_falsity"] is False
    assert len(res["blocked_absent_as_falsity_attempts"]) == 1
    assert res["blocked_absent_as_falsity_attempts"][0]["statement_id"] == "stmt_insuf"
    assert res["blocked_absent_as_falsity_attempts"][0]["enforced_category"] == "insufficient_evidence"

    # Disagreements and unknowns are retained with denominators.
    assert res["disagreements"]["denominator"] == 3
    assert res["disagreements"]["count"] >= 2
    disagreement_ids = {d["statement_id"] for d in res["disagreements"]["items"]}
    assert "stmt_con" in disagreement_ids
    assert "stmt_insuf" in disagreement_ids

    assert res["unknowns"]["denominator"] == 3
    assert res["unknowns"]["count"] >= 1
    assert any(u["statement_id"] == "stmt_insuf" for u in res["unknowns"]["items"])


def test_S20_T03(tmp_path: Path) -> None:
    """S20-T03: Synthetic addition suite with carry/no-carry examples; deliberately wrong output linked to exact input, variant, and captured step."""
    ctx = DummyCtx(tmp_path / "t03")
    res = notebook.OPERATIONS["reasoning_error_study"](
        {
            "task_type": "arithmetic",
            "cases": [
                {"id": "nc_1", "a": 12, "b": 25, "expected": "37"},
                {"id": "nc_2", "a": 31, "b": 42, "expected": "73"},
                {"id": "c_1", "a": 18, "b": 27, "expected": "45"},
                {"id": "c_2", "a": 49, "b": 36, "expected": "85"},
            ],
            "variants": [
                {"id": "direct", "template": "{a} + {b} ="},
                {"id": "worded", "template": "Sum {a} and {b}:"},
            ],
            "outputs": {
                "c_1::direct": {
                    "output": "35",
                    "captured_step": {
                        "step_index": 1,
                        "hook": "tens_column",
                        "detail": "Dropped carry from 8 + 7 = 15",
                    },
                }
            },
        },
        ctx,
    )

    assert res["by_stratum"]["no_carry"]["count"] == 4
    assert res["by_stratum"]["no_carry"]["denominator"] == 4
    assert res["by_stratum"]["carry"]["count"] == 3
    assert res["by_stratum"]["carry"]["denominator"] == 4

    assert res["failure_count"] == 1
    failure = res["linked_failures"][0]
    assert failure["case_id"] == "c_1"
    assert failure["variant_id"] == "direct"
    assert failure["exact_input"] == "18 + 27 ="
    assert failure["expected_answer"] == "45"
    assert failure["observed_output"] == "35"
    assert failure["error_type"] == "carry_error"
    assert failure["captured_step"]["hook"] == "tens_column"
    assert failure["captured_step_id"]

    trial_file = ctx.work / failure["trial_artifact_path"]
    assert trial_file.exists()
    assert common.file_sha(trial_file) == failure["trial_artifact_sha256"]


def test_S20_T04(tmp_path: Path) -> None:
    """S20-T04: Compare identity control, removed block, and alternative memory design; report metrics and flag unmatched budgets before differences."""
    ctx = DummyCtx(tmp_path / "t04")
    res = notebook.OPERATIONS["alternative_design_study"](
        notebook.EXAMPLES["alternative_design_study"],
        ctx,
    )

    # Budget audit is flagged before differences in presentation order.
    assert res["presentation_order"] == ["budget_audit", "variants", "differences"]
    assert res["budget_audit"]["flagged_before_differences"] is True
    assert res["budget_audit"]["budgets_matched"] is False
    assert res["budget_audit"]["unmatched_count"] >= 1

    unmatched_pairs = {(u["variant_id"], u["field"]) for u in res["budget_audit"]["unmatched_budgets"]}
    assert ("alternative_memory", "data_exposure_tokens") in unmatched_pairs

    by_id = {v["id"]: v for v in res["variants"]}
    assert set(by_id.keys()) == {"identity_control", "removed_block", "alternative_memory"}

    # Required metrics reported on every variant.
    for v in res["variants"]:
        assert v["parameters"] > 0
        assert v["data_exposure"] is not None
        assert v["accuracy"]["denominator"] > 0
        assert v["latency_ms"] >= 0.0
        assert v["peak_memory_bytes"] > 0

    # Removed block has strictly fewer parameters than identity control.
    assert by_id["removed_block"]["parameters"] < by_id["identity_control"]["parameters"]
    # Alternative memory sliding window reduces KV cache bytes compared to full context.
    assert by_id["alternative_memory"]["kv_cache_bytes"] < by_id["identity_control"]["kv_cache_bytes"]

    diff_by_id = {d["variant_id"]: d for d in res["differences"]}
    assert diff_by_id["alternative_memory"]["budget_matched"] is False
    assert len(diff_by_id["alternative_memory"]["budget_warnings"]) >= 1


def test_S20_T05(tmp_path: Path) -> None:
    """S20-T05: SERIES with missing checkpoint (30) and contradicted example; interval, uncertainty, drop, and example IDs inspectable on plotted points."""
    ctx = DummyCtx(tmp_path / "t05")
    # Pass shuffled SERIES to verify deterministic ordering.
    series = list(reversed(common.fixture("SERIES")))
    res = notebook.OPERATIONS["knowledge_timeline_study"](
        {
            "series": series,
            "threshold": 0.75,
            "schedule_interval": 10,
            "denominator": 20,
            "counterexamples": [
                {
                    "id": "ce_contradicted_40",
                    "step": 40,
                    "prompt": "Withheld transfer prompt #7",
                    "expected": " 7",
                    "observed": " 3",
                    "status": "contradicted",
                    "feature_ids": ["feat_3"],
                    "circuit_ids": ["circ_h0"],
                }
            ],
            "feature_links": {"10": ["feat_0"], "20": ["feat_0"], "40": ["feat_3"]},
            "circuit_links": {"20": ["circ_h0"], "40": ["circ_h0"]},
        },
        ctx,
    )

    assert res["input_was_shuffled"] is True
    assert res["first_crossing_interval"] == [0, 10]
    assert res["first_crossing_label"] == "(0, 10]"
    assert res["confirmed_at"] == 20
    assert res["missing_checkpoints"] == [30]
    assert len(res["regressions"]) == 1
    assert res["regressions"][0]["to_step"] == 40
    assert res["regressions"][0]["missing_intermediate_steps"] == [30]
    assert pytest.approx(res["regressions"][0]["drop"], abs=1e-6) == 0.2

    by_step = {p["step"]: p for p in res["plot_points"]}
    assert by_step[30]["missing"] is True
    assert by_step[30]["score"] is None
    assert by_step[10]["interval"] == [0, 10]
    assert by_step[10]["uncertainty"]["denominator"] == 20
    assert by_step[10]["uncertainty"]["ci_low"] is not None

    # Contradicted example, drop, interval, and uncertainty are directly inspectable on plotted point 40.
    pt40 = by_step[40]
    assert pt40["interval"] == [20, 40]
    assert pytest.approx(pt40["drop"], abs=1e-6) == 0.2
    assert pt40["regression_detected"] is True
    assert pt40["uncertainty"]["denominator"] == 20
    assert "ce_contradicted_40" in pt40["example_ids"]
    assert "ce_contradicted_40" in pt40["counterexample_ids"]
    assert "feat_3" in pt40["feature_ids"]
    assert "circ_h0" in pt40["circuit_ids"]


def test_S20_T06(tmp_path: Path) -> None:
    """S20-T06: Complete study manually with no assistant; with mock assistant reject over-budget proposal and execute 2-trial revision, keeping both in notebook."""
    # 1. Manual study without any assistant.
    ctx_manual = DummyCtx(tmp_path / "t06_manual")
    manual_res = notebook.OPERATIONS["assisted_enquiry"](
        {
            "mode": "manual",
            "question": "Does Head 0 mediate ROUTE output?",
            "trials": [
                {"id": "m1", "intervention": "A_head0_into_B"},
                {"id": "m2", "intervention": "A_head1_into_B"},
            ],
            "seed": 7,
        },
        ctx_manual,
    )
    assert manual_res["assistant_used"] is False
    assert len(manual_res["executed_runs"]) == 2
    assert manual_res["executed_runs"][0]["metrics"]["margin"] == 4.0
    assert manual_res["executed_runs"][1]["metrics"]["margin"] == -4.0

    # 2. Mock assistant: reject over-budget proposal and execute permitted 2-trial revision.
    ctx_assist = DummyCtx(tmp_path / "t06_assist")
    assist_res = notebook.OPERATIONS["assisted_enquiry"](
        {
            "mode": "mock_assistant",
            "notebook": manual_res["notebook"],
            "seed": 7,
        },
        ctx_assist,
    )
    assert assist_res["assistant_used"] is True
    assert assist_res["rejected_count"] == 1
    assert assist_res["executed_count"] == 1
    assert len(assist_res["executed_runs"]) == 2

    nb_proposals = assist_res["notebook"]["proposals"]
    assert len(nb_proposals) == 2
    assert nb_proposals[0]["status"] == "rejected"
    assert nb_proposals[0]["rejection_code"] == "over_budget"
    assert nb_proposals[0]["executed"] is False
    assert nb_proposals[0]["run_ids"] == []

    assert nb_proposals[1]["status"] == "executed"
    assert nb_proposals[1]["executed"] is True
    assert len(nb_proposals[1]["run_ids"]) == 2
    assert nb_proposals[1]["model_revision"] == assist_res["model_revision"]

    # 3. Model identity mismatch or unapproved grant must also be rejected without executing.
    ctx_deny = DummyCtx(tmp_path / "t06_deny")
    deny_res = notebook.OPERATIONS["assisted_enquiry"](
        {
            "mode": "proposal",
            "notebook": assist_res["notebook"],
            "grant": {"grant_id": "g_ok", "approved": True, "max_trials": 2, "max_cost": 1.0},
            "proposals": [
                {
                    "proposal_id": "prop_wrong_model",
                    "hypothesis": "Test wrong model revision.",
                    "falsification_criterion": "Zero delta.",
                    "controls": ["identity"],
                    "model_revision": "WRONG_REVISION_HASH",
                    "plan": {"trial_count": 1, "estimated_cost": 0.1, "trials": [{"id": "x1", "intervention": "identity"}]},
                }
            ],
        },
        ctx_deny,
    )
    assert deny_res["rejected_count"] == 1
    assert deny_res["executed_count"] == 0
    assert deny_res["proposal_results"][0]["rejection_code"] == "model_identity_mismatch"
    # All three proposals (previous 2 + rejected wrong-model) remain in notebook audit trail.
    assert len(deny_res["notebook"]["proposals"]) == 3


def test_S20_T07(tmp_path: Path) -> None:
    """S20-T07: Export null result with competing explanation to JSON/HTML; reopen offline; missing supporting run marks claim incomplete without deleting analyst note."""
    ctx_exp = DummyCtx(tmp_path / "t07_export")
    created = notebook.OPERATIONS["create_notebook"](
        {
            "title": "Head 1 Null Result Study",
            "question": "Does Head 1 attention weight causally change channel output?",
            "competing_hypotheses": [
                {
                    "id": "H1",
                    "role": "primary",
                    "statement": "Head 1 attention weight causally alters channel logits.",
                    "outcome": "null",
                },
                {
                    "id": "H2",
                    "role": "competing",
                    "statement": "Head 1 output projection is zero; Head 0 carries the entire effect.",
                    "outcome": "supported",
                },
            ],
            "controls": ["identity", "other_head", "reverse"],
        },
        ctx_exp,
    )

    updated = notebook.OPERATIONS["update_notebook"](
        {
            "notebook": created["notebook"],
            "add_runs": [
                {
                    "run_id": "run_h1_null_1",
                    "status": "succeeded",
                    "metrics": {"margin": -4.0, "delta": 0.0, "recovery": 0.0},
                },
                {
                    "run_id": "run_h0_ctrl_1",
                    "status": "succeeded",
                    "metrics": {"margin": 4.0, "delta": 8.0, "recovery": 1.0},
                },
            ],
            "add_transformations": [
                {
                    "id": "tr_margin",
                    "method": "logit_margin",
                    "formula": "logit(' 3') - logit(' 7')",
                }
            ],
            "add_interventions": [
                {
                    "id": "iv_route",
                    "controls": ["identity", "other_head", "reverse"],
                    "run_ids": ["run_h1_null_1", "run_h0_ctrl_1"],
                }
            ],
            "add_claims": [
                {
                    "claim_id": "claim_h1_null",
                    "statement": "Patching Head 1 produced 0.0 logit change across ROUTE controls.",
                    "value": 0.0,
                    "units": "logits",
                    "denominator": 2,
                    "run_ids": ["run_h1_null_1"],
                },
                {
                    "claim_id": "claim_h0_positive",
                    "statement": "Patching Head 0 produced +8.0 logit change.",
                    "value": 8.0,
                    "units": "logits",
                    "denominator": 2,
                    "run_ids": ["run_h0_ctrl_1"],
                },
            ],
            "add_analyst_notes": [
                {
                    "note_id": "note_keep_me",
                    "author": "researcher",
                    "text": "Null effect for Head 1 must remain visible even if a run file is missing later.",
                    "linked_claim_ids": ["claim_h1_null"],
                }
            ],
            "add_limitations": ["Evaluated on the deterministic ROUTE fixture only."],
            "amendment_reason": "record_null_and_control_runs",
        },
        ctx_exp,
    )

    exported = notebook.OPERATIONS["export_report"](
        {
            "notebook": updated["notebook"],
            "outcome": "null",
            "output_dir": "pkg_null",
            "include_html": True,
        },
        ctx_exp,
    )

    pkg_dir = Path(exported["package_dir"])
    assert (pkg_dir / "report.json").exists()
    assert (pkg_dir / "report.html").exists()
    assert (pkg_dir / "manifest.json").exists()
    assert (pkg_dir / "replay_plan.json").exists()

    # Verify separated report sections and offline self-contained HTML (no remote links).
    rep = exported["report"]
    for key in (
        "observations",
        "transformations",
        "hypotheses",
        "tested_interventions",
        "competing_explanations",
        "quantitative_claims",
        "limitations",
        "analyst_notes",
    ):
        assert key in rep
    assert len(rep["competing_explanations"]) >= 1
    assert rep["metadata"]["outcome"] == "null"

    html_text = (pkg_dir / "report.html").read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text
    assert "Head 1 Null Result Study" in html_text
    assert "note_keep_me" in html_text

    # 1. Clean offline replay succeeds with all claims complete.
    ctx_replay_ok = DummyCtx(tmp_path / "t07_replay_ok")
    replayed_ok = notebook.OPERATIONS["replay_report"]({"package_path": str(pkg_dir)}, ctx_replay_ok)
    assert replayed_ok["offline"] is True
    assert replayed_ok["replay_status"] == "verified"
    assert replayed_ok["complete_claim_count"] == 2
    assert replayed_ok["incomplete_claim_count"] == 0
    assert replayed_ok["null_result_preserved"] is True

    # 2. Remove a supporting run file and reopen offline.
    missing_run_file = pkg_dir / "runs" / "run_h1_null_1.json"
    assert missing_run_file.exists()
    missing_run_file.unlink()

    ctx_replay_missing = DummyCtx(tmp_path / "t07_replay_missing")
    replayed_missing = notebook.OPERATIONS["replay_report"]({"package_path": str(pkg_dir)}, ctx_replay_missing)

    assert replayed_missing["replay_status"] == "incomplete"
    assert replayed_missing["incomplete_claim_count"] == 1
    assert replayed_missing["complete_claim_count"] == 1

    incomp = replayed_missing["incomplete_claims"][0]
    assert incomp["claim_id"] == "claim_h1_null"
    assert incomp["status"] == "incomplete"
    assert "run:run_h1_null_1" in incomp["missing_dependencies"]

    # Analyst's note, competing explanation, and null result are preserved intact.
    assert replayed_missing["analyst_notes_preserved"] is True
    assert len(replayed_missing["analyst_notes"]) == 1
    assert replayed_missing["analyst_notes"][0]["note_id"] == "note_keep_me"
    assert "Null effect for Head 1" in replayed_missing["analyst_notes"][0]["text"]
    assert len(replayed_missing["competing_explanations"]) >= 1
    assert replayed_missing["null_result_preserved"] is True


def test_S20_T08_api_lazy_imports_and_guards(tmp_path: Path) -> None:
    """Contract check: OPERATIONS/EXAMPLES parity, lazy torch import, path escape & denominator/cancel/disk guards."""
    assert set(notebook.OPERATIONS.keys()) == set(notebook.EXAMPLES.keys())

    # Verify no top-level import of torch or heavy ML/GUI frameworks in deeptrainer/notebook.py.
    tree = ast.parse(inspect.getsource(notebook))
    forbidden_top_level = {"torch", "transformers", "onnx", "onnxruntime", "PySide6"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_top_level
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_top_level

    # Missing denominator in a quantitative claim raises ValueError.
    ctx = DummyCtx(tmp_path / "guards")
    nb = notebook.OPERATIONS["create_notebook"]({"question": "Check denominator guard?"}, ctx)["notebook"]
    with pytest.raises(ValueError, match="denominator"):
        notebook.OPERATIONS["update_notebook"](
            {
                "notebook": nb,
                "add_claims": [{"claim_id": "bad", "statement": "No denom", "value": 1.0, "run_ids": ["r1"]}],
            },
            ctx,
        )

    # Path traversal out of ctx.work raises ValueError.
    with pytest.raises(ValueError, match="escapes"):
        notebook.OPERATIONS["export_report"]({"notebook": nb, "output_dir": "../escape"}, ctx)

    # Cancellation raises immediately via ctx.check().
    ctx_cancel = DummyCtx(tmp_path / "cancel")
    ctx_cancel.cancelled = True
    with pytest.raises(RuntimeError, match="cancelled"):
        notebook.OPERATIONS["context_retention_study"]({}, ctx_cancel)

    # Disk ceiling guard enforced before write.
    ctx_tiny_disk = DummyCtx(tmp_path / "tiny_disk", disk=32)
    with pytest.raises(Exception):
        notebook.OPERATIONS["create_notebook"]({"question": "Exceed tiny disk budget"}, ctx_tiny_disk)
