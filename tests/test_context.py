from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from deeptrainer import context as ctx_mod
from deeptrainer import interventions as int_mod


class _TestCtx:
    def __init__(self, work: Path, cancel_on_check: int | None = None) -> None:
        self.work = work
        self.work.mkdir(parents=True, exist_ok=True)
        self.memory = 256 * 1024 * 1024
        self.disk = 256 * 1024 * 1024
        self.cancel_on_check = cancel_on_check
        self.checks = 0
        self.progress_events: list[tuple[float, str]] = []
        self.pause_frames: list[dict[str, Any]] = []

    def check(self) -> None:
        self.checks += 1
        if self.cancel_on_check is not None and self.checks >= self.cancel_on_check:
            raise RuntimeError("cancelled")

    def progress(self, fraction: float, message: str) -> None:
        assert 0.0 <= fraction <= 1.0
        self.progress_events.append((fraction, message))

    def pause(self, frame_dict: dict[str, Any]) -> str:
        self.pause_frames.append(frame_dict)
        return "continue"


def test_S08_T01(tmp_path: Path) -> None:
    """S08-T01: Triangular ATTENTION fixture row sums, masked cells, labels, and missing rows never rendered as zeros."""
    ctx = _TestCtx(tmp_path / "s08_t01")
    res = ctx_mod.inspect_attention(
        {
            "source": "fixture",
            "fixture": "ATTENTION",
            "query_labels": ["q0", "q1", "q2"],
            "key_labels": ["k0", "k1", "k2"],
        },
        ctx,
    )
    view = res["view"]
    assert view["direction"] == "query_to_key"
    assert view["key_order"] == "left_to_right"
    assert view["query_labels"] == ["q0", "q1", "q2"]
    assert view["key_labels"] == ["k0", "k1", "k2"]
    assert view["masked_cells"] == [[0, 1], [0, 2], [1, 2]]
    assert all(math.isclose(s, 1.0, abs_tol=1e-9) for s in view["row_sums"])
    assert view["probabilities"][2] == [0.1, 0.2, 0.7]
    assert view["cell_states"][0] == ["value", "masked", "masked"]
    assert res["aggregation"]["rule"]

    # Missing row must remain None / "missing" and never become zeros
    res_missing = ctx_mod.inspect_attention(
        {
            "source": "fixture",
            "fixture": "ATTENTION",
            "missing_rows": [1],
        },
        ctx,
    )
    mview = res_missing["view"]
    assert mview["missing_rows"] == [1]
    assert mview["row_states"] == ["present", "missing", "present"]
    assert mview["probabilities"][1] is None
    assert mview["row_sums"][1] is None
    assert mview["cell_states"][1] == ["missing", "missing", "missing"]

    # Also verify real TINY attention + pre-softmax score capture
    res_tiny = ctx_mod.inspect_attention(
        {
            "source": "model",
            "model": "",
            "layer": 0,
            "input_ids": [1, 3, 7],
            "aggregation": "mean",
        },
        ctx,
    )
    assert res_tiny["view"]["pre_softmax_available"] is True
    assert len(res_tiny["heads"]) == 2
    assert res_tiny["aggregation"]["method"] == "mean"
    assert res_tiny["view"]["max_row_sum_error"] < 1e-5


def test_S08_T02(tmp_path: Path) -> None:
    """S08-T02: First generated token links to query index 2; left crop preserves both local and absolute coordinates."""
    ctx = _TestCtx(tmp_path / "s08_t02")
    full = ctx_mod.align_prediction(
        {
            "input_ids": [1, 3, 7],
            "left_crop": 0,
            "output_index": 0,
            "run_model": True,
            "model": "",
        },
        ctx,
    )
    sel = full["selected_output"]
    assert sel["predicted_by_local_query"] == 2
    assert sel["predicted_by_absolute_position"] == 2
    assert sel["source_local_positions"] == [0, 1, 2]
    assert sel["source_absolute_positions"] == [0, 1, 2]

    cropped = ctx_mod.align_prediction(
        {
            "input_ids": [1, 3, 7],
            "left_crop": 1,
            "output_index": 0,
            "run_model": False,
        },
        ctx,
    )
    csel = cropped["selected_output"]
    assert csel["source_token_ids"] == [3, 7]
    assert csel["source_local_positions"] == [0, 1]
    assert csel["source_absolute_positions"] == [1, 2]
    assert csel["predicted_by_local_query"] == 1
    assert csel["predicted_by_absolute_position"] == 2
    assert len(cropped["cropped_prefix"]) == 1
    assert cropped["cropped_prefix"][0]["absolute_position"] == 0


def test_S08_T03(tmp_path: Path) -> None:
    """S08-T03: Find repeated mentions in separate turns with distinct jump targets; missing provenance stays unclassified."""
    ctx = _TestCtx(tmp_path / "s08_t03")
    res = ctx_mod.search_context(
        {
            "segments": [
                {
                    "text": "Guitar: channel 3.",
                    "source_type": "prompt_turn",
                    "turn_index": 0,
                    "token_ids": [1, 3, 7],
                },
                {
                    "text": "Microphone: channel 7.",
                    "source_type": "retrieved_passage",
                    "turn_index": 1,
                    "token_ids": [2, 7, 3],
                },
                {
                    "text": "Guitar: channel",
                    "turn_index": 2,
                    "token_ids": [1, 3],
                },
            ],
            "query_text": "Guitar",
            "query_token_ids": [1, 3],
        },
        ctx,
    )
    matches = res["text_matches"]
    assert len(matches) == 2
    assert res["repeated_mention"] is True
    assert matches[0]["turn_index"] == 0
    assert matches[1]["turn_index"] == 2
    assert matches[0]["jump_target"]["global_char_start"] != matches[1]["jump_target"]["global_char_start"]
    assert matches[0]["classification"] == "prompt_turn"
    # Segment without provenance MUST stay unclassified
    assert matches[1]["classification"] == "unclassified"
    assert res["segments"][2]["classification"] == "unclassified"
    assert len(res["token_matches"]) == 2


def test_S08_T04(tmp_path: Path) -> None:
    """S08-T04: 4-position sliding window over 6 positions yields visible range 2-5; no-eviction adapter reports unknown."""
    ctx = _TestCtx(tmp_path / "s08_t04")
    res = ctx_mod.trace_cache(
        {
            "total_positions": 6,
            "window_size": 4,
            "layers": 2,
            "num_query_heads": 16,
            "num_kv_heads": 4,
            "head_dim": 64,
            "dtype_bytes": 2,
            "supports_eviction_events": True,
        },
        ctx,
    )
    final = res["final_step"]
    assert final["visible_range"] == [2, 5]
    assert final["visible_positions"] == [2, 3, 4, 5]
    assert final["evicted_positions"] == [0, 1]
    assert final["layers"][0]["position_states"]["0"] == "evicted"
    assert final["layers"][0]["position_states"]["2"] == "cached"
    assert final["layers"][0]["position_states"]["5"] == "recomputed"
    assert final["layers"][0]["key_shape"] == [1, 4, 4, 64]
    assert res["geometry"]["group_size"] == 4
    assert len(res["geometry"]["kv_to_query_heads"]["0"]) == 4

    # Verification plan §4 KV byte oracle: 2 layers, B=1, 2048 pos, 4 KV heads, width 64, FP16 -> 4 MiB
    oracle = ctx_mod.trace_cache(
        {
            "total_positions": 1,
            "window_size": None,
            "layers": 2,
            "batch_size": 1,
            "num_query_heads": 16,
            "num_kv_heads": 4,
            "head_dim": 64,
            "dtype_bytes": 2,
        },
        ctx,
    )
    assert oracle["final_step"]["kv_bytes"] * 2048 == 4 * 1024 * 1024

    # Adapter lacking eviction events reports unknown lifecycle
    unknown = ctx_mod.trace_cache(
        {
            "total_positions": 6,
            "window_size": 4,
            "supports_eviction_events": False,
        },
        ctx,
    )
    assert unknown["lifecycle_status"] == "unknown"
    assert unknown["final_step"]["lifecycle_status"] == "unknown"
    assert unknown["final_step"]["visible_range"] is None


def test_S08_T05(tmp_path: Path) -> None:
    """S08-T05: CHANNEL swap shows changed tokens & deltas; token-count change reports shifts and requires alignment."""
    ctx = _TestCtx(tmp_path / "s08_t05")
    res = ctx_mod.compare_variants(
        {
            "use_channel_fixture": True,
            "candidate_order": [" 3", " 7"],
            "model": "",
        },
        ctx,
    )
    assert res["tokenizer_mode"] == "synthetic_id_fixture"
    assert "Synthetic" in res["evidence"]
    assert res["candidate_order"] == [" 3", " 7"]
    var = res["variants"][0]
    assert len(var["changed_tokens"]) >= 2
    assert var["token_count_delta"] == 0
    assert var["delta_log_prob_margin"] is not None
    assert var["delta_logit_margin"] is not None
    assert len(var["candidate_deltas"]) == 2
    assert (ctx.work / res["artifact"]["path"]).exists()

    # Token count change without alignment fails when position comparison is requested
    with pytest.raises(ValueError, match="position_alignment"):
        ctx_mod.compare_variants(
            {
                "original_ids": [1, 3, 7],
                "variants": [
                    {
                        "name": "inserted",
                        "edit_type": "insertion",
                        "token_ids": [1, 2, 3, 7],
                    }
                ],
                "candidate_order": [3, 7],
                "compare_positions": True,
                "model": "",
            },
            ctx,
        )

    # Supplying valid alignment succeeds and reports exact position shifts
    aligned = ctx_mod.compare_variants(
        {
            "original_ids": [1, 3, 7],
            "variants": [
                {
                    "name": "inserted",
                    "edit_type": "insertion",
                    "token_ids": [1, 2, 3, 7],
                    "position_alignment": [[0, 0], [1, 2], [2, 3]],
                }
            ],
            "candidate_order": [3, 7],
            "compare_positions": True,
            "model": "",
        },
        ctx,
    )
    v_al = aligned["variants"][0]
    assert v_al["position_shifted"] is True
    assert v_al["token_count_delta"] == 1
    assert v_al["position_comparison_status"] == "aligned"
    assert len(v_al["aligned_position_deltas"]) == 3


def test_S08_T06(tmp_path: Path) -> None:
    """S08-T06: 3 distances x 2 positions x 2 repeats -> 12 attempts; out-of-window separate from wrong_answer."""
    ctx = _TestCtx(tmp_path / "s08_t06")
    res = ctx_mod.study_distance(
        {
            "distances": [2, 4, 10],
            "positions": ["early", "late"],
            "distractors": [1],
            "repeats": 2,
            "window_size": 8,
            "target": " 3",
            "alternative": " 7",
            "seed": 7,
            "model": "",
        },
        ctx,
    )
    assert res["total_planned"] == 12
    assert res["total_accounted"] == 12
    assert len(res["trials"]) == 12
    counts = res["category_counts"]
    assert sum(counts.values()) == 12
    assert counts["out_of_window"] >= 4
    for trial in res["trials"]:
        if trial["outcome"] == "out_of_window":
            assert trial["correct"] is None
            assert trial["margin"] is None
    for cond in res["by_condition"]:
        assert cond["denominator_total"] == 2
        if cond["denominator_in_window"] > 0:
            assert cond["accuracy_ci95"] is not None
        else:
            assert cond["accuracy_in_window"] is None
            assert cond["accuracy_ci95"] is None


def test_S08_T07(tmp_path: Path) -> None:
    """S08-T07: ROUTE distractor has 0.99 attention but 0 output effect; exported report preserves distinction."""
    ctx = _TestCtx(tmp_path / "s08_t07")
    res = ctx_mod.context_study_report(
        {
            "fixture": "ROUTE",
            "include_experimental": True,
            "export_filename": "route_context_study.json",
        },
        ctx,
    )
    assert res["epistemic_separation"]["heatmap_alone_establishes_causality"] is False
    comp_map = {c["component_id"]: c for c in res["components"]}
    assert comp_map["head_0"]["is_causal_source"] is True
    assert comp_map["head_0"]["experimental_dependence"]["raw_change"] == pytest.approx(8.0)
    assert comp_map["head_1"]["attention_weight"]["value"] == pytest.approx(0.99)
    assert comp_map["head_1"]["experimental_dependence"]["raw_change"] == pytest.approx(0.0)
    assert comp_map["head_1"]["is_causal_source"] is False
    assert comp_map["head_1"]["classification"] == "high_attention_non_causal_distractor"

    # Heatmap-only mode cannot label anything causal
    attn_only = ctx_mod.context_study_report(
        {
            "fixture": "ROUTE",
            "include_experimental": False,
            "export_filename": "route_attention_only.json",
        },
        ctx,
    )
    assert all(c["is_causal_source"] is False for c in attn_only["components"])
    assert all(c["classification"] == "attention_only_not_causal" for c in attn_only["components"])

    # Verify persisted export on disk under ctx.work retains distinction
    exported_path = ctx.work / res["artifact"]["path"]
    assert exported_path.exists()
    reloaded = json.loads(exported_path.read_text(encoding="utf-8"))
    reloaded_h1 = next(c for c in reloaded["components"] if c["component_id"] == "head_1")
    assert reloaded_h1["is_causal_source"] is False
    assert reloaded_h1["attention_weight"]["establishes_causality"] is False


def test_S09_T01(tmp_path: Path) -> None:
    """S09-T01: Verification plan vector operations, invalid pool/direction rejection, and keep_only sibling list."""
    ctx = _TestCtx(tmp_path / "s09_t01")
    vec = [3.0, 4.0]

    r_zero = int_mod.apply_vector_intervention({"vector": vec, "operation": "zero"}, ctx)
    assert r_zero["result"] == [0.0, 0.0]

    r_gain = int_mod.apply_vector_intervention({"vector": vec, "operation": "gain", "strength": 2.0}, ctx)
    assert r_gain["result"] == [6.0, 8.0]

    r_add = int_mod.apply_vector_intervention(
        {"vector": vec, "operation": "add_direction", "direction": [1.0, 0.0], "strength": 2.0}, ctx
    )
    assert r_add["result"] == [5.0, 4.0]

    r_rem = int_mod.apply_vector_intervention(
        {"vector": vec, "operation": "remove_direction", "direction": [1.0, 0.0]}, ctx
    )
    assert r_rem["result"] == [0.0, 4.0]

    r_mean = int_mod.apply_vector_intervention(
        {"vector": vec, "operation": "mean_replace", "pool": [[1.0, 2.0], [5.0, 8.0]]}, ctx
    )
    assert r_mean["result"] == [3.0, 5.0]

    r_res = int_mod.apply_vector_intervention(
        {"vector": vec, "operation": "resample", "pool_name": "singleton", "pool": [[1.0, 2.0]]}, ctx
    )
    assert r_res["result"] == [1.0, 2.0]
    assert r_res["change_log"][0]["meta"]["pool_name"] == "singleton"
    assert r_res["change_log"][0]["meta"]["selected_index"] == 0

    r_keep = int_mod.apply_vector_intervention(
        {
            "vector": [10.0, 20.0, 30.0],
            "operation": "keep_only",
            "group_members": ["h0", "h1", "h2"],
            "keep": ["h0"],
        },
        ctx,
    )
    assert r_keep["result"] == [10.0, 0.0, 0.0]
    assert r_keep["change_log"][0]["meta"]["suppressed_siblings"] == ["h1", "h2"]

    # Empty mean pool fails before execution
    with pytest.raises(ValueError, match="non-empty"):
        int_mod.apply_vector_intervention({"vector": vec, "operation": "mean_replace", "pool": []}, ctx)

    # Zero-length direction fails before execution
    with pytest.raises(ValueError, match="Zero-length"):
        int_mod.apply_vector_intervention(
            {"vector": vec, "operation": "remove_direction", "direction": [0.0, 0.0]}, ctx
        )
    with pytest.raises(ValueError, match="Zero-length"):
        int_mod.apply_vector_intervention(
            {"vector": vec, "operation": "add_direction", "direction": [0.0, 0.0], "strength": 1.0}, ctx
        )


def test_S09_T02(tmp_path: Path) -> None:
    """S09-T02: Unequal head widths and unequal token spans fail without explicit mapping; no implicit broadcasting."""
    ctx = _TestCtx(tmp_path / "s09_t02")

    # Unequal head widths rejected
    with pytest.raises(ValueError, match="Unequal head widths"):
        int_mod.check_compatibility(
            {
                "donor": {
                    "hook": "blocks.0.head_output",
                    "shape": [1, 2, 3, 8],
                    "axes": ["batch", "head", "token", "head_dim"],
                    "dtype": "float32",
                },
                "recipient": {
                    "hook": "blocks.0.head_output",
                    "shape": [1, 2, 3, 4],
                    "axes": ["batch", "head", "token", "head_dim"],
                    "dtype": "float32",
                },
            },
            ctx,
        )

    # Unequal head widths accepted with explicit validated mapping
    ok_hw = int_mod.check_compatibility(
        {
            "donor": {
                "hook": "blocks.0.head_output",
                "shape": [1, 2, 3, 8],
                "axes": ["batch", "head", "token", "head_dim"],
                "dtype": "float32",
            },
            "recipient": {
                "hook": "blocks.0.head_output",
                "shape": [1, 2, 3, 4],
                "axes": ["batch", "head", "token", "head_dim"],
                "dtype": "float32",
            },
            "mapping": {"head_width_mapping": {"type": "channel_indices", "indices": [0, 2, 4, 6]}},
        },
        ctx,
    )
    assert ok_hw["compatible"] is True
    assert ok_hw["head_width_mapped"] is True

    # Unequal token spans rejected even on real TINY patch_model without token_alignment
    with pytest.raises(ValueError, match="Unequal token spans"):
        int_mod.patch_model(
            {
                "model": "",
                "recipient_ids": [1, 3, 7],
                "donor_ids": [1, 7, 3, 2],
                "candidate_ids": [3, 7],
                "interventions": [
                    {"order": 0, "hook": "blocks.0.head_output", "operation": "replace", "head": 0}
                ],
            },
            ctx,
        )

    # Succeeds once explicit token_alignment is supplied
    ok_tok = int_mod.patch_model(
        {
            "model": "",
            "recipient_ids": [1, 3, 7],
            "donor_ids": [1, 7, 3, 2],
            "candidate_ids": [3, 7],
            "interventions": [
                {
                    "order": 0,
                    "hook": "blocks.0.head_output",
                    "operation": "replace",
                    "head": 0,
                    "token_alignment": [[0, 0], [1, 1], [3, 2]],
                }
            ],
        },
        ctx,
    )
    assert ok_tok["change_log"][0]["meta"]["compatibility"]["token_mapped"] is True
    assert ok_tok["controls"]["identity"]["metrics"]["raw_change"] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError, match="donor_pos"):
        int_mod.patch_model({"interventions": [{"operation": "replace", "hook": "blocks.0.output",
                                               "token_alignment": [[3, 2]]}], "donor_ids": [1, 2, 3]}, ctx)

    # No implicit broadcasting for size-1 axes
    with pytest.raises(ValueError, match="no implicit broadcasting"):
        int_mod.check_compatibility(
            {
                "donor": {
                    "hook": "blocks.0.head_output",
                    "shape": [1, 1, 3, 4],
                    "axes": ["batch", "head", "token", "head_dim"],
                },
                "recipient": {
                    "hook": "blocks.0.head_output",
                    "shape": [1, 2, 3, 4],
                    "axes": ["batch", "head", "token", "head_dim"],
                },
            },
            ctx,
        )


def test_S09_T03(tmp_path: Path) -> None:
    """S09-T03: Gain 3 then add 1 on 2 -> 7; reverse -> 9; unordered overlap rejected; baseline isolated."""
    ctx = _TestCtx(tmp_path / "s09_t03")
    fwd = int_mod.apply_vector_intervention(
        {
            "value": 2.0,
            "interventions": [
                {"order": 0, "hook": "h", "operation": "gain", "strength": 3.0},
                {"order": 1, "hook": "h", "operation": "add", "value": 1.0},
            ],
        },
        ctx,
    )
    assert fwd["result"] == pytest.approx(7.0)
    assert fwd["baseline"] == pytest.approx(2.0)

    rev = int_mod.apply_vector_intervention(
        {
            "value": 2.0,
            "interventions": [
                {"order": 0, "hook": "h", "operation": "add", "value": 1.0},
                {"order": 1, "hook": "h", "operation": "gain", "strength": 3.0},
            ],
        },
        ctx,
    )
    assert rev["result"] == pytest.approx(9.0)
    assert rev["baseline"] == pytest.approx(2.0)

    # Unordered overlap (same order or missing order) rejected
    with pytest.raises(ValueError, match="Unordered overlap"):
        int_mod.apply_vector_intervention(
            {
                "value": 2.0,
                "interventions": [
                    {"order": 0, "hook": "h", "operation": "gain", "strength": 3.0},
                    {"order": 0, "hook": "h", "operation": "add", "value": 1.0},
                ],
            },
            ctx,
        )

    # Real TINY ordered hook intervention preserves baseline isolation
    tiny_res = int_mod.patch_model(
        {
            "model": "",
            "recipient_ids": [1, 3, 7],
            "donor_ids": [1, 7, 3],
            "candidate_ids": [3, 7],
            "interventions": [
                {"order": 0, "hook": "blocks.0.head_output", "operation": "replace", "head": 0},
                {"order": 1, "hook": "blocks.0.head_output", "operation": "gain", "head": 0, "strength": 2.0},
            ],
            "controls": ["identity", "baseline_rerun"],
        },
        ctx,
    )
    assert tiny_res["controls"]["baseline_rerun"]["matches_original"] is True
    assert tiny_res["controls"]["identity"]["metrics"]["raw_change"] == pytest.approx(0.0, abs=1e-6)
    assert len(tiny_res["change_log"]) == 2
    assert tiny_res["metrics"]["raw_change"] != 0.0


def test_S09_T04(tmp_path: Path) -> None:
    """S09-T04: ROUTE primary controls operation: A->B head 0 moves -4 to 4; identity/distractor stay -4; reverse gives -4."""
    ctx = _TestCtx(tmp_path / "s09_t04")
    # Route must be exposed as primary controls example
    assert next(iter(int_mod.OPERATIONS.keys())) == "route"
    assert "route" in int_mod.EXAMPLES

    res = int_mod.OPERATIONS["route"](dict(int_mod.EXAMPLES["route"]), ctx)
    assert res["direction"] == "A->B"
    assert res["donor"]["margin"] == pytest.approx(4.0)
    assert res["recipient"]["margin"] == pytest.approx(-4.0)
    assert res["patched"]["margin"] == pytest.approx(4.0)
    assert res["metrics"]["raw_change"] == pytest.approx(8.0)
    assert res["metrics"]["recovery"] == pytest.approx(1.0)

    assert res["controls"]["identity"]["eval"]["margin"] == pytest.approx(-4.0)
    assert res["controls"]["identity"]["metrics"]["raw_change"] == pytest.approx(0.0)
    assert res["controls"]["identity"]["metrics"]["recovery"] == pytest.approx(0.0)

    assert res["controls"]["other_head"]["eval"]["margin"] == pytest.approx(-4.0)
    assert res["controls"]["other_head"]["metrics"]["raw_change"] == pytest.approx(0.0)
    assert res["controls"]["other_head"]["attention_weights"] == [pytest.approx(0.99)]

    assert res["controls"]["reverse"]["direction"] == "B->A"
    assert res["controls"]["reverse"]["eval"]["margin"] == pytest.approx(-4.0)
    assert res["controls"]["reverse"]["metrics"]["raw_change"] == pytest.approx(-8.0)
    assert res["controls"]["reverse"]["metrics"]["recovery"] == pytest.approx(1.0)
    assert (ctx.work / res["artifact"]["path"]).exists()


def test_S09_T05(tmp_path: Path) -> None:
    """S09-T05: Overshoot recovery 1.25 preserved without clamping; zeroing gives 0.5; equal margins yield undefined recovery."""
    ctx = _TestCtx(tmp_path / "s09_t05")
    # Set head 0 in B to 3 -> margin 6, raw change 10, recovery 1.25
    overshoot = int_mod.route(
        {
            "donor": "A",
            "recipient": "B",
            "head_indices": [0],
            "operation": "set",
            "value": 3.0,
            "controls": ["identity", "equal_margin"],
        },
        ctx,
    )
    assert overshoot["patched"]["margin"] == pytest.approx(6.0)
    assert overshoot["metrics"]["raw_change"] == pytest.approx(10.0)
    assert overshoot["metrics"]["recovery"] == pytest.approx(1.25)
    assert overshoot["metrics"]["recovery_defined"] is True

    # Zero head 0 in B -> margin 0, raw change 4, recovery 0.5
    zeroed = int_mod.route(
        {
            "donor": "A",
            "recipient": "B",
            "head_indices": [0],
            "operation": "zero",
            "controls": ["identity"],
        },
        ctx,
    )
    assert zeroed["patched"]["margin"] == pytest.approx(0.0)
    assert zeroed["metrics"]["raw_change"] == pytest.approx(4.0)
    assert zeroed["metrics"]["recovery"] == pytest.approx(0.5)

    # Equal baseline margins -> recovery undefined, raw change preserved
    eq_ctrl = overshoot["controls"]["equal_margin"]["metrics"]
    assert eq_ctrl["recovery"] is None
    assert eq_ctrl["recovery_defined"] is False
    assert eq_ctrl["raw_change"] == pytest.approx(0.0)
    assert eq_ctrl["invalid_denominator_reason"] is not None

    direct_eq = int_mod.compute_causal_metrics(donor_margin=2.0, recipient_margin=2.0, patched_margin=5.0)
    assert direct_eq["recovery"] is None
    assert direct_eq["recovery_defined"] is False
    assert direct_eq["raw_change"] == pytest.approx(3.0)


def test_S09_T06(tmp_path: Path) -> None:
    """S09-T06: Sweep 2 ROUTE heads x 2 inputs -> 4 cells with controls; interrupted cell unavailable & excluded from mean."""
    ctx = _TestCtx(tmp_path / "s09_t06")
    full = int_mod.sweep_interventions(
        {"mode": "route", "heads": [0, 1], "inputs": ["B", "A"], "operation": "replace"},
        ctx,
    )
    assert full["total_cells"] == 4
    assert full["completed_count"] == 4
    assert full["unavailable_count"] == 0
    assert all("controls" in c and c["controls"] is not None for c in full["cells"])
    # Raw changes are [+8, 0, -8, 0] -> mean 0.0
    assert full["effect_mean"] == pytest.approx(0.0)
    assert full["effect_mean_denominator"] == 4

    # Interrupt the 4th trial (index 3) via cooperative cancellation
    cancel_ctx = _TestCtx(tmp_path / "s09_t06_cancel", cancel_on_check=5)
    interrupted = int_mod.sweep_interventions(
        {"mode": "route", "heads": [0, 1], "inputs": ["B", "A"], "operation": "replace"},
        cancel_ctx,
    )
    assert interrupted["status"] == "interrupted"
    assert interrupted["total_cells"] == 4
    assert interrupted["completed_count"] == 3
    assert interrupted["unavailable_count"] == 1
    assert interrupted["cells"][3]["status"] == "unavailable"
    assert interrupted["cells"][3]["available"] is False
    assert interrupted["cells"][3]["raw_change"] is None
    assert interrupted["effect_mean_denominator"] == 3
    assert (cancel_ctx.work / interrupted["artifact"]["path"]).exists()

    # Interrupt cell 2 (raw_change=-8) explicitly: remaining completed are [+8, 0, 0] -> mean 8/3
    partial = int_mod.sweep_interventions(
        {
            "mode": "route",
            "heads": [0, 1],
            "inputs": ["B", "A"],
            "operation": "replace",
            "interrupt_cells": [2],
        },
        ctx,
    )
    assert partial["cells"][2]["status"] == "unavailable"
    assert partial["completed_count"] == 3
    assert partial["effect_mean_denominator"] == 3
    assert partial["effect_mean"] == pytest.approx(8.0 / 3.0)

    # Real TINY sweep over layers x heads works end-to-end
    tiny_sweep = int_mod.sweep_interventions(
        {
            "mode": "model",
            "model": "",
            "recipient_ids": [1, 3, 7],
            "donor_ids": [1, 7, 3],
            "candidate_ids": [3, 7],
            "layers": [0, 1],
            "heads": [0, 1],
            "operation": "zero",
        },
        ctx,
    )
    assert tiny_sweep["total_cells"] == 4
    assert tiny_sweep["completed_count"] == 4
    assert tiny_sweep["effect_mean"] is not None


def test_examples_and_operations_api(tmp_path: Path) -> None:
    """Verify OPERATIONS and EXAMPLES contracts match and every default example executes cleanly."""
    for mod in (ctx_mod, int_mod):
        assert set(mod.OPERATIONS.keys()) == set(mod.EXAMPLES.keys())
        for op_name, fn in mod.OPERATIONS.items():
            c = _TestCtx(tmp_path / f"ex_{op_name}")
            out = fn(dict(mod.EXAMPLES[op_name]), c)
            assert isinstance(out, dict)
            # Must be strictly JSON-serializable
            json.dumps(out, allow_nan=False)


def test_S08_T05_real_channel(tmp_path):
    import os
    from deeptrainer.real import channel
    model = Path(os.environ.get("DEEPTRAINER_REAL_ROOT", Path(os.environ.get("DEEPTRAINER_BUILD_DIR", ".")) / "real")) / "143000"
    if not (model / "model.safetensors").is_file():
        pytest.skip("Pinned Pythia checkpoint absent")
    ctx = _TestCtx(tmp_path)
    ctx.memory = 1 << 30
    params = {"model": str(model), "use_channel_fixture": True}
    expected = channel(params, ctx)
    scored = ctx_mod.compare_variants(params, ctx)
    assert scored["tokenizer_mode"] == "model_tokenizer"
    assert scored["original"]["token_ids"] == expected["observations"][0]["ids"]
    swap = scored["variants"][0]
    assert swap["token_ids"] == expected["observations"][1]["ids"]
    assert len(swap["changed_tokens"]) >= 2
    assert swap["delta_logit_margin"] == pytest.approx(expected["delta"], abs=1e-5)
    assert swap["delta_log_prob_margin"] == pytest.approx(expected["delta"], abs=1e-5)


def test_S09_T02_reverse_uses_inverse_alignment(tmp_path):
    ctx = _TestCtx(tmp_path)
    args = {"recipient_ids": [1, 3, 7], "donor_ids": [1, 7, 3, 2],
            "interventions": [{"hook": "blocks.0.head_output", "head": 0, "operation": "replace",
                               "token_alignment": [[0, 0], [1, 1], [3, 2]]}],
            "controls": ["identity", "other_head", "reverse"]}
    record = int_mod.patch_model(args, ctx)
    rev = int_mod.patch_model({"recipient_ids": args["donor_ids"], "donor_ids": args["recipient_ids"],
                               "interventions": [dict(args["interventions"][0],
                                                      token_alignment=[[0, 0], [1, 1], [2, 3]])]}, ctx)
    assert record["controls"]["reverse"]["eval"] == rev["patched"]
    assert record["controls"]["other_head"]["change_log"][0]["meta"]["heads"] == [1]
