from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pytest

from deeptrainer import features
from deeptrainer.common import fixture


class DummyCtx:
    def __init__(self, work: Path, memory: int = 256 * 1024 * 1024, disk: int = 64 * 1024 * 1024) -> None:
        self.work = Path(work)
        self.memory = memory
        self.disk = disk
        self.cancelled = False
        self.progress_events: list[tuple[float, str]] = []

    def check(self) -> None:
        if self.cancelled:
            raise RuntimeError("Operation cancelled")

    def progress(self, fraction: float, message: str) -> None:
        self.progress_events.append((float(fraction), str(message)))

    def pause(self, frame: dict[str, Any]) -> str:
        return "continue"


def test_S18_T01(tmp_path: Path) -> None:
    """S18-T01: FEATURES query shows tied positive examples in stable ID order and counts missing rows."""
    ctx = DummyCtx(tmp_path / "s18_t01")
    extra_records = [
        {
            "id": 99,
            "source_id": "src_missing",
            "split": "discovery",
            "revision": "fixture:FEATURES",
            "hook": "features.residual",
            "position": 99,
            "dataset": "FEATURES",
            "context": "Missing activation row",
            "activation": None,
        },
        {
            "id": 100,
            "source_id": "src_nan",
            "split": "discovery",
            "revision": "fixture:FEATURES",
            "hook": "features.residual",
            "position": 100,
            "dataset": "FEATURES",
            "context": "Nonfinite activation row",
            "activation": ["NaN", 1.0],
        },
    ]

    result = features.OPERATIONS["index_activations"](
        {
            "fixture": "FEATURES",
            "include_held_out": False,
            "extra_records": extra_records,
            "direction": [1.0, 0.0],
            "query_split": "discovery",
            "top_k": 4,
            "bottom_k": 4,
            "random_k": 2,
            "seed": 11,
            "disclosure_policy": "full",
        },
        ctx,
    )

    assert result["total_input_rows"] == 6
    assert result["valid_count"] == 4
    assert result["excluded_count"] == 2
    assert result["excluded_counts"]["missing_activation"] == 1
    assert result["excluded_counts"]["nonfinite_activation"] == 1

    top = result["query"]["top"]
    assert len(top) == 4
    assert [row["id"] for row in top[:2]] == [0, 2]
    assert top[0]["score"] == pytest.approx(2.0, abs=1e-12)
    assert top[1]["score"] == pytest.approx(2.0, abs=1e-12)
    assert top[0]["tied"] is True
    assert top[1]["tied"] is True
    assert top[0]["rank"] == 1
    assert top[1]["rank"] == 1

    bottom = result["query"]["bottom"]
    assert [row["id"] for row in bottom[:2]] == [1, 3]
    assert bottom[0]["score"] == pytest.approx(-2.0, abs=1e-12)
    assert bottom[0]["tied"] is True and bottom[1]["tied"] is True

    # Query persisted corpus with redacted disclosure policy and integrity verification
    redacted = features.OPERATIONS["query_activations"](
        {
            "corpus_handle": result["corpus_handle"],
            "corpus_sha256": result["corpus_sha256"],
            "direction": "axis:0",
            "split": "discovery",
            "top_k": 2,
            "disclosure_policy": "redacted",
        },
        ctx,
    )
    assert [row["id"] for row in redacted["top"]] == [0, 2]
    assert all(row["context"] == "[REDACTED]" and row["context_disclosed"] is False for row in redacted["top"])


def test_S18_T02(tmp_path: Path) -> None:
    """S18-T02: PCA on FEATURES yields first axis up to sign with 0.8 variance share; held-out cannot alter basis."""
    ctx1 = DummyCtx(tmp_path / "s18_t02_a")
    res1 = features.OPERATIONS["fit_pca"](
        {
            "fixture": "FEATURES",
            "include_held_out": True,
            "method": "pca",
            "center": True,
            "n_components": 2,
        },
        ctx1,
    )

    assert res1["mean"] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert res1["covariance"][0] == pytest.approx([4.0, 0.0], abs=1e-12)
    assert res1["covariance"][1] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert abs(res1["components"][0][0]) == pytest.approx(1.0, abs=1e-12)
    assert abs(res1["components"][0][1]) == pytest.approx(0.0, abs=1e-12)
    assert res1["explained_variance_ratio"][0] == pytest.approx(0.8, abs=1e-12)
    assert res1["explained_variance_ratio"][1] == pytest.approx(0.2, abs=1e-12)
    assert res1["discovery"]["mse"] == pytest.approx(0.0, abs=1e-12)
    assert res1["held_out"]["mse"] == pytest.approx(0.0, abs=1e-12)

    # 1-component fit leaves residual variance 1.0 on discovery
    res_1c = features.OPERATIONS["fit_pca"](
        {
            "fixture": "FEATURES",
            "include_held_out": True,
            "method": "pca",
            "center": True,
            "n_components": 1,
        },
        ctx1,
    )
    assert res_1c["explained_variance_ratio"] == pytest.approx([0.8], abs=1e-12)
    assert res_1c["discovery"]["residual_variance"] == pytest.approx(1.0, abs=1e-12)

    # Changing held-out data drastically must NOT alter the fitted centring or basis
    feat = fixture("FEATURES")
    disc_records = [
        {"id": i, "source_id": f"disc_{i}", "activation": pt}
        for i, pt in enumerate(feat["points"])
    ]
    altered_ho = [
        {"id": 10, "source_id": "ho_a", "activation": [50.0, -90.0]},
        {"id": 11, "source_id": "ho_b", "activation": [-120.0, 45.0]},
        {"id": 12, "source_id": "ho_c", "activation": [15.0, 300.0]},
    ]
    ctx2 = DummyCtx(tmp_path / "s18_t02_b")
    res2 = features.OPERATIONS["fit_pca"](
        {
            "discovery": disc_records,
            "held_out": altered_ho,
            "method": "pca",
            "center": True,
            "n_components": 2,
        },
        ctx2,
    )
    assert res2["basis_digest"] == res1["basis_digest"]
    assert res2["mean"] == res1["mean"]
    assert res2["components"] == res1["components"]
    assert res2["explained_variance_ratio"] == res1["explained_variance_ratio"]
    assert res2["held_out"]["projections"] != res1["held_out"]["projections"]


def test_S18_T03(tmp_path: Path) -> None:
    """S18-T03: Probe detects leaked duplicate; after split repair separates held-out signs with visible controls."""
    ctx = DummyCtx(tmp_path / "s18_t03")
    discovery = [
        {"id": 0, "source_id": "d_0", "activation": [2.0, 1.0], "label": 1},
        {"id": 1, "source_id": "d_1", "activation": [-2.0, 1.0], "label": 0},
        {"id": 2, "source_id": "d_2", "activation": [2.0, -1.0], "label": 1},
        {"id": 3, "source_id": "d_3", "activation": [-2.0, -1.0], "label": 0},
        {"id": 4, "source_id": "d_4", "activation": [2.5, 0.5], "label": 1},
        {"id": 5, "source_id": "d_5", "activation": [-2.5, 0.5], "label": 0},
        {"id": 6, "source_id": "d_6", "activation": [2.5, -0.5], "label": 1},
        {"id": 7, "source_id": "d_7", "activation": [-2.5, -0.5], "label": 0},
    ]
    clean_held_out = [
        {"id": 10, "source_id": "h_0", "activation": [3.0, -1.0], "label": 1},
        {"id": 11, "source_id": "h_1", "activation": [-3.0, -1.0], "label": 0},
        {"id": 12, "source_id": "h_2", "activation": [3.0, 1.0], "label": 1},
        {"id": 13, "source_id": "h_3", "activation": [-3.0, 1.0], "label": 0},
    ]
    leaked_held_out = clean_held_out + [
        {"id": 99, "source_id": "d_0", "activation": [2.0, 1.0], "label": 1},
    ]

    # 1. Leakage detected in report mode
    leaked_res = features.OPERATIONS["fit_probe"](
        {
            "discovery": discovery,
            "held_out": leaked_held_out,
            "l2": 1.0,
            "on_leakage": "report",
            "n_permutations": 8,
            "seed": 3,
        },
        ctx,
    )
    assert leaked_res["leakage"]["detected"] is True
    assert leaked_res["leakage"]["count"] == 1
    assert leaked_res["evaluation_valid"] is False
    assert len(leaked_res["leakage"]["source_overlaps"]) == 1
    assert len(leaked_res["leakage"]["duplicate_vectors"]) == 1

    # 2. Strict error mode blocks leaked split
    with pytest.raises(ValueError, match="SPLIT_LEAKAGE"):
        features.OPERATIONS["fit_probe"](
            {
                "discovery": discovery,
                "held_out": leaked_held_out,
                "on_leakage": "error",
            },
            ctx,
        )

    # 3. Repair mode removes leaked row and separates held-out signs with controls visible
    repaired_res = features.OPERATIONS["fit_probe"](
        {
            "discovery": discovery,
            "held_out": leaked_held_out,
            "l2": 1.0,
            "on_leakage": "repair",
            "n_permutations": 10,
            "seed": 3,
        },
        ctx,
    )
    assert repaired_res["leakage"]["repaired"] is True
    assert repaired_res["leakage"]["overlap_after_repair"] == 0
    assert repaired_res["leakage"]["repaired_removed_ids"] == [99]
    assert repaired_res["evaluation_valid"] is True
    assert repaired_res["sample_counts"]["discovery"] == 8
    assert repaired_res["sample_counts"]["held_out"] == 4
    assert repaired_res["label_mapping"] == {"0": 0, "1": 1}
    assert repaired_res["held_out"]["accuracy"] == pytest.approx(1.0, abs=1e-12)
    assert repaired_res["held_out"]["predictions"] == [1, 0, 1, 0]
    assert repaired_res["controls"]["majority_baseline"]["accuracy"] == pytest.approx(0.5, abs=1e-12)
    assert repaired_res["controls"]["majority_baseline"]["sample_count"] == 4
    assert repaired_res["controls"]["shuffled_label_baseline"]["n_permutations"] == 10
    assert repaired_res["controls"]["shuffled_label_baseline"]["sample_count"] == 4
    assert 0.0 <= repaired_res["controls"]["shuffled_label_baseline"]["mean_accuracy"] <= 1.0


def test_S18_T04(tmp_path: Path) -> None:
    """S18-T04: Identity nonnegative SAE reconstructs positive input exactly, dead unit has 0 firing, wrong width blocks."""
    ctx = DummyCtx(tmp_path / "s18_t04")
    identity_sae_weights = {
        "input_width": 2,
        "hidden_width": 3,
        "center_pre": False,
        "W_enc": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "b_enc": [0.0, 0.0, 0.0],
        "W_dec": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
        "b_dec": [0.0, 0.0],
    }
    positive_rows = [
        {"id": 0, "source_id": "p0", "split": "discovery", "activation": [1.0, 2.0]},
        {"id": 1, "source_id": "p1", "split": "discovery", "activation": [3.5, 0.5]},
        {"id": 2, "source_id": "p2", "split": "discovery", "activation": [2.25, 4.75]},
    ]

    loaded = features.OPERATIONS["fit_sae"](
        {
            "discovery": positive_rows,
            "weights": identity_sae_weights,
        },
        ctx,
    )
    disc = loaded["discovery"]
    assert disc["reconstruction"]["mse"] == pytest.approx(0.0, abs=1e-15)
    assert disc["reconstruction"]["max_abs_error"] == pytest.approx(0.0, abs=1e-15)
    assert disc["reconstruction"]["exact_match"] is True
    assert disc["firing_rates"] == pytest.approx([1.0, 1.0, 0.0], abs=1e-15)
    assert disc["inactive_features"] == [2]
    assert disc["residual_contribution"]["per_feature"][2]["mean_l2_contribution"] == pytest.approx(0.0, abs=1e-15)
    assert disc["residual_contribution"]["unexplained_residual_max_l2"] == pytest.approx(0.0, abs=1e-15)

    # Attaching saved SAE to incompatible input width (3 != 2) must be blocked
    with pytest.raises(ValueError, match="INCOMPATIBLE_INPUT_WIDTH"):
        features.OPERATIONS["evaluate_sae"](
            {
                "sae_handle": loaded["sae_handle"],
                "sae_sha256": loaded["sae_sha256"],
                "activations": [[1.0, 2.0, 3.0]],
            },
            ctx,
        )

    # Also verify fitting a fresh small SAE on FEATURES completes cleanly
    fitted = features.OPERATIONS["fit_sae"](
        {
            "fixture": "FEATURES",
            "include_held_out": True,
            "hidden_width": 4,
            "l1_coeff": 0.02,
            "lr": 0.05,
            "steps": 150,
            "seed": 5,
        },
        ctx,
    )
    assert fitted["mode"] == "fitted"
    assert fitted["discovery"]["reconstruction"]["mse"] < 0.25
    assert math.isfinite(fitted["held_out"]["reconstruction"]["mse"])


def test_S18_T05(tmp_path: Path) -> None:
    """S18-T05: Projection removal on [3,4] gives [0,4], reopen restores [3,4], incompatible layer blocked without mapping."""
    ctx = DummyCtx(tmp_path / "s18_t05")
    saved = features.OPERATIONS["save_direction"](
        {
            "vector": [2.0, 0.0],
            "normalisation": "unit_l2",
            "source": {"method": "pca", "fit_revision": "rev_a"},
            "alignment": {"revision": "rev_a", "hook": "blocks.0.output", "layer": 0, "axis": "channel"},
        },
        ctx,
    )
    assert saved["direction"]["vector"] == pytest.approx([1.0, 0.0], abs=1e-12)
    assert saved["direction"]["original_norm"] == pytest.approx(2.0, abs=1e-12)

    original_vec = [3.0, 4.0]
    exp = features.OPERATIONS["direction_experiment"](
        {
            "direction_handle": saved["direction_handle"],
            "direction_sha256": saved["direction_sha256"],
            "target_alignment": {"revision": "rev_a", "hook": "blocks.0.output", "layer": 0},
            "vector": original_vec,
            "operation": "remove_projection",
            "strength": 1.0,
        },
        ctx,
    )
    assert exp["output"] == pytest.approx([0.0, 4.0], abs=1e-12)
    assert original_vec == [3.0, 4.0]

    # Reopening the saved original restores [3, 4] with verified integrity
    restored = features.reopen_artifact(
        exp["original_handle"], ctx, expected_sha256=exp["original_sha256"]
    )
    assert restored["verified"] is True
    assert restored["payload"]["original"] == pytest.approx([3.0, 4.0], abs=1e-12)

    # Verify addition, scaling, zeroing, and strength sweep match Verification Plan oracle
    added = features.OPERATIONS["direction_experiment"](
        {
            "direction_handle": saved["direction_handle"],
            "target_alignment": {"revision": "rev_a", "hook": "blocks.0.output", "layer": 0},
            "vector": [3.0, 4.0],
            "operation": "add",
            "strength": 2.0,
        },
        ctx,
    )
    assert added["output"] == pytest.approx([5.0, 4.0], abs=1e-12)

    scaled = features.OPERATIONS["direction_experiment"](
        {
            "direction_handle": saved["direction_handle"],
            "target_alignment": {"revision": "rev_a", "hook": "blocks.0.output", "layer": 0},
            "vector": [3.0, 4.0],
            "operation": "scale",
            "strength": 2.0,
        },
        ctx,
    )
    assert scaled["output"] == pytest.approx([6.0, 8.0], abs=1e-12)

    sweep = features.OPERATIONS["direction_experiment"](
        {
            "direction_handle": saved["direction_handle"],
            "target_alignment": {"revision": "rev_a", "hook": "blocks.0.output", "layer": 0},
            "vector": [3.0, 4.0],
            "operation": "strength_sweep",
            "sweep_operation": "remove_projection",
            "strengths": [0.0, 0.5, 1.0],
        },
        ctx,
    )
    assert sweep["sweep"][0]["output"] == pytest.approx([3.0, 4.0], abs=1e-12)
    assert sweep["sweep"][1]["output"] == pytest.approx([1.5, 4.0], abs=1e-12)
    assert sweep["sweep"][2]["output"] == pytest.approx([0.0, 4.0], abs=1e-12)

    # Second incompatible layer cannot use the direction without explicit mapping
    with pytest.raises(ValueError, match="INCOMPATIBLE_DIRECTION_SPACE"):
        features.OPERATIONS["direction_experiment"](
            {
                "direction_handle": saved["direction_handle"],
                "target_alignment": {"revision": "rev_a", "hook": "blocks.1.output", "layer": 1},
                "vector": [3.0, 4.0],
                "operation": "remove_projection",
            },
            ctx,
        )

    # Providing an explicit linear mapping allows cross-layer transfer
    mapped = features.OPERATIONS["direction_experiment"](
        {
            "direction_handle": saved["direction_handle"],
            "target_alignment": {"revision": "rev_a", "hook": "blocks.1.output", "layer": 1},
            "vector": [3.0, 4.0],
            "operation": "remove_projection",
            "mapping": {"matrix": [[0.0, 1.0], [1.0, 0.0]]},
        },
        ctx,
    )
    assert mapped["compatibility"]["mapping_applied"] is True
    assert mapped["output"] == pytest.approx([3.0, 0.0], abs=1e-12)


def test_S18_T06(tmp_path: Path) -> None:
    """S18-T06: Discovery label plus conflicting held-out example retains both and claims no universal meaning."""
    ctx = DummyCtx(tmp_path / "s18_t06")

    step1 = features.OPERATIONS["annotate_feature"](
        {
            "feature_id": "pca:axis_0",
            "fit_revision": "fixture:FEATURES",
            "label": "positive_first_axis_pattern",
            "author": "alice",
            "author_type": "human",
            "basis_split": "discovery",
            "rationale": "Fires strongly on discovery examples with positive first coordinate.",
            "alternative_labels": ["magnitude_feature"],
            "evidence_links": [
                {"kind": "pca", "ref_id": "pca_run_1", "split": "discovery", "measurement_type": "correlation"}
            ],
        },
        ctx,
    )
    assert step1["report"]["status"] == "unverified_discovery_only"
    assert step1["report"]["contradictions_present"] is False
    assert step1["report"]["universal_meaning_claimed"] is False
    assert len(step1["annotations"]) == 1

    # Add conflicting held-out counterexample and an assistant alternative label
    step2 = features.OPERATIONS["annotate_feature"](
        {
            "record_handle": step1["record_handle"],
            "record_sha256": step1["record_sha256"],
            "author": "assistant:review",
            "author_type": "assistant",
            "alternative_labels": ["context_dependent_direction"],
            "counterexamples": [
                {
                    "id": "held_out_7",
                    "split": "held_out",
                    "score": 3.0,
                    "expected_pattern": "positive_first_axis_pattern",
                    "observed_pattern": "contradictory_negative_concept",
                    "context": "Held-out text where high score does not match discovery label",
                    "author": "alice",
                    "evidence_link": {
                        "kind": "activation",
                        "ref_id": "held_out_7",
                        "split": "held_out",
                        "measurement_type": "correlation",
                    },
                }
            ],
            "held_out_results": [
                {
                    "metric": "probe_accuracy",
                    "measurement_type": "linear_decodability",
                    "value": 0.5,
                    "sample_count": 20,
                    "supports_label": False,
                    "controls": {"majority_baseline": 0.5},
                }
            ],
        },
        ctx,
    )

    report = step2["report"]
    assert report["status"] == "contested"
    assert report["contradictions_present"] is True
    assert report["universal_meaning_claimed"] is False
    assert report["annotations_count"] == 1
    assert report["annotations"][0]["label"] == "positive_first_axis_pattern"
    assert report["annotations"][0]["author"] == "alice"
    assert report["annotations"][0]["basis_split"] == "discovery"
    assert report["counterexamples_count"] == 1
    assert report["counterexamples"][0]["id"] == "held_out_7"
    assert report["counterexamples"][0]["split"] == "held_out"
    assert "magnitude_feature" in report["alternative_labels"]
    assert "context_dependent_direction" in report["alternative_labels"]

    # Reopen persisted annotation record and verify both earlier annotation and contradiction remain intact
    reopened = features.reopen_artifact(
        step2["record_handle"], ctx, expected_sha256=step2["record_sha256"]
    )
    assert reopened["payload"]["report"]["annotations"][0]["label"] == "positive_first_axis_pattern"
    assert reopened["payload"]["report"]["counterexamples"][0]["id"] == "held_out_7"
    assert reopened["payload"]["report"]["universal_meaning_claimed"] is False


def test_S18_examples_and_lazy_torch(tmp_path: Path) -> None:
    """Verify OPERATIONS/EXAMPLES parity, JSON safety, and that torch is not imported at module top level."""
    assert set(features.OPERATIONS.keys()) == set(features.EXAMPLES.keys())

    # AST check: no top-level torch or transformers import in deeptrainer/features.py
    src_path = Path(features.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("torch", "transformers"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("torch", "transformers"))

    for op_name, example_params in features.EXAMPLES.items():
        # Every example must be JSON-serializable and runnable on a fresh ctx
        json.dumps(example_params, allow_nan=False)
        ctx = DummyCtx(tmp_path / f"ex_{op_name}")
        result = features.OPERATIONS[op_name](example_params, ctx)
        assert isinstance(result, dict)
        json.dumps(result, allow_nan=False)


def test_S18_tiny_model_activation_and_direction_sweep(tmp_path: Path) -> None:
    """End-to-end check extracting activations and running a live direction sweep on the TINY fixture model."""
    ctx = DummyCtx(tmp_path / "s18_tiny")
    indexed = features.OPERATIONS["index_activations"](
        {
            "model": "",
            "hook": "blocks.0.output",
            "sequences": [
                {"source_id": "s0", "split": "discovery", "token_ids": [1, 3, 7], "context": "tiny seq 0"},
                {"source_id": "s1", "split": "held_out", "token_ids": [1, 4, 8], "context": "tiny seq 1"},
            ],
            "direction": "axis:0",
        },
        ctx,
    )
    assert indexed["valid_count"] == 6
    assert indexed["width"] == 8

    sweep = features.OPERATIONS["direction_experiment"](
        {
            "model": "",
            "token_ids": [1, 3, 7],
            "candidate_ids": [3, 7],
            "direction": {
                "vector": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "normalisation": "unit_l2",
                "alignment": {"hook": "blocks.0.output", "layer": 0},
            },
            "target_alignment": {"hook": "blocks.0.output", "layer": 0},
            "operation": "strength_sweep",
            "sweep_operation": "add",
            "strengths": [0.0, 1.5],
        },
        ctx,
    )
    runs = sweep["model_intervention"]["runs"]
    assert runs[0]["logit_max_abs_delta"] == pytest.approx(0.0, abs=1e-6)
    assert runs[1]["logit_max_abs_delta"] > 0.0
