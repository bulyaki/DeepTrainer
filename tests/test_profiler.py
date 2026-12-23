from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import pytest

from deeptrainer import common, profiler


class DummyCtx:
    def __init__(self, work: Path, memory: int = 16 * profiler.GIB, disk: int = 1 * profiler.GIB):
        self.work = Path(work)
        self.memory = memory
        self.disk = disk
        self.cancelled = False
        self.progress_events: list[tuple[float, str]] = []

    def check(self) -> None:
        if self.cancelled:
            raise RuntimeError("Operation cancelled")

    def progress(self, fraction: float, message: str) -> None:
        self.progress_events.append((fraction, message))

    def pause(self, frame: dict) -> str:
        return "continue"


def test_S06_T01_tiny_parameter_accounting_untie_and_display_precision(tmp_path: Path) -> None:
    ctx = DummyCtx(tmp_path)

    base = profiler.estimate_parameters({"model": ""}, ctx)
    assert base["unique_parameters"] == 1448
    assert base["unique_bytes"] == 5792
    assert base["logical_parameters"] == 1576
    assert base["trainable_elements"] == 1448
    assert base["frozen_elements"] == 0
    assert base["storage_dtype"] == "float32"
    assert base["alias_map"]["output"] == "tokens"
    assert base["per_block"]["blocks.0"]["unique_elements"] == 528
    assert base["per_block"]["blocks.1"]["unique_elements"] == 528
    assert base["per_block"]["embeddings"]["unique_elements"] == 384
    assert base["per_block"]["final_norm"]["unique_elements"] == 8
    assert base["quantisation"]["is_quantised"] is False

    untied = profiler.estimate_parameters({"model": "", "untie_output": True}, ctx)
    assert untied["unique_parameters"] == 1448 + 128
    assert untied["unique_bytes"] == 5792 + 128 * 4
    assert untied["alias_map"] == {}

    display_fp16 = profiler.estimate_parameters(
        {"model": "", "display_precision": "float16"}, ctx
    )
    assert display_fp16["unique_parameters"] == 1448
    assert display_fp16["unique_bytes"] == 5792
    assert display_fp16["display_precision"] == "float16"
    assert display_fp16["storage_dtype"] == "float32"
    assert display_fp16["display_precision_affects_storage"] is False

    frozen_report = profiler.estimate_parameters({"model": "", "frozen": ["blocks.0"]}, ctx)
    assert frozen_report["frozen_elements"] == 528
    assert frozen_report["trainable_elements"] == 1448 - 528


def test_S06_T02_gqa_kv_budget_and_shared_memory_pool(tmp_path: Path) -> None:
    ctx = DummyCtx(tmp_path)

    gqa = profiler.estimate_budget(
        {
            "layers": 2,
            "batch_size": 1,
            "retained_positions": 2048,
            "query_heads": 16,
            "kv_heads": 4,
            "head_width": 64,
            "kv_dtype": "float16",
            "activation_dtype": "float16",
            "memory_topology": "shared",
            "device_memory_bytes": 16 * profiler.GIB,
            "host_memory_bytes": 16 * profiler.GIB,
        },
        ctx,
    )
    assert gqa["itemised"]["kv_cache_bytes"] == 4 * profiler.MIB
    assert gqa["itemised_human"]["kv_cache"] == "4 MiB"
    assert gqa["provenance"]["kv_cache_bytes"] == "exact"

    # Changing query heads must not change KV cache bytes
    gqa_more_q = profiler.estimate_budget(
        {
            "layers": 2,
            "batch_size": 1,
            "retained_positions": 2048,
            "query_heads": 32,
            "kv_heads": 4,
            "head_width": 64,
            "kv_dtype": "float16",
            "memory_topology": "shared",
            "shared_pool_bytes": 16 * profiler.GIB,
        },
        ctx,
    )
    assert gqa_more_q["itemised"]["kv_cache_bytes"] == 4 * profiler.MIB

    # Shared 16 GiB pool is never presented as 32 GiB available
    pools = gqa["memory_pools"]
    assert pools["topology"] == "shared"
    assert pools["shared_pool"] is True
    assert pools["effective_available_bytes"] == 16 * profiler.GIB
    assert pools["effective_available_bytes"] != 32 * profiler.GIB

    # Separate pools report distinct device and host pools
    separate = profiler.estimate_budget(
        {
            "layers": 2,
            "batch_size": 1,
            "retained_positions": 2048,
            "query_heads": 16,
            "kv_heads": 4,
            "head_width": 64,
            "kv_dtype": "float16",
            "memory_topology": "separate",
            "device_memory_bytes": 16 * profiler.GIB,
            "host_memory_bytes": 16 * profiler.GIB,
        },
        ctx,
    )
    assert separate["memory_pools"]["topology"] == "separate"
    assert separate["memory_pools"]["shared_pool"] is False
    assert separate["memory_pools"]["device_bytes"] == 16 * profiler.GIB
    assert separate["memory_pools"]["host_bytes"] == 16 * profiler.GIB

    # Every required budget line item is present
    for key in (
        "weights_bytes",
        "live_activations_bytes",
        "scratch_bytes",
        "kv_cache_bytes",
        "capture_buffer_bytes",
        "host_copies_bytes",
        "disk_bytes",
        "unmeasured_overhead_bytes",
    ):
        assert key in gqa["itemised"]


def test_S06_T03_capture_planning_pre_allocation_and_alternatives(tmp_path: Path) -> None:
    ctx = DummyCtx(tmp_path)

    plan = profiler.plan_capture(
        {
            "batch_size": 1,
            "query_heads": 32,
            "query_length": 8192,
            "key_length": 8192,
            "layers": 1,
            "dtype": "float16",
            "limit_bytes": 1 * profiler.GIB,
            "selected_queries": 1,
        },
        ctx,
    )
    assert plan["pre_allocation"] is True
    assert plan["full"]["bytes"] == 4 * profiler.GIB
    assert plan["full"]["human"] == "4 GiB"
    assert plan["full"]["fits"] is False

    assert plan["selected"]["bytes"] == 512 * profiler.KIB
    assert plan["selected"]["human"] == "512 KiB"
    assert plan["selected"]["fits"] is True

    assert plan["streamed"]["total_output_bytes"] == 4 * profiler.GIB
    assert plan["streamed"]["fits"] is False
    assert plan["streamed"]["working_memory_bytes"] == 512 * profiler.KIB
    assert plan["streamed"]["fits_working_memory"] is True

    assert plan["recommended"] == "selected"
    assert len(plan["alternatives"]) >= 2
    assert any(alt["mode"] == "selected_queries" and alt["fits"] for alt in plan["alternatives"])


def test_S06_T04_timing_statistics_and_measured_cpu_tiny_forward(tmp_path: Path) -> None:
    ctx = DummyCtx(tmp_path)

    timing = profiler.analyze_timing(
        {
            "stages": {
                "prefill": {
                    "warmups_ms": [500.0],
                    "samples_ms": [float(i) for i in range(1, 21)],
                }
            }
        },
        ctx,
    )
    assert timing["sample_count"] == 20
    assert timing["median_ms"] == pytest.approx(10.5)
    assert timing["p95_ms"] == pytest.approx(19.0)
    assert timing["warmup_count"] == 1
    assert timing["warmups_ms"] == [500.0]

    # Also verify splitting warm-ups from a combined list
    split_timing = profiler.analyze_timing(
        {
            "samples_ms": [500.0] + [float(i) for i in range(1, 21)],
            "warmup_count": 1,
        },
        ctx,
    )
    assert split_timing["median_ms"] == pytest.approx(10.5)
    assert split_timing["p95_ms"] == pytest.approx(19.0)
    assert split_timing["warmups_ms"] == [500.0]

    # Measured CPU TINY forward pass with stage separation and artifact export
    measured = profiler.profile_forward(
        {
            "model": "",
            "ids": [1, 3, 7],
            "warmups": 2,
            "samples": 6,
            "decode_steps": 2,
            "capture_hooks": ["blocks.0.attention", "blocks.1.attention"],
            "measure_capture_overhead": True,
            "export": True,
        },
        ctx,
    )
    assert measured["device"] == "cpu"
    assert measured["precision"] == "float32"
    assert measured["parameters"]["unique_parameters"] == 1448
    assert measured["parameters"]["unique_bytes"] == 5792
    assert measured["inference_summary"]["logits_shape"] == [1, 3, 16]
    assert measured["sample_count"] == 6
    assert measured["warmup_count"] == 2
    assert len(measured["warmups_ms"]) == 2
    assert measured["median_ms"] > 0.0
    assert measured["p95_ms"] >= measured["median_ms"]

    for stage in profiler.CANONICAL_STAGES:
        assert stage in measured["stages"]
        assert measured["stages"][stage]["sample_count"] >= 1

    assert measured["capture"]["enabled"] is True
    assert set(measured["capture"]["captured_tensors"]) == {
        "blocks.0.attention",
        "blocks.1.attention",
    }
    assert measured["capture"]["captured_bytes"] == 2 * (1 * 2 * 3 * 3 * 4)

    export_info = measured["export"]
    assert export_info is not None
    exported_file = tmp_path / export_info["path"]
    assert exported_file.is_file()
    assert common.file_sha(exported_file) == export_info["sha256"]
    exported_data = json.loads(exported_file.read_text(encoding="utf-8"))
    assert exported_data["device"] == "cpu"
    assert exported_data["input_size"] == {"batch_size": 1, "input_length": 3}


def test_S06_T05_hardware_bandwidth_unavailable_utilisation_and_overlap(tmp_path: Path) -> None:
    ctx = DummyCtx(tmp_path)

    mock_report = profiler.attribute_hardware(
        {
            "device": "mock_gpu",
            "events": [
                {
                    "name": "transfer_weights",
                    "stage": "load",
                    "operator": "h2d_copy",
                    "start_s": 0.0,
                    "end_s": 0.5,
                    "bytes_transferred": 1 * profiler.GIB,
                    "peak_allocation_bytes": 1 * profiler.GIB,
                    "utilisation": None,
                    "source": "mock",
                }
            ],
        },
        ctx,
    )
    summary = mock_report["summary"]
    assert summary["active_wall_s"] == pytest.approx(0.5)
    assert summary["bandwidth"]["gib_per_s"] == pytest.approx(2.0)
    assert summary["utilisation"]["value"] is None
    assert summary["utilisation"]["status"] == "unavailable"

    # Overlapping kernels must not be summed as wall time
    overlap_report = profiler.attribute_hardware(
        {
            "device": "mock_gpu",
            "events": [
                {
                    "name": "kernel_a",
                    "stage": "prefill",
                    "operator": "matmul_q",
                    "start_s": 0.0,
                    "end_s": 0.4,
                    "bytes_transferred": 512 * profiler.MIB,
                    "peak_allocation_bytes": 256 * profiler.MIB,
                    "utilisation": None,
                    "source": "measured",
                },
                {
                    "name": "kernel_b",
                    "stage": "prefill",
                    "operator": "matmul_k",
                    "start_s": 0.2,
                    "end_s": 0.6,
                    "bytes_transferred": 512 * profiler.MIB,
                    "peak_allocation_bytes": 256 * profiler.MIB,
                    "utilisation": None,
                    "source": "measured",
                },
            ],
        },
        ctx,
    )
    ov = overlap_report["summary"]
    assert ov["overlap_detected"] is True
    assert ov["kernel_sum_s"] == pytest.approx(0.8)
    assert ov["active_wall_s"] == pytest.approx(0.6)
    assert ov["wall_span_s"] == pytest.approx(0.6)
    assert ov["active_wall_s"] < ov["kernel_sum_s"]
    assert ov["utilisation"]["status"] == "unavailable"


def test_S06_T06_profile_comparison_overhead_mismatch_and_export(tmp_path: Path) -> None:
    ctx = DummyCtx(tmp_path)

    baseline = {
        "median_ms": 10.0,
        "samples_ms": [9.5, 10.0, 10.5],
        "warmups_ms": [40.0],
        "device": "cpu",
        "precision": "float32",
        "input_size": {"batch_size": 1, "input_length": 128},
        "synchronisation": "cpu_synchronous",
    }
    instrumented = {
        "median_ms": 12.0,
        "samples_ms": [11.5, 12.0, 12.5],
        "warmups_ms": [45.0],
        "device": "cpu",
        "precision": "float32",
        "input_size": {"batch_size": 1, "input_length": 128},
        "synchronisation": "cpu_synchronous",
    }

    matched = profiler.compare_profiles(
        {"baseline": baseline, "instrumented": instrumented, "export": True}, ctx
    )
    assert matched["matched"] is True
    assert matched["comparable"] is True
    assert matched["mismatches"] == []
    assert matched["delta_ms"] == pytest.approx(2.0)
    assert matched["overhead_percent"] == pytest.approx(20.0)
    assert matched["export"] is not None

    export_path = tmp_path / matched["export"]["path"]
    assert export_path.is_file()
    assert common.file_sha(export_path) == matched["export"]["sha256"]
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported["metadata"]["baseline"]["device"] == "cpu"
    assert exported["metadata"]["baseline"]["precision"] == "float32"
    assert exported["metadata"]["baseline"]["input_size"]["input_length"] == 128
    assert exported["metadata"]["baseline"]["synchronisation"] == "cpu_synchronous"
    assert "python" in exported["metadata"]["baseline"]["software_versions"]
    assert exported["raw_samples"]["baseline"]["overall"]["samples_ms"] == [9.5, 10.0, 10.5]

    mismatched_input = dict(instrumented, input_size={"batch_size": 1, "input_length": 256})
    flagged = profiler.compare_profiles(
        {
            "baseline": baseline,
            "instrumented": mismatched_input,
            "export": True,
            "export_name": "mismatch.json",
        },
        ctx,
    )
    assert flagged["matched"] is False
    assert flagged["comparable"] is False
    assert any(m["field"] == "input_length" for m in flagged["mismatches"])


def test_profiler_operations_examples_lazy_torch_and_validation(tmp_path: Path) -> None:
    # Verify OPERATIONS and EXAMPLES stay in sync and all examples return JSON-safe dicts
    assert set(profiler.OPERATIONS) == set(profiler.EXAMPLES)
    ctx = DummyCtx(tmp_path)
    for op_name, op_fn in profiler.OPERATIONS.items():
        res = op_fn(profiler.EXAMPLES[op_name], ctx)
        encoded = json.dumps(res, allow_nan=False)
        assert isinstance(encoded, str) and len(encoded) > 2

    # Verify torch is not imported at module top level
    tree = ast.parse(inspect.getsource(profiler))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "torch"

    # Invalid inputs raise ValueError
    with pytest.raises(ValueError):
        profiler.plan_capture({"query_heads": 0, "query_length": 16, "dtype": "float16"}, ctx)
    with pytest.raises(ValueError):
        profiler.analyze_timing({"samples_ms": [-1.0, 2.0]}, ctx)
    with pytest.raises(ValueError):
        profiler.estimate_budget(
            {"layers": 2, "query_heads": 4, "kv_heads": 8, "head_width": 64}, ctx
        )

    # Cancellation via ctx.check()
    ctx.cancelled = True
    with pytest.raises(RuntimeError):
        profiler.estimate_parameters({"model": ""}, ctx)
