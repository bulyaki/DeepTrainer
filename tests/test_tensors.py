from __future__ import annotations

import json
import math
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from deeptrainer import common, models
from deeptrainer import tensors


class _TestContext:
    def __init__(self, work: Path, memory: int = 64 * 1024 * 1024, disk: int = 128 * 1024 * 1024) -> None:
        self.work = work
        self.memory = memory
        self.disk = disk
        self.cancelled = False
        self.progress_log: list[tuple[float, str]] = []

    def check(self) -> None:
        if self.cancelled:
            raise RuntimeError("Operation cancelled")

    def progress(self, fraction: float, message: str) -> None:
        self.progress_log.append((fraction, message))

    def pause(self, frame: dict[str, Any]) -> str:
        return "continue"


def test_S04_T01(tmp_path: Path) -> None:
    ctx = _TestContext(tmp_path / "work")
    seq = np.arange(24, dtype=np.int32).reshape(1, 2, 3, 4)

    # In-memory 4D indexing by labelled axes
    res = tensors.tensor_slice(
        {
            "array": seq,
            "name": "seq4d",
            "axes": ["batch", "head", "query", "key"],
            "fixed": {"batch": 0, "head": 1},
            "row": [0, 3],
            "column": [0, 4],
        },
        ctx,
    )
    assert res["shape"] == [1, 2, 3, 4]
    assert res["slice_shape"] == [3, 4]
    assert res["values"][0][0] == 12
    assert res["values"][2][3] == 23
    assert res["display_axes"] == ["query", "key"]
    assert res["transposed"] is False

    # Transposing once swaps coordinates and shape; transposing twice restores exact coordinates and values
    once = tensors.transpose_result(res)
    assert once["slice_shape"] == [4, 3]
    assert once["display_axes"] == ["key", "query"]
    assert once["coordinates"]["row_axis"] == "key"
    assert once["coordinates"]["column_axis"] == "query"
    assert once["values"][0][0] == 12
    assert once["values"][3][2] == 23
    assert once["transposed"] is True

    twice = tensors.transpose_result(once)
    assert twice["slice_shape"] == res["slice_shape"]
    assert twice["display_axes"] == res["display_axes"]
    assert twice["coordinates"] == res["coordinates"]
    assert twice["values"] == res["values"]
    assert twice["transposed"] is False

    # Same 4D indexing via SafeTensors safe_open.get_slice
    st_path = tmp_path / "seq4d.safetensors"
    save_file({"seq4d": seq}, str(st_path))
    st_res = tensors.tensor_slice(
        {
            "model": str(st_path),
            "name": "seq4d",
            "axes": ["batch", "head", "query", "key"],
            "fixed": {"batch": 0, "head": 1},
            "row": [0, 3],
            "column": [0, 4],
        },
        ctx,
    )
    assert st_res["access"]["method"] == "safetensors_slice"
    assert st_res["values"] == res["values"]
    assert st_res["values"][0][0] == 12
    assert st_res["values"][2][3] == 23

    # Index 2 on head axis (size 2) is rejected
    with pytest.raises(ValueError, match="out of bounds"):
        tensors.tensor_slice(
            {
                "model": str(st_path),
                "name": "seq4d",
                "axes": ["batch", "head", "query", "key"],
                "fixed": {"batch": 0, "head": 2},
            },
            ctx,
        )

    # Scalar (0D), vector (1D), and reset support
    scalar_res = tensors.tensor_slice({"array": 7.5, "name": "scalar"}, ctx)
    assert scalar_res["shape"] == []
    assert scalar_res["slice_shape"] == [1, 1]
    assert scalar_res["values"] == [[7.5]]

    vec_res = tensors.tensor_slice({"array": [10, 20, 30, 40], "name": "vec", "column": [1, 3]}, ctx)
    assert vec_res["shape"] == [4]
    assert vec_res["slice_shape"] == [1, 2]
    assert vec_res["values"] == [[20, 30]]

    reset_res = tensors.tensor_slice(
        {
            "array": seq,
            "name": "seq4d",
            "axes": ["batch", "head", "query", "key"],
            "fixed": {"batch": 0, "head": 1},
            "transpose": True,
            "reset": True,
        },
        ctx,
    )
    assert reset_res["transposed"] is False
    assert reset_res["values"][0][0] == 0
    assert reset_res["values"][2][3] == 11

    info = models.inspect_model("")
    for name, shape in [("tokens", [16,8]), ("blocks.0.norm1", [1,8])]:
        result = tensors.tensor_slice({"model":"", "name":name}, ctx)
        assert result["slice_shape"] == shape
        assert result["revision"] == info["revision"]
        assert result["values"] == np.asarray(common.fixture("TINY")["weights"][name]).reshape(shape).tolist()
    assert tensors.tensor_slice({"array":[1,2]},ctx)["revision"] != tensors.tensor_slice({"array":[1,3]},ctx)["revision"]

    # Verify OPERATIONS / EXAMPLES contract with TINY fixture
    assert set(tensors.OPERATIONS.keys()) == set(tensors.EXAMPLES.keys())
    assert "tensor_slice" in tensors.OPERATIONS
    for op_name, example in tensors.EXAMPLES.items():
        op_ctx = _TestContext(tmp_path / f"ex_{op_name}")
        out = tensors.OPERATIONS[op_name](dict(example), op_ctx)
        json.dumps(out, allow_nan=False)


def test_S04_T02(tmp_path: Path) -> None:
    ctx = _TestContext(tmp_path / "work")
    res = tensors.tensor_slice(
        {
            "fixture": "STATS",
            "mode": "heatmap",
            "vmin": -1.0,
            "vmax": 1.0,
        },
        ctx,
    )
    # Strict JSON compatibility even with NaN/+Inf/-Inf/None
    json.dumps(res, allow_nan=False)

    scale = res["scale"]
    assert scale["vmin"] == -1.0
    assert scale["vmax"] == 1.0
    assert scale["clipped_low"] == 1
    assert scale["clipped_high"] == 1
    assert scale["clipped_total"] == 2

    cells = scale["cells"][0]
    by_raw = {cell["raw"]: cell for cell in cells}
    # Clipped cells preserve original raw values
    assert by_raw[-2.0]["clipped"] is True
    assert by_raw[-2.0]["clip_side"] == "low"
    assert by_raw[-2.0]["display"] == -1.0
    assert by_raw[-2.0]["marker"] == "clipped_low"

    assert by_raw[2.0]["clipped"] is True
    assert by_raw[2.0]["clip_side"] == "high"
    assert by_raw[2.0]["display"] == 1.0
    assert by_raw[2.0]["marker"] == "clipped_high"

    # Unclipped finite cells
    for val in (-1.0, 0.0, 1.0):
        assert by_raw[val]["clipped"] is False
        assert by_raw[val]["display"] == val
        assert by_raw[val]["marker"] == "finite"

    # Nonfinite and missing cells have distinct markers and are not counted as clipped
    assert by_raw["NaN"]["marker"] == "nan"
    assert by_raw["NaN"]["display"] is None
    assert by_raw["NaN"]["clipped"] is False
    assert by_raw["+Inf"]["marker"] == "+inf"
    assert by_raw["+Inf"]["display"] is None
    assert by_raw["-Inf"]["marker"] == "-inf"
    assert by_raw["-Inf"]["display"] is None
    assert by_raw[None]["marker"] == "missing"
    assert by_raw[None]["display"] is None

    # Symmetric zero centring and histogram/line modes
    sym = tensors.tensor_stats({"fixture": "STATS", "mode": "histogram", "vmin": -0.5, "vmax": 1.5, "symmetric": True, "bins": 4}, ctx)
    assert sym["scale"]["vmin"] == -1.5
    assert sym["scale"]["vmax"] == 1.5
    assert sym["scale"]["symmetric"] is True
    assert sum(sym["scale"]["histogram"]["counts"]) == 3

    line_res = tensors.tensor_slice({"fixture": "STATS", "mode": "line"}, ctx)
    assert len(line_res["scale"]["series"]) == 1
    assert len(line_res["scale"]["series"][0]["values"]) == 9


def test_S04_T03(tmp_path: Path) -> None:
    ctx = _TestContext(tmp_path / "work")
    res = tensors.tensor_stats({"fixture": "STATS"}, ctx)
    stats = res["stats"]

    assert stats["total"] == 9
    assert stats["finite"] == 5
    assert stats["missing"] == 1
    assert stats["nan"] == 1
    assert stats["pos_inf"] == 1
    assert stats["neg_inf"] == 1
    assert stats["has_finite"] is True
    assert stats["min"] == pytest.approx(-2.0, abs=1e-12)
    assert stats["max"] == pytest.approx(2.0, abs=1e-12)
    assert stats["mean"] == pytest.approx(0.0, abs=1e-12)
    assert stats["std"] == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert stats["l2_norm"] == pytest.approx(math.sqrt(10.0), abs=1e-12)

    # All-NaN region shows no finite statistics and never displays zero as mean
    nan_res = tensors.tensor_stats({"array": [["NaN", float("nan")], [float("nan"), "NaN"]]}, ctx)
    nan_stats = nan_res["stats"]
    assert nan_stats["total"] == 4
    assert nan_stats["finite"] == 0
    assert nan_stats["nan"] == 4
    assert nan_stats["missing"] == 0
    assert nan_stats["has_finite"] is False
    assert nan_stats["min"] is None
    assert nan_stats["max"] is None
    assert nan_stats["mean"] is None
    assert nan_stats["mean"] != 0
    assert nan_stats["std"] is None
    assert nan_stats["l2_norm"] is None
    json.dumps(nan_res, allow_nan=False)


def test_S04_T04(tmp_path: Path) -> None:
    ctx = _TestContext(tmp_path / "work")
    diag_mat = [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]

    full = tensors.tensor_svd(
        {
            "array": diag_mat,
            "name": "diag340",
            "threshold": 0.01,
            "method": "full",
        },
        ctx,
    )
    assert full["status"] == "ok"
    assert full["approximation_status"] == "exact"
    assert full["singular_values"] == pytest.approx([4.0, 3.0, 0.0], abs=1e-12)
    assert full["rank"] == 2
    assert full["leading_energy_fraction"] == pytest.approx(0.64, abs=1e-12)
    assert full["cumulative_energy"] == pytest.approx([0.64, 1.0, 1.0], abs=1e-12)
    assert full["coverage"]["energy_covered"] == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError,match="nonfinite"):
        tensors.tensor_svd({"array":[[1e308]], "method":"truncated","rank":1}, ctx)
    with pytest.raises(ValueError,match="nonfinite"):
        tensors._matmul(np.array([[1e308]]),np.array([[1e308]]))

    # Truncated method states its coverage explicitly
    trunc = tensors.tensor_svd(
        {
            "array": diag_mat,
            "name": "diag340",
            "threshold": 0.01,
            "method": "truncated",
            "rank": 1,
            "seed": 7,
        },
        ctx,
    )
    assert trunc["status"] == "ok"
    assert trunc["approximation_status"] == "truncated"
    assert trunc["requested_rank"] == 1
    assert trunc["singular_values"] == pytest.approx([4.0], abs=1e-6)
    assert trunc["coverage"]["rank_count"] == 1
    assert trunc["coverage"]["max_possible_rank"] == 3
    assert trunc["coverage"]["energy_covered"] == pytest.approx(0.64, abs=1e-6)
    assert trunc["rank_is_lower_bound"] is True


def test_S04_T05(tmp_path: Path) -> None:
    # Build a 2048x2048 FP32 matrix (16 MiB) in SafeTensors, much larger than a 2 MiB budget
    st_path = tmp_path / "large.safetensors"
    rows = np.arange(2048, dtype=np.float32)[:, None]
    cols = np.arange(2048, dtype=np.float32)[None, :]
    matrix = (rows * np.float32(0.001) + cols * np.float32(0.0001)).astype(np.float32)
    save_file({"large_matrix": matrix}, str(st_path))
    expected_tile = matrix[128:192, 256:320].copy()
    expected_max = float(matrix[-1, -1])
    del matrix, rows, cols

    budget = 2 * 1024 * 1024  # 2 MiB ceiling
    ctx = _TestContext(tmp_path / "work", memory=budget)

    # 1. Requesting full SVD larger than budget refuses without oversized allocation and offers alternatives
    tracemalloc.start()
    svd_res = tensors.tensor_svd(
        {
            "model": str(st_path),
            "name": "large_matrix",
            "method": "full",
        },
        ctx,
    )
    _curr, peak_svd = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert svd_res["status"] == "budget_exceeded"
    assert svd_res["error_code"] == "exhausted_resource"
    assert svd_res["allocated_bytes"] == 0
    assert svd_res["estimated_bytes"] > budget
    assert peak_svd < 1024 * 1024
    alt_methods = {alt["method"] for alt in svd_res["alternatives"]}
    assert {"truncated", "streamed_stats", "tiled_slice"}.issubset(alt_methods)

    # 2. Read a 64x64 tile via safe_open.get_slice and verify exact values without decoding full matrix
    tracemalloc.start()
    tile_res = tensors.tensor_slice(
        {
            "model": str(st_path),
            "name": "large_matrix",
            "row": [128, 192],
            "column": [256, 320],
        },
        ctx,
    )
    _curr, peak_tile = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert tile_res["shape"] == [2048, 2048]
    assert tile_res["slice_shape"] == [64, 64]
    assert tile_res["access"]["method"] == "safetensors_slice"
    assert tile_res["access"]["full_tensor_loaded"] is False
    assert peak_tile < budget
    observed_tile = np.asarray(tile_res["values"], dtype=np.float32)
    assert np.array_equal(observed_tile, expected_tile)

    # 3. Requesting an oversized slice raises ValueError before reading
    with pytest.raises(ValueError):
        tensors.tensor_slice(
            {
                "model": str(st_path),
                "name": "large_matrix",
                "row": [0, 2048],
                "column": [0, 2048],
            },
            ctx,
        )

    # 4. Streamed truncated SVD and streamed stats run within budget
    trunc_res = tensors.tensor_svd(
        {
            "model": str(st_path),
            "name": "large_matrix",
            "method": "truncated",
            "rank": 2,
            "seed": 7,
        },
        ctx,
    )
    assert trunc_res["status"] == "ok"
    assert trunc_res["algorithm"] == "streamed_randomized_svd_float64"
    assert trunc_res["approximation_status"] == "truncated"
    assert trunc_res["coverage"]["energy_covered"] > 0.9999

    stream_stats = tensors.tensor_stats({"model": str(st_path), "name": "large_matrix"}, ctx)
    assert stream_stats["method"] == "streamed"
    assert stream_stats["stats"]["finite"] == 2048 * 2048
    assert stream_stats["stats"]["min"] == pytest.approx(0.0, abs=1e-6)
    assert stream_stats["stats"]["max"] == pytest.approx(expected_max, rel=1e-5)

    # 5. Sharded SafeTensors directory lookup and escaping shard rejection
    sharded_dir = tmp_path / "sharded"
    sharded_dir.mkdir()
    shard0 = np.arange(12, dtype=np.float32).reshape(3, 4)
    save_file({"part_a": shard0}, str(sharded_dir / "model-00001-of-00002.safetensors"))
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "part_a": "model-00001-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    sharded_res = tensors.tensor_slice({"model": str(sharded_dir), "name": "part_a", "row": [1, 3], "column": [1, 4]}, ctx)
    assert sharded_res["values"] == [[5.0, 6.0, 7.0], [9.0, 10.0, 11.0]]
    assert sharded_res["revision"] == models.inspect_model(sharded_dir)["revision"]
    save_file({"part_a": shard0 + 1}, str(sharded_dir / "model-00001-of-00002.safetensors"))
    with pytest.raises(ValueError, match="changed_source"):
        tensors.tensor_slice({"model":str(sharded_dir),"name":"part_a","revision":sharded_res["revision"]},ctx)
    index = sharded_dir / "model.safetensors.index.json"
    doc = json.loads(index.read_text())
    doc["weight_map"]["escape"] = "../large.safetensors"
    index.write_text(json.dumps(doc))
    for key in ("part_a","escape"):
        with pytest.raises(ValueError, match="outside model root"):
            tensors.tensor_slice({"model": str(sharded_dir), "name":key}, ctx)


def test_S04_T06(tmp_path: Path) -> None:
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    st_path = model_dir / "model.safetensors"
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((16, 8)).astype(np.float32)
    save_file({"tokens": weights}, str(st_path))

    sha_before = common.file_sha(st_path)
    ctx = _TestContext(tmp_path / "work")

    # Export a transposed submatrix in raw NPY mode
    exp = tensors.tensor_export(
        {
            "model": str(model_dir),
            "name": "tokens",
            "row": [2, 10],
            "column": [1, 6],
            "transpose": True,
            "format": "npy",
            "value_mode": "raw",
            "units": "weight",
        },
        ctx,
    )
    json.dumps(exp, allow_nan=False)

    data_rel = Path(exp["data_file"])
    meta_rel = Path(exp["metadata_file"])
    assert not data_rel.is_absolute()
    assert not meta_rel.is_absolute()
    assert (ctx.work / data_rel).is_file()
    assert (ctx.work / meta_rel).is_file()

    meta = exp["metadata"]
    assert meta["source_shape"] == [16, 8]
    assert meta["exported_shape"] == [5, 8]
    assert meta["source_dtype"] == "float32"
    assert meta["exported_dtype"] == "float32"
    assert meta["units"] == "weight"
    assert meta["value_mode"] == "raw"
    assert meta["source_sha256"] == sha_before
    assert meta["revision"] == models.inspect_model(model_dir)["revision"]
    assert any(t["op"] == "transpose" for t in meta["transforms"])

    # Reconstruct exported orientation and inverse-transposed original submatrix
    rec_transposed = tensors.reconstruct_export(ctx.work / meta_rel, inverse_transpose=False)
    assert rec_transposed["verified"] is True
    assert np.array_equal(rec_transposed["array"], weights[2:10, 1:6].T)

    rec_original = tensors.reconstruct_export(ctx.work / meta_rel, inverse_transpose=True)
    assert rec_original["verified"] is True
    assert rec_original["restored_original_order"] is True
    assert rec_original["shape"] == [8, 5]
    assert np.array_equal(rec_original["array"], weights[2:10, 1:6])

    # Export CSV in converted mode and verify reconstruction
    exp_csv = tensors.tensor_export(
        {
            "model": str(model_dir),
            "name": "tokens",
            "row": [2, 10],
            "column": [1, 6],
            "transpose": True,
            "format": "csv",
            "value_mode": "converted",
            "target_dtype": "float64",
            "units": "weight_f64",
            "filename": "sub/tokens_conv",
        },
        ctx,
    )
    rec_csv = tensors.reconstruct_export(ctx.work / exp_csv["metadata_file"], inverse_transpose=True)
    assert rec_csv["dtype"] == "float64"
    assert np.allclose(rec_csv["array"], weights[2:10, 1:6].astype(np.float64), atol=0.0, rtol=0.0)

    # Tampered export fails integrity verification
    tampered = ctx.work / data_rel
    tampered.write_bytes(tampered.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="integrity check failed"):
        tensors.reconstruct_export(ctx.work / meta_rel)

    # Path traversal in export filename is rejected
    with pytest.raises(ValueError):
        tensors.tensor_export(
            {
                "model": str(model_dir),
                "name": "tokens",
                "filename": "../outside",
            },
            ctx,
        )

    # Source bytes remain bit-for-bit identical before and after inspection and export
    assert common.file_sha(st_path) == sha_before
