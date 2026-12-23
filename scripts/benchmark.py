#!/usr/bin/env python3
"""Offline builtin TINY inference benchmark for DeepTrainer."""

import argparse
import copy
import json
import os
import platform
import statistics
import tempfile
import time

os.environ["HF_HUB_OFFLINE"] = "1"

import deeptrainer.inference
import deeptrainer.sdk
from deeptrainer.workspace import Project


def _parse_runs(raw: str) -> int:
    if not (raw.isascii() and raw.isdigit()) or not 1 <= (runs := int(raw)) <= 50:
        raise argparse.ArgumentTypeError("runs must be an integer between 1 and 50")
    return runs


def _id_list(val: object) -> list[int] | None:
    return list(val) if isinstance(val, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in val) else None


def _generated_ids(result: object) -> list[int]:
    if not (ids := _id_list(result.get("generated")) if isinstance(result, dict) else None):
        raise RuntimeError("result['generated'] must be a non-empty list of token IDs")
    return ids


def run_benchmark(runs: int) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as path, deeptrainer.sdk.Client(Project.create(os.path.join(path,"benchmark.deeptrainer"), "Benchmark")) as client:
        warmup = client.run("infer", copy.deepcopy(deeptrainer.inference.EXAMPLES["infer"]))
        expected = _generated_ids(warmup)
        input_ids = deeptrainer.inference.EXAMPLES["infer"]["ids"]
        timings_ms: list[float] = []
        for idx in range(1, runs + 1):
            payload = copy.deepcopy(deeptrainer.inference.EXAMPLES["infer"])
            t0 = time.perf_counter()
            result = client.run("infer", payload)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
            if _generated_ids(result) != expected:
                raise RuntimeError(f"Run {idx} generated IDs mismatched warmup")
    return {
        "runs": runs,
        "warmup_runs": 1,
        "input_ids": input_ids,
        "generated_ids": expected,
        "raw_timings_ms": timings_ms,
        "median_ms": statistics.median(timings_ms),
        "environment": {
            "python_version": platform.python_version(),
            "deeptrainer_sdk_version": deeptrainer.sdk.__version__,
            "platform": {"system": platform.system(), "release": platform.release()},
            "hardware": {"machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count()},
        },
        "scope": {
            "model": "TINY",
            "offline_mode": True,
            "includes_worker_dispatch": True,
            "note": "Offline builtin TINY inference including project and worker dispatch overhead.",
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark builtin offline DeepTrainer TINY inference.")
    parser.add_argument("--runs", type=_parse_runs, default=5, help="Timed runs (1-50, default 5).")
    print(json.dumps(run_benchmark(parser.parse_args(argv).runs), indent=2))


if __name__ == "__main__":
    main()
