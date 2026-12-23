"""Versioned, finite analysis pipelines over a single numeric series."""
import math
import re
import statistics

from .common import digest, guard

SCHEMA = "DEEPTRAINER.analysis/1"
MAX_VALUES = 4096
MAX_STEPS = 8
MAX_ABS = 1e30
TRANSFORMS = ("abs", "center", "delta", "square", "zscore")
METRICS = {
    "min": min,
    "max": max,
    "mean": statistics.fmean,
    "median": statistics.median,
    "std": statistics.pstdev,
    "sum": math.fsum,
    "rms": lambda xs: math.sqrt(statistics.fmean(x * x for x in xs)),
    "peak_abs": lambda xs: max(map(abs, xs)),
}


def _manifest(params, fields):
    if type(params) is not dict or params.keys() != fields:
        raise ValueError("Expected only " + ", ".join(sorted(fields)))
    spec = params["manifest"]
    if type(spec) is not dict or spec.keys() != {"schema", "id", "steps", "metrics"}:
        raise ValueError("A manifest requires exactly schema, id, steps and metrics")
    if spec["schema"] != SCHEMA:
        raise ValueError(f"Unsupported analysis schema. Use {SCHEMA}")
    if type(spec["id"]) is not str or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", spec["id"]):
        raise ValueError("Choose a short lower-case plugin identifier")
    for key, allowed, minimum in (("steps", TRANSFORMS, 0), ("metrics", METRICS, 1)):
        names = spec[key]
        if type(names) is not list or not minimum <= len(names) <= MAX_STEPS:
            raise ValueError(f"Expected {minimum} to {MAX_STEPS} entries in {key}")
        if any(type(name) is not str or name not in allowed for name in names):
            raise ValueError(f"Unknown {key} entry. Choose from " + ", ".join(allowed))
    if len(set(spec["metrics"])) != len(spec["metrics"]):
        raise ValueError("Metric names must be unique")
    return spec


def _identity(spec):
    return {"plugin": spec["id"], "manifest_digest": digest(spec),
            "minimum_values": 1 + spec["steps"].count("delta")}


def validate(params, ctx):
    spec = _manifest(params, {"manifest"})
    return {**_identity(spec), "schema": SCHEMA, "maximum_values": MAX_VALUES,
            "steps": spec["steps"], "metrics": spec["metrics"]}


def _transform(step, xs):
    if step == "abs":
        return list(map(abs, xs))
    if step == "square":
        return [x * x for x in xs]
    if step == "delta":
        return [right - left for left, right in zip(xs, xs[1:])]
    mean = statistics.fmean(xs)
    if step == "center":
        return [x - mean for x in xs]
    if step == "zscore":
        std = statistics.pstdev(xs)
        return [(x - mean) / std for x in xs] if std else [0.0] * len(xs)
    raise ValueError("Unsupported transform")


def _check(xs):
    if any(type(x) not in (int, float) or not -MAX_ABS <= x <= MAX_ABS for x in xs):
        raise ValueError("Inputs and transformed values must be finite numbers within ±1e30")


def run(params, ctx):
    spec = _manifest(params, {"manifest", "values"})
    info = _identity(spec)
    values = params["values"]
    minimum = info["minimum_values"]
    if type(values) is not list or not minimum <= len(values) <= MAX_VALUES:
        raise ValueError(f"Provide {minimum} to {MAX_VALUES} values for this pipeline")
    guard(16384 + 256 * len(values), ctx.memory)
    _check(values)
    series = list(map(float, values))
    for i, step in enumerate(spec["steps"]):
        ctx.progress(i / (len(spec["steps"]) + 1), step)
        series = _transform(step, series)
        _check(series)
    metrics = {name: METRICS[name](series) for name in spec["metrics"]}
    ctx.progress(1, "Analysis complete")
    return {**info, "schema": "DEEPTRAINER.analysis-result/1", "input_digest": digest(values),
            "count": len(series), "series": series, "metrics": metrics}


_SAMPLE = {"schema": SCHEMA, "id": "activation_change", "steps": ["delta", "abs"],
           "metrics": ["max", "mean", "rms"]}
OPERATIONS = {"plugins.validate": validate, "plugins.run": run}
EXAMPLES = {"plugins.validate": {"manifest": _SAMPLE},
            "plugins.run": {"manifest": _SAMPLE, "values": [3, 7, 7, 4, 6]}}
