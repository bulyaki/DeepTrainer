"""Immutable model comparisons and numeric training-step navigation."""
import math
from threading import Event

from .common import digest, fixture, guard
from .experiments import paired_statistics


def structure(left, right, mapping=None):
    from .graph import from_info
    names = mapping or {}
    a, b = left["tensors"], right["tensors"]
    if not set(names) <= set(a) or not set(names.values()) <= set(b):
        raise ValueError("Unknown parameter in explicit mapping")
    matched = {k: names.get(k, k) for k in a if names.get(k, k) in b}
    if len(set(matched.values())) != len(matched):
        raise ValueError("Ambiguous parameter mapping")
    changes = {}
    for key in left["aliases"].keys() | right["aliases"].keys():
        pair = [left["aliases"].get(key), right["aliases"].get(key)]
        if pair[0] != pair[1]:
            changes[key] = pair
    ga, gb = from_info(left), from_info(right)
    return {"left": left["revision"], "right": right["revision"], "added": sorted(b.keys() - set(matched.values())),
            "removed": sorted(a.keys() - matched.keys()), "parameter_delta": right["parameters"] - left["parameters"],
            "aliases": changes, "explicit_matches": names, "name_matches": sorted(matched.keys() - names.keys()),
            "reshaped": {k: [a[k]["shape"], b[v]["shape"]] for k, v in matched.items()
                         if a[k]["shape"] != b[v]["shape"]},
            "operations": {"added": sorted(gb.keys() - ga.keys()), "removed": sorted(ga.keys() - gb.keys()),
                           "changed": sorted(k for k in ga.keys() & gb.keys() if ga[k] != gb[k])},
            "caveat": "Matching names and shapes do not establish shared function."}


def compare_models(params, ctx):
    from .models import inspect_model
    a = inspect_model(params.get("left", ""), ctx)
    ctx.check()
    b = inspect_model(params.get("right", ""), ctx)
    return structure(a, b, params.get("mapping"))


def compare_arrays(params, ctx):
    import numpy as np
    a, b = [np.asarray(params[side], dtype=np.float64) for side in ("left", "right")]
    if a.shape != b.shape or not a.ndim or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected equal, nonempty finite array shapes")
    guard(a.nbytes * 10, ctx.memory)
    raw = b - a
    alignment = params.get("alignment")
    if alignment:
        if not all(k in alignment for k in ("method", "reference", "uncertainty", "axis", "order")):
            raise ValueError("Alignment requires method, reference, uncertainty, axis and order")
        axis, order = alignment["axis"], alignment["order"]
        if (type(axis) is not int or not 0 <= axis < a.ndim or
                not all(type(i) is int for i in order) or sorted(order) != list(range(a.shape[axis]))):
            raise ValueError("Alignment must be a complete axis permutation")
        b = np.take(b, order, axis=axis)
    delta = b - a
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    report = {"raw_l2": float(np.linalg.norm(raw)), "l2": float(np.linalg.norm(delta)), "delta": delta.tolist(),
              "cosine": float(np.vdot(a, b) / denom) if denom else None, "alignment": alignment,
              "direction": "right minus left", "axis_summaries": [], "kl_nats": None}
    for i in range(a.ndim):
        report["axis_summaries"].append({k: fn(delta, axis=i).tolist() for k, fn in
                                         (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))})
    if params.get("logits"):
        if not params.get("left_vocab") or params["left_vocab"] != params.get("right_vocab"):
            report["divergence_unavailable"] = "An explicitly shared vocabulary is required"
        else:
            def log_probs(x):
                x = x - x.max(axis=-1, keepdims=True)
                return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))
            p, q = log_probs(a), log_probs(b)
            report["kl_nats"] = (np.exp(p) * (p - q)).sum(axis=-1).tolist()
    return report


def behavior(params, ctx):
    def index(rows):
        result = {r["id"]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate prompt ID")
        return result
    left, right = [index(params[side]) for side in ("left", "right")]
    rows = []
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key, {}), right.get(key, {})
        same_condition = (bool(a and b) and "text" in a and a["text"] == b.get("text") and
                          a.get("target") == b.get("target") and a.get("metric") == b.get("metric"))
        aligned = (same_condition and bool(a.get("tokenizer")) and a["tokenizer"] == b.get("tokenizer")
                   and "ids" in a and a["ids"] == b.get("ids") and a.get("target_ids") == b.get("target_ids"))
        rows.append({"prompt": key, "left": a, "right": b, "token_aligned": aligned,
                     "baseline": a.get("score") if same_condition else None,
                     "score": b.get("score") if same_condition else None})
    return {"rows": rows, "paired": paired_statistics(rows),
            "convention": "Right minus left, summed natural log probability for the same continuation. "
                          "Raw indices require matching tokenization."}


class Timeline:
    """A generation token invalidates late responses even after scrubbing A→B→A."""
    def __init__(self, records, stride=10, coordinate="step", bookmarks=()):
        if type(stride) is not int or stride <= 0:
            raise ValueError("Expected positive integer stride")
        by_step = {}
        for item in records:
            i = item[coordinate]
            if type(i) is not int or i < 0 or i in by_step:
                raise ValueError("Duplicate or invalid timeline coordinate")
            if item.get("score") is not None and not math.isfinite(item["score"]):
                raise ValueError("Expected a finite score or null")
            by_step[i] = item
        if not by_step or max(by_step) - min(by_step) > 100000 * stride:
            raise ValueError("Empty or oversized timeline")
        if any((i - min(by_step)) % stride for i in by_step):
            raise ValueError("Observation outside the scheduled grid")
        self.coordinate = coordinate
        self.points = {i: by_step.get(i, {coordinate: i, "score": None, "missing": True})
                       for i in range(min(by_step), max(by_step) + 1, stride)}
        self.bookmarks = sorted(set(bookmarks))
        if any(k not in self.points for k in self.bookmarks):
            raise ValueError("Bookmark outside timeline")
        self.selected = self.value = None
        self.cancelled = Event()

    def select(self, coordinate):
        if coordinate not in self.points:
            raise ValueError("Unknown checkpoint")
        self.cancelled.set()
        self.cancelled = Event()
        self.selected, self.value = coordinate, None
        return self.cancelled

    def accept(self, token, value):
        if token is not self.cancelled or token.is_set():
            return False
        self.value = value
        return True

    def crossings(self, threshold=.75, consecutive=2, gaps="break"):
        if (type(consecutive) is not int or consecutive <= 0 or gaps not in ("break", "skip")
                or not math.isfinite(threshold)):
            raise ValueError("Invalid emergence settings")
        runs, drops, unknown, streak = [], [], [], []
        below = previous_above = None
        for step, point in self.points.items():
            value = point.get("score")
            if value is None:
                unknown.append(step)
                if gaps == "break":
                    streak.clear()
            elif value < threshold:
                if previous_above is not None:
                    drops.append({"last_above": previous_above, "observed": step})
                previous_above, below = None, step
                streak.clear()
            else:
                previous_above = step
                streak.append(step)
                if len(streak) == consecutive:
                    runs.append({"lower_exclusive": below, "upper_inclusive": streak[0], "confirmed": step,
                                 "observations": streak.copy()})
        return {"crossings": runs, "drops": drops, "unknown": unknown, "threshold": threshold,
                "consecutive": consecutive, "gaps": gaps, "coordinate": self.coordinate}


def timeline(params, ctx):
    track = Timeline(params.get("records", fixture("SERIES")), params.get("stride", 10),
                     params.get("coordinate", "step"), params.get("bookmarks", []))
    selected = params.get("selected", min(track.points))
    token = track.select(selected)
    item = track.points[selected]
    value = item
    if item.get("model"):
        from .models import inspect_model
        value = inspect_model(item["model"], ctx)
        if item.get("revision", value["revision"]) != value["revision"]:
            raise ValueError("Changed checkpoint")
    ctx.check()
    track.accept(token, value)
    result = track.crossings(params.get("threshold", .75), params.get("consecutive", 2), params.get("gaps", "break"))
    return {**result, "points": list(track.points.values()), "bookmarks": track.bookmarks,
            "selected": track.selected, "checkpoint": track.value, "manifest": digest(list(track.points.values()))}


OPERATIONS = {"compare_models": compare_models, "compare_arrays": compare_arrays, "compare_behavior": behavior,
              "timeline": timeline}
EXAMPLES = {"compare_models": {"left": "", "right": ""}, "compare_arrays": {"left": [1, 0], "right": [0, 1]},
            "compare_behavior": {"left": [{"id": "A", "text": "Guitar:", "target": " 3", "score": -2}],
                                 "right": [{"id": "A", "text": "Guitar:", "target": " 3", "score": -1}]},
            "timeline": {"stride": 10, "threshold": .75, "consecutive": 2, "selected": 20, "bookmarks": [10]}}
