"""Read-only observation, bounded recording, replay and deterministic trace forks."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
import math
import operator
import os
from pathlib import Path
import re

from .common import atomic_json, canonical, digest, file_sha, guard
from .inference import infer


# Names also define logical output axes. The primary input is used on the before side.
HEADS = ["batch", "head", "query", "head_width"]
MATRIX = ["batch", "head", "query", "key"]
RESIDUAL = ["batch", "token", "width"]
AXES = {"embeddings": RESIDUAL, "input": RESIDUAL, "norm1": RESIDUAL, "q": HEADS,
        "k": HEADS, "v": HEADS, "scores": MATRIX, "attention": MATRIX, "head_output": HEADS,
        "o": RESIDUAL, "residual": RESIDUAL, "norm2": RESIDUAL, "hidden": ["batch", "token", "hidden"],
        "down": RESIDUAL, "output": RESIDUAL, "logits": ["batch", "token", "vocabulary"]}
INPUT_AXES = {"embeddings": ["batch", "token"], "scores": HEADS, "attention": MATRIX,
              "head_output": MATRIX, "o": HEADS, "down": AXES["hidden"]}
OPS = {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge, "==": operator.eq}


def inventory(config):
    """The SDK and debugger negotiate exactly the same set of named hooks."""
    if config.get("family", "tiny") not in ("tiny", "pythia") or not config.get("layers"):
        return set()
    real = config.get("family") == "pythia"
    return {"embeddings", "logits"} | {
        f"blocks.{layer}.{key}" for layer in range(config["layers"])
        for key in AXES if key not in ("embeddings", "logits") and not (real and key == "residual")}


def _predicate(text):
    if not isinstance(text, str) or len(text) > 80:
        raise ValueError("Invalid predicate")
    match = re.fullmatch(r"(min|max|mean|norm|absmax)\s*(<=|>=|==|<|>)\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", text)
    if not match or not math.isfinite(float(match[3])):
        raise ValueError("Invalid predicate. Example: max > 2")
    stat, op, threshold = match.groups()

    def check(tensor):
        values = tensor.float()
        if stat == "absmax":
            value = values.abs().max()
        else:
            value = getattr(values, stat)()
        return OPS[op](float(value), float(threshold))
    return check


def _preview(tensor):
    # Slice first to avoid flattening a large noncontiguous activation.
    sample = tensor
    while sample.numel() > 128 and sample.ndim > 1:
        sample = sample[0]
    return [x if math.isfinite(x) else str(x) for x in sample.reshape(-1)[:128].tolist()]


def _select(tensor, axes, selector, offset):
    import torch

    selected = {}
    for key, axis in (("heads", "head"), ("positions", "query" if "query" in axes else "token"),
                      ("keys", "key"), ("channels", axes[-1])):
        if key not in selector:
            continue
        if axis not in axes or (key == "channels" and axis in ("key", "token")):
            raise ValueError(f"{key} not available on {axes}")
        values = selector[key]
        if not isinstance(values, list) or not values or any(type(v) is not int or v < 0 for v in values):
            raise ValueError(f"Invalid {key} selection")
        dim = axes.index(axis)
        indices = [v - offset if key == "positions" else v for v in values]
        if min(indices) < 0 or max(indices) >= tensor.shape[dim]:
            raise ValueError(f"Invalid {axis} selection {values} for {list(tensor.shape)} at offset {offset}")
        if len(set(indices)) != len(indices):
            raise ValueError(f"Duplicate {axis} selection")
        tensor = tensor.index_select(dim, torch.tensor(indices, device=tensor.device))
        selected[axis] = values
    return tensor, selected


def _write(path, tensor):
    from safetensors.torch import save_file
    tmp = str(path) + ".tmp"
    save_file({"value": tensor}, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return file_sha(path)


class Recorder:
    """A single ordered writer. The live worker owns all manifest changes."""

    def __init__(self, params, ctx):
        self.ctx = ctx
        self.params = params
        self.path = ctx.work / "trace.json"
        self.policy = params.get("policy", "pause")
        if self.policy not in ("pause", "sample"):
            raise ValueError("Use 'pause' or 'sample' for queue backpressure")
        self.limit = guard(params.get("queue_bytes", min(8 << 20, ctx.memory)), ctx.memory)
        self.chunk_limit = params.get("queue_chunks", 2)
        if type(self.chunk_limit) is not int or not 1 <= self.chunk_limit <= 256:
            raise ValueError("queue_chunks must be in [1,256]")
        self.capacity = guard(params.get("capture_bytes", ctx.disk), ctx.disk)
        self.queued = self.used = self.sequence = 0
        self.pending = deque()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trace")
        self.frames, self.gaps, self.parity = [], [], []
        self.occurrences = Counter()
        self.mode = "resume"
        self.trace = {"schema": "DEEPTRAINER.trace/1", "status": "partial",
                      "run": getattr(ctx, "job", ctx.work.name), "frames": self.frames,
                      "gaps": self.gaps, "parity": self.parity, "policy": self.policy,
                      "peak_chunks": 0, "peak_bytes": 0, "modified_kernels": []}

    def bind(self, spec, config):
        real = config.get("family") == "pythia"
        self.tolerance = 1e-4 if real else 1e-5
        self.names = inventory(config)
        self.breaks = []
        self.captures = self.params.get("capture", [{"hook": "blocks.0.output"}])
        for point in self.params.get("breakpoints", []):
            if point.get("phase", "prefill") not in ("prefill", "decode"):
                raise ValueError("Invalid breakpoint phase")
            for key, minimum in (("position", 0), ("occurrence", 1)):
                if key in point and (type(point[key]) is not int or point[key] < minimum):
                    raise ValueError(f"Invalid {key}")
            self.breaks.append((point, _predicate(point["predicate"]) if "predicate" in point else None))
        for selector in self.captures + [p for p, _ in self.breaks]:
            if selector.get("hook") not in self.names | {"*"}:
                raise ValueError(f"Unsupported hook: {selector.get('hook')}")
            side = selector.get("side", "after")
            if side not in ("before", "after"):
                raise ValueError(f"Unsupported hook side: {side} on {spec['adapter']}")
        self.trace.update(spec=spec, spec_digest=digest(spec), instrumentation="torch callbacks",
                          scope="primary input before op, logical output after op")
        self.save()

    def save(self):
        guard(self.used + len(canonical(self.trace)), self.ctx.disk)
        atomic_json(self.path, self.trace)

    def start(self, step, length):
        self.step, self.length = step, length
        self.offset = length - 1 if self.trace["spec"]["cache"] and step else 0
        self.phase = "decode" if step else "prefill"

    def _drain(self, block):
        while self.pending:
            self.ctx.check()
            frame, future = self.pending[0]
            if not block and not future.done():
                return
            try:
                frame["sha256"] = future.result(timeout=.03)
            except TimeoutError:
                if future.done():
                    raise
                continue
            self.pending.popleft()
            self.queued -= frame["bytes"]
            self.frames.append(frame)
            self.save()
            if block:
                return

    def flush(self):
        while self.pending:
            self._drain(True)

    def _enqueue(self, frame, tensor):
        import torch

        self._drain(False)
        size = tensor.numel() * tensor.element_size()
        self.sequence += 1
        frame.update(event=self.sequence, bytes=size, dtype=str(tensor.dtype), shape=list(tensor.shape))
        reason = None
        if size > self.limit or self.used + size + 256 > self.capacity:
            reason = "capture byte ceiling"
        while not reason and (len(self.pending) >= self.chunk_limit or self.queued + size > self.limit):
            if self.policy == "sample":
                reason = "writer backpressure"
                break
            self._drain(True)
        if reason:
            self.gaps.append({**frame, "range": [self.sequence, self.sequence + 1], "reason": reason})
            return
        frame["file"] = f"frame-{self.sequence:08d}.safetensors"
        copy = tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        future = self.writer.submit(_write, self.ctx.work / frame["file"], copy)
        self.pending.append((frame, future))
        self.queued += size
        self.used += size + 256
        self.trace["peak_chunks"] = max(self.trace["peak_chunks"], len(self.pending))
        self.trace["peak_bytes"] = max(self.trace["peak_bytes"], self.queued)

    def before(self, name, tensor):
        self.observe(name, tensor, "before")

    def __call__(self, name, tensor):
        self.observe(name, tensor, "after")

    def observe(self, name, tensor, side):
        self.ctx.check()
        key = name.split(".")[-1]
        axes = INPUT_AXES.get(key, RESIDUAL) if side == "before" else AXES[key]
        self.occurrences[name, side] += 1
        occurrence = self.occurrences[name, side]
        meta = dict(hook=name, side=side, phase=self.phase, step=self.step, axes=axes,
                    occurrence=occurrence, query_offset=self.offset, length=self.length)
        def applies(point):
            return (point["hook"] in (name, "*") and point.get("side", "after") == side
                    and point.get("phase", self.phase) == self.phase
                    and point.get("occurrence", occurrence) == occurrence
                    and ("steps" not in point or self.step in point["steps"]))

        for selection in self.captures:
            if applies(selection):
                value, selected = _select(tensor, axes, selection, self.offset)
                self._enqueue({**meta, "selection": selected}, value)
        pause_value, pause_at = tensor, {}
        hit = False
        for point, predicate in self.breaks:
            if not applies(point):
                continue
            pos = point.get("position")
            if pos is not None and not self.offset <= pos < self.length:
                continue
            region = {"positions": [pos]} if pos is not None else {}
            candidate, selection = _select(tensor, axes, region, self.offset)
            if predicate is None or predicate(candidate):
                pause_value, pause_at, hit = candidate, selection, True
                break
        if side == "after":
            hit |= (self.mode == "operation" or (self.mode == "block" and key == "output")
                    or (self.mode == "token" and key == "logits") or self.mode == "cursor:" + name)
        if hit:
            self.pause(meta, pause_value, pause_at)
        if self.mode == "head" and key == "head_output" and side == "after":
            for index in range(tensor.shape[1]):
                self.pause(meta, tensor[:, index:index + 1], {"head": [index]})
                if self.mode != "head":
                    break

    def pause(self, meta, value, selection):
        self.flush()
        self.save()
        self.mode = self.ctx.pause({**meta, "selection": selection, "shape": list(value.shape),
                                    "preview": _preview(value), "committed": len(self.frames)})
        if self.mode == "step":
            self.mode = "operation"
        if self.mode not in ("operation", "block", "head", "token", "resume") and not (
                self.mode.startswith("cursor:") and self.mode[7:] in self.names):
            raise ValueError(f"Unsupported step mode: {self.mode}")

    def compare(self, observed, reference):
        import torch

        expected = reference()[self.offset:]
        error = (observed - expected).abs()
        maximum, index = error.flatten().max(dim=0)
        self.parity.append(dict(step=self.step, max_error=float(maximum),
                                coordinates=list(divmod(int(index), error.shape[-1])),
                                atol=self.tolerance, rtol=self.tolerance,
                                suitable=torch.allclose(observed, expected, atol=self.tolerance,
                                                        rtol=self.tolerance)))

    def finish(self):
        self.flush()
        self.trace["status"] = "complete" if not self.gaps else "with gaps"
        self.trace["suitable"] = all(p["suitable"] for p in self.parity)
        self.save()
        return {"file": self.path.name, "sha256": file_sha(self.path), "frames": len(self.frames),
                "gaps": len(self.gaps), "parity": self.parity, "suitable": self.trace["suitable"],
                "peak_bytes": self.trace["peak_bytes"], "peak_chunks": self.trace["peak_chunks"]}

    def close(self):
        self.writer.shutdown(wait=False, cancel_futures=True)


def debug(params, ctx):
    if params.get("format", "safetensors") != "safetensors":
        raise ValueError("Capture unavailable for this format. Select TINY SafeTensors")
    recorder = Recorder(params, ctx)
    try:
        result = infer(params, ctx, recorder=recorder)
        result["trace"] = recorder.finish()
        return result
    finally:
        recorder.close()


def _open_trace(params, ctx):
    from safetensors.torch import load_file

    path = Path(params["trace"])
    if not path.is_absolute() or path.name != "trace.json" or path.is_symlink():
        raise ValueError("Select the original absolute trace.json path")
    guard(path.stat().st_size, min(ctx.memory // 4, 32 << 20))
    sha = file_sha(path)
    if params.get("sha256") is not None and params["sha256"] != sha:
        raise ValueError("Trace manifest changed")
    trace = json.loads(path.read_bytes())
    if trace["schema"] != "DEEPTRAINER.trace/1" or digest(trace["spec"]) != trace["spec_digest"]:
        raise ValueError("Invalid trace metadata")
    index = params.get("frame", -1)
    if type(index) is not int or not -len(trace["frames"]) <= index < len(trace["frames"]):
        raise ValueError("No committed frame at this index")
    frame = trace["frames"][index]
    if not re.fullmatch(r"frame-[0-9]{8}\.safetensors", frame["file"]):
        raise ValueError("Invalid frame handle")
    chunk = path.parent / frame["file"]
    if chunk.is_symlink() or file_sha(chunk) != frame["sha256"]:
        raise ValueError("Changed capture chunk")
    guard(chunk.stat().st_size, ctx.memory)
    value = load_file(str(chunk))["value"]
    if frame["shape"] != list(value.shape) or frame["dtype"] != str(value.dtype):
        raise ValueError("Invalid frame shape or dtype")
    return trace, sha, frame, value


def replay(params, ctx):
    """Navigation has no side effects, even when rerun prerequisites are absent."""
    from .models import inspect_model

    trace, sha, frame, value = _open_trace(params, ctx)
    spec = trace["spec"]
    reason = None
    try:
        source = inspect_model(spec["model"], ctx=ctx)
        if source["revision"] != spec["revision"] or not source["capabilities"]["run"]:
            reason = "Original model missing or changed"
    except (OSError, ValueError) as exc:
        reason = str(exc)
    return dict(source_sha256=sha, frame=frame, preview=_preview(value), frames=len(trace["frames"]),
                status=trace["status"], gaps=trace["gaps"], run=trace["run"], can_fork=reason is None,
                reason=reason, mode="read-only replay")


def fork_trace(params, ctx):
    from .inference import DEFAULTS

    trace, sha, frame, _ = _open_trace(params, ctx)
    spec = trace["spec"]
    # Accept only the original run settings, never replay arbitrary manifest keys.
    options = {k: spec[k] for k in DEFAULTS}
    if spec["prompt"] is not None:
        options["text"] = spec["prompt"]
    else:
        options["ids"] = spec["original_ids"]
    options["revision"] = spec["revision"]
    options["breakpoints"] = [{key: frame[key] for key in ("hook", "side", "occurrence", "phase")}]
    options["capture"] = params.get("capture", [{"hook": frame["hook"], "side": frame["side"]}])
    options["parent"] = {"run": trace["run"], "source_sha256": sha, "event": frame["event"]}
    result = debug(options, ctx)
    result.update(source_sha256=sha, fork="deterministic rerun from prompt")
    return result


OPERATIONS = {"debug": debug, "replay": replay, "fork_trace": fork_trace}
EXAMPLES = {
    "debug": {"model": "", "ids": [1, 3, 7], "max_new_tokens": 1,
              "breakpoints": [{"hook": "blocks.0.output", "position": 2}],
              "capture": [{"hook": "blocks.0.attention", "heads": [0], "positions": [1, 2]},
                          {"hook": "blocks.0.output"}, {"hook": "blocks.1.output"}]},
    "replay": {"trace": "", "frame": -1},
    "fork_trace": {"trace": "", "frame": -1},
}
