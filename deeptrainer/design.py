"""Editable, data-only graph. Trusted operators are registered by the application."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import Callable

from .common import digest, guard
from .graph import decoder, node

PALETTE = ("embedding", "positions", "linear", "projection", "reshape", "transpose",
           "split", "matmul", "causal_mask", "masked_scores", "softmax", "aggregate",
           "merge_heads", "attention", "grouped_attention", "relu", "gelu", "silu",
           "rms_norm", "layer_norm", "add", "output", "identity", "zero")


@dataclass(frozen=True)
class Operator:
    shape: Callable
    forward: Callable
    differentiable: bool = False
    state: str = "stateless"
    parameters: tuple = ()
    estimate: Callable | None = None
    hooks: tuple = ("output",)


def shapes(config):
    w, h = config["width"], config["mlp_width"]
    kv = config.get("kv_heads", config["heads"]) * w // config["heads"]
    params = {"tokens": [config["vocab"], w], "positions": [config["max_positions"], w],
              "final_norm": [w]}
    if not config.get("tied_output", "tokens"):
        params["output"] = [config["vocab"], w]
    for i in range(config["layers"]):
        for name, shape in {"norm1":[w], "q":[w,w], "k":[w,kv], "v":[w,kv], "o":[w,w],
                            "norm2":[w], "up":[w,h], "down":[h,w]}.items():
            params[f"blocks.{i}.{name}"] = shape
    return params


class Design:
    def __init__(self, config, parent=None, length=3):
        self.parent = parent
        self.config = deepcopy(config)
        self.length = length
        self.nodes = decoder(self.config, length)
        self.layout = shapes(self.config)
        self.policy = {}
        self.history = []
        self.future = []
        self.registry = {}

    def record(self):
        return dict(schema="DEEPTRAINER.design/1", parent=self.parent, config=self.config,
                    nodes=list(self.nodes.values()), layout=self.layout, policy=self.policy,
                    length=self.length)

    @classmethod
    def restore(cls, record):
        if record.get("schema") != "DEEPTRAINER.design/1":
            raise ValueError("unsupported design schema")
        d = cls(record["config"], record["parent"], record["length"])
        d._restore(record)
        return d

    def _restore(self, record):
        r = deepcopy(record)
        self.nodes = {n["id"]: n for n in r["nodes"]}
        self.config, self.layout, self.policy = r["config"], r["layout"], r["policy"]

    @property
    def revision(self):
        return digest(self.record())

    def undo(self):
        if self.history:
            self.future.append(deepcopy(self.record()))
            self._restore(self.history.pop())

    def redo(self):
        if self.future:
            self.history.append(deepcopy(self.record()))
            self._restore(self.future.pop())

    def uses(self, binding):
        return [k for k,n in self.nodes.items() if binding in n["bindings"]]

    def edit(self, change):
        before = deepcopy(self.record())
        try:
            self._apply(deepcopy(change))
            for key, shape in self.layout.items():
                if not isinstance(shape, list) or not 1 <= len(shape) <= 8 or any(
                        type(k) is not int or not 0 < k <= 2**31 for k in shape):
                    raise ValueError(f"{key}: invalid parameter shape")
            for path,n in self.nodes.items():
                if not isinstance(path,str) or not path or not isinstance(n["op"],str):
                    raise ValueError("expected named operation")
                if not isinstance(n["shape"],list) or any(type(k) is not int or k <= 0 for k in n["shape"]):
                    raise ValueError(f"{path}: invalid port shape")
                if not isinstance(n["attrs"],dict) or any(not isinstance(k,str) for k in n["inputs"]+n["bindings"]):
                    raise ValueError(f"{path}: invalid inputs, bindings or attributes")
                if path.endswith(".head_output") and (len(n["shape"])!=4 or n["shape"][1]>1024):
                    raise ValueError(f"{path}: invalid head output")
        except Exception:
            self._restore(before)
            raise
        self.history.append(before)
        self.future.clear()

    def _apply(self, e):
        action, path = e["action"], e.get("path")
        if action == "duplicate_block":
            count = self.config["layers"]
            i = e.get("index", count - 1)
            if not 0 <= i < count:
                raise ValueError("missing block")
            source, target = f"blocks.{i}.", f"blocks.{count}."
            at = self.nodes["final_norm"]["inputs"][0]
            dup = {}
            for name, original in self.nodes.items():
                if not name.startswith(source):
                    continue
                n = deepcopy(original)
                n["id"] = name.replace(source, target, 1)
                n["inputs"] = [at] if name == source+"input" else [
                    x.replace(source, target, 1) for x in n["inputs"]]
                self._clone_bindings(n, source, target, e.get("policy", "copy"))
                dup[n["id"]] = n
            if not dup:
                raise ValueError("missing block")
            self.config["layers"] += 1
            self.nodes["final_norm"]["inputs"] = [target+"output"]
            last = {k:self.nodes.pop(k) for k in ("final_norm","logits")}
            self.nodes.update(dup)
            self.nodes.update(last)
        elif action == "untie_output":
            if self.config.get("tied_output", "tokens"):
                self.config["tied_output"] = None
                self.nodes["logits"]["bindings"] = ["output"]
                self.layout["output"] = list(self.layout["tokens"])
                self.policy["output"] = {"source":"tokens", "mode":"copy"}
        elif action == "insert":
            if not path or path in self.nodes:
                raise ValueError("insert requires a new path")
            self.nodes[path] = node(path, e["op"], e.get("inputs", []), e["shape"],
                                    e.get("axes", []), e.get("bindings", []), **e.get("attrs", {}))
            for name, shape in e.get("parameters", {}).items():
                if name in self.layout:
                    raise ValueError(f"{name}: parameter already defined")
                self.layout[name] = shape
                self.policy[name] = {"mode":"init"}
        elif action == "duplicate":
            name = e["target"]
            if name in self.nodes:
                raise ValueError(f"{name}: node exists")
            n = deepcopy(self.nodes[path])
            n["id"] = name
            self._clone_bindings(n, path, name, e["policy"])
            self.nodes[name] = n
        elif action == "delete":
            del self.nodes[path]
            for k in list(self.layout):
                if not self.uses(k):
                    del self.layout[k]
                    self.policy.pop(k, None)
        elif action == "reorder":
            n = self.nodes.pop(path)
            items = list(self.nodes.items())
            items.insert(e["index"], (path, n))
            self.nodes = dict(items)
        elif action == "connect":
            self.nodes[path]["inputs"] = list(e["inputs"])
        elif action == "resize_parameter":
            uses = self.uses(path)
            if not uses:
                raise ValueError(f"{path}: missing parameter")
            if sorted(e.get("confirmed_uses",[])) != sorted(uses):
                raise ValueError(f"{path}: confirm linked consumers {uses} before resize")
            self.layout[path] = e["shape"]
            self.policy[path] = {"mode":"transform","transform":{"op":"resize",
                                 "shape":e["shape"], "allow_discard":e.get("allow_discard",False)}}
        elif action == "group":
            self.nodes[path]["group"] = e["group"]
        elif action == "disable":
            self.nodes[path]["disabled"] = e.get("value", True)
        elif action == "replace":
            n = self.nodes[path]
            n.update(op=e["op"], version=e.get("version", 1), attrs=e.get("attrs", {}))
            for key in ("inputs", "shape", "axes", "bindings"):
                if key in e:
                    n[key] = list(e[key])
        else:
            raise ValueError(f"unknown edit {action}")

    def _clone_bindings(self, n, old, new, policy):
        if policy not in ("linked","copy","independent"):
            raise ValueError("unknown duplication policy")
        if policy != "linked":
            for i, source in enumerate(n["bindings"]):
                target = source.replace(old, new, 1) if source.startswith(old) else f"{new}.{i}"
                if target in self.layout:
                    raise ValueError(f"{target}: binding collision")
                self.layout[target] = list(self.layout[source])
                self.policy[target] = ({"mode":"copy", "source":source}
                                       if policy == "copy" else {"mode":"init"})
                n["bindings"][i] = target

    def capabilities(self):
        reasons, training = [], []
        for path,n in self.nodes.items():
            key = (n["op"], n["version"])
            if key[0] in PALETTE and key[1] == 1:
                continue
            if key not in self.registry:
                reasons.append(f"{path}: missing operator {key}")
            elif not self.registry[key].differentiable:
                training.append(f"{path}: forward only")
        return {"forward":not reasons, "training":not (reasons or training),
                "reasons":reasons + training}

    def order(self):
        if "logits" not in self.nodes:
            raise ValueError("logits: missing graph output")
        for path,n in self.nodes.items():
            for ref in n["inputs"]:
                if ref not in self.nodes:
                    raise ValueError(f"{ref} -> {path}: missing port")
        try:
            return tuple(TopologicalSorter({k:n["inputs"] for k,n in self.nodes.items()}).static_order())
        except CycleError as exc:
            raise ValueError("cycle: "+" -> ".join(exc.args[1])) from exc

    def run(self, weights, ids, limit, *, simulate=False):
        """Simulate with allocation-free meta tensors before a bounded FP32 forward."""
        import torch
        if not self.capabilities()["forward"]:
            raise ValueError(self.capabilities()["reasons"])
        if not simulate:
            self.run(weights, ids, limit, simulate=True)
        if list(ids.shape) != [1,self.length]:
            raise ValueError("tokens: input shape mismatch")
        values = {}
        cost = 0
        if simulate:
            ids = ids.to("meta")
        for path in self.order():
            n = self.nodes[path]
            args = [values[x] for x in n["inputs"]]
            bindings = []
            for key in n["bindings"]:
                if key not in self.layout or key not in weights or list(weights[key].shape) != self.layout[key]:
                    raise ValueError(f"{path}: missing or incompatible parameter {key}")
                bindings.append(weights[key].to("meta") if simulate else weights[key])
            try:
                key = (n["op"], n["version"])
                if n.get("disabled"):
                    y = args[0]
                elif key in self.registry:
                    op = self.registry[key]
                    if simulate:
                        y = torch.empty(op.shape([list(x.shape) for x in args], n["attrs"]), device="meta")
                    else:
                        y = op.forward(args, bindings, n["attrs"])
                else:
                    y = _primitive(n, args, bindings, ids, self.config)
                if list(y.shape) != n["shape"] or y.dtype != torch.float32:
                    raise ValueError(f"expected FP32 {n['shape']}, got {y.dtype} {list(y.shape)}")
                cost += y.numel() * 4
                guard(cost * 3, limit)
                if not simulate:
                    mask = torch.isfinite(y)
                    if n["op"] in ("masked_scores", "causal_mask"):
                        mask |= torch.isneginf(y) & torch.ones_like(mask).triu(1)
                    if not mask.all():
                        raise ValueError("nonfinite output")
                values[path] = y
            except (RuntimeError, ValueError, IndexError, KeyError, TypeError, AssertionError) as exc:
                raise ValueError(f"{n['inputs']} -> {path}: {exc}") from exc
        return values["logits"]


def _primitive(n, args, weights, ids, config):
    import torch
    import torch.nn.functional as F
    op, attrs = n["op"], n["attrs"]
    if op == "embedding":
        return weights[0][ids]
    if op == "positions":
        return weights[0][:ids.shape[1]].expand(ids.shape[0],-1,-1)
    x = args[0]
    if op == "add":
        if len(args) < 2 or any(a.shape != x.shape for a in args):
            raise ValueError("residual shape mismatch")
        return sum(args[1:], x)
    if op == "identity":
        return x
    if op == "zero":
        return torch.zeros_like(x)
    if op == "linear":
        return x @ weights[0]
    if op == "output":
        return x @ weights[0].T
    if op == "projection":
        return (x @ weights[0]).reshape(*x.shape[:2], attrs["heads"], -1).transpose(1,2)
    if op == "merge_heads":
        return x.transpose(1,2).reshape(x.shape[0], x.shape[2], -1)
    if op == "rms_norm":
        return x * torch.rsqrt(x.square().mean(-1,keepdim=True)+config["rms_epsilon"]) * weights[0]
    if op == "layer_norm":
        return F.layer_norm(x, [x.shape[-1]], *weights)
    if op in ("relu","gelu","silu"):
        return getattr(F, op)(x)
    if op == "softmax":
        return x.softmax(-1)
    if op == "reshape":
        return x.reshape(attrs["shape"])
    if op == "transpose":
        return x.transpose(*attrs["axes"])
    if op == "split":
        return x.narrow(attrs["axis"],attrs["start"],attrs["length"])
    if op == "matmul":
        return x @ args[1]
    if op in ("attention","grouped_attention"):
        return F.scaled_dot_product_attention(*args, is_causal=True, enable_gqa=op=="grouped_attention")
    if op in ("masked_scores","aggregate"):
        y = args[1]
        if x.shape[1] % y.shape[1]:
            raise ValueError("incompatible KV head count")
        if x.shape[1] != y.shape[1]:
            y = y.repeat_interleave(x.shape[1]//y.shape[1],dim=1)
        if op == "aggregate":
            return x @ y
        x = (x @ y.transpose(-1,-2)) * attrs["scale"]
    if op in ("causal_mask","masked_scores"):
        return x.masked_fill(torch.ones_like(x,dtype=torch.bool).triu(1), -torch.inf)
    raise ValueError(f"unimplemented operator {op}")


def validate_design(params, ctx):
    from .migration import build
    return build(params, ctx, export=False)


OPERATIONS = {"validate_design":validate_design}
EXAMPLES = {"validate_design":{"model":"", "edits":[{"action":"replace", "path":"blocks.1.o",
                                                       "op":"zero", "bindings":[]}]}}
