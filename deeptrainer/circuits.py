from __future__ import annotations

import itertools
import json
import math
import random
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from deeptrainer.common import atomic_json, digest, file_sha, fixture, guard

CANONICALIZATION_VERSION = "1.0"
CIRCUIT_SCHEMA = "DEEPTRAINER.circuit/1.0"
RECOVERY_DENOM_THRESHOLD = 1e-6
DEFAULT_ATOL = 1e-5
DEFAULT_RTOL = 1e-5


def _check(ctx: Any) -> None:
    if ctx is not None and hasattr(ctx, "check"):
        ctx.check()


def _progress(ctx: Any, fraction: float, message: str) -> None:
    if ctx is not None and hasattr(ctx, "progress"):
        clamped = max(0.0, min(1.0, float(fraction)))
        ctx.progress(clamped, message)


def _memory_limit(ctx: Any) -> int:
    if ctx is not None and getattr(ctx, "memory", None) is not None:
        return int(ctx.memory)
    return 512 * 1024 * 1024


def _disk_limit(ctx: Any) -> int:
    if ctx is not None and getattr(ctx, "disk", None) is not None:
        return int(ctx.disk)
    return 512 * 1024 * 1024


def _work_dir(ctx: Any) -> Path:
    if ctx is None or getattr(ctx, "work", None) is None:
        raise ValueError("invalid_context: ctx.work pathlib.Path is required")
    work = Path(ctx.work)
    work.mkdir(parents=True, exist_ok=True)
    return work


def _resolve_work_path(ctx: Any, relative_path: str) -> tuple[Path, str]:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("invalid_bounds: relative path under ctx.work must be a non-empty string")
    rel = Path(relative_path)
    if rel.is_absolute():
        raise ValueError(f"invalid_bounds: absolute path {relative_path!r} is not allowed; use a path relative to ctx.work")
    work_root = _work_dir(ctx).resolve()
    target = (work_root / rel).resolve()
    if not target.is_relative_to(work_root) or target == work_root:
        raise ValueError(f"invalid_bounds: path {relative_path!r} escapes ctx.work")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target, target.relative_to(work_root).as_posix()


def _write_work_json(ctx: Any, relative_path: str, payload: Any) -> dict[str, Any]:
    target, clean_rel = _resolve_work_path(ctx, relative_path)
    clean_payload = _to_jsonable(payload)
    encoded = json.dumps(clean_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    guard(len(encoded), _disk_limit(ctx))
    atomic_json(target, clean_payload)
    return {
        "handle": clean_rel,
        "sha256": file_sha(target),
        "bytes": int(target.stat().st_size),
    }


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"numerical_failure: non-finite float {value!r} cannot be serialized as valid evidence")
        return value
    if isinstance(value, np.generic):
        return _to_jsonable(value.item())
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, set):
        return [_to_jsonable(v) for v in sorted(value, key=str)]
    return str(value)


def _as_array(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("numerical_failure: non-finite value encountered in circuit evaluation")
    return arr


def _array_to_python(arr: np.ndarray) -> Any:
    if arr.ndim == 0:
        return float(arr.item())
    return arr.tolist()


def _scalars_close(
    observed: float,
    reference: float,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> tuple[bool, float]:
    if math.isnan(observed) or math.isnan(reference):
        return (math.isnan(observed) and math.isnan(reference)), float("nan")
    if not (math.isfinite(observed) and math.isfinite(reference)):
        return (observed == reference), float("inf") if observed != reference else 0.0
    diff = abs(observed - reference)
    return diff <= atol + rtol * abs(reference), diff


def _compute_recovery(
    score: float,
    baseline_score: float,
    clean_score: float,
    denom_threshold: float = RECOVERY_DENOM_THRESHOLD,
) -> dict[str, Any]:
    raw_change = float(score - baseline_score)
    denom = float(clean_score - baseline_score)
    if abs(denom) <= denom_threshold:
        return {
            "raw_change": raw_change,
            "normalized_recovery": None,
            "recovery_status": "undefined",
            "denominator": denom,
            "denom_threshold": float(denom_threshold),
        }
    return {
        "raw_change": raw_change,
        "normalized_recovery": float(raw_change / denom),
        "recovery_status": "defined",
        "denominator": denom,
        "denom_threshold": float(denom_threshold),
    }


def _gradients_allowed(params: dict[str, Any], ctx: Any) -> tuple[bool, str | None]:
    if params.get("gradients_enabled") is False:
        return False, "gradients_enabled is False"
    worker_caps = params.get("worker_capabilities")
    if isinstance(worker_caps, dict):
        if worker_caps.get("gradients") is False or worker_caps.get("autograd") is False or worker_caps.get("no_gradient") is True:
            return False, "no-gradient worker disables gradient ranking"
    ctx_caps = getattr(ctx, "capabilities", None)
    if isinstance(ctx_caps, dict):
        if ctx_caps.get("gradients") is False or ctx_caps.get("autograd") is False or ctx_caps.get("no_gradient") is True:
            return False, "no-gradient worker disables gradient ranking"
    if getattr(ctx, "no_gradient", False) is True:
        return False, "no-gradient worker disables gradient ranking"
    return True, None


def _build_fixture_spec(fixture_name: str, params: dict[str, Any]) -> dict[str, Any]:
    name = str(fixture_name).upper()
    if name == "ROUTE":
        data = fixture("ROUTE")
        head_a = [float(v) for v in data["head_A"]]
        head_b = [float(v) for v in data["head_B"]]
        proj = data["output_projection"]
        distractor_attn = [float(v) for v in data["distractor_attention"]]
        candidates = list(data["ordered_candidates"])
        condition = str(params.get("condition", "A")).upper()
        if condition not in {"A", "B"}:
            raise ValueError(f"Invalid ROUTE condition {condition!r}; expected 'A' or 'B'")

        clean_vals = head_a if condition == "A" else head_b
        other_vals = head_b if condition == "A" else head_a

        nodes: list[dict[str, Any]] = [
            {
                "id": "head_0",
                "kind": "head",
                "op": "input",
                "position": 0,
                "order": 1,
                "available": True,
                "value": clean_vals[0],
                "attrs": {"head_index": 0, "distractor_attention": distractor_attn[0]},
            },
            {
                "id": "head_1",
                "kind": "head",
                "op": "input",
                "position": 0,
                "order": 1,
                "available": True,
                "value": clean_vals[1],
                "attrs": {"head_index": 1, "distractor_attention": distractor_attn[1]},
            },
            {
                "id": "logits",
                "kind": "output",
                "op": "linear",
                "position": 0,
                "order": 2,
                "available": True,
                "attrs": {"ordered_candidates": candidates},
            },
        ]
        edges: list[dict[str, Any]] = [
            {
                "id": "head_0->logits",
                "source": "head_0",
                "target": "logits",
                "weight": [float(v) for v in proj[0]],
                "kind": "projection",
                "masked": False,
            },
            {
                "id": "head_1->logits",
                "source": "head_1",
                "target": "logits",
                "weight": [float(v) for v in proj[1]],
                "kind": "projection",
                "masked": False,
            },
        ]

        if params.get("include_disconnected_control"):
            nodes.append(
                {
                    "id": "disconnected_control",
                    "kind": "control",
                    "op": "input",
                    "position": 0,
                    "order": 1,
                    "available": True,
                    "value": 1.0,
                    "attrs": {"role": "disconnected_control"},
                }
            )
        if params.get("include_masked_future"):
            nodes.append(
                {
                    "id": "future_source",
                    "kind": "token",
                    "op": "input",
                    "position": 1,
                    "order": 0,
                    "available": True,
                    "value": 5.0,
                    "attrs": {"role": "future_source"},
                }
            )
            edges.append(
                {
                    "id": "future_source->logits",
                    "source": "future_source",
                    "target": "logits",
                    "weight": [1.0, -1.0],
                    "kind": "attention",
                    "masked": True,
                }
            )
        for feat_id in params.get("unavailable_features") or []:
            fid = str(feat_id)
            nodes.append(
                {
                    "id": fid,
                    "kind": "feature",
                    "op": "input",
                    "position": 0,
                    "order": 1,
                    "available": False,
                    "value": 0.0,
                    "attrs": {"role": "unavailable_feature"},
                }
            )
            edges.append(
                {
                    "id": f"{fid}->logits",
                    "source": fid,
                    "target": "logits",
                    "weight": [1.0, -1.0],
                    "kind": "feature",
                    "masked": False,
                }
            )

        graph = {
            "name": "ROUTE",
            "nodes": nodes,
            "edges": edges,
            "target_node": "logits",
            "target_position": 0,
            "causal_mask": True,
        }
        return {
            "source_type": "fixture",
            "fixture_name": "ROUTE",
            "graph": graph,
            "inputs": {"head_0": clean_vals[0], "head_1": clean_vals[1]},
            "corrupt_inputs": {"head_0": other_vals[0], "head_1": other_vals[1]},
            "objective": {
                "kind": "logit_margin",
                "pos_index": 0,
                "neg_index": 1,
                "ordered_candidates": candidates,
            },
            "fixture_metadata": {
                "condition": condition,
                "expected_margin": dict(data["expected_margin"]),
                "distractor_attention": distractor_attn,
            },
        }

    if name == "FORK":
        data = fixture("FORK")
        parent_orig = float(data["parent_original"])
        parent_repl = float(data["parent_replacement"])
        m0, m1 = [float(v) for v in data["branch_multipliers"]]
        graph = {
            "name": "FORK",
            "nodes": [
                {
                    "id": "parent",
                    "kind": "residual",
                    "op": "input",
                    "position": 0,
                    "order": 0,
                    "available": True,
                    "value": parent_orig,
                },
                {
                    "id": "branch_0",
                    "kind": "head",
                    "op": "linear",
                    "position": 0,
                    "order": 1,
                    "available": True,
                },
                {
                    "id": "branch_1",
                    "kind": "ffn",
                    "op": "linear",
                    "position": 0,
                    "order": 1,
                    "available": True,
                },
                {
                    "id": "total",
                    "kind": "output",
                    "op": "sum",
                    "position": 0,
                    "order": 2,
                    "available": True,
                },
            ],
            "edges": [
                {"id": "parent->branch_0", "source": "parent", "target": "branch_0", "weight": m0, "kind": "direct", "masked": False},
                {"id": "parent->branch_1", "source": "parent", "target": "branch_1", "weight": m1, "kind": "direct", "masked": False},
                {"id": "branch_0->total", "source": "branch_0", "target": "total", "weight": 1.0, "kind": "residual", "masked": False},
                {"id": "branch_1->total", "source": "branch_1", "target": "total", "weight": 1.0, "kind": "residual", "masked": False},
            ],
            "target_node": "total",
            "target_position": 0,
            "causal_mask": True,
        }
        return {
            "source_type": "fixture",
            "fixture_name": "FORK",
            "graph": graph,
            "inputs": {"parent": parent_orig},
            "corrupt_inputs": {"parent": parent_repl},
            "objective": {"kind": "scalar"},
            "fixture_metadata": {
                "baseline": float(data["baseline"]),
                "first_edge_only": float(data["first_edge_only"]),
                "whole_node": float(data["whole_node"]),
            },
        }

    if name == "REDUNDANT":
        data = fixture("REDUNDANT")
        in0, in1 = [float(v) for v in data["inputs"]]
        op_name = str(data.get("function", "max"))
        graph = {
            "name": "REDUNDANT",
            "nodes": [
                {"id": "left", "kind": "head", "op": "input", "position": 0, "order": 0, "available": True, "value": in0},
                {"id": "right", "kind": "head", "op": "input", "position": 0, "order": 0, "available": True, "value": in1},
                {
                    "id": "output",
                    "kind": "output",
                    "op": op_name,
                    "position": 0,
                    "order": 1,
                    "available": True,
                    "attrs": {"empty_value": 0.0},
                },
            ],
            "edges": [
                {"id": "left->output", "source": "left", "target": "output", "weight": 1.0, "kind": "direct", "masked": False},
                {"id": "right->output", "source": "right", "target": "output", "weight": 1.0, "kind": "direct", "masked": False},
            ],
            "target_node": "output",
            "target_position": 0,
            "causal_mask": True,
        }
        return {
            "source_type": "fixture",
            "fixture_name": "REDUNDANT",
            "graph": graph,
            "inputs": {"left": in0, "right": in1},
            "corrupt_inputs": {"left": 0.0, "right": 0.0},
            "objective": {"kind": "scalar"},
            "fixture_metadata": {
                "baseline": float(data["baseline"]),
                "remove_left": float(data["remove_left"]),
                "remove_right": float(data["remove_right"]),
                "remove_both": float(data["remove_both"]),
            },
        }

    raise ValueError(f"Unknown circuit fixture {fixture_name!r}; expected one of 'ROUTE', 'FORK', 'REDUNDANT'")


def _append_extra_graph_items(graph: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    extra_nodes = params.get("extra_nodes")
    extra_edges = params.get("extra_edges")
    if not extra_nodes and not extra_edges:
        return graph
    merged = {
        **graph,
        "nodes": list(graph.get("nodes", [])) + list(extra_nodes or []),
        "edges": list(graph.get("edges", [])) + list(extra_edges or []),
    }
    return merged


def _resolve_spec(params: dict[str, Any]) -> dict[str, Any]:
    if "graph" in params and params["graph"] is not None:
        raw_graph = _append_extra_graph_items(dict(params["graph"]), params)
        inputs = dict(params.get("inputs") or {})
        for node in raw_graph.get("nodes", []):
            nid = str(node["id"])
            if nid not in inputs and node.get("op", "input") in {"input", "source"}:
                if "value" in node:
                    inputs[nid] = node["value"]
                elif isinstance(node.get("attrs"), dict) and "value" in node["attrs"]:
                    inputs[nid] = node["attrs"]["value"]
        objective = dict(params.get("objective") or {"kind": "scalar"})
        return {
            "source_type": "custom_graph",
            "fixture_name": None,
            "graph": raw_graph,
            "inputs": inputs,
            "corrupt_inputs": dict(params["corrupt_inputs"]) if params.get("corrupt_inputs") is not None else None,
            "objective": objective,
            "fixture_metadata": {},
        }

    if "fixture" in params and params["fixture"] is not None:
        spec = _build_fixture_spec(str(params["fixture"]), params)
        spec["graph"] = _append_extra_graph_items(spec["graph"], params)
        if params.get("inputs") is not None:
            spec["inputs"] = {**spec["inputs"], **dict(params["inputs"])}
        if params.get("corrupt_inputs") is not None:
            spec["corrupt_inputs"] = {**(spec["corrupt_inputs"] or {}), **dict(params["corrupt_inputs"])}
        if params.get("objective") is not None:
            spec["objective"] = dict(params["objective"])
        return spec

    raise ValueError("Missing circuit source: specify 'fixture' ('ROUTE', 'FORK', 'REDUNDANT') or 'graph'")


def _canonical_graph_digest(graph: dict[str, Any]) -> str:
    canonical = {
        "canonicalization_version": CANONICALIZATION_VERSION,
        "name": graph.get("name"),
        "target_node": graph.get("target_node"),
        "target_position": graph.get("target_position"),
        "causal_mask": bool(graph.get("causal_mask", True)),
        "nodes": sorted(_to_jsonable(graph.get("nodes", [])), key=lambda n: str(n.get("id", ""))),
        "edges": sorted(_to_jsonable(graph.get("edges", [])), key=lambda e: str(e.get("id", f"{e.get('source')}->{e.get('target')}"))),
    }
    return digest(canonical)


def _derive_candidate_graph(
    graph: dict[str, Any],
    *,
    target_node: str | None = None,
    target_position: int | None = None,
    causal_mask: bool | None = None,
    max_paths: int = 256,
) -> dict[str, Any]:
    raw_nodes = graph.get("nodes")
    raw_edges = graph.get("edges")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("Graph must include a non-empty 'nodes' list")
    if not isinstance(raw_edges, list):
        raise ValueError("Graph must include an 'edges' list")

    use_causal = bool(graph.get("causal_mask", True) if causal_mask is None else causal_mask)
    tgt_node = str(target_node if target_node is not None else graph.get("target_node", ""))
    if not tgt_node:
        raise ValueError("Graph must define 'target_node'")

    nodes_by_id: dict[str, dict[str, Any]] = {}
    for raw in raw_nodes:
        if not isinstance(raw, dict) or "id" not in raw:
            raise ValueError("Each graph node must be a dict with an 'id'")
        nid = str(raw["id"])
        if nid in nodes_by_id:
            raise ValueError(f"Duplicate node id {nid!r}")
        norm_node = {
            "id": nid,
            "kind": str(raw.get("kind", "op")),
            "op": str(raw.get("op", "linear")),
            "position": raw.get("position"),
            "order": raw.get("order"),
            "available": bool(raw.get("available", True)),
            "attrs": dict(raw.get("attrs") or {}),
        }
        if "value" in raw:
            norm_node["value"] = raw["value"]
        nodes_by_id[nid] = norm_node

    if tgt_node not in nodes_by_id:
        raise ValueError(f"Target node {tgt_node!r} not found in graph")
    if not nodes_by_id[tgt_node]["available"]:
        raise ValueError(f"Target node {tgt_node!r} is unavailable")

    if target_position is None:
        target_position = graph.get("target_position")
        if target_position is None:
            target_position = nodes_by_id[tgt_node].get("position")

    excluded_nodes: list[dict[str, Any]] = []
    excluded_node_ids: set[str] = set()
    for nid, node in nodes_by_id.items():
        if not node["available"]:
            reason = "unavailable_feature" if node["kind"] == "feature" else "unavailable"
            excluded_nodes.append({"id": nid, "kind": node["kind"], "reason": reason})
            excluded_node_ids.add(nid)
        elif use_causal and target_position is not None and node["position"] is not None:
            if int(node["position"]) > int(target_position):
                excluded_nodes.append({"id": nid, "kind": node["kind"], "reason": "masked_future"})
                excluded_node_ids.add(nid)

    seen_edge_ids: set[str] = set()
    normalized_edges: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_edges):
        if not isinstance(raw, dict):
            raise ValueError("Each graph edge must be a dict")
        src = str(raw.get("source", raw.get("src", "")))
        dst = str(raw.get("target", raw.get("dst", "")))
        if not src or not dst:
            raise ValueError(f"Edge at index {idx} must define 'source' and 'target'")
        eid = str(raw.get("id") or f"{src}->{dst}")
        if eid in seen_edge_ids:
            eid = f"{eid}#{idx}"
        seen_edge_ids.add(eid)
        norm_edge = {
            "id": eid,
            "source": src,
            "target": dst,
            "weight": raw.get("weight", 1.0),
            "kind": str(raw.get("kind", "direct")),
            "masked": bool(raw.get("masked", False)),
            "attrs": dict(raw.get("attrs") or {}),
        }
        if "index" in raw and raw["index"] is not None:
            norm_edge["index"] = raw["index"]
        if "op" in raw and raw["op"] is not None:
            norm_edge["op"] = raw["op"]
        if "transpose" in raw:
            norm_edge["transpose"] = bool(raw["transpose"])
        normalized_edges.append(norm_edge)

    excluded_edges: list[dict[str, Any]] = []
    active_edges: list[dict[str, Any]] = []

    for edge in normalized_edges:
        src = edge["source"]
        dst = edge["target"]
        if src == dst:
            raise ValueError(f"Candidate graph contains a self-loop cycle on node {src!r}")
        if src not in nodes_by_id or dst not in nodes_by_id:
            excluded_edges.append({"id": edge["id"], "source": src, "target": dst, "reason": "missing_endpoint"})
            continue
        if src in excluded_node_ids or dst in excluded_node_ids:
            if not nodes_by_id[src]["available"] or not nodes_by_id[dst]["available"]:
                reason = "incident_unavailable_node"
            else:
                reason = "masked_future"
            excluded_edges.append({"id": edge["id"], "source": src, "target": dst, "reason": reason})
            continue
        if edge["masked"]:
            excluded_edges.append({"id": edge["id"], "source": src, "target": dst, "reason": "masked_edge"})
            continue
        src_node = nodes_by_id[src]
        dst_node = nodes_by_id[dst]
        if use_causal and src_node["position"] is not None and dst_node["position"] is not None:
            if int(src_node["position"]) > int(dst_node["position"]):
                excluded_edges.append({"id": edge["id"], "source": src, "target": dst, "reason": "masked_future"})
                continue
        if src_node["order"] is not None and dst_node["order"] is not None:
            if float(src_node["order"]) > float(dst_node["order"]):
                excluded_edges.append({"id": edge["id"], "source": src, "target": dst, "reason": "execution_order_violation"})
                continue
        active_edges.append(edge)

    active_node_ids = [nid for nid in nodes_by_id if nid not in excluded_node_ids]
    in_degree: dict[str, int] = {nid: 0 for nid in active_node_ids}
    forward_adj: dict[str, list[dict[str, Any]]] = {nid: [] for nid in active_node_ids}
    reverse_adj: dict[str, list[dict[str, Any]]] = {nid: [] for nid in active_node_ids}
    for edge in active_edges:
        forward_adj[edge["source"]].append(edge)
        reverse_adj[edge["target"]].append(edge)
        in_degree[edge["target"]] += 1

    queue = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
    topo_all: list[str] = []
    while queue:
        u = queue.popleft()
        topo_all.append(u)
        for edge in sorted(forward_adj[u], key=lambda e: e["id"]):
            v = edge["target"]
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)

    if len(topo_all) != len(active_node_ids):
        cycle_nodes = sorted(set(active_node_ids) - set(topo_all))
        raise ValueError(f"Candidate graph contains a cycle involving nodes: {cycle_nodes}")

    reachable: set[str] = {tgt_node}
    rev_queue = deque([tgt_node])
    while rev_queue:
        cur = rev_queue.popleft()
        for edge in reverse_adj[cur]:
            src = edge["source"]
            if src not in reachable:
                reachable.add(src)
                rev_queue.append(src)

    for nid in active_node_ids:
        if nid not in reachable:
            excluded_nodes.append({"id": nid, "kind": nodes_by_id[nid]["kind"], "reason": "disconnected_from_target"})

    valid_edges: list[dict[str, Any]] = []
    for edge in active_edges:
        if edge["source"] in reachable and edge["target"] in reachable:
            valid_edges.append(edge)
        else:
            excluded_edges.append(
                {
                    "id": edge["id"],
                    "source": edge["source"],
                    "target": edge["target"],
                    "reason": "disconnected_from_target",
                }
            )

    topo_valid = [nid for nid in topo_all if nid in reachable]
    valid_nodes = [nodes_by_id[nid] for nid in topo_valid]
    valid_edges_sorted = sorted(valid_edges, key=lambda e: (topo_valid.index(e["source"]), topo_valid.index(e["target"]), e["id"]))

    valid_in_deg: dict[str, int] = {nid: 0 for nid in topo_valid}
    valid_fwd: dict[str, list[dict[str, Any]]] = {nid: [] for nid in topo_valid}
    for edge in valid_edges_sorted:
        valid_fwd[edge["source"]].append(edge)
        valid_in_deg[edge["target"]] += 1

    roots = [nid for nid in topo_valid if valid_in_deg[nid] == 0]
    paths: list[dict[str, Any]] = []
    paths_truncated = False

    def _dfs_paths(cur: str, node_path: list[str], edge_path: list[str]) -> None:
        nonlocal paths_truncated
        if len(paths) >= max_paths:
            paths_truncated = True
            return
        if cur == tgt_node:
            paths.append({"nodes": list(node_path), "edges": list(edge_path)})
            return
        for edge in valid_fwd[cur]:
            if len(paths) >= max_paths:
                paths_truncated = True
                return
            _dfs_paths(edge["target"], node_path + [edge["target"]], edge_path + [edge["id"]])

    for root in roots:
        _dfs_paths(root, [root], [])

    valid_graph = {
        "name": graph.get("name"),
        "nodes": valid_nodes,
        "edges": valid_edges_sorted,
        "target_node": tgt_node,
        "target_position": target_position,
        "causal_mask": use_causal,
    }
    return {
        "graph": valid_graph,
        "graph_digest": _canonical_graph_digest(valid_graph),
        "raw_graph_digest": _canonical_graph_digest(graph),
        "target_node": tgt_node,
        "target_position": target_position,
        "causal_mask": use_causal,
        "topological_order": topo_valid,
        "valid_node_ids": topo_valid,
        "valid_edge_ids": [e["id"] for e in valid_edges_sorted],
        "nodes": valid_nodes,
        "edges": valid_edges_sorted,
        "excluded_nodes": sorted(excluded_nodes, key=lambda x: str(x["id"])),
        "excluded_edges": sorted(excluded_edges, key=lambda x: str(x["id"])),
        "paths": paths,
        "paths_truncated": paths_truncated,
    }


def _apply_edge_transform_np(signal: np.ndarray, edge: dict[str, Any]) -> np.ndarray:
    arr = np.asarray(signal, dtype=np.float64)
    if "index" in edge and edge["index"] is not None:
        idx = edge["index"]
        arr = arr[idx]
    weight = edge.get("weight", 1.0)
    w = np.asarray(weight, dtype=np.float64)
    if edge.get("transpose") and w.ndim >= 2:
        w = w.T
    if w.ndim == 0:
        return arr * w
    if w.ndim == 1:
        if edge.get("op") == "dot" and arr.ndim == 1:
            return np.asarray(float(np.dot(arr, w)), dtype=np.float64)
        return arr * w
    if w.ndim == 2:
        if arr.ndim == 0:
            return arr * w
        return arr @ w
    raise ValueError(f"Unsupported edge weight rank {w.ndim} on edge {edge['id']!r}")


def _eval_node_op_np(op: str, contributions: list[np.ndarray], attrs: dict[str, Any]) -> np.ndarray:
    op_lower = op.lower()
    if op_lower in {"linear", "sum", "add", "passthrough", "identity"}:
        if not contributions:
            out = np.asarray(attrs.get("empty_value", 0.0), dtype=np.float64)
        else:
            out = contributions[0].copy()
            for item in contributions[1:]:
                out = out + item
        if "bias" in attrs and attrs["bias"] is not None:
            out = out + np.asarray(attrs["bias"], dtype=np.float64)
        return out
    if op_lower in {"scale", "mul_const"}:
        base = _eval_node_op_np("sum", contributions, attrs)
        return base * float(attrs.get("scale", 1.0))
    if op_lower == "max":
        if not contributions:
            return np.asarray(attrs.get("empty_value", 0.0), dtype=np.float64)
        out = contributions[0].copy()
        for item in contributions[1:]:
            out = np.maximum(out, item)
        return out
    if op_lower == "min":
        if not contributions:
            return np.asarray(attrs.get("empty_value", 0.0), dtype=np.float64)
        out = contributions[0].copy()
        for item in contributions[1:]:
            out = np.minimum(out, item)
        return out
    if op_lower == "mean":
        if not contributions:
            return np.asarray(attrs.get("empty_value", 0.0), dtype=np.float64)
        return _eval_node_op_np("sum", contributions, attrs) / float(len(contributions))
    if op_lower in {"product", "mul"}:
        if not contributions:
            return np.asarray(attrs.get("empty_value", 1.0), dtype=np.float64)
        out = contributions[0].copy()
        for item in contributions[1:]:
            out = out * item
        return out
    if op_lower == "relu":
        return np.maximum(0.0, _eval_node_op_np("sum", contributions, attrs))
    if op_lower == "tanh":
        return np.tanh(_eval_node_op_np("sum", contributions, attrs))
    if op_lower == "sigmoid":
        x = np.clip(_eval_node_op_np("sum", contributions, attrs), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-x))
    if op_lower == "margin":
        vec = _eval_node_op_np("sum", contributions, attrs).reshape(-1)
        pos = int(attrs.get("pos_index", 0))
        neg = int(attrs.get("neg_index", 1))
        return np.asarray(float(vec[pos] - vec[neg]), dtype=np.float64)
    raise ValueError(f"Unsupported node operator {op!r}")


def _compute_objective_np(output_val: np.ndarray, objective: dict[str, Any]) -> float:
    kind = str(objective.get("kind", "scalar")).lower()
    arr = np.asarray(output_val, dtype=np.float64)
    if kind == "scalar":
        if arr.ndim == 0:
            val = float(arr.item())
        elif arr.size == 1:
            val = float(arr.reshape(-1)[0])
        elif "index" in objective:
            val = float(arr.reshape(-1)[int(objective["index"])])
        else:
            raise ValueError(f"Scalar objective requires scalar target output, got shape {arr.shape}")
    elif kind == "logit_margin":
        flat = arr.reshape(-1)
        pos = int(objective.get("pos_index", 0))
        neg = int(objective.get("neg_index", 1))
        if pos >= flat.size or neg >= flat.size:
            raise ValueError(f"invalid_bounds: logit_margin indices ({pos}, {neg}) out of range for size {flat.size}")
        val = float(flat[pos] - flat[neg])
    elif kind == "target_value":
        flat = arr.reshape(-1)
        pos = int(objective.get("pos_index", 0))
        if pos >= flat.size:
            raise ValueError(f"invalid_bounds: target_value index {pos} out of range for size {flat.size}")
        val = float(flat[pos])
    elif kind == "log_prob":
        flat = arr.reshape(-1)
        pos = int(objective.get("pos_index", 0))
        if pos >= flat.size:
            raise ValueError(f"invalid_bounds: log_prob index {pos} out of range for size {flat.size}")
        shifted = flat - np.max(flat)
        lse = float(np.log(np.sum(np.exp(shifted))))
        val = float(shifted[pos] - lse)
    elif kind == "l2_distance":
        ref = np.asarray(objective["reference"], dtype=np.float64)
        val = -float(np.linalg.norm(arr - ref))
    else:
        raise ValueError(f"Unsupported objective kind {kind!r}")
    if not math.isfinite(val):
        raise ValueError("numerical_failure: non-finite objective value")
    return val


def _forward_clean_np(derived: dict[str, Any], inputs: dict[str, Any]) -> dict[str, np.ndarray]:
    nodes_by_id = {n["id"]: n for n in derived["nodes"]}
    incoming: dict[str, list[dict[str, Any]]] = {nid: [] for nid in derived["topological_order"]}
    for edge in derived["edges"]:
        incoming[edge["target"]].append(edge)

    values: dict[str, np.ndarray] = {}
    for nid in derived["topological_order"]:
        node = nodes_by_id[nid]
        if node["op"].lower() in {"input", "source"} and not incoming[nid]:
            if nid in inputs:
                raw = inputs[nid]
            elif "value" in node:
                raw = node["value"]
            elif "value" in node.get("attrs", {}):
                raw = node["attrs"]["value"]
            else:
                raise ValueError(f"Missing input value for source node {nid!r}")
            values[nid] = _as_array(raw)
        else:
            contribs = [_apply_edge_transform_np(values[e["source"]], e) for e in incoming[nid]]
            values[nid] = _eval_node_op_np(node["op"], contribs, node.get("attrs", {}))
            if not np.all(np.isfinite(values[nid])):
                raise ValueError(f"numerical_failure: non-finite activation at node {nid!r}")
    return values


def _apply_signal_action_np(
    current_val: np.ndarray,
    baseline_val: np.ndarray,
    donor_val: np.ndarray | None,
    spec: dict[str, Any],
) -> np.ndarray:
    action = str(spec.get("action", "replace")).lower()
    if action == "replace":
        if "value" in spec and spec["value"] is not None:
            return _as_array(spec["value"])
        if donor_val is not None:
            return donor_val.copy()
        raise ValueError("Replace intervention requires 'value' or donor_inputs")
    if action == "zero":
        return np.zeros_like(baseline_val, dtype=np.float64)
    if action == "scale":
        factor = float(spec.get("factor", spec.get("strength", 1.0)))
        return current_val * factor
    if action == "add":
        delta = _as_array(spec.get("delta", spec.get("value", 0.0)))
        return current_val + delta
    if action == "remove_direction":
        direction = _as_array(spec["direction"])
        norm_sq = float(np.sum(direction * direction))
        if norm_sq <= 0.0:
            raise ValueError("remove_direction requires a non-zero direction vector")
        proj = float(np.sum(current_val * direction)) / norm_sq
        return current_val - proj * direction
    if action == "mean":
        if "pool" in spec and spec["pool"]:
            arrs = [_as_array(item) for item in spec["pool"]]
            return np.mean(np.stack(arrs, axis=0), axis=0)
        if donor_val is not None:
            return 0.5 * (baseline_val + donor_val)
        return np.zeros_like(baseline_val, dtype=np.float64)
    raise ValueError(f"Unsupported intervention action {action!r}")


def _run_intervened_np(
    derived: dict[str, Any],
    baseline_inputs: dict[str, Any],
    interventions: list[dict[str, Any]],
    *,
    donor_inputs: dict[str, Any] | None = None,
    recompute_policy: str = "downstream",
    baseline_values: dict[str, np.ndarray] | None = None,
    donor_values: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    if recompute_policy not in {"downstream", "fixed_others"}:
        raise ValueError(f"Unknown recompute_policy {recompute_policy!r}; expected 'downstream' or 'fixed_others'")

    base_vals = baseline_values if baseline_values is not None else _forward_clean_np(derived, baseline_inputs)
    don_vals = donor_values if donor_values is not None else (_forward_clean_np(derived, donor_inputs) if donor_inputs is not None else None)

    nodes_by_id = {n["id"]: n for n in derived["nodes"]}
    edges_by_id = {e["id"]: e for e in derived["edges"]}
    incoming: dict[str, list[dict[str, Any]]] = {nid: [] for nid in derived["topological_order"]}
    for edge in derived["edges"]:
        incoming[edge["target"]].append(edge)

    node_interventions: dict[str, list[dict[str, Any]]] = {}
    edge_interventions: dict[str, list[dict[str, Any]]] = {}
    for item in interventions:
        scope = str(item.get("scope", "edge")).lower()
        target = item.get("target")
        if scope == "node":
            nid = str(target)
            if nid not in nodes_by_id:
                raise ValueError(f"Unknown node intervention target {nid!r}")
            node_interventions.setdefault(nid, []).append(item)
        elif scope == "edge":
            if isinstance(target, dict):
                eid = f"{target['source']}->{target['target']}"
            else:
                eid = str(target)
            if eid not in edges_by_id:
                raise ValueError(f"Unknown edge intervention target {eid!r}")
            edge_interventions.setdefault(eid, []).append(item)
        else:
            raise ValueError(f"Unknown intervention scope {scope!r}; expected 'node' or 'edge'")

    current_values: dict[str, np.ndarray] = {}
    intervened_nodes: list[str] = []
    intervened_edges: list[str] = []
    recomputed_nodes: list[str] = []
    fixed_nodes: list[str] = []
    changed_nodes_set: set[str] = set()

    for nid in derived["topological_order"]:
        node = nodes_by_id[nid]
        if nid in node_interventions:
            val = base_vals[nid].copy()
            if incoming[nid]:
                contribs = []
                for edge in incoming[nid]:
                    src_id = edge["source"]
                    src_sig = current_values[src_id] if recompute_policy == "downstream" else base_vals[src_id]
                    contribs.append(_apply_edge_transform_np(src_sig, edge))
                val = _eval_node_op_np(node["op"], contribs, node.get("attrs", {}))
            for spec in node_interventions[nid]:
                dval = don_vals[nid] if don_vals is not None and nid in don_vals else None
                val = _apply_signal_action_np(val, base_vals[nid], dval, spec)
            current_values[nid] = val
            intervened_nodes.append(nid)
            changed_nodes_set.add(nid)
            continue

        if node["op"].lower() in {"input", "source"} and not incoming[nid]:
            current_values[nid] = base_vals[nid].copy()
            fixed_nodes.append(nid)
            continue

        contribs = []
        upstream_modified = False
        for edge in incoming[nid]:
            eid = edge["id"]
            src_id = edge["source"]
            if eid in edge_interventions:
                upstream_modified = True
                if eid not in intervened_edges:
                    intervened_edges.append(eid)
                sig = current_values[src_id].copy() if recompute_policy == "downstream" else base_vals[src_id].copy()
                apply_weight = True
                for spec in edge_interventions[eid]:
                    if spec.get("apply_edge_weight") is False:
                        apply_weight = False
                    dval = don_vals[src_id] if don_vals is not None and src_id in don_vals else None
                    sig = _apply_signal_action_np(sig, base_vals[src_id], dval, spec)
                contribs.append(_apply_edge_transform_np(sig, edge) if apply_weight else sig)
            else:
                if recompute_policy == "downstream" and src_id in changed_nodes_set:
                    upstream_modified = True
                    sig = current_values[src_id]
                else:
                    sig = base_vals[src_id]
                contribs.append(_apply_edge_transform_np(sig, edge))

        val = _eval_node_op_np(node["op"], contribs, node.get("attrs", {}))
        if not np.all(np.isfinite(val)):
            raise ValueError(f"numerical_failure: non-finite activation at node {nid!r}")
        current_values[nid] = val
        if upstream_modified:
            recomputed_nodes.append(nid)
            changed_nodes_set.add(nid)
        else:
            fixed_nodes.append(nid)

    if intervened_nodes and intervened_edges:
        kind = "mixed"
    elif intervened_nodes:
        kind = "whole_node"
    elif intervened_edges:
        kind = "edge"
    else:
        kind = "none"

    return {
        "intervention_kind": kind,
        "recompute_policy": recompute_policy,
        "intervened_nodes": intervened_nodes,
        "intervened_edges": intervened_edges,
        "recomputed_nodes": recomputed_nodes,
        "fixed_nodes": fixed_nodes,
        "values": current_values,
        "baseline_values": base_vals,
    }


def _ablation_interventions_for_subset(
    candidate_edges: list[str],
    kept_edges: set[str],
    ablation_mode: str,
) -> list[dict[str, Any]]:
    mode = str(ablation_mode).lower()
    if mode not in {"zero", "corrupt", "mean"}:
        raise ValueError(f"Unsupported ablation_mode {ablation_mode!r}; expected 'zero', 'corrupt', or 'mean'")
    action = "replace" if mode == "corrupt" else mode
    return [
        {"scope": "edge", "target": eid, "action": action}
        for eid in candidate_edges
        if eid not in kept_edges
    ]


def _evaluate_edge_subset(
    derived: dict[str, Any],
    inputs: dict[str, Any],
    objective: dict[str, Any],
    candidate_edges: list[str],
    kept_edges: set[str],
    *,
    ablation_mode: str = "zero",
    corrupt_inputs: dict[str, Any] | None = None,
    baseline_values: dict[str, np.ndarray] | None = None,
    corrupt_values: dict[str, np.ndarray] | None = None,
) -> tuple[float, dict[str, Any]]:
    interventions = _ablation_interventions_for_subset(candidate_edges, kept_edges, ablation_mode)
    if ablation_mode == "corrupt" and corrupt_inputs is None and corrupt_values is None:
        raise ValueError("ablation_mode='corrupt' requires 'corrupt_inputs'")
    run = _run_intervened_np(
        derived,
        inputs,
        interventions,
        donor_inputs=corrupt_inputs,
        baseline_values=baseline_values,
        donor_values=corrupt_values,
    )
    tgt = derived["target_node"]
    score = _compute_objective_np(run["values"][tgt], objective)
    return score, run


def _gradient_edge_attribution_torch(
    derived: dict[str, Any],
    inputs: dict[str, Any],
    objective: dict[str, Any],
    candidate_edges: list[str],
    *,
    ablation_mode: str = "zero",
    corrupt_inputs: dict[str, Any] | None = None,
) -> dict[str, float]:
    import torch

    base_vals_np = _forward_clean_np(derived, inputs)
    if ablation_mode == "corrupt":
        if corrupt_inputs is None:
            raise ValueError("ablation_mode='corrupt' requires 'corrupt_inputs'")
        ablate_vals_np = _forward_clean_np(derived, corrupt_inputs)
    elif ablation_mode == "mean" and corrupt_inputs is not None:
        c_vals = _forward_clean_np(derived, corrupt_inputs)
        ablate_vals_np = {k: 0.5 * (base_vals_np[k] + c_vals[k]) for k in base_vals_np}
    else:
        ablate_vals_np = {k: np.zeros_like(v, dtype=np.float64) for k, v in base_vals_np.items()}

    nodes_by_id = {n["id"]: n for n in derived["nodes"]}
    incoming: dict[str, list[dict[str, Any]]] = {nid: [] for nid in derived["topological_order"]}
    for edge in derived["edges"]:
        incoming[edge["target"]].append(edge)

    candidate_set = set(candidate_edges)
    gates: dict[str, Any] = {
        eid: torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        for eid in candidate_edges
    }

    def _edge_transform_torch(sig: Any, edge: dict[str, Any]) -> Any:
        if "index" in edge and edge["index"] is not None:
            sig = sig[edge["index"]]
        w = torch.tensor(edge.get("weight", 1.0), dtype=torch.float64)
        if edge.get("transpose") and w.ndim >= 2:
            w = w.transpose(-1, -2)
        if w.ndim == 0:
            return sig * w
        if w.ndim == 1:
            if edge.get("op") == "dot" and sig.ndim == 1:
                return torch.dot(sig, w)
            return sig * w
        if w.ndim == 2:
            if sig.ndim == 0:
                return sig * w
            return torch.matmul(sig, w)
        raise ValueError(f"Unsupported weight rank {w.ndim}")

    def _eval_op_torch(op: str, contribs: list[Any], attrs: dict[str, Any]) -> Any:
        op_l = op.lower()
        if op_l in {"linear", "sum", "add", "passthrough", "identity"}:
            if not contribs:
                out = torch.tensor(attrs.get("empty_value", 0.0), dtype=torch.float64)
            else:
                out = contribs[0]
                for item in contribs[1:]:
                    out = out + item
            if "bias" in attrs and attrs["bias"] is not None:
                out = out + torch.tensor(attrs["bias"], dtype=torch.float64)
            return out
        if op_l in {"scale", "mul_const"}:
            return _eval_op_torch("sum", contribs, attrs) * float(attrs.get("scale", 1.0))
        if op_l == "max":
            if not contribs:
                return torch.tensor(attrs.get("empty_value", 0.0), dtype=torch.float64)
            out = contribs[0]
            for item in contribs[1:]:
                out = torch.maximum(out, item)
            return out
        if op_l == "min":
            if not contribs:
                return torch.tensor(attrs.get("empty_value", 0.0), dtype=torch.float64)
            out = contribs[0]
            for item in contribs[1:]:
                out = torch.minimum(out, item)
            return out
        if op_l == "mean":
            if not contribs:
                return torch.tensor(attrs.get("empty_value", 0.0), dtype=torch.float64)
            return _eval_op_torch("sum", contribs, attrs) / float(len(contribs))
        if op_l in {"product", "mul"}:
            if not contribs:
                return torch.tensor(attrs.get("empty_value", 1.0), dtype=torch.float64)
            out = contribs[0]
            for item in contribs[1:]:
                out = out * item
            return out
        if op_l == "relu":
            return torch.relu(_eval_op_torch("sum", contribs, attrs))
        if op_l == "tanh":
            return torch.tanh(_eval_op_torch("sum", contribs, attrs))
        if op_l == "sigmoid":
            return torch.sigmoid(_eval_op_torch("sum", contribs, attrs))
        if op_l == "margin":
            vec = _eval_op_torch("sum", contribs, attrs).reshape(-1)
            return vec[int(attrs.get("pos_index", 0))] - vec[int(attrs.get("neg_index", 1))]
        raise ValueError(f"Unsupported node operator {op!r} for gradient attribution")

    t_vals: dict[str, Any] = {}
    for nid in derived["topological_order"]:
        node = nodes_by_id[nid]
        if node["op"].lower() in {"input", "source"} and not incoming[nid]:
            t_vals[nid] = torch.tensor(base_vals_np[nid], dtype=torch.float64)
        else:
            contribs = []
            for edge in incoming[nid]:
                eid = edge["id"]
                src_id = edge["source"]
                clean_c = _edge_transform_torch(t_vals[src_id], edge)
                if eid in candidate_set:
                    ablate_sig = torch.tensor(ablate_vals_np[src_id], dtype=torch.float64)
                    ablate_c = _edge_transform_torch(ablate_sig, edge)
                    contribs.append(ablate_c + gates[eid] * (clean_c - ablate_c))
                else:
                    contribs.append(clean_c)
            t_vals[nid] = _eval_op_torch(node["op"], contribs, node.get("attrs", {}))

    tgt_val = t_vals[derived["target_node"]]
    kind = str(objective.get("kind", "scalar")).lower()
    if kind == "scalar":
        obj_t = tgt_val.reshape(-1)[int(objective.get("index", 0))] if tgt_val.ndim > 0 else tgt_val
    elif kind == "logit_margin":
        flat = tgt_val.reshape(-1)
        obj_t = flat[int(objective.get("pos_index", 0))] - flat[int(objective.get("neg_index", 1))]
    elif kind == "target_value":
        obj_t = tgt_val.reshape(-1)[int(objective.get("pos_index", 0))]
    elif kind == "log_prob":
        flat = tgt_val.reshape(-1)
        obj_t = torch.log_softmax(flat, dim=0)[int(objective.get("pos_index", 0))]
    elif kind == "l2_distance":
        ref = torch.tensor(objective["reference"], dtype=torch.float64)
        obj_t = -torch.linalg.norm(tgt_val - ref)
    else:
        raise ValueError(f"Unsupported objective kind {kind!r} for gradient attribution")

    obj_t.backward()
    scores: dict[str, float] = {}
    for eid in candidate_edges:
        g = gates[eid].grad
        scores[eid] = 0.0 if g is None else float(g.item())
    return scores


def _meets_faithfulness(
    score: float,
    clean_score: float,
    baseline_score: float,
    faithfulness_threshold: float,
    tolerance: float,
) -> tuple[bool, float | None, float]:
    err = abs(score - clean_score)
    rec = _compute_recovery(score, baseline_score, clean_score)
    frac = rec["normalized_recovery"]
    if frac is not None:
        ok = (frac >= faithfulness_threshold - 1e-12) or (err <= tolerance)
    else:
        ok = err <= tolerance
    return ok, frac, err


def _extract_minimal_subsets(satisfying: list[list[str]]) -> list[list[str]]:
    sorted_subs = sorted((sorted(s) for s in satisfying), key=lambda s: (len(s), s))
    minimal: list[list[str]] = []
    minimal_sets: list[set[str]] = []
    for sub in sorted_subs:
        sset = set(sub)
        if any(prev.issubset(sset) for prev in minimal_sets):
            continue
        minimal.append(sub)
        minimal_sets.append(sset)
    return minimal


def _summarize_samples(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None, "ci95_low": None, "ci95_high": None}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=0))
    half = 1.96 * (std / math.sqrt(n)) if n > 1 else 0.0
    return {
        "count": n,
        "mean": mean,
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_low": float(mean - half) if n > 1 else None,
        "ci95_high": float(mean + half) if n > 1 else None,
    }


def _build_edge_evidence(
    derived: dict[str, Any],
    circuit_edges: list[str],
    per_edge_removal: list[dict[str, Any]],
    *,
    estimated_scores: dict[str, float] | None = None,
    supporting_trial_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    circuit_set = set(circuit_edges)
    removal_by_id = {row["edge_id"]: row for row in per_edge_removal}
    evidence_rows: list[dict[str, Any]] = []
    for edge in derived["edges"]:
        eid = edge["id"]
        if eid in removal_by_id:
            row = removal_by_id[eid]
            trials = list(row.get("supporting_trials") or supporting_trial_ids or [f"removal:{eid}"])
            evidence_rows.append(
                {
                    "edge_id": eid,
                    "source": edge["source"],
                    "target": edge["target"],
                    "in_circuit": eid in circuit_set,
                    "value": float(row["removal_effect"]),
                    "evidence_type": "measured",
                    "uncertainty": {
                        "std": row.get("std"),
                        "ci95_low": row.get("ci95_low"),
                        "ci95_high": row.get("ci95_high"),
                        "sample_count": int(row.get("sample_count", 1)),
                        "method": "exact_intervention",
                    },
                    "supporting_trials": trials,
                }
            )
        elif estimated_scores is not None and eid in estimated_scores:
            evidence_rows.append(
                {
                    "edge_id": eid,
                    "source": edge["source"],
                    "target": edge["target"],
                    "in_circuit": eid in circuit_set,
                    "value": float(estimated_scores[eid]),
                    "evidence_type": "estimated",
                    "uncertainty": {
                        "std": None,
                        "ci95_low": None,
                        "ci95_high": None,
                        "sample_count": 1,
                        "method": "first_order_gradient",
                    },
                    "supporting_trials": list(supporting_trial_ids or ["gradient_attribution"]),
                }
            )
        else:
            evidence_rows.append(
                {
                    "edge_id": eid,
                    "source": edge["source"],
                    "target": edge["target"],
                    "in_circuit": eid in circuit_set,
                    "value": None,
                    "evidence_type": "unavailable",
                    "uncertainty": {
                        "std": None,
                        "ci95_low": None,
                        "ci95_high": None,
                        "sample_count": 0,
                        "method": "none",
                    },
                    "supporting_trials": [],
                }
            )
    return evidence_rows


def circuit_capabilities(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    grad_ok, grad_reason = _gradients_allowed(params, ctx)
    return _to_jsonable(
        {
            "schema": CIRCUIT_SCHEMA,
            "methods": {
                "exhaustive": {"enabled": True, "evidence_type": "exact_intervention", "reason": None},
                "greedy": {"enabled": True, "evidence_type": "exact_intervention", "reason": None},
                "gradient": {
                    "enabled": grad_ok,
                    "evidence_type": "estimated_gradient",
                    "code": None if grad_ok else "unsupported_operation",
                    "reason": grad_reason,
                },
            },
            "fixtures": ["ROUTE", "FORK", "REDUNDANT"],
            "objectives": ["scalar", "logit_margin", "target_value", "log_prob", "l2_distance"],
            "ablation_modes": ["zero", "corrupt", "mean"],
        }
    )


def build_candidate_graph(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    _progress(ctx, 0.1, "Resolving circuit specification")
    if "model" in params and params["model"] is not None and "fixture" not in params and "graph" not in params:
        return _build_model_candidate_graph(params, ctx)
    spec = _resolve_spec(params)
    derived = _derive_candidate_graph(
        spec["graph"],
        target_node=params.get("target_node"),
        target_position=params.get("target_position"),
        causal_mask=params.get("causal_mask"),
        max_paths=int(params.get("max_paths", 256)),
    )
    grad_ok, grad_reason = _gradients_allowed(params, ctx)
    _progress(ctx, 1.0, "Candidate graph derived")
    return _to_jsonable(
        {
            "source_type": spec["source_type"],
            "fixture_name": spec["fixture_name"],
            "model_digest": derived["raw_graph_digest"],
            "graph_digest": derived["graph_digest"],
            "target_node": derived["target_node"],
            "target_position": derived["target_position"],
            "causal_mask": derived["causal_mask"],
            "topological_order": derived["topological_order"],
            "valid_node_ids": derived["valid_node_ids"],
            "valid_edge_ids": derived["valid_edge_ids"],
            "nodes": derived["nodes"],
            "edges": derived["edges"],
            "excluded_nodes": derived["excluded_nodes"],
            "excluded_edges": derived["excluded_edges"],
            "paths": derived["paths"],
            "paths_truncated": derived["paths_truncated"],
            "capabilities": {
                "exhaustive": True,
                "greedy": True,
                "gradient": grad_ok,
                "gradient_disabled_reason": grad_reason,
            },
        }
    )


def path_intervention(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    _progress(ctx, 0.1, "Deriving graph for path intervention")
    spec = _resolve_spec(params)
    derived = _derive_candidate_graph(
        spec["graph"],
        target_node=params.get("target_node"),
        target_position=params.get("target_position"),
        causal_mask=params.get("causal_mask"),
    )
    inputs = spec["inputs"]
    donor_inputs = params.get("donor_inputs", spec.get("corrupt_inputs"))
    objective = spec["objective"]
    recompute_policy = str(params.get("recompute_policy", "downstream"))
    interventions = list(params.get("interventions") or [])

    base_vals = _forward_clean_np(derived, inputs)
    tgt = derived["target_node"]
    baseline_score = _compute_objective_np(base_vals[tgt], objective)

    donor_vals = _forward_clean_np(derived, donor_inputs) if donor_inputs is not None else None
    donor_score = _compute_objective_np(donor_vals[tgt], objective) if donor_vals is not None else None

    run = _run_intervened_np(
        derived,
        inputs,
        interventions,
        donor_inputs=donor_inputs,
        recompute_policy=recompute_policy,
        baseline_values=base_vals,
        donor_values=donor_vals,
    )
    intervened_score = _compute_objective_np(run["values"][tgt], objective)
    delta = float(intervened_score - baseline_score)
    recovery = (
        _compute_recovery(intervened_score, baseline_score, donor_score)
        if donor_score is not None
        else None
    )

    result: dict[str, Any] = {
        "source_type": spec["source_type"],
        "fixture_name": spec["fixture_name"],
        "graph_digest": derived["graph_digest"],
        "target_node": tgt,
        "intervention_kind": run["intervention_kind"],
        "recompute_policy": run["recompute_policy"],
        "interventions": interventions,
        "intervened_nodes": run["intervened_nodes"],
        "intervened_edges": run["intervened_edges"],
        "fixed_nodes": run["fixed_nodes"],
        "recomputed_nodes": run["recomputed_nodes"],
        "baseline_score": baseline_score,
        "donor_score": donor_score,
        "score": intervened_score,
        "delta": delta,
        "recovery": recovery,
        "baseline_node_values": {k: _array_to_python(v) for k, v in base_vals.items()},
        "node_values": {k: _array_to_python(v) for k, v in run["values"].items()},
        "evidence_type": "exact_intervention",
    }

    if params.get("compare_whole_node"):
        node_target = str(params["compare_whole_node"])
        node_spec: dict[str, Any] = {"scope": "node", "target": node_target, "action": "replace"}
        if "replacement_value" in params and params["replacement_value"] is not None:
            node_spec["value"] = params["replacement_value"]
        node_run = _run_intervened_np(
            derived,
            inputs,
            [node_spec],
            donor_inputs=donor_inputs,
            recompute_policy=recompute_policy,
            baseline_values=base_vals,
            donor_values=donor_vals,
        )
        whole_score = _compute_objective_np(node_run["values"][tgt], objective)
        result["whole_node_comparison"] = {
            "target_node": node_target,
            "score": whole_score,
            "delta_from_baseline": float(whole_score - baseline_score),
            "difference_from_edge": float(whole_score - intervened_score),
            "intervened_nodes": node_run["intervened_nodes"],
            "fixed_nodes": node_run["fixed_nodes"],
            "recomputed_nodes": node_run["recomputed_nodes"],
            "node_values": {k: _array_to_python(v) for k, v in node_run["values"].items()},
        }

    _progress(ctx, 1.0, "Path intervention completed")
    return _to_jsonable(result)


def search_circuits(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    method = str(params.get("method", "exhaustive")).lower()
    if method not in {"exhaustive", "greedy", "gradient"}:
        raise ValueError(f"Unknown search method {method!r}; expected 'exhaustive', 'greedy', or 'gradient'")

    budget = params.get("budget", 64)
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("budget must be an integer >= 1")

    if method == "gradient":
        grad_ok, grad_reason = _gradients_allowed(params, ctx)
        if not grad_ok:
            raise ValueError(f"unsupported_operation: {grad_reason or 'gradient ranking is disabled on this worker'}")

    seed = int(params.get("seed", 0))
    rng = random.Random(seed)
    ablation_mode = str(params.get("ablation_mode", "zero")).lower()
    faithfulness_threshold = float(params.get("faithfulness_threshold", 0.95))
    tolerance = float(params.get("tolerance", 1e-5))

    spec = _resolve_spec(params)
    derived = _derive_candidate_graph(
        spec["graph"],
        target_node=params.get("target_node"),
        target_position=params.get("target_position"),
        causal_mask=params.get("causal_mask"),
    )
    inputs = spec["inputs"]
    corrupt_inputs = spec.get("corrupt_inputs")
    objective = spec["objective"]

    all_edges = list(derived["valid_edge_ids"])
    candidate_edges = list(params.get("candidate_edges") or all_edges)
    invalid_cands = [e for e in candidate_edges if e not in set(all_edges)]
    if invalid_cands:
        raise ValueError(f"Unknown candidate edges not in valid graph: {invalid_cands}")

    base_vals = _forward_clean_np(derived, inputs)
    corrupt_vals = _forward_clean_np(derived, corrupt_inputs) if corrupt_inputs is not None else None
    tgt = derived["target_node"]
    clean_score = _compute_objective_np(base_vals[tgt], objective)
    baseline_score, _ = _evaluate_edge_subset(
        derived,
        inputs,
        objective,
        candidate_edges,
        set(),
        ablation_mode=ablation_mode,
        corrupt_inputs=corrupt_inputs,
        baseline_values=base_vals,
        corrupt_values=corrupt_vals,
    )

    history: list[dict[str, Any]] = []
    satisfying: list[list[str]] = []
    evaluations_used = 0
    total_candidates = 0
    complete = False
    stop_reason = "complete"
    estimated_scores: dict[str, float] | None = None

    if method == "exhaustive":
        max_subset_size = int(params.get("max_subset_size", len(candidate_edges)))
        max_subset_size = max(0, min(max_subset_size, len(candidate_edges)))
        total_candidates = sum(math.comb(len(candidate_edges), k) for k in range(max_subset_size + 1))
        guard(min(total_candidates, budget) * 256, _memory_limit(ctx))

        exhausted = False
        for k in range(max_subset_size + 1):
            for combo in itertools.combinations(candidate_edges, k):
                _check(ctx)
                if evaluations_used >= budget:
                    exhausted = True
                    break
                subset_list = list(combo)
                score, _ = _evaluate_edge_subset(
                    derived,
                    inputs,
                    objective,
                    candidate_edges,
                    set(subset_list),
                    ablation_mode=ablation_mode,
                    corrupt_inputs=corrupt_inputs,
                    baseline_values=base_vals,
                    corrupt_values=corrupt_vals,
                )
                evaluations_used += 1
                ok, frac, err = _meets_faithfulness(score, clean_score, baseline_score, faithfulness_threshold, tolerance)
                if ok:
                    satisfying.append(subset_list)
                history.append(
                    {
                        "eval_index": evaluations_used,
                        "subset": subset_list,
                        "size": len(subset_list),
                        "score": score,
                        "retained_fraction": frac,
                        "faithfulness_error": err,
                        "meets_threshold": ok,
                        "evidence_type": "exact_intervention",
                    }
                )
                _progress(ctx, min(0.95, evaluations_used / max(1, min(total_candidates, budget))), f"Evaluated {evaluations_used} subsets")
            if exhausted:
                break

        complete = evaluations_used >= total_candidates
        stop_reason = "complete" if complete else "budget_exhausted"

    elif method == "greedy":
        current = list(candidate_edges)
        total_candidates = 1 + (len(candidate_edges) * (len(candidate_edges) + 1)) // 2
        if evaluations_used < budget:
            _check(ctx)
            score, _ = _evaluate_edge_subset(
                derived,
                inputs,
                objective,
                candidate_edges,
                set(current),
                ablation_mode=ablation_mode,
                corrupt_inputs=corrupt_inputs,
                baseline_values=base_vals,
                corrupt_values=corrupt_vals,
            )
            evaluations_used += 1
            ok, frac, err = _meets_faithfulness(score, clean_score, baseline_score, faithfulness_threshold, tolerance)
            if ok:
                satisfying.append(list(current))
            history.append(
                {
                    "eval_index": evaluations_used,
                    "subset": list(current),
                    "size": len(current),
                    "score": score,
                    "retained_fraction": frac,
                    "faithfulness_error": err,
                    "meets_threshold": ok,
                    "evidence_type": "exact_intervention",
                }
            )

        pruned_to_limit = False
        while current:
            _check(ctx)
            if evaluations_used >= budget:
                pruned_to_limit = True
                break
            order = list(current)
            if params.get("shuffle_tie_break", True) and seed != 0:
                rng.shuffle(order)
            best_trial: tuple[float, int, list[str], float, float | None, bool] | None = None
            for idx, edge_to_drop in enumerate(order):
                _check(ctx)
                if evaluations_used >= budget:
                    pruned_to_limit = True
                    break
                trial_subset = [e for e in current if e != edge_to_drop]
                score, _ = _evaluate_edge_subset(
                    derived,
                    inputs,
                    objective,
                    candidate_edges,
                    set(trial_subset),
                    ablation_mode=ablation_mode,
                    corrupt_inputs=corrupt_inputs,
                    baseline_values=base_vals,
                    corrupt_values=corrupt_vals,
                )
                evaluations_used += 1
                ok, frac, err = _meets_faithfulness(score, clean_score, baseline_score, faithfulness_threshold, tolerance)
                if ok:
                    satisfying.append(trial_subset)
                history.append(
                    {
                        "eval_index": evaluations_used,
                        "subset": trial_subset,
                        "size": len(trial_subset),
                        "score": score,
                        "retained_fraction": frac,
                        "faithfulness_error": err,
                        "meets_threshold": ok,
                        "dropped_edge": edge_to_drop,
                        "evidence_type": "exact_intervention",
                    }
                )
                if ok:
                    cand_key = (err, idx)
                    if best_trial is None or cand_key < (best_trial[0], best_trial[1]):
                        best_trial = (err, idx, trial_subset, score, frac, ok)
            if pruned_to_limit:
                break
            if best_trial is None:
                break
            current = best_trial[2]

        complete = not pruned_to_limit
        stop_reason = "no_prunable_edge" if complete else "budget_exhausted"

    elif method == "gradient":
        _check(ctx)
        estimated_scores = _gradient_edge_attribution_torch(
            derived,
            inputs,
            objective,
            candidate_edges,
            ablation_mode=ablation_mode,
            corrupt_inputs=corrupt_inputs,
        )
        ranked = sorted(
            candidate_edges,
            key=lambda eid: (-abs(estimated_scores[eid]), rng.random(), eid),
        )
        total_candidates = len(ranked) + 1
        verify_prefixes = bool(params.get("verify_prefixes", True))
        for k in range(1, len(ranked) + 1):
            _check(ctx)
            if evaluations_used >= budget:
                break
            subset_list = ranked[:k]
            if verify_prefixes:
                score, _ = _evaluate_edge_subset(
                    derived,
                    inputs,
                    objective,
                    candidate_edges,
                    set(subset_list),
                    ablation_mode=ablation_mode,
                    corrupt_inputs=corrupt_inputs,
                    baseline_values=base_vals,
                    corrupt_values=corrupt_vals,
                )
                ok, frac, err = _meets_faithfulness(score, clean_score, baseline_score, faithfulness_threshold, tolerance)
                ev_type = "estimated_gradient_verified"
            else:
                score = baseline_score + sum(estimated_scores[e] for e in subset_list)
                ok, frac, err = _meets_faithfulness(score, clean_score, baseline_score, faithfulness_threshold, tolerance)
                ev_type = "estimated_gradient"
            evaluations_used += 1
            if ok:
                satisfying.append(subset_list)
            history.append(
                {
                    "eval_index": evaluations_used,
                    "subset": subset_list,
                    "size": len(subset_list),
                    "score": score,
                    "retained_fraction": frac,
                    "faithfulness_error": err,
                    "meets_threshold": ok,
                    "estimated_attribution_sum": float(sum(estimated_scores[e] for e in subset_list)),
                    "evidence_type": ev_type,
                }
            )
        complete = evaluations_used >= len(ranked)
        stop_reason = "complete" if complete else "budget_exhausted"

    minimal_circuits = _extract_minimal_subsets(satisfying)
    if minimal_circuits:
        best_subset = minimal_circuits[0]
        best_entry = next(
            (h for h in history if sorted(h["subset"]) == sorted(best_subset)),
            history[0],
        )
    elif history:
        best_entry = min(history, key=lambda h: (h["faithfulness_error"], h["size"], h["eval_index"]))
        best_subset = list(best_entry["subset"])
    else:
        best_entry = None
        best_subset = []

    coverage = float(min(1.0, evaluations_used / max(1, total_candidates)))
    edge_evidence = _build_edge_evidence(
        derived,
        best_subset,
        [],
        estimated_scores=estimated_scores,
        supporting_trial_ids=[f"search:{method}:seed={seed}"],
    )

    _progress(ctx, 1.0, f"Circuit search finished ({stop_reason})")
    return _to_jsonable(
        {
            "source_type": spec["source_type"],
            "fixture_name": spec["fixture_name"],
            "model_digest": derived["raw_graph_digest"],
            "graph_digest": derived["graph_digest"],
            "method": method,
            "evidence_type": "estimated_gradient" if method == "gradient" else "exact_intervention",
            "seed": seed,
            "budget": budget,
            "ablation_mode": ablation_mode,
            "objective": objective,
            "clean_score": clean_score,
            "baseline_score": baseline_score,
            "evaluations_used": evaluations_used,
            "total_candidates": total_candidates,
            "coverage": coverage,
            "complete": complete,
            "stop_reason": stop_reason,
            "best_circuit": {
                "edges": best_subset,
                "size": len(best_subset),
                "score": best_entry["score"] if best_entry else None,
                "retained_fraction": best_entry["retained_fraction"] if best_entry else None,
                "faithfulness_error": best_entry["faithfulness_error"] if best_entry else None,
                "meets_threshold": best_entry["meets_threshold"] if best_entry else False,
            },
            "minimal_circuits": minimal_circuits,
            "gradient_attributions": estimated_scores,
            "edge_evidence": edge_evidence,
            "history": history,
        }
    )


def _validate_on_example(
    derived: dict[str, Any],
    inputs: dict[str, Any],
    corrupt_inputs: dict[str, Any] | None,
    objective: dict[str, Any],
    candidate_edges: list[str],
    circuit_edges: list[str],
    ablation_mode: str,
) -> dict[str, Any]:
    base_vals = _forward_clean_np(derived, inputs)
    corrupt_vals = _forward_clean_np(derived, corrupt_inputs) if corrupt_inputs is not None else None
    tgt = derived["target_node"]
    clean_score = _compute_objective_np(base_vals[tgt], objective)

    baseline_score, _ = _evaluate_edge_subset(
        derived,
        inputs,
        objective,
        candidate_edges,
        set(),
        ablation_mode=ablation_mode,
        corrupt_inputs=corrupt_inputs,
        baseline_values=base_vals,
        corrupt_values=corrupt_vals,
    )
    circuit_set = set(circuit_edges)
    retained_score, retained_run = _evaluate_edge_subset(
        derived,
        inputs,
        objective,
        candidate_edges,
        circuit_set,
        ablation_mode=ablation_mode,
        corrupt_inputs=corrupt_inputs,
        baseline_values=base_vals,
        corrupt_values=corrupt_vals,
    )
    complement_set = set(candidate_edges) - circuit_set
    removal_score, removal_run = _evaluate_edge_subset(
        derived,
        inputs,
        objective,
        candidate_edges,
        complement_set,
        ablation_mode=ablation_mode,
        corrupt_inputs=corrupt_inputs,
        baseline_values=base_vals,
        corrupt_values=corrupt_vals,
    )

    retained_rec = _compute_recovery(retained_score, baseline_score, clean_score)
    removal_effect = float(clean_score - removal_score)
    removal_rec = _compute_recovery(clean_score - removal_effect, clean_score, baseline_score)

    return {
        "clean_score": clean_score,
        "baseline_score": baseline_score,
        "retained_score": retained_score,
        "retained_fraction": retained_rec["normalized_recovery"],
        "retained_recovery": retained_rec,
        "removal_score": removal_score,
        "removal_effect": removal_effect,
        "removal_fraction": (
            float(removal_effect / (clean_score - baseline_score))
            if abs(clean_score - baseline_score) > RECOVERY_DENOM_THRESHOLD
            else None
        ),
        "removal_recovery": removal_rec,
        "retained_run": retained_run,
        "removal_run": removal_run,
        "baseline_values": base_vals,
        "corrupt_values": corrupt_vals,
    }


def validate_circuit(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    _progress(ctx, 0.1, "Validating candidate circuit")
    spec = _resolve_spec(params)
    derived = _derive_candidate_graph(
        spec["graph"],
        target_node=params.get("target_node"),
        target_position=params.get("target_position"),
        causal_mask=params.get("causal_mask"),
    )
    inputs = spec["inputs"]
    corrupt_inputs = spec.get("corrupt_inputs")
    objective = spec["objective"]
    ablation_mode = str(params.get("ablation_mode", "zero")).lower()
    seed = int(params.get("seed", 0))
    rng = random.Random(seed)
    num_random_controls = int(params.get("num_random_controls", 8))
    if num_random_controls < 0:
        raise ValueError("num_random_controls must be >= 0")

    all_edges = list(derived["valid_edge_ids"])
    candidate_edges = list(params.get("candidate_edges") or all_edges)
    circuit_edges = list(params.get("circuit_edges") or [])
    unknown = [e for e in circuit_edges if e not in set(candidate_edges)]
    if unknown:
        raise ValueError(f"Circuit contains edges not in candidate_edges: {unknown}")

    primary = _validate_on_example(
        derived,
        inputs,
        corrupt_inputs,
        objective,
        candidate_edges,
        circuit_edges,
        ablation_mode,
    )
    base_vals = primary["baseline_values"]
    corrupt_vals = primary["corrupt_values"]
    clean_score = primary["clean_score"]
    baseline_score = primary["baseline_score"]

    per_edge_removal: list[dict[str, Any]] = []
    exported_interventions: list[dict[str, Any]] = []

    circuit_set = set(circuit_edges)
    exported_interventions.append(
        {
            "id": "keep_circuit_only",
            "description": "Keep candidate circuit edges active and ablate all other candidate edges",
            "kept_edges": list(circuit_edges),
            "ablated_edges": [e for e in candidate_edges if e not in circuit_set],
            "ablation_mode": ablation_mode,
            "score": primary["retained_score"],
            "delta_from_clean": float(primary["retained_score"] - clean_score),
            "retained_fraction": primary["retained_fraction"],
            "evidence_type": "exact_intervention",
        }
    )
    exported_interventions.append(
        {
            "id": "remove_circuit",
            "description": "Ablate candidate circuit edges while keeping all other candidate edges active",
            "kept_edges": [e for e in candidate_edges if e not in circuit_set],
            "ablated_edges": list(circuit_edges),
            "ablation_mode": ablation_mode,
            "score": primary["removal_score"],
            "delta_from_clean": float(primary["removal_score"] - clean_score),
            "removal_effect": primary["removal_effect"],
            "evidence_type": "exact_intervention",
        }
    )

    for eid in candidate_edges:
        _check(ctx)
        kept = set(candidate_edges) - {eid}
        score_without, _ = _evaluate_edge_subset(
            derived,
            inputs,
            objective,
            candidate_edges,
            kept,
            ablation_mode=ablation_mode,
            corrupt_inputs=corrupt_inputs,
            baseline_values=base_vals,
            corrupt_values=corrupt_vals,
        )
        delta = float(score_without - clean_score)
        removal_eff = float(clean_score - score_without)
        per_edge_removal.append(
            {
                "edge_id": eid,
                "in_circuit": eid in circuit_set,
                "score_without": score_without,
                "delta_from_clean": delta,
                "removal_effect": removal_eff,
                "sample_count": 1,
                "evidence_type": "exact_intervention",
                "supporting_trials": [f"remove_edge:{eid}"],
            }
        )
        exported_interventions.append(
            {
                "id": f"remove_edge:{eid}",
                "description": f"Remove single edge {eid}",
                "kept_edges": sorted(kept),
                "ablated_edges": [eid],
                "ablation_mode": ablation_mode,
                "score": score_without,
                "delta_from_clean": delta,
                "removal_effect": removal_eff,
                "evidence_type": "exact_intervention",
            }
        )

    matched_size = len(circuit_edges)
    control_samples: list[dict[str, Any]] = []
    if num_random_controls > 0 and 0 < matched_size < len(candidate_edges):
        total_other = math.comb(len(candidate_edges), matched_size) - 1
        sampled_subsets: list[list[str]] = []
        if total_other <= num_random_controls:
            for combo in itertools.combinations(candidate_edges, matched_size):
                if set(combo) != circuit_set:
                    sampled_subsets.append(list(combo))
        else:
            seen_keys: set[tuple[str, ...]] = {tuple(sorted(circuit_edges))}
            attempts = 0
            max_attempts = num_random_controls * 20
            while len(sampled_subsets) < num_random_controls and attempts < max_attempts:
                attempts += 1
                pick = sorted(rng.sample(candidate_edges, matched_size))
                key = tuple(pick)
                if key not in seen_keys:
                    seen_keys.add(key)
                    sampled_subsets.append(pick)

        for idx, ctrl_edges in enumerate(sampled_subsets):
            _check(ctx)
            ctrl_set = set(ctrl_edges)
            r_score, _ = _evaluate_edge_subset(
                derived,
                inputs,
                objective,
                candidate_edges,
                ctrl_set,
                ablation_mode=ablation_mode,
                corrupt_inputs=corrupt_inputs,
                baseline_values=base_vals,
                corrupt_values=corrupt_vals,
            )
            rem_score, _ = _evaluate_edge_subset(
                derived,
                inputs,
                objective,
                candidate_edges,
                set(candidate_edges) - ctrl_set,
                ablation_mode=ablation_mode,
                corrupt_inputs=corrupt_inputs,
                baseline_values=base_vals,
                corrupt_values=corrupt_vals,
            )
            r_rec = _compute_recovery(r_score, baseline_score, clean_score)
            control_samples.append(
                {
                    "control_index": idx,
                    "edges": ctrl_edges,
                    "size": matched_size,
                    "retained_score": r_score,
                    "retained_fraction": r_rec["normalized_recovery"],
                    "removal_score": rem_score,
                    "removal_effect": float(clean_score - rem_score),
                }
            )

    ctrl_retained = [c["retained_score"] for c in control_samples]
    ctrl_removal = [c["removal_effect"] for c in control_samples]
    beats_count = sum(
        1
        for c in control_samples
        if abs(primary["retained_score"] - clean_score) < abs(c["retained_score"] - clean_score) - 1e-12
    )
    random_controls = {
        "seed": seed,
        "matched_size": matched_size,
        "count": len(control_samples),
        "independent_unit": "matched_edge_subset",
        "retained_summary": _summarize_samples(ctrl_retained),
        "removal_effect_summary": _summarize_samples(ctrl_removal),
        "circuit_beats_controls_fraction": (float(beats_count / len(control_samples)) if control_samples else None),
        "samples": control_samples,
    }

    held_out_raw = params.get("held_out_examples")
    if held_out_raw:
        held_rows: list[dict[str, Any]] = []
        for idx, ex in enumerate(held_out_raw):
            _check(ctx)
            ex_inputs = dict(ex.get("inputs") or {})
            ex_corrupt = dict(ex["corrupt_inputs"]) if ex.get("corrupt_inputs") is not None else corrupt_inputs
            ex_obj = dict(ex["objective"]) if ex.get("objective") is not None else objective
            ex_res = _validate_on_example(
                derived,
                ex_inputs,
                ex_corrupt,
                ex_obj,
                candidate_edges,
                circuit_edges,
                ablation_mode,
            )
            held_rows.append(
                {
                    "id": str(ex.get("id", f"held_out_{idx}")),
                    "clean_score": ex_res["clean_score"],
                    "baseline_score": ex_res["baseline_score"],
                    "retained_score": ex_res["retained_score"],
                    "retained_fraction": ex_res["retained_fraction"],
                    "removal_score": ex_res["removal_score"],
                    "removal_effect": ex_res["removal_effect"],
                }
            )
        held_out: dict[str, Any] = {
            "status": "evaluated",
            "sample_count": len(held_rows),
            "independent_unit": "held_out_example",
            "retained_summary": _summarize_samples([r["retained_score"] for r in held_rows]),
            "removal_effect_summary": _summarize_samples([r["removal_effect"] for r in held_rows]),
            "examples": held_rows,
        }
    else:
        held_out = {
            "status": "unavailable",
            "sample_count": 0,
            "reason": "no_held_out_data",
            "examples": [],
        }

    edge_evidence = _build_edge_evidence(derived, circuit_edges, per_edge_removal)

    exports: dict[str, Any] = {}
    if params.get("export_interventions_path"):
        exports["interventions"] = _write_work_json(
            ctx,
            str(params["export_interventions_path"]),
            {
                "schema": "DEEPTRAINER.circuit_interventions/1.0",
                "model_digest": derived["raw_graph_digest"],
                "graph_digest": derived["graph_digest"],
                "circuit_edges": circuit_edges,
                "ablation_mode": ablation_mode,
                "clean_score": clean_score,
                "baseline_score": baseline_score,
                "interventions": exported_interventions,
            },
        )

    _progress(ctx, 1.0, "Circuit validation completed")
    return _to_jsonable(
        {
            "source_type": spec["source_type"],
            "fixture_name": spec["fixture_name"],
            "model_digest": derived["raw_graph_digest"],
            "graph_digest": derived["graph_digest"],
            "circuit_edges": circuit_edges,
            "size": matched_size,
            "total_candidate_edges": len(candidate_edges),
            "size_fraction": float(matched_size / max(1, len(candidate_edges))),
            "ablation_mode": ablation_mode,
            "objective": objective,
            "clean_score": clean_score,
            "baseline_score": baseline_score,
            "retained_score": primary["retained_score"],
            "retained_fraction": primary["retained_fraction"],
            "retained_recovery": primary["retained_recovery"],
            "removal_score": primary["removal_score"],
            "removal_effect": primary["removal_effect"],
            "removal_fraction": primary["removal_fraction"],
            "per_edge_removal": per_edge_removal,
            "random_controls": random_controls,
            "held_out": held_out,
            "edge_evidence": edge_evidence,
            "interventions": exported_interventions,
            "exports": exports,
        }
    )


def analyze_redundancy(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    _progress(ctx, 0.1, "Analyzing redundancy and grouped ablations")
    spec = _resolve_spec(params)
    derived = _derive_candidate_graph(
        spec["graph"],
        target_node=params.get("target_node"),
        target_position=params.get("target_position"),
        causal_mask=params.get("causal_mask"),
    )
    inputs = spec["inputs"]
    corrupt_inputs = spec.get("corrupt_inputs")
    objective = spec["objective"]
    ablation_mode = str(params.get("ablation_mode", "zero")).lower()
    tolerance = float(params.get("tolerance", 1e-5))
    faithfulness_threshold = float(params.get("faithfulness_threshold", 0.95))
    budget = int(params.get("budget", 128))
    if budget < 1:
        raise ValueError("budget must be >= 1")

    candidate_edges = list(params.get("candidate_edges") or derived["valid_edge_ids"])
    base_vals = _forward_clean_np(derived, inputs)
    corrupt_vals = _forward_clean_np(derived, corrupt_inputs) if corrupt_inputs is not None else None
    tgt = derived["target_node"]
    clean_score = _compute_objective_np(base_vals[tgt], objective)

    single_deletions: dict[str, dict[str, Any]] = {}
    for eid in candidate_edges:
        _check(ctx)
        score, _ = _evaluate_edge_subset(
            derived,
            inputs,
            objective,
            candidate_edges,
            set(candidate_edges) - {eid},
            ablation_mode=ablation_mode,
            corrupt_inputs=corrupt_inputs,
            baseline_values=base_vals,
            corrupt_values=corrupt_vals,
        )
        delta = float(score - clean_score)
        single_deletions[eid] = {
            "ablated_edges": [eid],
            "score": score,
            "delta": delta,
            "preserves_behavior": abs(delta) <= tolerance,
        }

    custom_groups = params.get("groups")
    grouped_results: list[dict[str, Any]] = []
    if isinstance(custom_groups, dict) and custom_groups:
        groups_to_run = {str(k): list(v) for k, v in custom_groups.items()}
    else:
        groups_to_run = {}
        for eid in candidate_edges:
            groups_to_run[f"single:{eid}"] = [eid]
        max_pairs = int(params.get("max_pairs", 32))
        for idx, (e1, e2) in enumerate(itertools.combinations(candidate_edges, 2)):
            if idx >= max_pairs:
                break
            groups_to_run[f"pair:{e1}+{e2}"] = [e1, e2]
        if len(candidate_edges) > 2:
            groups_to_run["all_candidates"] = list(candidate_edges)

    for gname, targets in groups_to_run.items():
        _check(ctx)
        unknown = [e for e in targets if e not in set(candidate_edges)]
        if unknown:
            raise ValueError(f"Group {gname!r} references unknown edges: {unknown}")
        score, _ = _evaluate_edge_subset(
            derived,
            inputs,
            objective,
            candidate_edges,
            set(candidate_edges) - set(targets),
            ablation_mode=ablation_mode,
            corrupt_inputs=corrupt_inputs,
            baseline_values=base_vals,
            corrupt_values=corrupt_vals,
        )
        delta = float(score - clean_score)
        grouped_results.append(
            {
                "group": gname,
                "ablated_edges": list(targets),
                "size": len(targets),
                "score": score,
                "delta": delta,
                "preserves_behavior": abs(delta) <= tolerance,
            }
        )

    compensating_pairs: list[dict[str, Any]] = []
    max_pairs = int(params.get("max_pairs", 32))
    for idx, (e1, e2) in enumerate(itertools.combinations(candidate_edges, 2)):
        if idx >= max_pairs:
            break
        _check(ctx)
        joint_score, _ = _evaluate_edge_subset(
            derived,
            inputs,
            objective,
            candidate_edges,
            set(candidate_edges) - {e1, e2},
            ablation_mode=ablation_mode,
            corrupt_inputs=corrupt_inputs,
            baseline_values=base_vals,
            corrupt_values=corrupt_vals,
        )
        d1 = single_deletions[e1]["delta"]
        d2 = single_deletions[e2]["delta"]
        d_joint = float(joint_score - clean_score)
        interaction = float(d_joint - (d1 + d2))
        if single_deletions[e1]["preserves_behavior"] and single_deletions[e2]["preserves_behavior"] and abs(d_joint) > tolerance:
            compensating_pairs.append(
                {
                    "edges": [e1, e2],
                    "single_scores": {e1: single_deletions[e1]["score"], e2: single_deletions[e2]["score"]},
                    "joint_score": joint_score,
                    "joint_delta": d_joint,
                    "interaction_effect": interaction,
                    "redundancy_type": "compensating_or_backup",
                }
            )

    exh_params = {
        "graph": spec["graph"],
        "inputs": inputs,
        "corrupt_inputs": corrupt_inputs,
        "objective": objective,
        "candidate_edges": candidate_edges,
        "method": "exhaustive",
        "budget": budget,
        "ablation_mode": ablation_mode,
        "faithfulness_threshold": faithfulness_threshold,
        "tolerance": tolerance,
    }
    exh = search_circuits(exh_params, ctx)
    alternatives = exh["minimal_circuits"]

    order_outcomes: list[dict[str, Any]] = []
    distinct_order_circuits: set[tuple[str, ...]] = set()
    orderings: list[tuple[str, list[str]]] = [
        ("forward", list(candidate_edges)),
        ("reverse", list(reversed(candidate_edges))),
    ]
    if len(candidate_edges) > 2:
        rng = random.Random(int(params.get("seed", 0)) + 17)
        shuf = list(candidate_edges)
        rng.shuffle(shuf)
        orderings.append(("shuffled", shuf))

    for label, edge_order in orderings:
        _check(ctx)
        kept = list(edge_order)
        for edge_to_drop in list(edge_order):
            trial = [e for e in kept if e != edge_to_drop]
            score, _ = _evaluate_edge_subset(
                derived,
                inputs,
                objective,
                candidate_edges,
                set(trial),
                ablation_mode=ablation_mode,
                corrupt_inputs=corrupt_inputs,
                baseline_values=base_vals,
                corrupt_values=corrupt_vals,
            )
            if abs(score - clean_score) <= tolerance:
                kept = trial
        canonical = tuple(sorted(kept))
        distinct_order_circuits.add(canonical)
        order_outcomes.append({"order_label": label, "drop_sequence": edge_order, "resulting_circuit": list(canonical)})

    order_dependence = {
        "order_dependent": len(distinct_order_circuits) > 1,
        "distinct_circuit_count": len(distinct_order_circuits),
        "outcomes": order_outcomes,
    }

    examples = params.get("examples")
    if examples and len(examples) > 1:
        ex_circuits: list[dict[str, Any]] = []
        circuit_signatures: set[tuple[tuple[str, ...], ...]] = set()
        for idx, ex in enumerate(examples):
            _check(ctx)
            ex_exh = search_circuits(
                {
                    "graph": spec["graph"],
                    "inputs": dict(ex.get("inputs") or {}),
                    "corrupt_inputs": dict(ex["corrupt_inputs"]) if ex.get("corrupt_inputs") is not None else corrupt_inputs,
                    "objective": dict(ex["objective"]) if ex.get("objective") is not None else objective,
                    "candidate_edges": candidate_edges,
                    "method": "exhaustive",
                    "budget": budget,
                    "ablation_mode": ablation_mode,
                    "faithfulness_threshold": faithfulness_threshold,
                    "tolerance": tolerance,
                },
                ctx,
            )
            mins = [tuple(sorted(m)) for m in ex_exh["minimal_circuits"]]
            circuit_signatures.add(tuple(mins))
            ex_circuits.append(
                {
                    "id": str(ex.get("id", f"example_{idx}")),
                    "clean_score": ex_exh["clean_score"],
                    "minimal_circuits": ex_exh["minimal_circuits"],
                }
            )
        dataset_sensitivity: dict[str, Any] = {
            "status": "evaluated",
            "sample_count": len(ex_circuits),
            "sensitive": len(circuit_signatures) > 1,
            "distinct_minimal_sets": len(circuit_signatures),
            "examples": ex_circuits,
        }
    else:
        dataset_sensitivity = {
            "status": "single_example",
            "sample_count": 1,
            "sensitive": None,
            "examples": [],
        }

    _progress(ctx, 1.0, "Redundancy analysis completed")
    return _to_jsonable(
        {
            "source_type": spec["source_type"],
            "fixture_name": spec["fixture_name"],
            "graph_digest": derived["graph_digest"],
            "clean_score": clean_score,
            "ablation_mode": ablation_mode,
            "single_deletions": single_deletions,
            "grouped_ablations": grouped_results,
            "compensating_pairs": compensating_pairs,
            "has_redundancy": bool(compensating_pairs) or len(alternatives) > 1,
            "alternative_circuits": alternatives,
            "exhaustive_complete": exh["complete"],
            "order_dependence": order_dependence,
            "dataset_sensitivity": dataset_sensitivity,
        }
    )


def export_circuit(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    _progress(ctx, 0.1, "Preparing circuit export bundle")
    spec = _resolve_spec(params)
    derived = _derive_candidate_graph(
        spec["graph"],
        target_node=params.get("target_node"),
        target_position=params.get("target_position"),
        causal_mask=params.get("causal_mask"),
    )
    circuit_edges = list(params.get("circuit_edges") or [])
    candidate_edges = list(params.get("candidate_edges") or derived["valid_edge_ids"])
    ablation_mode = str(params.get("ablation_mode", "zero")).lower()
    seed = int(params.get("seed", 0))
    num_random_controls = int(params.get("num_random_controls", 8))
    faithfulness_threshold = float(params.get("faithfulness_threshold", 0.95))
    tolerance = float(params.get("tolerance", DEFAULT_ATOL))

    val_report = validate_circuit(
        {
            "graph": spec["graph"],
            "inputs": spec["inputs"],
            "corrupt_inputs": spec.get("corrupt_inputs"),
            "objective": spec["objective"],
            "circuit_edges": circuit_edges,
            "candidate_edges": candidate_edges,
            "ablation_mode": ablation_mode,
            "seed": seed,
            "num_random_controls": num_random_controls,
            "held_out_examples": params.get("held_out_examples"),
            "target_node": params.get("target_node"),
            "target_position": params.get("target_position"),
            "causal_mask": params.get("causal_mask"),
        },
        ctx,
    )

    model_digest = str(params.get("model_digest") or derived["raw_graph_digest"])
    replay_settings = {
        "inputs": spec["inputs"],
        "corrupt_inputs": spec.get("corrupt_inputs"),
        "objective": spec["objective"],
        "candidate_edges": candidate_edges,
        "ablation_mode": ablation_mode,
        "seed": seed,
        "num_random_controls": num_random_controls,
        "faithfulness_threshold": faithfulness_threshold,
        "tolerance": tolerance,
        "held_out_examples": params.get("held_out_examples"),
        "target_node": derived["target_node"],
        "target_position": derived["target_position"],
        "causal_mask": derived["causal_mask"],
    }
    recorded_scores = {
        "clean_score": val_report["clean_score"],
        "baseline_score": val_report["baseline_score"],
        "retained_score": val_report["retained_score"],
        "retained_fraction": val_report["retained_fraction"],
        "removal_score": val_report["removal_score"],
        "removal_effect": val_report["removal_effect"],
        "per_edge_removal": {row["edge_id"]: row["score_without"] for row in val_report["per_edge_removal"]},
    }

    payload_core = {
        "schema": CIRCUIT_SCHEMA,
        "canonicalization_version": CANONICALIZATION_VERSION,
        "model_identity": {
            "source_type": spec["source_type"],
            "fixture_name": spec["fixture_name"],
            "model_path": params.get("model"),
            "model_digest": model_digest,
            "graph_digest": derived["graph_digest"],
        },
        "graph": spec["graph"],
        "circuit_edges": circuit_edges,
        "replay_settings": replay_settings,
        "edge_evidence": val_report["edge_evidence"],
        "recorded_scores": recorded_scores,
        "random_controls": val_report["random_controls"],
        "held_out": val_report["held_out"],
        "interventions": val_report["interventions"],
    }
    bundle_digest = digest(_to_jsonable(payload_core))
    circuit_id = digest({"model_digest": model_digest, "graph_digest": derived["graph_digest"], "circuit_edges": sorted(circuit_edges)})
    bundle = {
        **payload_core,
        "circuit_id": circuit_id,
        "bundle_digest": bundle_digest,
    }

    filename = str(params.get("filename") or f"circuit_{circuit_id[:12]}.json")
    written = _write_work_json(ctx, filename, bundle)
    _progress(ctx, 1.0, "Circuit exported")
    return _to_jsonable(
        {
            "circuit_id": circuit_id,
            "model_digest": model_digest,
            "graph_digest": derived["graph_digest"],
            "bundle_digest": bundle_digest,
            "handle": written["handle"],
            "sha256": written["sha256"],
            "bytes": written["bytes"],
            "circuit_edges": circuit_edges,
            "recorded_scores": recorded_scores,
            "edge_evidence": val_report["edge_evidence"],
        }
    )


def replay_circuit(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    _progress(ctx, 0.1, "Loading saved circuit bundle")
    handle = params.get("handle")
    if not handle:
        raise ValueError("replay_circuit requires 'handle' relative to ctx.work")
    if Path(handle).is_absolute():
        target, clean_rel = Path(handle), str(handle)
    else:
        target, clean_rel = _resolve_work_path(ctx, str(handle))
    if not target.is_file():
        raise ValueError(f"Saved circuit handle {clean_rel!r} does not exist under ctx.work")

    if target.stat().st_size > ctx.memory:
        raise ValueError("Circuit exceeds project memory budget")
    actual_sha = file_sha(target)
    expected_sha = params.get("expected_sha256")
    if expected_sha is not None and str(expected_sha) != actual_sha:
        raise ValueError(f"integrity_error: file sha256 mismatch for {clean_rel!r} (expected {expected_sha}, observed {actual_sha})")

    bundle = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or bundle.get("schema") != CIRCUIT_SCHEMA:
        raise ValueError(f"incompatible_bundle: expected schema {CIRCUIT_SCHEMA!r}")

    saved_bundle_digest = bundle.get("bundle_digest")
    payload_core = {k: v for k, v in bundle.items() if k not in {"circuit_id", "bundle_digest"}}
    recomputed_bundle_digest = digest(_to_jsonable(payload_core))
    if saved_bundle_digest != recomputed_bundle_digest:
        raise ValueError(
            f"integrity_error: bundle_digest mismatch (expected {saved_bundle_digest}, recomputed {recomputed_bundle_digest})"
        )

    model_identity = bundle["model_identity"]
    expected_model_digest = str(model_identity["model_digest"])
    source_type = str(model_identity.get("source_type", "custom_graph"))

    if params.get("current_model_digest") is not None:
        observed_model_digest = str(params["current_model_digest"])
    elif params.get("current_graph") is not None:
        observed_model_digest = _canonical_graph_digest(dict(params["current_graph"]))
    elif params.get("model") is not None or source_type == "safetensors_model":
        from deeptrainer.models import inspect_model

        model_path = params.get("model", model_identity.get("model_path", ""))
        info = inspect_model(model_path)
        observed_model_digest = str(info["revision"])
    elif source_type == "fixture" and model_identity.get("fixture_name"):
        fresh_spec = _build_fixture_spec(str(model_identity["fixture_name"]), {})
        observed_model_digest = _canonical_graph_digest(fresh_spec["graph"])
    else:
        observed_model_digest = _canonical_graph_digest(bundle["graph"])

    if observed_model_digest != expected_model_digest:
        _progress(ctx, 1.0, "Replay rejected: model digest mismatch")
        return _to_jsonable(
            {
                "handle": clean_rel,
                "sha256": actual_sha,
                "circuit_id": bundle["circuit_id"],
                "status": "rejected_model_mismatch",
                "validated": False,
                "reusable_as_evidence": False,
                "model_match": False,
                "scores_match": False,
                "expected_model_digest": expected_model_digest,
                "observed_model_digest": observed_model_digest,
                "diagnostic": {
                    "code": "changed_source",
                    "path": clean_rel,
                    "expected": expected_model_digest,
                    "observed": observed_model_digest,
                    "message": "Model digest changed; saved circuit cannot be silently reused as validated evidence.",
                    "remedy": "Re-run circuit discovery and validation against the updated model revision.",
                    "retryable": False,
                },
                "recorded_scores": bundle["recorded_scores"],
                "replayed_scores": None,
            }
        )

    atol = float(params.get("atol", DEFAULT_ATOL))
    rtol = float(params.get("rtol", DEFAULT_RTOL))
    replay_settings = bundle["replay_settings"]

    if source_type == "safetensors_model":
        replayed = _replay_model_bundle(bundle, params, ctx)
        replayed_scores = replayed["scores"]
        replayed_edge_evidence = replayed["edge_evidence"]
    else:
        val_report = validate_circuit(
            {
                "graph": bundle["graph"],
                "inputs": replay_settings["inputs"],
                "corrupt_inputs": replay_settings.get("corrupt_inputs"),
                "objective": replay_settings["objective"],
                "circuit_edges": bundle["circuit_edges"],
                "candidate_edges": replay_settings["candidate_edges"],
                "ablation_mode": replay_settings["ablation_mode"],
                "seed": replay_settings["seed"],
                "num_random_controls": replay_settings["num_random_controls"],
                "held_out_examples": replay_settings.get("held_out_examples"),
                "target_node": replay_settings.get("target_node"),
                "target_position": replay_settings.get("target_position"),
                "causal_mask": replay_settings.get("causal_mask"),
            },
            ctx,
        )
        replayed_scores = {
            "clean_score": val_report["clean_score"],
            "baseline_score": val_report["baseline_score"],
            "retained_score": val_report["retained_score"],
            "retained_fraction": val_report["retained_fraction"],
            "removal_score": val_report["removal_score"],
            "removal_effect": val_report["removal_effect"],
            "per_edge_removal": {row["edge_id"]: row["score_without"] for row in val_report["per_edge_removal"]},
        }
        replayed_edge_evidence = val_report["edge_evidence"]

    recorded = bundle["recorded_scores"]
    score_diffs: dict[str, dict[str, Any]] = {}
    all_match = True
    max_abs_error = 0.0

    for key in ["clean_score", "baseline_score", "retained_score", "retained_fraction", "removal_score", "removal_effect"]:
        rec_val = recorded.get(key)
        rep_val = replayed_scores.get(key)
        if rec_val is None and rep_val is None:
            score_diffs[key] = {"match": True, "abs_error": 0.0, "recorded": None, "replayed": None}
            continue
        if rec_val is None or rep_val is None:
            all_match = False
            score_diffs[key] = {"match": False, "abs_error": None, "recorded": rec_val, "replayed": rep_val}
            continue
        ok, diff = _scalars_close(float(rep_val), float(rec_val), atol=atol, rtol=rtol)
        all_match = all_match and ok
        if math.isfinite(diff):
            max_abs_error = max(max_abs_error, diff)
        score_diffs[key] = {"match": ok, "abs_error": diff, "recorded": float(rec_val), "replayed": float(rep_val)}

    rec_per_edge = recorded.get("per_edge_removal") or {}
    rep_per_edge = replayed_scores.get("per_edge_removal") or {}
    if set(rec_per_edge.keys()) != set(rep_per_edge.keys()):
        all_match = False
    for eid in sorted(set(rec_per_edge.keys()) & set(rep_per_edge.keys())):
        ok, diff = _scalars_close(float(rep_per_edge[eid]), float(rec_per_edge[eid]), atol=atol, rtol=rtol)
        all_match = all_match and ok
        if math.isfinite(diff):
            max_abs_error = max(max_abs_error, diff)
        score_diffs[f"edge:{eid}"] = {
            "match": ok,
            "abs_error": diff,
            "recorded": float(rec_per_edge[eid]),
            "replayed": float(rep_per_edge[eid]),
        }

    validated = bool(all_match)
    _progress(ctx, 1.0, "Circuit replay completed")
    return _to_jsonable(
        {
            "handle": clean_rel,
            "sha256": actual_sha,
            "circuit_id": bundle["circuit_id"],
            "status": "validated" if validated else "score_mismatch",
            "validated": validated,
            "reusable_as_evidence": validated,
            "model_match": True,
            "scores_match": all_match,
            "max_abs_error": max_abs_error,
            "expected_model_digest": expected_model_digest,
            "observed_model_digest": observed_model_digest,
            "recorded_scores": recorded,
            "replayed_scores": replayed_scores,
            "score_diffs": score_diffs,
            "edge_evidence": replayed_edge_evidence,
        }
    )


def _infer_model_dims(config: dict[str, Any], weights: dict[str, Any]) -> tuple[int, int]:
    layers = config.get("layers", config.get("n_layers", config.get("num_layers")))
    if layers is None:
        layer_ids = set()
        for key in weights:
            if key.startswith("blocks."):
                parts = key.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    layer_ids.add(int(parts[1]))
        layers = max(layer_ids) + 1 if layer_ids else 1
    heads = config.get("heads", config.get("n_heads", config.get("num_heads", config.get("num_attention_heads", 2))))
    return int(layers), int(heads)


def _build_model_graph_structure(
    config: dict[str, Any],
    weights: dict[str, Any],
    seq_len: int,
    target_position: int,
    unavailable_features: list[str] | None = None,
) -> dict[str, Any]:
    layers, heads = _infer_model_dims(config, weights)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for pos in range(seq_len):
        nodes.append(
            {
                "id": f"token.{pos}",
                "kind": "token",
                "op": "input",
                "position": pos,
                "order": 0,
                "available": True,
            }
        )

    prev_layer_nodes: dict[int, list[str]] = {pos: [f"token.{pos}"] for pos in range(seq_len)}
    for layer in range(layers):
        head_order = 2 * layer + 1
        ffn_order = 2 * layer + 2
        next_layer_nodes: dict[int, list[str]] = {pos: [] for pos in range(seq_len)}
        for pos in range(seq_len):
            for h in range(heads):
                hid = f"blocks.{layer}.head.{h}.pos.{pos}"
                nodes.append(
                    {
                        "id": hid,
                        "kind": "head",
                        "op": "linear",
                        "position": pos,
                        "order": head_order,
                        "available": True,
                        "attrs": {"layer": layer, "head": h, "position": pos},
                    }
                )
                for src_pos in range(seq_len):
                    for src_id in prev_layer_nodes[src_pos]:
                        edges.append(
                            {
                                "id": f"{src_id}->{hid}",
                                "source": src_id,
                                "target": hid,
                                "kind": "attention",
                                "masked": src_pos > pos,
                            }
                        )
                next_layer_nodes[pos].append(hid)

            fid = f"blocks.{layer}.ffn.pos.{pos}"
            nodes.append(
                {
                    "id": fid,
                    "kind": "ffn",
                    "op": "linear",
                    "position": pos,
                    "order": ffn_order,
                    "available": True,
                    "attrs": {"layer": layer, "position": pos},
                }
            )
            for src_id in prev_layer_nodes[pos] + next_layer_nodes[pos]:
                edges.append(
                    {
                        "id": f"{src_id}->{fid}",
                        "source": src_id,
                        "target": fid,
                        "kind": "mlp",
                        "masked": False,
                    }
                )
            next_layer_nodes[pos].append(fid)
        prev_layer_nodes = next_layer_nodes

    tgt_id = f"logits.pos.{target_position}"
    nodes.append(
        {
            "id": tgt_id,
            "kind": "output",
            "op": "linear",
            "position": target_position,
            "order": 2 * layers + 1,
            "available": True,
        }
    )
    for layer in range(layers):
        for h in range(heads):
            hid = f"blocks.{layer}.head.{h}.pos.{target_position}"
            edges.append({"id": f"{hid}->{tgt_id}", "source": hid, "target": tgt_id, "kind": "residual", "masked": False})
        fid = f"blocks.{layer}.ffn.pos.{target_position}"
        edges.append({"id": f"{fid}->{tgt_id}", "source": fid, "target": tgt_id, "kind": "residual", "masked": False})

    for feat_id in unavailable_features or []:
        uf = str(feat_id)
        nodes.append(
            {
                "id": uf,
                "kind": "feature",
                "op": "input",
                "position": target_position,
                "order": 2 * layers,
                "available": False,
            }
        )
        edges.append({"id": f"{uf}->{tgt_id}", "source": uf, "target": tgt_id, "kind": "feature", "masked": False})

    return {
        "name": str(config.get("family", "tiny")),
        "nodes": nodes,
        "edges": edges,
        "target_node": tgt_id,
        "target_position": target_position,
        "causal_mask": True,
    }


def _build_model_candidate_graph(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    from deeptrainer.models import inspect_model, load_model

    model_path = params.get("model", "")
    info = inspect_model(model_path)
    config, weights = load_model(model_path)
    ids = [int(x) for x in params.get("ids", [1, 3, 7])]
    if not ids:
        raise ValueError("ids must be a non-empty list of token IDs")
    target_position = int(params.get("target_position", len(ids) - 1))
    if target_position < 0 or target_position >= len(ids):
        raise ValueError(f"invalid_bounds: target_position {target_position} out of range for sequence length {len(ids)}")

    raw_graph = _build_model_graph_structure(
        config,
        weights,
        len(ids),
        target_position,
        unavailable_features=params.get("unavailable_features"),
    )
    derived = _derive_candidate_graph(raw_graph, target_position=target_position, causal_mask=True)
    grad_ok, grad_reason = _gradients_allowed(params, ctx)
    return _to_jsonable(
        {
            "source_type": "safetensors_model",
            "model_path": model_path,
            "model_digest": str(info["revision"]),
            "graph_digest": derived["graph_digest"],
            "target_node": derived["target_node"],
            "target_position": target_position,
            "causal_mask": True,
            "topological_order": derived["topological_order"],
            "valid_node_ids": derived["valid_node_ids"],
            "valid_edge_ids": derived["valid_edge_ids"],
            "nodes": derived["nodes"],
            "edges": derived["edges"],
            "excluded_nodes": derived["excluded_nodes"],
            "excluded_edges": derived["excluded_edges"],
            "capabilities": {
                "exhaustive": True,
                "greedy": True,
                "gradient": grad_ok,
                "gradient_disabled_reason": grad_reason,
            },
        }
    )


def _eval_model_component_subset(
    config: dict[str, Any],
    weights: dict[str, Any],
    ids: list[int],
    target_position: int,
    pos_token: int,
    neg_token: int,
    all_components: list[str],
    kept_components: set[str],
) -> float:
    import torch
    from deeptrainer.inference import forward

    ablated = [c for c in all_components if c not in kept_components]
    ablated_heads: dict[int, list[tuple[int, int]]] = {}
    ablated_ffns: dict[int, list[int]] = {}
    for cid in ablated:
        parts = cid.split(".")
        layer = int(parts[1])
        if parts[2] == "head":
            head = int(parts[3])
            pos = int(parts[5])
            ablated_heads.setdefault(layer, []).append((head, pos))
        elif parts[2] == "ffn":
            pos = int(parts[4])
            ablated_ffns.setdefault(layer, []).append(pos)

    def hook(name: str, tensor: Any) -> Any:
        if name.endswith(".head_output"):
            layer = int(name.split(".")[1])
            if layer in ablated_heads:
                out = tensor.clone()
                for head, pos in ablated_heads[layer]:
                    out[:, head, pos, :] = 0.0
                return out
        elif name.endswith(".down"):
            layer = int(name.split(".")[1])
            if layer in ablated_ffns:
                out = tensor.clone()
                for pos in ablated_ffns[layer]:
                    out[:, pos, :] = 0.0
                return out
        return None

    ids_t = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = forward(weights, ids_t, config, hook=hook)
    row = logits[0, target_position]
    return float((row[pos_token] - row[neg_token]).item())


def _replay_model_bundle(bundle: dict[str, Any], params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    from deeptrainer.models import load_model

    model_path = params.get("model", bundle["model_identity"].get("model_path", ""))
    config, weights = load_model(model_path)
    rs = bundle["replay_settings"]
    ids = [int(x) for x in rs["ids"]]
    target_position = int(rs["target_position"])
    pos_token = int(rs["pos_token"])
    neg_token = int(rs["neg_token"])
    all_components = list(rs["candidate_edges"])
    circuit = list(bundle["circuit_edges"])

    clean_score = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, all_components, set(all_components))
    baseline_score = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, all_components, set())
    retained_score = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, all_components, set(circuit))
    removal_score = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, all_components, set(all_components) - set(circuit))
    retained_rec = _compute_recovery(retained_score, baseline_score, clean_score)

    per_edge: dict[str, float] = {}
    edge_evidence: list[dict[str, Any]] = []
    for cid in all_components:
        _check(ctx)
        sc = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, all_components, set(all_components) - {cid})
        per_edge[cid] = sc
        edge_evidence.append(
            {
                "edge_id": cid,
                "source": cid,
                "target": f"logits.pos.{target_position}",
                "in_circuit": cid in set(circuit),
                "value": float(clean_score - sc),
                "evidence_type": "measured",
                "uncertainty": {"std": None, "ci95_low": None, "ci95_high": None, "sample_count": 1, "method": "exact_intervention"},
                "supporting_trials": [f"remove_component:{cid}"],
            }
        )

    return {
        "scores": {
            "clean_score": clean_score,
            "baseline_score": baseline_score,
            "retained_score": retained_score,
            "retained_fraction": retained_rec["normalized_recovery"],
            "removal_score": removal_score,
            "removal_effect": float(clean_score - removal_score),
            "per_edge_removal": per_edge,
        },
        "edge_evidence": edge_evidence,
    }


def model_circuit_study(params: dict[str, Any], ctx: Any) -> dict[str, Any]:
    _check(ctx)
    _progress(ctx, 0.1, "Loading model for circuit study")
    from deeptrainer.models import inspect_model, load_model

    model_path = params.get("model", "")
    info = inspect_model(model_path)
    config, weights = load_model(model_path)
    model_digest = str(info["revision"])

    ids = [int(x) for x in params.get("ids", [1, 3, 7])]
    if not ids:
        raise ValueError("ids must be a non-empty list of token IDs")
    target_position = int(params.get("target_position", len(ids) - 1))
    if target_position < 0 or target_position >= len(ids):
        raise ValueError(f"invalid_bounds: target_position {target_position} out of range for sequence length {len(ids)}")

    pos_token = int(params.get("pos_token", 7))
    neg_token = int(params.get("neg_token", 3))
    layers, heads = _infer_model_dims(config, weights)

    components: list[str] = []
    for layer in range(layers):
        for h in range(heads):
            components.append(f"blocks.{layer}.head.{h}.pos.{target_position}")
        components.append(f"blocks.{layer}.ffn.pos.{target_position}")

    clean_score = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, components, set(components))
    baseline_score = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, components, set())

    per_component: list[dict[str, Any]] = []
    for cid in components:
        _check(ctx)
        sc = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, components, set(components) - {cid})
        per_component.append(
            {
                "component": cid,
                "score_without": sc,
                "removal_effect": float(clean_score - sc),
                "evidence_type": "exact_intervention",
            }
        )

    top_k = int(params.get("top_k", max(1, min(2, len(components)))))
    if top_k < 1 or top_k > len(components):
        raise ValueError(f"top_k must be between 1 and {len(components)}")
    ranked = sorted(per_component, key=lambda r: (-abs(r["removal_effect"]), r["component"]))
    selected = [r["component"] for r in ranked[:top_k]]

    retained_score = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, components, set(selected))
    removal_score = _eval_model_component_subset(config, weights, ids, target_position, pos_token, neg_token, components, set(components) - set(selected))
    retained_rec = _compute_recovery(retained_score, baseline_score, clean_score)

    raw_graph = _build_model_graph_structure(config, weights, len(ids), target_position)
    derived = _derive_candidate_graph(raw_graph, target_position=target_position, causal_mask=True)

    edge_evidence = [
        {
            "edge_id": r["component"],
            "source": r["component"],
            "target": derived["target_node"],
            "in_circuit": r["component"] in set(selected),
            "value": r["removal_effect"],
            "evidence_type": "measured",
            "uncertainty": {"std": None, "ci95_low": None, "ci95_high": None, "sample_count": 1, "method": "exact_intervention"},
            "supporting_trials": [f"remove_component:{r['component']}"],
        }
        for r in per_component
    ]

    recorded_scores = {
        "clean_score": clean_score,
        "baseline_score": baseline_score,
        "retained_score": retained_score,
        "retained_fraction": retained_rec["normalized_recovery"],
        "removal_score": removal_score,
        "removal_effect": float(clean_score - removal_score),
        "per_edge_removal": {r["component"]: r["score_without"] for r in per_component},
    }

    export_info = None
    if params.get("export_filename"):
        payload_core = {
            "schema": CIRCUIT_SCHEMA,
            "canonicalization_version": CANONICALIZATION_VERSION,
            "model_identity": {
                "source_type": "safetensors_model",
                "fixture_name": None,
                "model_path": model_path,
                "model_digest": model_digest,
                "graph_digest": derived["graph_digest"],
            },
            "graph": raw_graph,
            "circuit_edges": selected,
            "replay_settings": {
                "ids": ids,
                "target_position": target_position,
                "pos_token": pos_token,
                "neg_token": neg_token,
                "candidate_edges": components,
                "ablation_mode": "zero",
                "seed": int(params.get("seed", 0)),
            },
            "edge_evidence": edge_evidence,
            "recorded_scores": recorded_scores,
            "random_controls": None,
            "held_out": {"status": "unavailable", "sample_count": 0, "reason": "no_held_out_data"},
            "interventions": [],
        }
        bundle_digest = digest(_to_jsonable(payload_core))
        circuit_id = digest({"model_digest": model_digest, "circuit_edges": sorted(selected), "ids": ids})
        bundle = {**payload_core, "circuit_id": circuit_id, "bundle_digest": bundle_digest}
        written = _write_work_json(ctx, str(params["export_filename"]), bundle)
        export_info = {
            "circuit_id": circuit_id,
            "bundle_digest": bundle_digest,
            **written,
        }

    _progress(ctx, 1.0, "Model circuit study completed")
    return _to_jsonable(
        {
            "source_type": "safetensors_model",
            "model_path": model_path,
            "model_digest": model_digest,
            "graph_digest": derived["graph_digest"],
            "ids": ids,
            "target_position": target_position,
            "pos_token": pos_token,
            "neg_token": neg_token,
            "components": components,
            "selected_circuit": selected,
            "scores": recorded_scores,
            "per_component": per_component,
            "edge_evidence": edge_evidence,
            "export": export_info,
        }
    )


OPERATIONS = {
    "circuit_capabilities": circuit_capabilities,
    "build_candidate_graph": build_candidate_graph,
    "path_intervention": path_intervention,
    "search_circuits": search_circuits,
    "validate_circuit": validate_circuit,
    "analyze_redundancy": analyze_redundancy,
    "export_circuit": export_circuit,
    "replay_circuit": replay_circuit,
    "model_circuit_study": model_circuit_study,
}

EXAMPLES = {
    "circuit_capabilities": {
        "worker_capabilities": {"gradients": True},
    },
    "build_candidate_graph": {
        "fixture": "ROUTE",
        "include_disconnected_control": True,
        "include_masked_future": True,
        "unavailable_features": ["sae_feat_42"],
    },
    "path_intervention": {
        "fixture": "FORK",
        "interventions": [
            {"scope": "edge", "target": "parent->branch_0", "action": "replace", "value": 4.0},
        ],
        "compare_whole_node": "parent",
        "replacement_value": 4.0,
    },
    "search_circuits": {
        "fixture": "ROUTE",
        "method": "exhaustive",
        "budget": 16,
        "seed": 7,
        "ablation_mode": "zero",
        "faithfulness_threshold": 0.95,
    },
    "validate_circuit": {
        "fixture": "ROUTE",
        "circuit_edges": ["head_0->logits"],
        "ablation_mode": "zero",
        "seed": 7,
        "num_random_controls": 4,
        "export_interventions_path": "route_interventions.json",
    },
    "analyze_redundancy": {
        "fixture": "REDUNDANT",
        "ablation_mode": "zero",
        "budget": 16,
        "seed": 7,
    },
    "export_circuit": {
        "fixture": "ROUTE",
        "circuit_edges": ["head_0->logits"],
        "ablation_mode": "zero",
        "seed": 7,
        "filename": "route_circuit.json",
    },
    "replay_circuit": {
        "handle": "route_circuit.json",
        "atol": 1e-5,
        "rtol": 1e-5,
    },
    "model_circuit_study": {
        "model": "",
        "ids": [1, 3, 7],
        "target_position": 2,
        "pos_token": 7,
        "neg_token": 3,
        "top_k": 2,
        "export_filename": "tiny_circuit.json",
    },
}
