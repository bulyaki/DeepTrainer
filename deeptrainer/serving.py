"""Bounded service adapters. Only the operator environment defines destinations."""
import http.client
import ipaddress
import json
import math
import os
import re
import ssl
import time
from urllib.parse import urlsplit
import uuid

from .common import canonical, digest, guard

_SERVERS = ("vllm", "sglang", "exo", "gpustack")
_PROFILES = (*_SERVERS, "comfyui")


class ServiceError(ValueError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def _profile(name):
    prefix = f"DEEPTRAINER_{name.upper()}"
    root = os.getenv(prefix + "_URL", "")
    token = os.getenv(prefix + "_TOKEN", "")
    if not root:
        raise ServiceError(f"Set {prefix}_URL before starting DeepTrainer")
    try:
        url = urlsplit(root)
        host, port = url.hostname, url.port
        if (not host or port == 0 or url.scheme not in ("http", "https")
                or url.username is not None or url.path not in ("", "/")
                or url.query or url.fragment or "\\" in root or not root.isprintable()
                or any(c.isspace() for c in root) or len(root) > 2048):
            raise ValueError
        if url.scheme == "http":
            if host == "localhost":
                host = "127.0.0.1"
            if token or not ipaddress.ip_address(host).is_loopback or "%" in host:
                raise ValueError
        if token and not re.fullmatch(r"[!-~]{1,8192}", token):
            raise ValueError
    except ValueError:
        raise ServiceError(f"Invalid {prefix} profile. Use an HTTPS server root or "
                           "unauthenticated HTTP on loopback.") from None
    return url.scheme, host, port, token


def _check_params(params, *keys):
    if not isinstance(params, dict) or params.keys() - set(keys):
        raise ValueError("Unexpected parameter. Service destinations and credentials are operator settings.")


def _number(value, low, high, *, integer=False):
    if (type(value) not in ((int,) if integer else (int, float))
            or not low <= value <= high):
        raise ValueError(f"Expected a {'whole ' if integer else ''}number in [{low}, {high}]")
    return value


def _remaining(end):
    left = end - time.monotonic()
    if left <= 0:
        raise ServiceError("Service deadline exceeded")
    return left


def _elapsed(start):
    return round((time.monotonic() - start) * 1000, 2)


def _reject_constant(_):
    raise ValueError


class _Service:
    def __init__(self, name, ctx, timeout):
        self.name, self.ctx = name, ctx
        self.scheme, self.host, self.port, self.token = _profile(name)
        self.start = time.monotonic()
        self.end = self.start + _number(timeout, 1, 1800)
        self.limit = min(ctx.memory // 16, 8 << 20)
        guard(1024, self.limit)

    def request(self, path, payload=None, *, text=False, cleanup=False):
        if not cleanup:
            self.ctx.check()
        end = time.monotonic() + 2 if cleanup else self.end
        body = None if payload is None else canonical(payload)
        if body is not None:
            guard(len(body), min(1 << 20, self.limit))
        headers = {"Content-Type": "application/json", "Accept": "text/plain" if text else "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        # No ambient proxies, user-supplied paths, redirects or retries of writes.
        timeout = min(_remaining(end), 10 if self.name == "comfyui" else 1800)
        if self.scheme == "https":
            import certifi
            context = ssl.create_default_context(cafile=certifi.where())
            conn = http.client.HTTPSConnection(self.host, self.port, timeout=timeout, context=context)
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("GET" if body is None else "POST", path, body, headers)
            with conn.getresponse() as response:
                if not 200 <= response.status < 300:
                    raise ServiceError(f"{self.name} returned HTTP {response.status}", response.status)
                if response.length is not None and response.length > self.limit:
                    raise ServiceError("Service response too large")
                data = bytearray()
                while True:
                    _remaining(end)
                    chunk = response.read1(min(65536, self.limit + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                    if len(data) > self.limit:
                        raise ServiceError("Service response too large")
                if response.length:
                    raise ServiceError("Incomplete service response")
                if cleanup and not data:
                    return {}
                decoded = data.decode("utf-8")
                if self.token and self.token in decoded:
                    raise ServiceError("Service echoed its credential")
                return decoded if text else json.loads(decoded, parse_constant=_reject_constant)
        except ServiceError:
            raise
        except (OSError, http.client.HTTPException, UnicodeError, ValueError, RecursionError):
            raise ServiceError(f"{self.name} unavailable, timed out or returned invalid data") from None
        finally:
            conn.close()


def serving_profiles(params, ctx):
    _check_params(params)
    profiles = []
    for name in _PROFILES:
        row = {"provider": name, "configured": False,
               "operations": ["comfy_run"] if name == "comfyui" else ["serving_inventory", "serving_generate"]}
        try:
            scheme, _, _, _ = _profile(name)
            row.update(configured=True, transport=scheme)
        except ServiceError as exc:
            row["diagnostic"] = str(exc)
        profiles.append(row)
    return {"profiles": profiles, "network_checked": False}


def _server(params, ctx, default):
    name = params.get("provider")
    if name not in _SERVERS:
        raise ValueError("Choose vllm, sglang, exo or gpustack")
    return _Service(name, ctx, params.get("timeout", default))


def _object(value):
    if not isinstance(value, dict):
        raise ServiceError("Invalid service object")
    return value


def _array(value):
    if not isinstance(value, list):
        raise ServiceError("Invalid service list")
    return value


def _fields(obj, *names):
    """Copy only expected scalars. Config and cluster endpoints may include secrets."""
    _object(obj)
    return {k: v for k in names if (v := obj.get(k)) is not None and (
        isinstance(v, (bool, int)) or isinstance(v, float) and math.isfinite(v)
        or isinstance(v, str) and len(v) <= 512 and v.isprintable())}


def _models(service):
    doc = service.request("/v1/models")
    rows = doc if isinstance(doc, list) else _object(doc).get("data")
    models = []
    for row in _array(rows):
        item = _fields(row, "id", "owned_by", "max_model_len", "context_length", "is_custom")
        if service.name == "exo" and "id" not in item:
            item["id"] = _fields(row, "modelId", "model_id").get("modelId", row.get("model_id"))
        if not isinstance(item.get("id"), str) or not item["id"] or len(item["id"]) > 512:
            raise ServiceError("Invalid service model ID")
        models.append(item)
    return models


def _vllm(service):
    metrics = {}
    allowed = {"num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
               "gpu_cache_usage_perc", "cpu_cache_usage_perc", "num_requests_swapped"}
    for line in service.request("/metrics", text=True).splitlines():
        sample = re.match(r"vllm:(\w+)(?:\{.*\})?\s+([-+.\deE]+)(?:\s|$)", line)
        if sample and sample[1] in allowed:
            try:
                value = float(sample[2])
            except ValueError:
                continue
            if math.isfinite(value):
                metrics.setdefault(sample[1], []).append(value)
    if not metrics:
        raise ServiceError("No supported vLLM metrics exposed")
    return {"metrics": metrics}


def _sglang(service):
    doc = service.request("/server_info")
    fields = _fields(doc, "version", "tp_size", "dp_size", "pp_size", "ep_size",
                     "context_length", "max_total_num_tokens", "device", "dtype",
                     "mem_fraction_static", "max_running_requests", "served_model_name",
                     "nnodes", "node_rank")
    if not fields:
        raise ServiceError("No supported SGLang server details exposed")
    return {"server": fields}


def _untag(obj):
    obj = _object(obj)
    if len(obj) == 1:
        tag, inner = next(iter(obj.items()))
        if tag.endswith(("Instance", "ShardMetadata")) and isinstance(inner, dict):
            return tag, inner
    return None, obj


def _exo(service):
    doc = _object(service.request("/state"))
    topo = _object(doc.get("topology"))
    identities = _object(doc.get("nodeIdentities", doc.get("node_identities", {})))
    memory = _object(doc.get("nodeMemory", doc.get("node_memory", {})))
    nodes, links, placements = [], [], []
    for node in _array(topo.get("nodes")):
        if not isinstance(node, str):
            raise ServiceError("Invalid exo node")
        identity = _fields(identities.get(node, {}), "friendlyName", "modelId", "chipId",
                           "friendly_name", "model_id", "chip_id")
        sizes = {}
        for key in ("ramTotal", "ramAvailable", "gpuWorkingSet", "ram_total", "ram_available", "gpu_working_set"):
            value = _object(memory.get(node, {})).get(key)
            if isinstance(value, dict):
                value = value.get("inBytes", value.get("in_bytes"))
            if type(value) is int and value >= 0:
                sizes[key] = value
        nodes.append({"id": node, **identity, "memory_bytes": sizes})
    for source, targets in _object(topo.get("connections", {})).items():
        for target, connections in _object(targets).items():
            links.append({"source": source, "target": target, "connections": len(_array(connections))})
    for instance_id, wrapped in _object(doc.get("instances", {})).items():
        backend, instance = _untag(wrapped)
        assignment = _object(instance.get("shardAssignments", instance.get("shard_assignments")))
        runners = _object(assignment.get("nodeToRunner", assignment.get("node_to_runner")))
        shards = _object(assignment.get("runnerToShard", assignment.get("runner_to_shard")))
        assignment_rows = []
        for node, runner in runners.items():
            if not isinstance(runner, str):
                raise ServiceError("Invalid exo runner")
            kind, shard = _untag(shards.get(runner))
            placement = _fields(shard, "deviceRank", "worldSize", "startLayer", "endLayer", "nLayers",
                                "device_rank", "world_size", "start_layer", "end_layer", "n_layers")
            assignment_rows.append({"node": node, "runner": runner, "kind": kind, **placement})
        placements.append({"instance": instance_id, "backend": backend, "shards": assignment_rows,
                           **_fields(assignment, "modelId", "model_id")})
    return {"nodes": nodes, "links": links, "placements": placements}


def _gpustack_pages(service, collection):
    prefix = "/v2/"
    result = []
    for page in range(1, 33):
        query = f"{collection}?page={page}&perPage=100"
        try:
            doc = _object(service.request(prefix + query))
        except ServiceError as exc:
            if page != 1 or exc.status != 404:
                raise
            prefix = "/v1/"
            doc = _object(service.request(prefix + query))
        for row in _array(doc.get("items")):
            if collection == "workers":
                item = _fields(row, "id", "name", "state", "cluster_id")
                gpus = _object(row.get("status") or {}).get("gpu_devices") or []
                item["gpus"] = [{**_fields(g, "index", "name", "vendor", "type"),
                                 "memory": _fields(g.get("memory") or {}, "total", "used", "allocated")}
                                for g in _array(gpus)]
            else:
                item = _fields(row, "id", "name", "state", "worker_id", "worker_name", "model_id",
                               "model_name", "download_progress", "cluster_id")
                indexes = _array(row.get("gpu_indexes") or [])
                if not all(type(x) is int for x in indexes):
                    raise ServiceError("Invalid GPUStack GPU indexes")
                item["gpu_indexes"] = indexes
            result.append(item)
        pagination = _object(doc.get("pagination") or {})
        pages = pagination.get("totalPage", pagination.get("total_page", 1))
        if type(pages) is not int or pages < 0:
            raise ServiceError("Invalid GPUStack pagination")
        if page >= pages:
            return result
    raise ServiceError("GPUStack inventory exceeds 32 pages")


def serving_inventory(params, ctx):
    _check_params(params, "provider", "timeout")
    service = _server(params, ctx, 15)
    ctx.progress(.05, "Reading available models")
    models = _models(service)
    diagnostics, topology = [], {}
    ctx.progress(.4, "Reading service topology and resource state")
    if service.name == "gpustack":
        for collection, key in (("workers", "workers"), ("model-instances", "placements")):
            try:
                topology[key] = _gpustack_pages(service, collection)
            except ServiceError as exc:
                diagnostics.append(f"{collection} unavailable. {exc}")
    else:
        try:
            topology = {"vllm": _vllm, "sglang": _sglang, "exo": _exo}[service.name](service)
        except ServiceError as exc:
            diagnostics.append(f"Resource information unavailable. {exc}")
    ctx.check()
    return {"provider": service.name, "available": True, "models": models, "topology": topology,
            "diagnostics": diagnostics, "elapsed_ms": _elapsed(service.start)}


def serving_generate(params, ctx):
    _check_params(params, "provider", "model", "prompt", "max_tokens", "temperature", "timeout")
    service = _server(params, ctx, 60)
    model, prompt = params.get("model"), params.get("prompt")
    if not isinstance(model, str) or not model.strip() or len(model) > 512 or not model.isprintable():
        raise ValueError("Choose a served model ID")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 65536:
        raise ValueError("Provide a prompt of 1 to 65536 characters")
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
               "max_tokens": _number(params.get("max_tokens", 32), 1, 4096, integer=True),
               "temperature": _number(params.get("temperature", 0), 0, 2)}
    ctx.progress(.1, "Waiting for model response")
    doc = _object(service.request("/v1/chat/completions", payload))
    ctx.check()
    choices = _array(doc.get("choices"))
    if not choices:
        raise ServiceError("Service returned no completions")
    choice = _object(choices[0])
    text = _object(choice.get("message")).get("content")
    if not isinstance(text, str):
        raise ServiceError("Service did not return a text completion")
    usage = _fields(doc.get("usage") or {}, "prompt_tokens", "completion_tokens", "total_tokens")
    return {"provider": service.name, "requested_model": model, **_fields(doc, "model"),
            "text": text, **_fields(choice, "finish_reason"), "usage": usage,
            "elapsed_ms": _elapsed(service.start)}


def _relative(value, *, filename=False):
    if not isinstance(value, str) or not value or len(value) > 1024 or not value.isprintable():
        return False
    if ":" in value or "\\" in value or (filename and "/" in value):
        return False
    return all(part not in ("", ".", "..") for part in value.split("/"))


def _workflow(params, ctx):
    # The desktop Run action or exact-parameter MCP grant approves this API graph.
    # Do not resolve a filename, URL, server-side preset or another job's history.
    graph = params.get("workflow")
    if not isinstance(graph, dict) or not 1 <= len(graph) <= 1024:
        raise ValueError("Provide a ComfyUI API workflow with 1 to 1024 nodes")
    guard(len(canonical(graph)), min(ctx.memory // 16, 512 << 10))
    for node_id, node in graph.items():
        if (not isinstance(node_id, str) or not re.fullmatch(r"[\w.:-]{1,128}", node_id)
                or not isinstance(node, dict) or node.keys() - {"inputs", "class_type", "_meta"}
                or not isinstance(node.get("class_type"), str) or not node["class_type"].strip()
                or not isinstance(node.get("inputs"), dict)):
            raise ValueError("Invalid ComfyUI API node. Export the workflow in API format.")
        for key, value in node["inputs"].items():
            if re.search(r"(?:^|_)(?:password|token|api_key|authorization|url|endpoint)(?:$|_)", key.lower()):
                raise ValueError("Workflow cannot supply service endpoints or credentials")
            if isinstance(value, str) and (key.endswith(("_name", "_path")) or
                                           key in ("filename_prefix", "filename", "image", "video", "audio")):
                if not _relative(value.replace("\\", "/")):
                    raise ValueError("Use relative ComfyUI input and output names")
    return graph


def _outputs(history):
    outputs = []
    for node, channels in _object(history.get("outputs")).items():
        for kind, items in _object(channels).items():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or "filename" not in item:
                    continue
                filename = item["filename"]
                subfolder = item.get("subfolder", "")
                if isinstance(subfolder, str):
                    subfolder = subfolder.replace("\\", "/")
                storage = item.get("type", "output")
                if (not _relative(filename, filename=True) or (subfolder != "" and not _relative(subfolder))
                        or storage not in ("output", "temp", "input")):
                    raise ServiceError("Unsafe ComfyUI output reference")
                outputs.append({"node": node, "kind": kind, "filename": filename,
                                "subfolder": subfolder, "type": storage})
    return outputs


def _cancel_comfy(service, prompt_id):
    try:
        service.request(f"/api/jobs/{prompt_id}/cancel", {}, cleanup=True)
    except ServiceError as exc:
        if exc.status not in (404, 405):
            raise
        # Older servers may interrupt *any* current job on /interrupt, even
        # when a prompt ID is supplied. Only remove this pending entry.
        service.request("/queue", {"delete": [prompt_id]}, cleanup=True)


def _queue_position(doc, prompt_id):
    for key, stage in (("queue_running", "running"), ("queue_pending", "queued")):
        for index, row in enumerate(_array(doc.get(key))):
            if isinstance(row, list) and len(row) >= 2 and row[1] == prompt_id:
                return stage, index + 1
    return "awaiting history", None


def comfy_run(params, ctx):
    _check_params(params, "workflow", "timeout")
    service = _Service("comfyui", ctx, params.get("timeout", 120))
    graph = _workflow(params, ctx)
    ctx.progress(.02, "Submitting approved ComfyUI workflow")
    requested = str(uuid.uuid4())
    response = _object(service.request("/prompt", {"prompt": graph, "client_id": str(uuid.uuid4()),
                                                   "prompt_id": requested}))
    # Older servers generate their own ID. Never operate on an ID from job input.
    prompt_id = response.get("prompt_id")
    if not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", prompt_id):
        raise ServiceError("ComfyUI did not acknowledge a valid prompt ID")
    stages = []
    finished = False
    try:
        while True:
            ctx.check()
            history = _object(service.request("/history/" + prompt_id)).get(prompt_id)
            if history is not None:
                finished = True
                status = _object(_object(history).get("status"))
                if status.get("status_str") != "success" or status.get("completed") is not True:
                    raise ServiceError(f"ComfyUI workflow {prompt_id} failed or was interrupted")
                outputs = _outputs(history)
                elapsed = _elapsed(service.start)
                stages.append({"status": "success", "elapsed_ms": elapsed})
                ctx.progress(1, "ComfyUI workflow completed")
                return {"provider": "comfyui", "prompt_id": prompt_id, "workflow_sha256": digest(graph),
                        "status": "success", "history": stages, "outputs": outputs, "elapsed_ms": elapsed}
            stage, position = _queue_position(_object(service.request("/queue")), prompt_id)
            if not stages or (stage, position) != (stages[-1]["status"], stages[-1]["position"]):
                stages.append({"status": stage, "position": position, "elapsed_ms": _elapsed(service.start)})
            label = f"queued at position {position}" if stage == "queued" else stage
            ctx.progress({"queued": .1, "running": .5, "awaiting history": .8}[stage], f"ComfyUI {label}")
            time.sleep(min(.4, _remaining(service.end)))
    except Exception as exc:
        if not finished:
            try:
                _cancel_comfy(service, prompt_id)
            except ServiceError:
                if isinstance(exc, ServiceError):
                    raise ServiceError(f"{exc}. Cancellation unconfirmed for ComfyUI job {prompt_id}") from None
        raise


OPERATIONS = {"serving_profiles": serving_profiles, "serving_inventory": serving_inventory,
              "serving_generate": serving_generate, "comfy_run": comfy_run}
EXAMPLES = {
    "serving_profiles": {},
    "serving_inventory": {"provider": "vllm", "timeout": 15},
    "serving_generate": {"provider": "vllm", "model": "served-model", "prompt": "Explain attention.",
                         "max_tokens": 32, "temperature": 0.0, "timeout": 60},
    "comfy_run": {"workflow": {
        "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0}},
        "2": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}}}, "timeout": 120},
}
