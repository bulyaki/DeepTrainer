"""Loopback service contracts. No external engines or configured tokens are used."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from types import SimpleNamespace

import pytest

from deeptrainer import serving
from deeptrainer.worker import Cancelled


@pytest.fixture
def ctx():
    progress = []
    return SimpleNamespace(memory=128 << 20, check=lambda: None, events=progress,
                           progress=lambda fraction, note: progress.append((fraction, note)))


@pytest.fixture
def server(monkeypatch):
    state = SimpleNamespace(requests=[], routes={})

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = json.loads(data) if data else None
            state.requests.append((self.command, self.path, payload))
            response = state.routes.get(self.path, (404, {}))
            if callable(response):
                response = response(payload)
            if response is None:
                self.close_connection = True
                return
            status, body = response if isinstance(response, tuple) else (200, response)
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/unexpected")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_POST = do_GET

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = Thread(target=httpd.serve_forever, args=(.02,), daemon=True)
        thread.start()
        state.root = f"http://127.0.0.1:{httpd.server_port}"
        for provider in ("VLLM", "SGLANG", "EXO", "GPUSTACK", "COMFYUI"):
            monkeypatch.setenv(f"DEEPTRAINER_{provider}_URL", state.root)
            monkeypatch.delenv(f"DEEPTRAINER_{provider}_TOKEN", raising=False)
        try:
            yield state
        finally:
            httpd.shutdown()
            thread.join(2)


def test_profiles_are_offline_and_reject_remote_http_or_embedded_secrets(server, ctx, monkeypatch):
    monkeypatch.setenv("DEEPTRAINER_EXO_URL", "http://192.0.2.1:8000")
    monkeypatch.setenv("DEEPTRAINER_SGLANG_URL", "https://admin:private@example.org")
    monkeypatch.setenv("DEEPTRAINER_VLLM_TOKEN", "private")
    monkeypatch.setenv("DEEPTRAINER_GPUSTACK_URL", "https://server.invalid:5000")
    monkeypatch.setenv("DEEPTRAINER_GPUSTACK_TOKEN", "private")
    result = serving.serving_profiles({}, ctx)
    assert {row["provider"] for row in result["profiles"] if row["configured"]} == {"gpustack", "comfyui"}
    assert "private" not in str(result) and "server.invalid" not in str(result)
    with pytest.raises(ValueError, match="unauthenticated"):
        serving.serving_inventory({"provider": "vllm"}, ctx)
    with pytest.raises(ValueError, match="operator"):
        serving.serving_inventory({"provider": "sglang", "url": server.root}, ctx)
    assert not server.requests


@pytest.mark.parametrize("provider", ["vllm", "sglang", "exo", "gpustack"])
def test_served_inference(server, ctx, provider):
    server.routes["/v1/chat/completions"] = {
        "model": "model-rev1", "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        "choices": [{"message": {"content": "Three."}, "finish_reason": "stop"}],
        "sensitive": "private"}
    result = serving.serving_generate({"provider": provider, "model": "model", "prompt": "1 + 2?",
                                       "max_tokens": 7, "temperature": .1}, ctx)
    assert server.requests == [("POST", "/v1/chat/completions", {
        "model": "model", "messages": [{"role": "user", "content": "1 + 2?"}],
        "max_tokens": 7, "stream": False, "temperature": .1})]
    assert result["provider"] == provider and result["text"] == "Three."
    assert result["usage"]["completion_tokens"] == 2 and result["elapsed_ms"] >= 0
    assert result["requested_model"] == "model" and result["model"] == "model-rev1"
    assert "private" not in str(result)


def test_inventory_partial_failure_and_redaction(server, ctx):
    server.routes["/v1/models"] = {"data": [{"id": "xyz", "max_model_len": 2048, "root": "/private/model"}]}
    server.routes["/metrics"] = b'# ignored\nvllm:num_requests_running{model_name="private"} 3.0\nvllm:kv_cache_usage_perc 0.25\nvllm:private 10\n'
    result = serving.serving_inventory({"provider": "vllm"}, ctx)
    assert result["models"] == [{"id": "xyz", "max_model_len": 2048}]
    assert result["topology"]["metrics"] == {"num_requests_running": [3.0], "kv_cache_usage_perc": [.25]}
    assert "private" not in str(result)
    server.routes["/server_info"] = {"tp_size": 4, "version": "0.7", "api_key": "private"}
    result = serving.serving_inventory({"provider": "sglang"}, ctx)
    assert result["topology"] == {"server": {"tp_size": 4, "version": "0.7"}}
    assert "private" not in str(result)
    server.routes["/server_info"] = (403, {"error": "private"})
    result = serving.serving_inventory({"provider": "sglang"}, ctx)
    assert result["available"] and result["models"] and not result["topology"]
    assert "403" in result["diagnostics"][0] and "private" not in str(result)


def test_exo_node_links_and_shards(server, ctx):
    server.routes["/v1/models"] = [{"id": "m"}]
    server.routes["/state"] = {
        "topology": {"nodes": ["a", "b"], "connections": {"a": {"b": [{"address": "private"}]}}},
        "nodeMemory": {"a": {"ramAvailable": {"inBytes": 4096}}},
        "nodeIdentities": {"a": {"chipId": "M4", "secret": "private"}},
        "instances": {"i": {"MlxRingInstance": {"shardAssignments": {
            "modelId": "m", "nodeToRunner": {"a": "r1", "b": "r2"},
            "runnerToShard": {"r1": {"PipelineShardMetadata": {"startLayer": 0, "endLayer": 6}},
                              "r2": {"PipelineShardMetadata": {"startLayer": 6, "endLayer": 12}}}}}}},
        "tasks": {"0": {"text": "private"}}}
    result = serving.serving_inventory({"provider": "exo"}, ctx)
    topo = result["topology"]
    assert topo["nodes"][0]["memory_bytes"] == {"ramAvailable": 4096}
    assert topo["links"] == [{"source": "a", "target": "b", "connections": 1}]
    placement = topo["placements"][0]
    assert placement["backend"] == "MlxRingInstance" and placement["modelId"] == "m"
    assert [(s["node"], s["startLayer"]) for s in placement["shards"]] == [("a", 0), ("b", 6)]
    assert "private" not in str(result)


def test_gpustack_inventory_multiple_pages_and_placements(server, ctx):
    server.routes["/v1/models"] = {"data": [{"id": "m"}]}
    for n in (1, 2):
        server.routes[f"/v2/workers?page={n}&perPage=100"] = {
            "items": [{"id": n, "name": f"w{n}", "state": "ready", "token": "private",
                       "status": {"gpu_devices": [{"index": 0, "name": "gpu", "memory": {"used": 123}}]}}],
            "pagination": {"totalPage": 2}}
    server.routes["/v2/model-instances?page=1&perPage=100"] = {"items": [
        {"model_name": "m", "state": "running", "worker_id": 2, "gpu_indexes": [0]}]}
    result = serving.serving_inventory({"provider": "gpustack"}, ctx)
    topo = result["topology"]
    assert [w["id"] for w in topo["workers"]] == [1, 2]
    assert topo["workers"][1]["gpus"][0]["memory"]["used"] == 123
    assert topo["placements"] == [{"model_name": "m", "worker_id": 2, "gpu_indexes": [0], "state": "running"}]
    assert "private" not in str(result)


@pytest.mark.parametrize("response", [(302, {"detail": "private"}), (401, {"detail": "private"}),
                                      None, b"not JSON", {"data": [{}]}])
def test_inventory_does_not_follow_redirects_or_echo_failures(server, ctx, response):
    server.routes["/v1/models"] = response
    with pytest.raises(ValueError) as exc:
        serving.serving_inventory({"provider": "sglang"}, ctx)
    assert "private" not in str(exc.value)
    assert len(server.requests) == 1


def test_bounded_request_and_reply(server, ctx):
    ctx.memory = 1 << 15
    with pytest.raises(ValueError, match="resource_exhausted"):
        serving.serving_generate({"provider": "vllm", "model": "m", "prompt": "a" * 16384}, ctx)
    assert not server.requests
    server.routes["/v1/models"] = b" " * 4096
    with pytest.raises(ValueError, match="too large"):
        serving.serving_inventory({"provider": "vllm"}, ctx)


def test_comfy_queue_progress_history_and_output_scope(server, ctx):
    server.routes["/prompt"] = {"prompt_id": "ours"}
    foreign = [1, "foreign", {"private": "prompt"}]
    queue = iter([{"queue_running": [foreign], "queue_pending": [foreign, [2, "ours"]]},
                  {"queue_running": [[2, "ours"]], "queue_pending": []}])
    server.routes["/queue"] = lambda _: next(queue)
    history = iter([{}, {}, {
        "ours": {"status": {"completed": True, "status_str": "success", "messages": ["private"]},
                 "outputs": {"2": {"images": [{"filename": "pic.png", "subfolder": "job", "type": "temp"}]}}},
        "foreign": {"outputs": {"3": {"images": [{"filename": "private.png"}]}}}}])
    server.routes["/history/ours"] = lambda _: next(history)
    params = serving.EXAMPLES["comfy_run"]
    result = serving.comfy_run(params, ctx)
    assert server.requests[0][2]["prompt"] == params["workflow"]
    assert result["status"] == "success" and result["prompt_id"] == "ours"
    assert [r["status"] for r in result["history"]] == ["queued", "running", "success"]
    assert result["history"][0]["position"] == 2
    assert result["outputs"] == [{"node": "2", "kind": "images", "filename": "pic.png",
                                  "subfolder": "job", "type": "temp"}]
    assert "private" not in str(result) and "foreign" not in str(result)
    assert ctx.events[-1][0] == 1
    assert [path for verb, path, _ in server.requests if verb == "POST"] == ["/prompt"]


@pytest.mark.parametrize("legacy", [False, True])
def test_comfy_cancel_never_interrupts_other_work(server, ctx, legacy):
    server.routes["/prompt"] = {"prompt_id": "ours"}
    server.routes["/history/ours"] = {}
    server.routes["/queue"] = lambda body: (b"" if body else {"queue_running": [[1, "foreign"]],
                                                               "queue_pending": [[2, "ours"]]})
    if not legacy:
        server.routes["/api/jobs/ours/cancel"] = {"cancelled": True}

    def cancel_on_queue(_, message):
        if "queued" in message:
            raise Cancelled()

    ctx.progress = cancel_on_queue
    with pytest.raises(Cancelled):
        serving.comfy_run(serving.EXAMPLES["comfy_run"], ctx)
    writes = [(path, body) for verb, path, body in server.requests[1:] if verb == "POST"]
    assert writes == [("/api/jobs/ours/cancel", {})] + ([("/queue", {"delete": ["ours"]})] if legacy else [])


def test_comfy_refusal_disconnect_and_untrusted_results(server, ctx):
    with pytest.raises(ValueError, match="workflow"):
        serving.comfy_run({"workflow": {}}, ctx)
    with pytest.raises(ValueError, match="operator"):
        serving.comfy_run({"workflow": {}, "url": server.root}, ctx)
    assert not server.requests
    server.routes["/prompt"] = (400, {"detail": "private"})
    with pytest.raises(ValueError, match="HTTP 400"):
        serving.comfy_run(serving.EXAMPLES["comfy_run"], ctx)
    assert len(server.requests) == 1
    server.routes["/prompt"] = {"prompt_id": "ours"}
    server.routes["/history/ours"] = None
    server.routes["/api/jobs/ours/cancel"] = {"cancelled": True}
    with pytest.raises(ValueError, match="unavailable"):
        serving.comfy_run(serving.EXAMPLES["comfy_run"], ctx)
    assert server.requests[-1][1] == "/api/jobs/ours/cancel"
    server.routes["/history/ours"] = {"ours": {"status": {"completed": True, "status_str": "success"},
                                               "outputs": {"2": {"images": [{"filename": "../secret"}]}}}}
    with pytest.raises(ValueError, match="Unsafe"):
        serving.comfy_run(serving.EXAMPLES["comfy_run"], ctx)
    assert server.requests[-1][1] == "/history/ours"
