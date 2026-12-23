"""Unified experiment comparison, portable redacted export, verification, and tracking."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import sys
import urllib.error
import urllib.parse
import urllib.request

from .common import VERSION, atomic_json, canonical, digest, file_sha, file_signature, guard

SCHEMA_VERSION = "deeptrainer.study/1"
BUNDLE_SCHEMA_VERSION = "deeptrainer.study.bundle/1"

MAX_JOBS = 64
MAX_METRICS_PER_JOB = 256
MAX_METRIC_ROWS = 4096
MAX_EVENTS_PER_JOB = 2048
MAX_ARTIFACTS_PER_JOB = 64
MAX_BUNDLE_FILES = MAX_JOBS + 4
MAX_RESULT_BYTES = 4 * 1024 * 1024
MAX_OTLP_RESPONSE_BYTES = 65536
MAX_STRING_LEN = 64
MAX_ERROR_LEN = 256
OTLP_TIMEOUT_SECONDS = 15.0

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_SAFE_STR_RE = re.compile(r"^[A-Za-z0-9._:@+-]{1,64}$")
_SAFE_UNIT_RE = re.compile(r"^[A-Za-z0-9%/_.*^+-]{0,32}$")
_SAFE_EXP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_. -]{0,95}$")
_SAFE_OP_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SAFE_MLFLOW_KEY_RE = re.compile(r"[^A-Za-z0-9_.\- /:]")
_SECRET_VALUE_RE = re.compile(
    r"(?i)(?:sk-[a-z0-9]{8,}|ghp_[a-z0-9]{10,}|akia[0-9a-z]{12,}|"
    r"bearer\s+\S+|basic\s+\S+|-----begin\s+|eyj[a-z0-9_-]{8,}\.|"
    r"wandb_[a-z0-9_-]{8,}|://[^/\s:@]+:[^/\s@]+@)"
)

_SENSITIVE_TERMS = frozenset({
    "secret", "secrets", "token", "tokens", "key", "keys", "apikey",
    "pass", "passwd", "password", "pwd", "auth", "authorization",
    "bearer", "cookie", "cookies", "session", "cred", "credential",
    "credentials", "private", "prompt", "prompts", "message", "messages",
    "instruction", "instructions", "system", "user", "username", "email",
    "phone", "ssn", "address", "weight", "weights", "checkpoint", "ckpt",
    "model", "raw", "text", "content", "body", "header", "headers",
    "url", "uri", "endpoint", "dsn", "host", "cert", "pem", "ssh",
    "env", "path", "file", "files", "dir", "folder", "input", "inputs",
    "output", "outputs", "data", "payload", "blob", "bytes", "buffer",
    "query", "sql", "cmd", "command", "script", "code", "bundle", "source",
})

# Only scalar settings used as experiment controls can cross the project boundary.
_CONTROLS = frozenset("""
    seed random_seed rng_seed temperature top_p top_k steps epochs learning_rate lr
    weight_decay batch_size trials repeats samples horizon scale layers layer heads
    position top budget rank width bits dropout warmup quantile threshold max_new_tokens
    max_length context_length stride sample deterministic use_cache shuffle
""".split())
_OPTIONS = {
    "backend": {"native", "transformer_lens", "nnsight", "cpu", "cuda", "mps", "onnx", "torch"},
    "site": {"hidden", "output"},
    "device": {"cpu", "cuda", "mps"},
    "dtype": {"fp16", "fp32", "bf16", "float16", "float32", "bfloat16"},
    "optimizer": {"adam", "adamw", "sgd"},
}
# Explicit metrics carry their own names. Outside those containers only known
# aggregate fields are measurements. This deliberately excludes tensor contents.
_AGGREGATES = frozenset("""
    clean corrupt gap effect ablation_effect identity_error repeat_error score accuracy
    loss validation_loss train_loss perplexity average_loss final_loss initial_loss
    mean_error error max_error mean median baseline delta improvement duration elapsed
    latency throughput memory peak_bytes total_bytes cost parameters count steps samples
    evaluations runs tokens_per_second prefill_ms decode_ms time_ms p50_ms p95_ms
    recall precision f1 auc entropy kl_divergence margin norm rank layers final_rank
    cosine_similarity max_abs_error cka score_delta avg_ms latency_ms elapsed_ms
""".split())
_KNOWN_UNITS = {"elapsed": "s", "duration": "s", "tokens_per_second": "tokens/s",
                "peak_bytes": "bytes", "total_bytes": "bytes", "parameters": "parameters"}


def _project_root(ctx):
    work = Path(ctx.work)
    if len(work.parents) < 3:
        raise ValueError("invalid_workspace: work path lacks project root")
    project = work.parents[2]
    if (work.name != "assets" or work.parent.parent.name != "runs" or
            not _HEX32_RE.fullmatch(work.parent.name) or not (project / "project.json").is_file()):
        raise ValueError("invalid_workspace: expected a project job's assets")
    _safe_under(project, "runs", work.parent.name, "assets")
    return project


def _safe_under(base, *parts):
    base_real = base.resolve(strict=True)
    cur = base
    for part in parts:
        if (not isinstance(part, str) or not part or part in (".", "..")
                or "/" in part or "\\" in part or "\x00" in part):
            raise ValueError(f"invalid_path_component: {part!r}")
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink_rejected: {part}")
    resolved = cur.resolve(strict=False)
    if not resolved.is_relative_to(base_real):
        raise ValueError("unauthorized_path: path escapes project root")
    return cur


def _read_json_no_follow(path, mem_limit, expected_sha=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular project file: {path.name}")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Expected a regular file")
        guard(before.st_size, mem_limit)
        raw = stream.read(before.st_size + 1)
        if len(raw) != before.st_size or any(file_signature(before) != file_signature(after)
                                            for after in (os.fstat(stream.fileno()), path.stat())):
            raise ValueError(f"changed_source: {path.name}")
    if expected_sha is not None and hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"checksum_mismatch: {path.name}")
    return json.loads(raw)


def _parse_iso_ns(ts):
    if not isinstance(ts, str) or not ts or len(ts) > 64:
        raise ValueError("invalid_timestamp")
    norm = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError as exc:
        raise ValueError(f"invalid_timestamp: {ts}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    delta = dt - epoch
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _key_tokens(key):
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    return [tok for tok in re.split(r"[^A-Za-z0-9]+", split.lower()) if tok]


def _is_sensitive_key(key):
    if not isinstance(key, str) or not key:
        return True
    low = key.lower()
    tokens = _key_tokens(key)
    if any(tok in _SENSITIVE_TERMS for tok in tokens):
        return True
    for marker in ("secret", "token", "passwd", "password", "apikey", "api_key",
                   "prompt", "private", "credential", "bearer", "cookie", "weight"):
        if marker in low:
            return True
    return False


def _looks_secret_or_path(val):
    if not isinstance(val, str):
        return True
    if "\x00" in val or "\n" in val or "\r" in val:
        return True
    if _SECRET_VALUE_RE.search(val):
        return True
    if val.startswith(("/", "\\", "~", "./", "../")) or ".." in val:
        return True
    if "://" in val or re.match(r"^[A-Za-z]:\\", val):
        return True
    return False


def _sanitize_short_str(val, max_len=MAX_STRING_LEN):
    if not isinstance(val, str) or not val or len(val) > max_len:
        return None
    if _looks_secret_or_path(val) or not _SAFE_STR_RE.fullmatch(val):
        return None
    return val


def _sanitize_unit(val):
    if val is None or val == "":
        return ""
    if not isinstance(val, str) or len(val) > 32:
        return ""
    if _looks_secret_or_path(val) or not _SAFE_UNIT_RE.fullmatch(val):
        return ""
    return val


def _sanitize_params(params):
    permitted = {}
    seeds = []
    for key, value in params.items():
        if key in _CONTROLS and (isinstance(value, bool) or _is_finite_number(value)):
            permitted[key] = value
            if key in ("seed", "random_seed", "rng_seed") and type(value) is int:
                seeds.append(value)
        elif key == "seeds" and isinstance(value, list) and len(value) <= 32 and all(
                type(seed) is int for seed in value):
            seeds.extend(value)
            permitted[key] = value
        elif key in _OPTIONS and isinstance(value, str) and value in _OPTIONS[key]:
            permitted[key] = value
    return permitted, sorted(set(seeds)), len(params) - len(permitted)


def _sanitize_event(event):
    if not isinstance(event, dict) or event.get("type") not in {
            "queued", "running", "paused", "resumed", "succeeded", "cancelling",
            "cancelled", "failed", "interrupted", "progress"}:
        raise ValueError("Invalid job event")
    timestamp = event["timestamp"]
    payload = event.get("payload", {})
    attrs = {k: payload[k] for k in ("size", "fraction", "step", "epoch", "duration_ms")
             if _is_finite_number(payload.get(k))}
    return dict(timestamp=timestamp, time_ns=_parse_iso_ns(timestamp),
                type=event["type"], attributes=attrs)


def _extract_metrics(result):
    metrics = {}
    units_map = result.get("units") if isinstance(result.get("units"), dict) else {}

    def record(name, raw_val, raw_unit=""):
        if len(metrics) >= MAX_METRICS_PER_JOB:
            return
        if not isinstance(name, str) or not name or len(name) > 96:
            return
        if not all(_SAFE_KEY_RE.fullmatch(part) and not _is_sensitive_key(part) for part in name.split(".")):
            return
        unit = _sanitize_unit(raw_unit or units_map.get(name) or
                              _KNOWN_UNITS.get(name, "ms" if name.endswith("_ms") else ""))
        if raw_val is None:
            metrics[name] = (None, unit)
        elif _is_finite_number(raw_val):
            metrics[name] = (float(raw_val) if isinstance(raw_val, float) else raw_val, unit)
        elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            metrics[name] = (None, unit)

    def measure(name, value):
        if isinstance(value, dict):
            record(name, value.get("value", value.get("val")), value.get("unit", ""))
        else:
            record(name, value)

    raw = result.get("metrics")
    if isinstance(raw, dict):
        for key, value in sorted(raw.items()):
            measure(key, value)
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "name" in item:
                measure(item["name"], item)
    for key in sorted(_AGGREGATES.intersection(result)):
        if key not in metrics and not isinstance(result[key], list):
            measure(key, result[key])
    # Compare like-for-like candidates without including calibration inputs,
    # feature vectors, host names or free-form service metadata.
    if result.get("schema") == "DEEPTRAINER.separation/1":
        for row in result.get("candidates", []):
            key = row.get("id", "")
            if not re.fullmatch(r"original|pipeline|sync|route-(?:[0-9]{1,3}|capfit)", key):
                continue
            for field in ("max_tv", "mean_tv", "max_kl", "match_rate", "residual_cut", "predicted_link_ms"):
                if field in row:
                    record(f"{key}.{field}", row[field])
            if "peak_bytes" in row:
                record(f"{key}.peak_memory", row["peak_bytes"], "B")
    if result.get("schema") == "DEEPTRAINER.feature-study/1":
        for row in result.get("features", []):
            if type(row.get("feature")) is int and 0 <= row["feature"] < 1_000_000:
                for field in ("effect", "ablation_effect", "recovery"):
                    if field in row:
                        record(f"feature{row['feature']}.{field}", row[field])
    return metrics


def _inventory_assets(project, job_id, ctx):
    assets_dir = _safe_under(project, "runs", job_id, "assets")
    artifacts = []
    redacted_artifacts = 0
    if not assets_dir.is_dir():
        return artifacts, redacted_artifacts

    for entry in assets_dir.iterdir():
        ctx.check()
        if entry.is_symlink():
            raise ValueError("symlink_rejected: job artifact")
        if (len(artifacts) >= MAX_ARTIFACTS_PER_JOB or not entry.is_file()
                or entry.suffix not in (".json", ".csv", ".ipynb", ".png", ".svg", ".html")):
            redacted_artifacts += 1
            continue
        # Artifact names can contain prompt fragments and local model names.
        checksum = file_sha(entry)
        name = "result.json" if entry.name == "result.json" else "artifact-" + checksum[:16]
        artifacts.append(dict(name=name, size=entry.stat().st_size, sha256=checksum))
    artifacts.sort(key=lambda item: item["name"])
    return artifacts, redacted_artifacts


def _load_validated_job(project, job_id, ctx):
    if not isinstance(job_id, str) or not _HEX32_RE.fullmatch(job_id):
        raise ValueError(f"invalid_job_id: {job_id!r}")
    ctx.check()

    job_path = _safe_under(project, "runs", job_id, "job.json")
    job_data = _read_json_no_follow(job_path, ctx.memory)
    if not isinstance(job_data, dict):
        raise ValueError(f"invalid_job_record: {job_id}")

    if job_data.get("id") != job_id:
        raise ValueError(f"job_id_mismatch: {job_id}")
    if job_data.get("state") != "succeeded":
        raise ValueError(f"job_not_succeeded: {job_id}")

    operation = job_data.get("operation")
    if not isinstance(operation, str) or not _SAFE_OP_RE.fullmatch(operation):
        raise ValueError(f"invalid_job_operation: {job_id}")

    created = job_data.get("created")
    created_ns = _parse_iso_ns(created)

    params = job_data.get("params")
    if not isinstance(params, dict):
        raise ValueError(f"invalid_job_params: {job_id}")

    job_digest = job_data.get("digest")
    if not isinstance(job_digest, str) or not _HEX64_RE.fullmatch(job_digest):
        raise ValueError(f"invalid_job_digest: {job_id}")

    raw_events = job_data.get("events")
    if not isinstance(raw_events, list) or len(raw_events) > MAX_EVENTS_PER_JOB:
        raise ValueError(f"invalid_job_events: {job_id}")
    events = [_sanitize_event(ev) for ev in raw_events]

    if digest({"operation": operation, "params": params}) != job_digest:
        raise ValueError(f"Job request digest mismatch: {job_id}")
    actual_file_sha = job_data.get("sha256")
    if not isinstance(actual_file_sha, str) or not _HEX64_RE.fullmatch(actual_file_sha):
        raise ValueError(f"Missing job checksum: {job_id}")
    result_path = _safe_under(project, "runs", job_id, "assets", "result.json")
    result_data = _read_json_no_follow(result_path, ctx.memory, actual_file_sha)
    if not isinstance(result_data, dict):
        raise ValueError(f"invalid_job_result: {job_id}")
    actual_result_digest = digest(result_data)
    revision = result_data.get("revision")
    if not isinstance(revision, str) or not re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}", revision):
        revision = None

    permitted_inputs, seeds, redacted_param_count = _sanitize_params(params)
    params_digest = digest(params)
    metrics = _extract_metrics(result_data)
    artifacts, redacted_artifact_count = _inventory_assets(project, job_id, ctx)

    return {
        "id": job_id,
        "state": "succeeded",
        "operation": operation,
        "created": created,
        "created_ns": created_ns,
        "digest": job_digest,
        "revision": revision,
        "version": _sanitize_short_str(job_data.get("version")),
        "result_digest": actual_result_digest,
        "sha256": actual_file_sha,
        "params_digest": params_digest,
        "permitted_inputs": permitted_inputs,
        "seeds": seeds,
        "redacted_params": redacted_param_count,
        "redacted_artifacts": redacted_artifact_count,
        "metrics": metrics,
        "events": events,
        "artifacts": artifacts,
    }


def _validate_job_ids(p):
    if not isinstance(p, dict):
        raise ValueError("invalid_params: expected object")
    jobs = p.get("jobs")
    if not isinstance(jobs, list) or not jobs or len(jobs) > MAX_JOBS:
        raise ValueError("invalid_jobs: expected non-empty list of job ids")
    result = []
    seen = set()
    for job_id in jobs:
        if not isinstance(job_id, str) or not _HEX32_RE.fullmatch(job_id):
            raise ValueError(f"invalid_job_id: {job_id!r}")
        if job_id in seen:
            raise ValueError("Duplicate job ID")
        seen.add(job_id)
        result.append(job_id)
    return result


def _job_public_summary(job):
    return {
        "id": job["id"],
        "operation": job["operation"],
        "created": job["created"],
        "state": job["state"],
        "digest": job["digest"],
        "revision": job["revision"],
        "version": job["version"],
        "result_digest": job["result_digest"],
        "sha256": job["sha256"],
        "params_digest": job["params_digest"],
        "permitted_inputs": job["permitted_inputs"],
        "seeds": job["seeds"],
        "redacted_params": job["redacted_params"],
        "metric_count": len(job["metrics"]),
        "event_count": len(job["events"]),
        "artifact_count": len(job["artifacts"]),
        "artifact_digest": digest(job["artifacts"]),
    }


def _compare_jobs(loaded_jobs, baseline_id, metric_filter=None):
    by_id = {job["id"]: job for job in loaded_jobs}
    if baseline_id not in by_id:
        raise ValueError(f"invalid_baseline: {baseline_id}")

    all_names = set()
    for job in loaded_jobs:
        all_names.update(job["metrics"].keys())

    if metric_filter is not None:
        all_names = all_names.intersection(metric_filter)

    if len(loaded_jobs) * len(all_names) > MAX_METRIC_ROWS:
        raise ValueError("Select fewer runs or filter the metrics to compare")
    sorted_names = sorted(all_names)
    baseline_job = by_id[baseline_id]

    rows = []
    missing = []
    unit_mismatches = []

    for name in sorted_names:
        base_entry = baseline_job["metrics"].get(name)
        base_val = base_entry[0] if base_entry is not None else None
        base_unit = base_entry[1] if base_entry is not None else ""

        fallback_unit = base_unit
        if not fallback_unit:
            for job in loaded_jobs:
                entry = job["metrics"].get(name)
                if entry is not None and entry[1]:
                    fallback_unit = entry[1]
                    break

        for job in loaded_jobs:
            entry = job["metrics"].get(name)
            if entry is None or entry[0] is None:
                unit = entry[1] if (entry is not None and entry[1]) else fallback_unit
                rows.append({
                    "name": name,
                    "job": job["id"],
                    "value": None,
                    "unit": unit,
                    "delta": None,
                })
                missing.append({"name": name, "job": job["id"]})
                continue

            val, unit = entry
            delta = None
            if base_val is not None:
                if unit == base_unit:
                    diff = float(val) - float(base_val)
                    delta = diff if math.isfinite(diff) else None
                else:
                    unit_mismatches.append({
                        "name": name,
                        "baseline_unit": base_unit,
                        "job": job["id"],
                        "unit": unit,
                    })
            rows.append({
                "name": name,
                "job": job["id"],
                "value": val,
                "unit": unit,
                "delta": delta,
            })

    job_summaries = [_job_public_summary(job) for job in loaded_jobs]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "baseline": baseline_id,
        "jobs": job_summaries,
        "metrics": rows,
        "missing": missing[:MAX_METRIC_ROWS],
        "unit_mismatches": unit_mismatches[:MAX_METRIC_ROWS],
    }
    payload["digest"] = digest(payload)
    return payload


def _otlp_attr(key, val):
    if isinstance(val, bool):
        return {"key": key, "value": {"boolValue": val}}
    if isinstance(val, int):
        return {"key": key, "value": {"intValue": str(val)}}
    if isinstance(val, float) and math.isfinite(val):
        return {"key": key, "value": {"doubleValue": val}}
    if isinstance(val, str):
        return {"key": key, "value": {"stringValue": val}}
    return None


def _span_id_for(*parts):
    raw = "|".join(str(x) for x in parts).encode("utf-8")
    cand = hashlib.sha256(b"DEEPTRAINER.span/1\0" + raw).hexdigest()[:16]
    return cand if cand != "0" * 16 else "0000000000000001"


def _trace_id_for(job_id):
    if _HEX32_RE.fullmatch(job_id) and job_id != "0" * 32:
        return job_id
    cand = hashlib.sha256(b"DEEPTRAINER.trace/1\0" + job_id.encode("utf-8")).hexdigest()[:32]
    return cand if cand != "0" * 32 else "0" * 31 + "1"


def _build_otlp_payload(loaded_jobs, experiment):
    spans = []
    job_span_count = 0
    stage_span_count = 0

    for job in loaded_jobs:
        trace_id = _trace_id_for(job["id"])
        parent_span_id = _span_id_for("job", job["id"])
        events = job["events"]

        start_ns = job["created_ns"]
        end_ns = start_ns
        if events:
            ev_times = [ev["time_ns"] for ev in events]
            start_ns = min(start_ns, min(ev_times))
            end_ns = max(end_ns, max(ev_times))

        parent_attrs = []
        for k, v in (
            ("deeptrainer.job_id", job["id"]),
            ("deeptrainer.operation", job["operation"]),
            ("deeptrainer.state", job["state"]),
            ("deeptrainer.digest", job["digest"]),
            ("deeptrainer.result_digest", job["result_digest"]),
            ("deeptrainer.sha256", job["sha256"]),
            ("deeptrainer.params_digest", job["params_digest"]),
            ("deeptrainer.metric_count", len(job["metrics"])),
            ("deeptrainer.event_count", len(events)),
            ("deeptrainer.redacted", True),
        ):
            attr = _otlp_attr(k, v)
            if attr is not None:
                parent_attrs.append(attr)

        for k, v in sorted(job["permitted_inputs"].items()):
            if isinstance(v, list):
                continue
            attr = _otlp_attr(f"deeptrainer.input.{k}", v)
            if attr is not None:
                parent_attrs.append(attr)

        for m_name, (m_val, m_unit) in sorted(job["metrics"].items()):
            if m_val is not None:
                attr = _otlp_attr(f"deeptrainer.metric.{m_name}", float(m_val))
                if attr is not None:
                    parent_attrs.append(attr)
                if m_unit:
                    u_attr = _otlp_attr(f"deeptrainer.metric_unit.{m_name}", m_unit)
                    if u_attr is not None:
                        parent_attrs.append(u_attr)

        otlp_events = []
        for ev in events:
            ev_attrs = []
            for k, v in sorted(ev["attributes"].items()):
                attr = _otlp_attr(f"deeptrainer.event.{k}", v)
                if attr is not None:
                    ev_attrs.append(attr)
            otlp_events.append({
                "timeUnixNano": str(ev["time_ns"]),
                "name": ev["type"],
                "attributes": ev_attrs,
            })

        spans.append({
            "traceId": trace_id,
            "spanId": parent_span_id,
            "name": f"deeptrainer.job.{job['operation']}",
            "kind": 1,
            "startTimeUnixNano": str(start_ns),
            "endTimeUnixNano": str(max(end_ns, start_ns)),
            "attributes": parent_attrs,
            "events": otlp_events,
            "status": {"code": 1},
        })
        job_span_count += 1

        # A native event marks the start of a state. The next event ends it.
        # The terminal state already supplies the job span's end and status.
        for idx, (ev, following) in enumerate(zip(events, events[1:])):
            stage = ev["type"]
            spans.append({
                "traceId": trace_id,
                "spanId": _span_id_for("stage", job["id"], idx, stage),
                "parentSpanId": parent_span_id,
                "name": f"deeptrainer.stage.{stage}",
                "kind": 1,
                "startTimeUnixNano": str(ev["time_ns"]),
                "endTimeUnixNano": str(max(ev["time_ns"], following["time_ns"])),
                "attributes": [_otlp_attr("deeptrainer.job_id", job["id"]),
                               _otlp_attr("deeptrainer.stage", stage), _otlp_attr("deeptrainer.sequence", idx + 1)],
                "status": {"code": 1},
            })
            stage_span_count += 1

    payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "deeptrainer"}},
                        {"key": "service.version", "value": {"stringValue": VERSION}},
                        {"key": "deeptrainer.experiment", "value": {"stringValue": experiment}},
                        {"key": "deeptrainer.redacted", "value": {"boolValue": True}},
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {
                            "name": "deeptrainer.studies",
                            "version": VERSION,
                        },
                        "spans": spans,
                    }
                ],
            }
        ]
    }
    counts = {
        "total_spans": len(spans),
        "job_spans": job_span_count,
        "stage_spans": stage_span_count,
    }
    return payload, counts


def _to_source_lines(text):
    lines = text.splitlines(keepends=True)
    return lines if lines else [""]


def _build_notebook(manifest_preview, comparison, otlp_doc):
    embedded_blob = json.dumps(
        {
            "manifest_preview": manifest_preview,
            "comparison": comparison,
            "spans": otlp_doc,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    job_ids = [j["id"] for j in comparison.get("jobs", [])]

    md_text = (
        "# DeepTrainer Portable Study Report\n\n"
        f"This report uses schema `{BUNDLE_SCHEMA_VERSION}`. "
        f"Changes are relative to job `{comparison['baseline']}`.\n\n"
        f"## Selected jobs ({len(job_ids)})\n\n" + "".join(f"- `{jid}`\n" for jid in job_ids)
        + "\nThe report includes selected controls and measurements. "
        "It excludes raw prompts, credentials, model weights and local paths.\n"
    )

    cell_load = (
        "import hashlib\n"
        "import json\n"
        "from pathlib import Path\n\n"
        f"EMBEDDED_STUDY = json.loads({embedded_blob!r})\n"
        "BASE_DIR = Path.cwd()\n"
        "manifest_path = BASE_DIR / 'manifest.json'\n"
        "if manifest_path.is_file():\n"
        "    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))\n"
        "    expected = {'comparison.json', 'telemetry/spans.json', 'notebook.ipynb'}\n"
        "    expected.update('runs/' + job['id'] + '/summary.json' "
        "for job in EMBEDDED_STUDY['comparison']['jobs'])\n"
        "    if {entry['path'] for entry in manifest.get('files', [])} != expected:\n"
        "        raise ValueError('Unexpected study file inventory')\n"
        "    verified_files = 0\n"
        "    for entry in manifest.get('files', []):\n"
        "        rel = entry['path']\n"
        "        if rel == 'notebook.ipynb':\n"
        "            continue\n"
        "        target = (BASE_DIR / rel).resolve()\n"
        "        if not target.is_relative_to(BASE_DIR):\n"
        "            raise ValueError('Study file escaped its bundle')\n"
        "        actual = hashlib.sha256(target.read_bytes()).hexdigest()\n"
        "        if actual != entry['sha256']:\n"
        "            raise ValueError(f'Checksum mismatch for {rel}')\n"
        "        verified_files += 1\n"
        "    comparison = json.loads((BASE_DIR / 'comparison.json').read_text(encoding='utf-8'))\n"
        "    spans_doc = json.loads((BASE_DIR / 'telemetry' / 'spans.json').read_text(encoding='utf-8'))\n"
        "    if comparison != EMBEDDED_STUDY['comparison'] or spans_doc != EMBEDDED_STUDY['spans']:\n"
        "        raise ValueError('Saved data differs from the original notebook')\n"
        "    SOURCE_MODE = 'bundle_files'\n"
        "else:\n"
        "    manifest = EMBEDDED_STUDY['manifest_preview']\n"
        "    comparison = EMBEDDED_STUDY['comparison']\n"
        "    spans_doc = EMBEDDED_STUDY['spans']\n"
        "    verified_files = 0\n"
        "    SOURCE_MODE = 'embedded'\n\n"
        "print(f'Loaded study ({SOURCE_MODE}): {len(comparison.get(\"jobs\", []))} jobs, {verified_files} sibling files verified')\n"
    )

    cell_metrics = (
        "from collections import defaultdict\n\n"
        "by_metric = defaultdict(list)\n"
        "for row in comparison.get('metrics', []):\n"
        "    by_metric[row['name']].append(row)\n\n"
        "METRICS_SUMMARY = {}\n"
        "TABLE_ROWS = []\n"
        "for name in sorted(by_metric):\n"
        "    rows = by_metric[name]\n"
        "    values = [r['value'] for r in rows if isinstance(r.get('value'), (int, float)) and not isinstance(r.get('value'), bool)]\n"
        "    units = sorted({r.get('unit', '') for r in rows if r.get('unit')})\n"
        "    METRICS_SUMMARY[name] = {\n"
        "        'count': len(values),\n"
        "        'missing': len(rows) - len(values),\n"
        "        'min': min(values) if values else None,\n"
        "        'max': max(values) if values else None,\n"
        "        'units': units,\n"
        "    }\n"
        "    for r in rows:\n"
        "        TABLE_ROWS.append((name, r['job'][:8], r.get('value'), r.get('unit', ''), r.get('delta')))\n\n"
        "print(f'Metrics summarized: {len(METRICS_SUMMARY)}, rows: {len(TABLE_ROWS)}')\n"
        "for item in TABLE_ROWS[:25]:\n"
        "    print(f'  {item[0]} | {item[1]} | value={item[2]} {item[3]} | delta={item[4]}')\n"
    )

    cell_spans = (
        "all_spans = []\n"
        "for rs in spans_doc.get('resourceSpans', []):\n"
        "    for ss in rs.get('scopeSpans', []):\n"
        "        all_spans.extend(ss.get('spans', []))\n\n"
        "job_spans = [s for s in all_spans if not s.get('parentSpanId')]\n"
        "stage_spans = [s for s in all_spans if s.get('parentSpanId')]\n"
        "SPAN_SUMMARY = {\n"
        "    'total_spans': len(all_spans),\n"
        "    'job_spans': len(job_spans),\n"
        "    'stage_spans': len(stage_spans),\n"
        "}\n"
        "print(f\"Spans: total={SPAN_SUMMARY['total_spans']} job={SPAN_SUMMARY['job_spans']} stage={SPAN_SUMMARY['stage_spans']}\")\n"
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}",
            },
        },
        "cells": [
            {
                "id": "deeptrainer-overview",
                "cell_type": "markdown",
                "metadata": {},
                "source": _to_source_lines(md_text),
            },
            {
                "id": "deeptrainer-load-verify",
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": _to_source_lines(cell_load),
            },
            {
                "id": "deeptrainer-metrics",
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": _to_source_lines(cell_metrics),
            },
            {
                "id": "deeptrainer-telemetry",
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": _to_source_lines(cell_spans),
            },
        ],
    }


def _bounded_result(result, ctx):
    encoded = canonical(result)
    guard(len(encoded), min(ctx.memory, MAX_RESULT_BYTES))
    return result


def _write_budgeted_json(path, value, ctx, written_total):
    encoded = canonical(value)
    next_total = written_total + len(encoded)
    guard(next_total, ctx.disk)
    atomic_json(path, value)
    return next_total, len(encoded)


def _resolve_bundle_dir(project, raw_bundle):
    if not isinstance(raw_bundle, str) or not raw_bundle:
        raise ValueError("Select a project study bundle")
    parts = Path(raw_bundle).parts
    if (len(parts) != 4 or parts[0] != "runs" or not _HEX32_RE.fullmatch(parts[1])
            or parts[2:] != ("assets", "bundle")):
        raise ValueError("Select a project bundle at runs/<job ID>/assets/bundle")
    return _safe_under(project, *parts)


def _validate_operator_url(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("missing_operator_destination")
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"disallowed_destination_scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("disallowed_destination_credentials")
    host = parsed.hostname
    if not host:
        raise ValueError("invalid_destination_host")
    if parsed.scheme == "http":
        is_loopback = host.lower() == "localhost"
        if not is_loopback:
            try:
                is_loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                is_loopback = False
        if not is_loopback:
            raise ValueError("disallowed_destination: http allowed only for loopback")

    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _tracking_destination(params, backend):
    online = params.get("online", False)
    if not isinstance(online, bool):
        raise ValueError("Online must be a boolean")
    destination = params.get("destination")
    if not online:
        if destination:
            raise ValueError("Remove the destination for offline tracking")
        return None
    # An approved request names the exact operator-configured destination. An
    # environment change invalidates that request instead of redirecting it.
    names = {"otlp": ("DEEPTRAINER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"),
             "mlflow": ("DEEPTRAINER_MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_URI"),
             "wandb": ("DEEPTRAINER_WANDB_BASE_URL", "WANDB_BASE_URL")}
    configured = next((os.getenv(k) for k in names[backend] if os.getenv(k)), None)
    if not configured or _validate_operator_url(configured) != destination:
        raise ValueError(f"Destination must match {names[backend][0]} exactly")
    return destination


def _parse_otlp_headers(raw_headers):
    headers = {}
    if not raw_headers:
        return headers
    for pair in raw_headers.split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        key = urllib.parse.unquote(k.strip())
        val = urllib.parse.unquote(v.strip())
        if key and "\r" not in key and "\n" not in key and "\r" not in val and "\n" not in val:
            headers[key] = val
    return headers


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, "redirects_disallowed", headers, fp
        )


@contextmanager
def _scoped_env(updates):
    previous = {}
    for key, val in updates.items():
        previous[key] = os.environ.get(key)
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val
    try:
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _sanitize_error_text(text):
    clean = str(text).replace("\r", " ").replace("\n", " ").strip()
    clean = _SECRET_VALUE_RE.sub("[REDACTED]", clean)
    return clean[:MAX_ERROR_LEN]


def _mlflow_key(name):
    cleaned = _SAFE_MLFLOW_KEY_RE.sub("_", str(name)).strip()
    return (cleaned or "key")[:250]


def _write_sanitized_job_artifacts(loaded_jobs, out_dir, ctx):
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    paths = {}
    for job in loaded_jobs:
        ctx.check()
        summary = {
            "schema_version": SCHEMA_VERSION,
            "job": _job_public_summary(job),
            "metrics": {
                k: {"value": v, "unit": u}
                for k, (v, u) in sorted(job["metrics"].items())
            },
            "artifacts": job["artifacts"],
        }
        target = out_dir / f"{job['id']}_summary.json"
        written, _ = _write_budgeted_json(target, summary, ctx, written)
        paths[job["id"]] = target
    return paths, written


def _track_mlflow(loaded_jobs, experiment, destination, ctx, artifact_paths):
    if destination:
        tracking_uri = dest_label = destination
    else:
        store_dir = Path(ctx.work) / "mlflow"
        store_dir.mkdir(parents=True, exist_ok=True)
        tracking_uri = store_dir.resolve().as_uri()
        dest_label = str(store_dir)

    try:
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError("backend_unavailable: mlflow is not installed") from exc

    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    exp = client.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp is not None else client.create_experiment(experiment)

    runs = []
    failed = []
    total = len(loaded_jobs)
    for idx, job in enumerate(loaded_jobs):
        ctx.check()
        ctx.progress(0.25 + 0.7 * (idx / max(total, 1)), f"Tracking {job['id'][:8]} in mlflow")
        run_id = None
        try:
            tags = {
                "deeptrainer.job_id": job["id"],
                "deeptrainer.operation": job["operation"],
                "deeptrainer.digest": job["digest"],
                "deeptrainer.result_digest": job["result_digest"],
                "deeptrainer.params_digest": job["params_digest"],
                "deeptrainer.version": VERSION,
                "deeptrainer.redacted": "true",
            }
            run = client.create_run(
                experiment_id=exp_id,
                run_name=f"{job['operation']}-{job['id'][:8]}",
                tags=tags,
            )
            run_id = run.info.run_id

            params_logged = 0
            for k, v in sorted(job["permitted_inputs"].items()):
                if isinstance(v, list):
                    val_str = ",".join(str(x) for x in v)
                else:
                    val_str = str(v)
                client.log_param(run_id, _mlflow_key(k), val_str[:250])
                params_logged += 1

            metrics_logged = 0
            for m_name, (m_val, _) in sorted(job["metrics"].items()):
                if m_val is not None:
                    client.log_metric(run_id, _mlflow_key(m_name), float(m_val))
                    metrics_logged += 1

            client.log_artifact(run_id, str(artifact_paths[job["id"]]), artifact_path="sanitized")
            client.set_terminated(run_id, status="FINISHED")
            runs.append({
                "job": job["id"],
                "run_id": str(run_id),
                "status": "succeeded",
                "params_logged": params_logged,
                "metrics_logged": metrics_logged,
                "artifacts_logged": 1,
            })
        except Exception as exc:
            if run_id is not None:
                try:
                    client.set_terminated(run_id, status="FAILED")
                except Exception:
                    pass
            failed.append({
                "job": job["id"],
                "error": _sanitize_error_text(exc),
            })

    if not runs and failed:
        raise RuntimeError(f"mlflow_tracking_failed: {failed[0]['error']}")

    return {
        "schema_version": SCHEMA_VERSION,
        "backend": "mlflow",
        "mode": "online" if destination else "offline",
        "experiment": experiment,
        "experiment_id": str(exp_id),
        "destination": dest_label,
        "runs": runs,
        "failed": failed,
        "partial_failure": bool(failed),
        "ok": not failed,
    }


def _track_wandb(loaded_jobs, experiment, destination, ctx, artifact_paths):
    wandb_dir = Path(ctx.work) / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)

    env_updates = {
        "WANDB_DIR": str(wandb_dir),
        "WANDB_CACHE_DIR": str(wandb_dir / "cache"),
        "WANDB_DATA_DIR": str(wandb_dir / "data"),
        "WANDB_CONFIG_DIR": str(wandb_dir / "config"),
        "WANDB_SILENT": "true",
        "WANDB_DISABLE_GIT": "true",
        "WANDB_DISABLE_CODE": "true",
        "WANDB_CONSOLE": "off",
    }

    if destination:
        base_url = dest_label = destination
        env_updates["WANDB_MODE"] = "online"
        env_updates["WANDB_BASE_URL"] = base_url
        entity = os.environ.get("DEEPTRAINER_WANDB_ENTITY") or os.environ.get("WANDB_ENTITY")
        mode = "online"
    else:
        env_updates["WANDB_MODE"] = "offline"
        dest_label = str(wandb_dir)
        entity = None
        mode = "offline"

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("backend_unavailable: wandb is not installed") from exc

    runs = []
    failed = []
    total = len(loaded_jobs)

    with _scoped_env(env_updates):
        for idx, job in enumerate(loaded_jobs):
            ctx.check()
            ctx.progress(0.25 + 0.7 * (idx / max(total, 1)), f"Tracking {job['id'][:8]} in wandb")
            run = None
            try:
                config = {
                    "deeptrainer_job_id": job["id"],
                    "deeptrainer_operation": job["operation"],
                    "deeptrainer_digest": job["digest"],
                    "deeptrainer_result_digest": job["result_digest"],
                    "deeptrainer_params_digest": job["params_digest"],
                    "deeptrainer_version": VERSION,
                    "deeptrainer_redacted": True,
                    "seeds": job["seeds"],
                    "permitted_inputs": job["permitted_inputs"],
                }
                init_kwargs = {
                    "project": experiment,
                    "name": f"{job['operation']}-{job['id'][:8]}",
                    "mode": mode,
                    "dir": str(wandb_dir),
                    "config": config,
                    "tags": ["deeptrainer", job["operation"], "redacted"],
                    "reinit": "finish_previous",
                    "settings": wandb.Settings(disable_git=True, disable_code=True, save_code=False,
                                               x_disable_meta=True, x_disable_stats=True,
                                               x_disable_machine_info=True, console="off",
                                               **({"base_url": destination} if destination else {})),
                }
                if entity:
                    init_kwargs["entity"] = entity
                run = wandb.init(**init_kwargs)

                numeric_metrics = {
                    k: float(v)
                    for k, (v, _) in sorted(job["metrics"].items())
                    if v is not None
                }
                if numeric_metrics:
                    run.log(numeric_metrics)

                artifact = wandb.Artifact(name=f"deeptrainer-{job['id'][:12]}", type="study-summary")
                artifact.add_file(str(artifact_paths[job["id"]]), name="summary.json")
                run.log_artifact(artifact)

                run_id = str(run.id)
                run.finish()
                run = None
                runs.append({
                    "job": job["id"],
                    "run_id": run_id,
                    "status": "succeeded",
                    "params_logged": len(job["permitted_inputs"]),
                    "metrics_logged": len(numeric_metrics),
                    "artifacts_logged": 1,
                })
            except Exception as exc:
                failed.append({
                    "job": job["id"],
                    "error": _sanitize_error_text(exc),
                })
            finally:
                if run is not None:
                    try:
                        run.finish(exit_code=1)
                    except Exception:
                        pass

    if not runs and failed:
        raise RuntimeError(f"wandb_tracking_failed: {failed[0]['error']}")

    return {
        "schema_version": SCHEMA_VERSION,
        "backend": "wandb",
        "mode": mode,
        "experiment": experiment,
        "destination": dest_label,
        "runs": runs,
        "failed": failed,
        "partial_failure": bool(failed),
        "ok": not failed,
    }


def _track_otlp(loaded_jobs, experiment, destination, ctx):
    otlp_doc, counts = _build_otlp_payload(loaded_jobs, experiment)
    spans_path = Path(ctx.work) / "otlp_spans.json"
    _write_budgeted_json(spans_path, otlp_doc, ctx, 0)

    if not destination:
        return {
            "schema_version": SCHEMA_VERSION,
            "backend": "otlp",
            "mode": "offline",
            "experiment": experiment,
            "destination": str(spans_path),
            "spans_file": str(spans_path),
            "delivered": False,
            "total_spans": counts["total_spans"],
            "job_spans": counts["job_spans"],
            "stage_spans": counts["stage_spans"],
            "accepted_spans": 0,
            "rejected_spans": 0,
            "partial_failure": False,
            "ok": True,
        }

    endpoint_url = safe_dest = destination
    payload_bytes = canonical(otlp_doc)
    guard(len(payload_bytes), ctx.memory)

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    raw_hdrs = (
        os.environ.get("OTEL_EXPORTER_OTLP_TRACES_HEADERS")
        or os.environ.get("OTEL_EXPORTER_OTLP_HEADERS")
        or ""
    )
    for k, v in _parse_otlp_headers(raw_hdrs).items():
        if k.lower() not in ("content-type", "content-length", "host"):
            headers[k] = v

    ctx.check()
    ctx.progress(0.6, "Delivering OTLP spans")

    req = urllib.request.Request(endpoint_url, data=payload_bytes, headers=headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirectHandler(), urllib.request.ProxyHandler({}))

    try:
        with opener.open(req, timeout=OTLP_TIMEOUT_SECONDS) as resp:
            http_status = int(getattr(resp, "status", resp.getcode()))
            body = resp.read(MAX_OTLP_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"otlp_delivery_failed: HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise RuntimeError(f"otlp_delivery_failed: {_sanitize_error_text(exc)}") from exc

    if len(body) > MAX_OTLP_RESPONSE_BYTES:
        raise RuntimeError("otlp_delivery_failed: response_too_large")
    if not 200 <= http_status < 300:
        raise RuntimeError(f"otlp_delivery_failed: HTTP {http_status}")

    try:
        reply = json.loads(body) if body.strip() else {}
        if not isinstance(reply, dict) or set(reply) - {"partialSuccess", "partial_success"}:
            raise ValueError
        partial = reply.get("partialSuccess", reply.get("partial_success", {}))
        if not isinstance(partial, dict):
            raise ValueError
        rejected = partial.get("rejectedSpans", partial.get("rejected_spans", 0))
        if not re.fullmatch(r"[0-9]+", str(rejected)) or int(rejected) > counts["total_spans"]:
            raise ValueError
        rejected_spans = int(rejected)
        error_message = _sanitize_error_text(partial.get("errorMessage", partial.get("error_message", "")))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("otlp_delivery_failed: invalid collector response") from exc

    partial_failure = rejected_spans > 0 or bool(error_message)
    accepted_spans = max(0, counts["total_spans"] - rejected_spans)

    return {
        "schema_version": SCHEMA_VERSION,
        "backend": "otlp",
        "mode": "online",
        "experiment": experiment,
        "destination": safe_dest,
        "spans_file": str(spans_path),
        "delivered": not partial_failure,
        "http_status": http_status,
        "total_spans": counts["total_spans"],
        "job_spans": counts["job_spans"],
        "stage_spans": counts["stage_spans"],
        "accepted_spans": accepted_spans,
        "rejected_spans": rejected_spans,
        "partial_failure": partial_failure,
        "error_message": error_message,
        "ok": not partial_failure,
    }


def study_compare(p, ctx):
    ctx.check()
    ctx.progress(0.0, "Validating comparison request")
    project = _project_root(ctx)
    job_ids = _validate_job_ids(p)

    baseline = p.get("baseline") or job_ids[0]
    if baseline not in job_ids:
        raise ValueError("invalid_baseline: must be included in jobs")

    metric_filter = None
    if p.get("metrics") not in (None, []):
        raw_filter = p["metrics"]
        if not isinstance(raw_filter, list) or len(raw_filter) > MAX_METRICS_PER_JOB:
            raise ValueError("invalid_metrics_filter")
        if not all(isinstance(m, str) and m for m in raw_filter):
            raise ValueError("invalid_metrics_filter")
        metric_filter = set(raw_filter)

    loaded = []
    for idx, jid in enumerate(job_ids):
        ctx.progress(0.1 + 0.7 * (idx / len(job_ids)), f"Loading job {jid[:8]}")
        loaded.append(_load_validated_job(project, jid, ctx))

    ctx.check()
    ctx.progress(0.85, "Comparing metrics")
    comparison = _compare_jobs(loaded, baseline, metric_filter=metric_filter)
    _write_budgeted_json(Path(ctx.work) / "comparison.json", comparison, ctx, 0)
    ctx.progress(1.0, "Comparison complete")
    return _bounded_result(comparison, ctx)


def study_export(p, ctx):
    ctx.check()
    ctx.progress(0.0, "Validating export request")
    project = _project_root(ctx)
    job_ids = _validate_job_ids(p)

    experiment = p.get("experiment", "DeepTrainer")
    if not isinstance(experiment, str) or not _SAFE_EXP_RE.fullmatch(experiment):
        raise ValueError("invalid_experiment_name")

    loaded = []
    for idx, jid in enumerate(job_ids):
        ctx.progress(0.05 + 0.45 * (idx / len(job_ids)), f"Validating job {jid[:8]}")
        loaded.append(_load_validated_job(project, jid, ctx))

    ctx.check()
    ctx.progress(0.55, "Building redacted bundle")
    comparison = _compare_jobs(loaded, loaded[0]["id"])
    otlp_doc, span_counts = _build_otlp_payload(loaded, experiment)

    bundle_dir = Path(ctx.work) / "bundle"
    bundle_dir.mkdir()
    written_total = 0
    written_paths = []

    def record_file(rel_posix, obj):
        nonlocal written_total
        target = bundle_dir / rel_posix
        written_total, size = _write_budgeted_json(target, obj, ctx, written_total)
        written_paths.append((rel_posix, target, size))

    record_file("comparison.json", comparison)
    record_file("telemetry/spans.json", otlp_doc)

    manifest_jobs = []
    manifest_artifacts = []
    all_seeds = {}
    permitted_inputs_map = {}
    redacted_counts = {}

    for job in loaded:
        ctx.check()
        job_record = {
            "id": job["id"],
            "operation": job["operation"],
            "created": job["created"],
            "state": job["state"],
            "digest": job["digest"],
            "result_digest": job["result_digest"],
            "sha256": job["sha256"],
            "params_digest": job["params_digest"],
            "permitted_inputs": job["permitted_inputs"],
            "seeds": job["seeds"],
            "redacted_params": job["redacted_params"],
            "redacted_artifacts": job["redacted_artifacts"],
            "metrics": {
                k: {"value": v, "unit": u}
                for k, (v, u) in sorted(job["metrics"].items())
            },
            "events": [
                {
                    "timestamp": ev["timestamp"],
                    "type": ev["type"],
                    "attributes": ev["attributes"],
                }
                for ev in job["events"]
            ],
            "artifacts": job["artifacts"],
        }
        record_file(f"runs/{job['id']}/summary.json", job_record)
        manifest_jobs.append(_job_public_summary(job))
        all_seeds[job["id"]] = job["seeds"]
        permitted_inputs_map[job["id"]] = job["permitted_inputs"]
        redacted_counts[job["id"]] = job["redacted_params"]
        for art in job["artifacts"]:
            manifest_artifacts.append({
                "job": job["id"],
                "name": art["name"],
                "size": art["size"],
                "sha256": art["sha256"],
            })

    study_created = max(job["created"] for job in loaded)
    manifest_body = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "deeptrainer_version": VERSION,
        "experiment": experiment,
        "created": study_created,
        "revisions": {
            "deeptrainer": VERSION,
            "schema": BUNDLE_SCHEMA_VERSION,
            "operations": {job["id"]: job["operation"] for job in loaded},
            "job_digests": {job["id"]: job["digest"] for job in loaded},
            "models": {job["id"]: job["revision"] for job in loaded if job["revision"]},
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "machine": platform.machine(),
        },
        "seeds": all_seeds,
        "permitted_inputs": permitted_inputs_map,
        "redaction": {
            "policy": "allowlist+denylist/1",
            "raw_params_exported": False,
            "secrets_exported": False,
            "private_model_data_exported": False,
            "redacted_param_counts": redacted_counts,
        },
        "jobs": manifest_jobs,
        "artifacts": manifest_artifacts,
        "telemetry": span_counts,
    }

    ctx.progress(0.75, "Generating portable notebook")
    notebook_doc = _build_notebook(manifest_body, comparison, otlp_doc)
    record_file("notebook.ipynb", notebook_doc)

    bundle_files = []
    for rel_posix, path_obj, size in sorted(written_paths, key=lambda item: item[0]):
        bundle_files.append({
            "path": rel_posix,
            "size": size,
            "sha256": file_sha(path_obj),
        })
    manifest_body["files"] = bundle_files
    manifest = dict(manifest_body)
    manifest["bundle_digest"] = digest(manifest_body)

    manifest_path = bundle_dir / "manifest.json"
    written_total, _ = _write_budgeted_json(manifest_path, manifest, ctx, written_total)

    ctx.progress(1.0, "Export complete")
    result = {
        "schema_version": SCHEMA_VERSION,
        "bundle": bundle_dir.relative_to(project).as_posix(),
        "manifest": manifest_path.relative_to(project).as_posix(),
        "notebook": (bundle_dir / "notebook.ipynb").relative_to(project).as_posix(),
        "spans": (bundle_dir / "telemetry" / "spans.json").relative_to(project).as_posix(),
        "bundle_digest": manifest["bundle_digest"],
        "jobs": [job["id"] for job in loaded],
        "file_count": len(bundle_files) + 1,
        "total_bytes": written_total,
        "redacted_param_counts": redacted_counts,
    }
    return _bounded_result(result, ctx)


def study_verify(p, ctx):
    """Reopen only a committed project export. Never execute supplied notebook code."""
    ctx.check()
    project = _project_root(ctx)
    bundle_dir = _resolve_bundle_dir(project, p.get("bundle"))
    export_id = bundle_dir.parents[1].name
    ctx.progress(0., "Checking the saved export record")
    record = _safe_under(project, "runs", export_id, "job.json")
    job = _read_json_no_follow(record, ctx.memory)
    if (job.get("id") != export_id or job.get("operation") != "study_export"
            or job.get("state") != "succeeded" or not _HEX64_RE.fullmatch(str(job.get("sha256")))
            or job.get("digest") != digest(dict(operation="study_export", params=job.get("params")))):
        raise ValueError("A completed study export is required")
    saved = _read_json_no_follow(_safe_under(project, "runs", export_id, "assets", "result.json"),
                                 ctx.memory, job["sha256"])
    jobs = _validate_job_ids(job["params"])
    if saved.get("jobs") != jobs or saved.get("bundle") != p["bundle"]:
        raise ValueError("Study does not match the approved export")
    result = dict(schema_version=SCHEMA_VERSION, bundle=p["bundle"], jobs=jobs, checked_files=0,
                  failed_files=[], errors=[], drift_detected=False, project_drift=[], valid=False,
                  bundle_digest=saved["bundle_digest"])
    manifest_path = _safe_under(bundle_dir, "manifest.json")
    try:
        manifest = _read_json_no_follow(manifest_path, ctx.memory)
        recorded = manifest.pop("bundle_digest")
        if (recorded != saved["bundle_digest"] or digest(manifest) != recorded
                or manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION):
            raise ValueError("Manifest digest mismatch")
    except (KeyError, TypeError, ValueError, OSError):
        result["errors"].append("Invalid or changed bundle manifest")
        result["failed_files"].append("manifest.json")
        return result

    expected = {"comparison.json", "telemetry/spans.json", "notebook.ipynb"}
    expected.update(f"runs/{jid}/summary.json" for jid in jobs)
    files = {entry["path"]: entry for entry in manifest["files"]}
    if set(files) != expected or len(manifest["files"]) != len(expected) or len(files) > MAX_BUNDLE_FILES:
        raise ValueError("Invalid study file inventory")
    for idx, (rel, entry) in enumerate(files.items()):
        ctx.check()
        ctx.progress(0.1 + 0.55 * idx / len(files), "Checking exported files")
        try:
            path = _safe_under(bundle_dir, *rel.split("/"))
            if not path.is_file() or path.stat().st_size != entry["size"] or file_sha(path) != entry["sha256"]:
                raise ValueError("Checksum mismatch")
        except (ValueError, OSError):
            result["failed_files"].append(rel)
        result["checked_files"] += 1
    if result["failed_files"]:
        result["errors"].append("Missing or changed bundle files")
        return result

    comparison = _read_json_no_follow(bundle_dir / "comparison.json", ctx.memory,
                                      files["comparison.json"]["sha256"])
    if comparison["digest"] != digest({k: v for k, v in comparison.items() if k != "digest"}):
        result["errors"].append("Comparison digest mismatch")
        return result
    result.update(valid=True, baseline=comparison["baseline"], metrics=comparison["metrics"])
    ctx.progress(0.7, "Comparing saved identities with live runs")
    for rec in manifest["jobs"]:
        ctx.check()
        jid = rec["id"]
        try:
            live = _load_validated_job(project, jid, ctx)
            status = "unchanged" if rec == _job_public_summary(live) else "changed"
        except (ValueError, OSError):
            status = "missing or changed"
        result["drift_detected"] |= status != "unchanged"
        result["project_drift"].append(dict(job=jid, status=status))
    ctx.progress(1., "Verification complete")
    return _bounded_result(result, ctx)


def study_track(p, ctx):
    ctx.check()
    ctx.progress(0.0, "Validating tracking request")
    if not isinstance(p, dict):
        raise ValueError("invalid_params: expected object")

    if set(p) - set(EXAMPLES["study_track"]):
        raise ValueError("Unsupported tracking option. Configure credentials outside project records.")
    backend = p.get("backend")
    if backend not in ("mlflow", "wandb", "otlp"):
        raise ValueError("Choose mlflow, wandb or otlp")
    destination = _tracking_destination(p, backend)

    experiment = p.get("experiment", "DeepTrainer")
    if not isinstance(experiment, str) or not _SAFE_EXP_RE.fullmatch(experiment):
        raise ValueError("invalid_experiment_name")

    project = _project_root(ctx)
    job_ids = _validate_job_ids(p)

    loaded = []
    for idx, jid in enumerate(job_ids):
        ctx.progress(0.05 + 0.15 * (idx / len(job_ids)), f"Validating job {jid[:8]}")
        loaded.append(_load_validated_job(project, jid, ctx))

    ctx.check()
    if backend == "otlp":
        result = _track_otlp(loaded, experiment, destination, ctx)
    else:
        artifact_paths, _ = _write_sanitized_job_artifacts(
            loaded, Path(ctx.work) / "sanitized_artifacts", ctx
        )
        if backend == "mlflow":
            with _scoped_env({"MLFLOW_ALLOW_FILE_STORE": "true" if not destination else "false",
                              "MLFLOW_ENABLE_TELEMETRY": "false"}):
                result = _track_mlflow(loaded, experiment, destination, ctx, artifact_paths)
        else:
            result = _track_wandb(loaded, experiment, destination, ctx, artifact_paths)

    ctx.progress(1.0, "Tracking complete")
    return _bounded_result(result, ctx)


OPERATIONS = {
    "study_compare": study_compare,
    "study_export": study_export,
    "study_verify": study_verify,
    "study_track": study_track,
}

EXAMPLES = {
    "study_compare": dict(jobs=[], baseline="", metrics=[]),
    "study_export": dict(jobs=[], experiment="DeepTrainer"),
    "study_verify": dict(bundle=""),
    "study_track": dict(jobs=[], experiment="DeepTrainer", backend="otlp", online=False, destination=""),
}
