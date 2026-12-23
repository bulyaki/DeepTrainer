"""Observed workloads and exact latency-minimizing placement for the FP32 relay."""
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from . import fleet, models, pipeline
from .common import digest
from .inference import _checked_ids, forward
from .native import core


def _positive(number, zero=False):
    return type(number) in (float, int) and (0 < number < 1e25 or (zero and number == 0))


def solve(sizes, profiles, width, vocab, tokens, steps=1, *, tied=0, scratch=0,
          final_scratch=0, check=None):
    """Return the two lowest single-stream costs for each feasible computer count.

    Sizes include both copies of shared embeddings, 'tied' of which collapse on
    one host. Units are bytes, Mbit/s, and milliseconds. All steps replay the
    full prefix as the actual CPU host does. A shared controller relays each
    internal tensor twice. Throughput is the ideal upper bound for independent
    streams with perfect overlap, not a claim about the current scheduler.
    """
    n, count = len(sizes), len(profiles)
    if not 1 <= count <= 8 or not 1 <= n <= 4096 or any(
            type(v) is not int or not 0 < v < 2**63 for v in [*sizes, width, vocab, tokens, steps]):
        raise ValueError("Check layer sizes, token counts and number of computers")
    if any(type(x) is not int or x < 0 for x in (tied, scratch, final_scratch)) or (
            tied > min(sizes[0], sizes[-1]) or tokens+steps-1 > 128):
        raise ValueError("Invalid runtime reservation, tied rows or host context")
    seen = set()
    for p in profiles:
        if (not isinstance(p.get("machine"), str) or not p["machine"] or p["machine"] in seen
                or any(type(v) is not int or v < 0 for v in [p["memory"], p.get("reserve", 0)])
                or not _positive(p["mbps"]) or not _positive(p["latency_ms"], True)
                or not _positive(p["ms_per_layer_token"])):
            raise ValueError("Supply distinct machines, memory and positive measured speed")
        seen.add(p["machine"])

    hosts = [(p["memory"], p.get("reserve",0), p["ms_per_layer_token"],
              p["latency_ms"], p["mbps"]) for p in profiles]
    try:
        paths = core.placement_paths(sizes, hosts, (width,vocab,tokens,steps),
                                     (tied,scratch,final_scratch),check)
    except OverflowError as exc:
        raise ValueError("Placement dimensions exceed the native byte range") from exc
    candidates = []
    for order, rows, status_ms in paths:
        stages = [dict(start=a,stop=b,bytes=size,free_bytes=free,compute_ms=compute,
                       link_ms=link,wire_bytes=wire)
                  for a,b,size,free,compute,link,wire in rows]
        service = [s["compute_ms"] + s["link_ms"] for s in stages]
        candidates.append(dict(order=order, cuts=[s["stop"] for s in stages[:-1]], stages=stages,
                               latency_ms=sum(service)+status_ms, preflight_ms=status_ms,
                               wire_bytes=sum(s["wire_bytes"] for s in stages),
                               bottleneck=order[service.index(max(service))],
                               throughput_tps=1000*steps/max(service)))
    return sorted(candidates, key=lambda x:(x["latency_ms"], x["order"], x["cuts"]))


def _problem(info, tokens, steps):
    cfg = info["config"]
    if not info["capabilities"]["run"] or cfg.get("family") not in ("tiny", "pythia"):
        raise ValueError("Select a supported TINY or Pythia checkpoint")
    n = tokens + steps - 1
    if not 1 <= tokens <= n <= min(cfg["max_positions"],128):
        raise ValueError("Shorten the input or generation to fit the host context")
    sizes = [sum(info["tensors"][key]["elements"]*4 for key in group)
             for group in pipeline._layers(info)]
    w, v = cfg["width"], cfg["vocab"]
    # Match the client forward allocation check at the longest uncached step.
    scratch = 4*n*(32*w + 4*cfg["mlp_width"] + 4*n*cfg["heads"])
    return dict(sizes=sizes, tied=sum(sizes)-info["parameters"]*4,
                width=w, vocab=v, tokens=tokens, steps=steps,
                scratch=scratch+32*n*w, final_scratch=scratch+4*n*v+32*v)


def _summarize(runs, failures, expected):
    timings = sorted(row["ms"] for row in runs)
    mismatches = None if expected is None else sum(row["output"] != expected for row in runs)
    summary = dict(runs=len(runs), failures=failures, mismatches=mismatches,
                   p50_ms=None, p95_ms=None, first_ms=None, decode_tps=None,
                   wire_bytes=None, stages=[])
    if not runs:
        return summary
    stages = []
    for rows in zip(*(row["stages"] for row in runs), strict=True):
        stages.append(dict(machine=rows[0]["machine"],
                           ms=median(r["ms"] for r in rows),
                           elapsed_ms=median(r["elapsed_ms"] for r in rows),
                           wire_bytes=rows[0]["wire_bytes"]))
    decode = [row["ms"] - row["first"] for row in runs]
    more = len(runs[0]["output"])-1
    summary.update(p50_ms=median(timings), p95_ms=timings[ceil(.95*len(runs))-1],
                   first_ms=median(row["first"] for row in runs),
                   decode_tps=1000*more/median(decode) if more and median(decode)>0 else None,
                   wire_bytes=sum(s["wire_bytes"] for s in stages), stages=stages)
    return summary


def _sample(generate, ids, steps, repeats, check, expected=None):
    """Perform one unreported warm-up, then repeated greedy runs."""
    runs = []
    failures = 0
    for run in range(repeats+1):
        check()
        seq, stages = list(ids), {}
        started = perf_counter()
        try:
            for step in range(steps):
                check()
                top, results = generate(seq)
                seq.append(top)
                if step == 0:
                    first = (perf_counter()-started)*1000
                for s in results:
                    stage = stages.setdefault(s["machine"], dict(machine=s["machine"],ms=0.,
                                                                elapsed_ms=0.,wire_bytes=0))
                    stage["ms"] += s["ms"]
                    stage["elapsed_ms"] += s["elapsed_ms"]
                    stage["wire_bytes"] += s["input_base64_bytes"] + s["output_base64_bytes"]
            if run:
                runs.append(dict(first=first, ms=(perf_counter()-started)*1000,
                                 output=seq[len(ids):], stages=list(stages.values())))
        except InterruptedError:
            raise
        except (ValueError, OSError, RuntimeError):
            failures += 1
    reference = runs[0]["output"] if runs and expected is None else expected
    return _summarize(runs, failures, expected), reference


def _context(check, work=None):
    import psutil
    import shutil
    return SimpleNamespace(memory=int(psutil.virtual_memory().available*.65),
                           disk=shutil.disk_usage(work).free if work else 0,
                           check=check, progress=lambda *_: None, work=work)


def _baseline(model, revision, ids, steps, repeats, ctx):
    import torch
    started = perf_counter()
    cfg, weights = models.load_model(model, revision, ctx)
    load_ms = (perf_counter()-started)*1000
    def generate(seq):
        scores = forward(weights, torch.tensor([seq]), cfg)[0,-1]
        if not scores.isfinite().all():
            raise ValueError("Nonfinite local prediction")
        return scores.argmax().item(), []
    with torch.inference_mode():
        summary, reference = _sample(generate, ids, steps, repeats, ctx.check)
    summary["load_ms"] = load_ms
    return summary,reference


def measure(endpoints, manifest, model, ids, steps=3, repeats=3, reserve=0,
            check=lambda:None, progress=lambda _:None):
    """Calibrate each link, compare deployed behavior and return a portable report."""
    from .discovery import probe
    if not 1 <= len(endpoints) <= 8 or not 1 <= repeats <= 20 or not 1 <= steps <= 32:
        raise ValueError("Use 1–8 paired clients, 1–20 samples and 1–32 generated tokens")
    ctx = _context(check)
    progress("Verifying model and client identities…")
    info = models.import_model(dict(model=model), ctx)
    cfg = info["config"]
    if not info["capabilities"]["run"]:
        raise ValueError("Select a mapped TINY or Pythia model")
    ids = _checked_ids(ids,cfg["vocab"],"benchmark")
    problem = _problem(info, len(ids), steps)
    states = fleet.status(endpoints)
    if any("error" in s for s in states):
        raise ValueError("Some clients are unreachable. Check pairing and refresh.")
    links = []
    notes = []
    for i, endpoint in enumerate(endpoints,1):
        check()
        progress(f"Calibrating link and CPU {i} of {len(endpoints)}…")
        links.append(probe(endpoint))

    baseline, active, reference = None, None, None
    if info["parameters"]*4+problem["final_scratch"] <= ctx.memory:
        progress("Measuring the unsplit model locally after warm-up…")
        baseline, reference = _baseline(model, info["revision"], ids, steps, repeats, ctx)
    if reference is None:
        notes.append("Local baseline unavailable. Prediction agreement is unknown.")

    observed = {}
    if manifest:
        _, doc, deployment = fleet._manifest(manifest,len(endpoints))
        if doc["revision"] != info["revision"]:
            raise ValueError("Select the original checkpoint matching the pipeline revision.")
        if all((s["active"] or {}).get("deployment")==deployment for s in states):
            progress("Measuring the deployed pipeline after warm-up…")
            def generate(seq):
                out = fleet.infer(endpoints,manifest,seq,lambda *_:check(),last_only=True)
                if out["deployment"] != deployment:
                    raise ValueError("Pipeline changed while measuring")
                scores = out["logits"][0]
                return max(range(len(scores)), key=scores.__getitem__),out["stages"]
            active,_ = _sample(generate, ids, steps, repeats, check, reference)
            active.update(cuts=doc["cuts"], deployment=deployment)
            for stage, row in zip(doc["stages"], active["stages"]):
                observed[row["machine"]] = row["ms"] / (
                    (stage["stop"]-stage["start"])*sum(range(len(ids),len(ids)+steps)))
            if active["mismatches"]:
                notes.append("Prediction mismatch against the unsplit model. Investigate before deploying.")
        else:
            notes.append("The selected pipeline is not active on these clients. Using CPU probes.")
    else:
        notes.append("No active manifest selected. Using CPU probes.")

    profiles = []
    for row, link in zip(states,links):
        rate = observed.get(row["machine"])
        label = "Active stage"
        if not rate:
            if not link.get("gflops"):
                raise ValueError("No CPU calibration available. Deploy the pipeline first.")
            # Multiply-add count for the four attention and two MLP projections.
            rate = 2*cfg["width"]*(4*cfg["width"]+2*cfg["mlp_width"])/(link["gflops"]*1e6)
            label = "GEMM estimate"
        profiles.append(dict(machine=row["machine"],memory=row["memory"],reserve=reserve,
                             latency_ms=link["latency_ms"],mbps=link["mbps"],
                             ms_per_layer_token=rate,calibration=label,gflops=link.get("gflops")))
    progress("Ranking feasible host orders and boundaries…")
    candidates = solve(profiles=profiles,check=check,**problem)
    if active and active["runs"]:
        # Reconstruct the cost even when the running configuration is outside
        # the ranked shortlist. Compute is calibrated on this same workload.
        estimate = 2*steps*max(p["latency_ms"] for p in profiles)
        for s, profile in zip(active["stages"], profiles, strict=True):
            s["link_ms"] = (2*steps*profile["latency_ms"] +
                            .008*s["wire_bytes"]/profile["mbps"])
            estimate += s["ms"] + s["link_ms"]
        active["estimate_ms"] = estimate
    if not candidates:
        notes.append("No layout fits. Increase serving memory, lower the reserve or shorten the workload.")
    return dict(schema="DEEPTRAINER.placement/1", created=datetime.now(timezone.utc).isoformat(),
                engine="DeepTrainer CPU FP32", revision=info["revision"], workload=digest(ids),
                input_tokens=len(ids), output_tokens=steps, repeats=repeats,
                profiles=profiles, problem=problem, candidates=candidates,
                active=active,baseline=baseline,notes=notes)


def publish(directory, model, endpoints, report, index=0, check=lambda:None):
    """Revalidate the original model and current host identities before export."""
    choice = report["candidates"][index]
    ctx = _context(check,Path(directory))
    info = models.relink_model(dict(model=model,revision=report["revision"]),ctx)
    selected = [endpoints[i] for i in choice["order"]]
    plan = pipeline.placed_plan(info,choice["cuts"],report["input_tokens"],ctx)
    problem = _problem(info, report["input_tokens"], report["output_tokens"])
    if len(plan["stages"]) != len(selected):
        raise ValueError("Unexpected number of computers")
    for n,(i, state, stage) in enumerate(zip(choice["order"],fleet.status(selected),plan["stages"])):
        p = report["profiles"][i]
        scratch = problem["final_scratch" if n == len(selected)-1 else "scratch"]
        if state.get("machine") != p["machine"] or state["memory"] < stage["bytes"]+scratch+p["reserve"]:
            raise ValueError("Client identity or memory no longer matches. Measure again.")
    output = ctx.work/pipeline.export(info,plan,ctx)
    return selected, str(output)
