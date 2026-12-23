"""Functional separation study for distributed TINY and Pythia decoders.

Measure held-out prediction drift against the unmodified FP32 decoder.
Keep estimated link costs separate from activation-based dependency scores.
"""

import numpy as np

from . import dense, models, pipeline, specialists, split
from .common import atomic_json, canonical, digest, guard
from .inference import _checked_ids, forward

DEFAULTS = dict(
    model="",
    nodes=2,
    overlaps=[0, 25, 50, 75, 90],
    calibration=[],
    validation=[],
    capacities=[],
    max_drift=0.2,
    export=False,
    tokens=12,
    mbps=1000,
    latency_ms=1,
)


def _unit_geometry(info):
    """Return FP32 byte costs for shared parameters, one head across layers, and one neuron across layers."""
    cfg = info["config"]
    h, w, m, layers = (cfg[k] for k in ("heads", "width", "mlp_width", "layers"))
    real = cfg.get("family") == "pythia"
    head_params = (4 * w + 3 * int(real)) * cfg["head_width"]
    neuron_params = 2 * w + int(real)
    shared_params = info["parameters"] - layers * (head_params * h + neuron_params * m)
    return (
        4 * shared_params,
        4 * layers * head_params,
        4 * layers * neuron_params,
    )


def _parse_options(params):
    opt = {**DEFAULTS, **params}
    nodes, overlaps, caps = opt["nodes"], opt["overlaps"], opt["capacities"]
    if not isinstance(opt["model"], str) or type(opt["export"]) is not bool:
        raise ValueError("Expected a model path and a boolean export flag")
    if type(nodes) is not int or not 2 <= nodes <= 8:
        raise ValueError("Choose 2 to 8 computers")
    if type(opt["tokens"]) is not int or not 1 <= opt["tokens"] <= 4096:
        raise ValueError("Choose 1 to 4096 prefill tokens")
    if not isinstance(overlaps, list) or not 1 <= len(overlaps) <= 12 or any(
            type(p) is not int or not 0 <= p <= 100 for p in overlaps):
        raise ValueError("Choose 1 to 12 integer overlap percentages from 0 to 100")
    if (not isinstance(caps, list) or len(caps) not in (0, nodes) or
            any(type(c) is not int or not 1 <= c <= 1 << 60 for c in caps)):
        raise ValueError("capacities must be positive integer weight limits in bytes, one per computer")
    for key, lo, hi in (("mbps", .001, 1e9), ("latency_ms", 0, 1e9), ("max_drift", 0, 1)):
        if type(opt[key]) not in (int, float) or not lo <= opt[key] <= hi:
            raise ValueError(f"Invalid {key}")
    if not all(isinstance(opt[k], list) for k in ("calibration", "validation")):
        raise ValueError("Calibration and validation prompts must be lists")
    return dict(opt, overlaps=sorted(set(overlaps)), capacities=caps or [2 << 30] * nodes)


def _parse_split(info, rows, name, nodes):
    cfg = info["config"]
    limit = min(cfg["max_positions"], 64)
    if not isinstance(rows, list) or not nodes <= len(rows) <= 24:
        raise ValueError(f"Need {nodes} to 24 {name} prompts")
    if all(isinstance(item, str) for item in rows):
        ids_list = split.prompts(info, rows, [])[0]
    elif all(isinstance(item, list) for item in rows):
        ids_list = rows
    else:
        raise ValueError(f"{name} prompts must all be strings or token ID lists")
    for ids in ids_list:
        _checked_ids(ids, cfg["vocab"], name)
        if len(ids) > limit:
            raise ValueError(f"Use at most {limit} tokens per {name} prompt")
    if len(set(map(tuple, ids_list))) != len(ids_list):
        raise ValueError(f"Use distinct {name} prompts")
    return ids_list


def _resolve_prompts(info, cal_raw, val_raw, nodes):
    is_text = bool(info["capabilities"].get("text"))
    if not cal_raw:
        cal_raw = list(split.TEXT_CALIBRATION if is_text else split.CALIBRATION)
    if not val_raw:
        val_raw = list(split.TEXT_VALIDATION if is_text else split.VALIDATION)
    train_ids = _parse_split(info, cal_raw, "calibration", nodes)
    test_ids = _parse_split(info, val_raw, "validation", nodes)
    if set(map(tuple, train_ids)).intersection(map(tuple, test_ids)):
        raise ValueError("Validation prompts must be unseen during calibration")
    return train_ids, test_ids


def _functional_coupling(demand):
    """Compute weighted co-demand coupling matrix and normalized cut from calibration demand."""
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("Expected finite nonnegative calibration demand")
    _, layers, _ = demand.shape
    totals = demand.sum(axis=(1, 2))
    total_mass = float(totals.sum())
    if total_mass <= 0.0 or (totals <= 0.0).any():
        raise ValueError("No measurable contribution for a calibration group")
    unit_totals = demand.sum(axis=0)
    safe_totals = np.where(unit_totals > 0.0, unit_totals, 1.0)
    weighted = np.where(unit_totals[None, :, :] > 0.0, demand / safe_totals[None, :, :], 0.0)
    matrix = np.einsum("ilu,jlu->ij", demand, weighted)
    off_diag = matrix.copy()
    np.fill_diagonal(off_diag, 0.0)
    coupling_ratio = float(off_diag.sum() / total_mass)
    row_vols = matrix.sum(axis=1)
    normalized_cut = float(np.mean(off_diag.sum(axis=1) / np.where(row_vols > 0.0, row_vols, 1.0)))
    layer_coupling = []
    for layer_idx in range(layers):
        l_mass = float(demand[:, layer_idx, :].sum())
        if l_mass <= 0.0:
            layer_coupling.append(0.0)
            continue
        l_mat = np.einsum("iu,ju->ij", demand[:, layer_idx, :], weighted[:, layer_idx, :])
        l_off = l_mat.copy()
        np.fill_diagonal(l_off, 0.0)
        layer_coupling.append(float(l_off.sum() / l_mass))
    return dict(
        metric_class="calibration_proxy",
        note="Weighted co-demand reflects shared calibration activations. It cannot establish independence.",
        coupling_ratio=coupling_ratio,
        normalized_cut=normalized_cut,
        coupling_matrix=[[float(v) for v in row] for row in matrix.tolist()],
        group_demand_volumes=[float(v) for v in totals.tolist()],
        layer_coupling=layer_coupling,
    )


def _permute_groups_to_hosts(demand, capacities):
    """Deterministically assign logical groups to physical hosts using effective unit breadth and host capacity."""
    nodes = len(capacities)
    if len(set(capacities)) == 1:
        return list(range(nodes))
    group_need = []
    for g in range(nodes):
        flat = demand[g].ravel()
        vol = float(flat.sum())
        sq = float((flat * flat).sum())
        eff_units = (vol * vol / sq) if sq > 0.0 else 0.0
        group_need.append((eff_units, vol, g))
    host_order = sorted(range(nodes), key=lambda j: (-capacities[j], j))
    group_order = [g for _, _, g in sorted(group_need, key=lambda item: (-item[0], -item[1], item[2]))]
    group_for_host = [0] * nodes
    for host_idx, group_idx in zip(host_order, group_order, strict=True):
        group_for_host[host_idx] = group_idx
    return group_for_host


def _permute_stages_to_hosts(stage_bytes, capacities):
    """Assign pipeline stages to physical hosts to maximize capacity margin."""
    nodes = len(capacities)
    if len(set(capacities)) == 1:
        return list(range(nodes))
    host_order = sorted(range(nodes), key=lambda j: (-capacities[j], j))
    stage_order = sorted(range(nodes), key=lambda s: (-stage_bytes[s], s))
    stage_for_host = [0] * nodes
    for host_idx, stage_idx in zip(host_order, stage_order, strict=True):
        stage_for_host[host_idx] = stage_idx
    return stage_for_host


def _allocate_slots(heads, neurons, capacities, shared_bytes, head_bytes, neuron_bytes):
    """Compute capacity-aware disjoint owner slot counts per physical host."""
    nodes = len(capacities)
    head_slots = [1] * nodes
    neuron_slots = [1] * nodes
    usable = [max(0, cap - shared_bytes) for cap in capacities]
    weights = usable if sum(usable) > 0 else list(capacities)
    w_sum = float(sum(weights))
    frac = [w / w_sum for w in weights]

    def slack(idx):
        return capacities[idx] - (shared_bytes + head_slots[idx] * head_bytes + neuron_slots[idx] * neuron_bytes)

    for _ in range(heads - nodes):
        fitting = [i for i in range(nodes) if slack(i) >= head_bytes]
        if fitting:
            pick = max(fitting, key=lambda i: (frac[i] * heads - head_slots[i], slack(i), -i))
        else:
            pick = max(range(nodes), key=lambda i: (slack(i) - head_bytes, frac[i] * heads - head_slots[i], -i))
        head_slots[pick] += 1

    for _ in range(neurons - nodes):
        fitting = [i for i in range(nodes) if slack(i) >= neuron_bytes]
        if fitting:
            pick = max(fitting, key=lambda i: (frac[i] * neurons - neuron_slots[i], slack(i), -i))
        else:
            pick = max(range(nodes), key=lambda i: (slack(i) - neuron_bytes, frac[i] * neurons - neuron_slots[i], -i))
        neuron_slots[pick] += 1

    return head_slots, neuron_slots


def _owners_with_slots(scores, slots):
    nodes, units = scores.shape
    balanced = [units // nodes + int(i < units % nodes) for i in range(nodes)]
    if slots == balanced:
        return specialists._owners(scores)
    remaining = list(slots)
    ranking = np.argsort(-scores, axis=0, kind="stable")
    best, second = np.take_along_axis(scores, ranking[:2], axis=0)
    owner = np.empty(units, dtype=int)
    for u in np.argsort(second - best, kind="stable"):
        idx = next(i for i in ranking[:, u] if remaining[i] > 0)
        owner[u] = idx
        remaining[idx] -= 1
    return owner


def _assign_with_budgets(demand, heads, head_slots, neuron_slots, extra_heads, extra_neurons, ctx, owners=None):
    """Hold ownership fixed across trials so overlap is the only placement change."""
    nodes = len(demand)
    residual = np.zeros((nodes, nodes))
    if owners is None:
        owners = []
        for layer in demand.transpose(1, 0, 2):
            ctx.check()
            owners.append(dict(heads=_owners_with_slots(layer[:, :heads], head_slots).tolist(),
                               neurons=_owners_with_slots(layer[:, heads:], neuron_slots).tolist()))
    machines = [[] for _ in range(nodes)]
    for layer, assignment in zip(demand.transpose(1, 0, 2), owners, strict=True):
        ctx.check()
        for machine in machines:
            machine.append({})
        for kind, scores, extras in (
            ("heads", layer[:, :heads], extra_heads),
            ("neurons", layer[:, heads:], extra_neurons),
        ):
            owner = np.asarray(assignment[kind])
            for i, local in enumerate(scores):
                keep = owner == i
                others = np.flatnonzero(~keep)
                budget = min(len(others), max(0, extras[i]))
                if budget:
                    order = np.argsort(-local[others], kind="stable")
                    keep[others[order[:budget]]] = True
                machines[i][-1][kind] = np.flatnonzero(keep).tolist()
                dropped = ~keep
                residual[i] += np.bincount(owner[dropped], weights=local[dropped], minlength=nodes)
    totals = demand.sum(axis=(1, 2))
    if (totals <= 0.0).any():
        raise ValueError("No measurable contribution for a calibration group")
    residual_cut = float(residual.sum() / totals.sum())
    dependencies = [[float(v) for v in row] for row in (residual / totals[:, None]).tolist()]
    return owners, machines, residual_cut, dependencies


def _capfit_extras(heads, neurons, head_slots, neuron_slots, capacities, shared_bytes, head_bytes, neuron_bytes, max_pct):
    """Compute per-host overlap budgets that fit within each host's exact byte capacity."""
    nodes = len(capacities)
    extra_heads = []
    extra_neurons = []
    for i in range(nodes):
        owner_bytes = shared_bytes + head_slots[i] * head_bytes + neuron_slots[i] * neuron_bytes
        rem = capacities[i] - owner_bytes
        if rem < 0:
            return None
        cap_h = (heads - head_slots[i]) * max_pct // 100
        cap_m = (neurons - neuron_slots[i]) * max_pct // 100
        full_extra = cap_h * head_bytes + cap_m * neuron_bytes
        if full_extra <= rem:
            eh, em = cap_h, cap_m
        else:
            ratio = rem / full_extra
            eh = min(cap_h, int(cap_h * ratio))
            em = min(cap_m, int(cap_m * ratio))
            while eh < cap_h and (eh + 1) * head_bytes + em * neuron_bytes <= rem:
                eh += 1
            while em < cap_m and eh * head_bytes + (em + 1) * neuron_bytes <= rem:
                em += 1
        extra_heads.append(eh)
        extra_neurons.append(em)
    return extra_heads, extra_neurons


def _log_probs(logits):
    row = logits[0, -1]
    if not row.isfinite().all():
        raise ValueError("Nonfinite next-token prediction")
    return row.double().log_softmax(-1)


def _sample(actual, reference):
    p = reference.exp()
    return dict(tv=float((p - actual.exp()).abs().sum()) / 2,
                kl=float((p * (reference - actual)).sum().clamp(min=0)),
                match=bool(actual.argmax() == reference.argmax()))


def _metrics(samples):
    stats = dict(count=len(samples), matches=sum(s["match"] for s in samples))
    for key in ("tv", "kl"):
        values = [s[key] for s in samples]
        stats["max_" + key] = max(values, default=None)
        stats["mean_" + key] = sum(values) / len(values) if values else None
    return stats


def _pipeline_prediction(config, weights, ids, plan, ctx):
    residual = None
    for s in plan["stages"]:
        ctx.check()
        residual = forward(weights, ids, config, stage=(s["start"], s["stop"]), incoming=residual)
    return residual


def _sync_prediction(config, weights, ids, owners, nodes, ctx):
    """Simulate independent output projections locally, adding each bias once after reduction."""
    import torch
    activations = {}
    real = config.get("family") == "pythia"

    def reduce(name, result):
        if not name.startswith("blocks."):
            return
        _, layer, op = name.split(".", 2)
        if op in ("head_output", "hidden"):
            activations[op] = result
        if op not in ("o", "down"):
            return
        ctx.check()
        heads = op == "o"
        owner = torch.tensor(owners[int(layer)]["heads" if heads else "neurons"])
        if heads:
            x = activations.pop("head_output").transpose(1, 2).flatten(2)
            owner = owner.repeat_interleave(config["head_width"])
        else:
            x = activations.pop("hidden")
        if real:
            prefix = f"gpt_neox.layers.{layer}." + ("attention.dense" if heads else "mlp.dense_4h_to_h")
            matrix = weights[prefix + ".weight"].T
        else:
            matrix = weights[name]
        partial = torch.zeros_like(result)
        for host in range(nodes):
            columns = owner == host
            partial += x[..., columns] @ matrix[columns]
        return partial + weights[prefix + ".bias"] if real else partial

    return forward(weights, ids, config, reduce)


def _evaluate_machines(config, weights, machines, validation, routes, reference, ctx):
    """Measure held-out drift with one physically compact decoder resident at a time."""
    sizes, stats, samples = [], [], []
    for i, machine in enumerate(machines):
        cfg, compact = specialists._compact(config, weights, machine, ctx)
        sizes.append(sum(v.numel() * v.element_size() for v in compact.values()))
        routed = []
        for ids, route, expected in zip(validation, routes, reference, strict=True):
            if route == i:
                ctx.check()
                routed.append(_sample(_log_probs(forward(compact, ids, cfg)), expected))
        stats.append(_metrics(routed))
        samples.extend(routed)
        del compact
    return sizes, stats, _metrics(samples)


def _trials(opt, h, m, head_slots, neuron_slots, geometry):
    """Include a capacity-limited candidate when the requested grid misses the fit boundary."""
    seen = set()
    for pct in opt["overlaps"]:
        ex_h = [(h - n) * pct // 100 for n in head_slots]
        ex_m = [(m - n) * pct // 100 for n in neuron_slots]
        seen.add(tuple(ex_h + ex_m))
        yield f"route-{pct}", pct, ex_h, ex_m
    fit = _capfit_extras(h, m, head_slots, neuron_slots, opt["capacities"], *geometry, max(opt["overlaps"]))
    if fit and tuple(fit[0] + fit[1]) not in seen:
        available = (h + m) * (opt["nodes"] - 1)
        pct = round(100 * (sum(fit[0]) + sum(fit[1])) / available)
        yield "route-capfit", pct, *fit


_OBJECTIVES = ("max_tv", "predicted_link_ms", "peak_bytes", "replicated_bytes")


def _frontier(rows):
    def dominates(a, b):
        return all(a[k] <= b[k] for k in _OBJECTIVES) and any(a[k] < b[k] for k in _OBJECTIVES)

    feasible = [r for r in rows if r["qualified"]]
    return [r["id"] for r in feasible if not any(dominates(other, r) for other in feasible)]


def _candidate(opt, total, cid, sizes, quality, *, messages=0, payload=0, covered=True,
               overlap=0, overlap_bytes=0, owner_cut=0., residual_cut=0., coupling_ratio=None):
    capacities = opt["capacities"]
    if cid == "original":
        capacities = [max(capacities)]
    exact = not cid.startswith("route-")
    margins = [cap - size for cap, size in zip(capacities, sizes, strict=True)]
    match_ok = quality["matches"] == quality["count"]
    drift_ok = quality["max_tv"] <= (1e-5 if exact else opt["max_drift"])
    fits = min(margins) >= 0
    if not fits:
        grade = "Exceeds host capacity"
    elif not covered:
        grade = "Untested routes"
    elif not match_ok or not drift_ok:
        grade = "Prediction mismatch or excessive drift"
    elif not exact and min(sizes) >= total:
        grade = "All hosts retain the full model"
    else:
        grade = "Reference" if cid == "original" else "Within sample limit"
    return dict(id=cid, kind=cid if exact else "routed", overlap=overlap, exact=exact,
                fits=fits, covered=covered, grade=grade, qualified=grade in ("Reference", "Within sample limit"),
                host_bytes=sizes, peak_bytes=max(sizes), total_bytes=sum(sizes),
                replicated_bytes=sum(sizes)-total, overlap_bytes=overlap_bytes,
                capacity_margin_bytes=min(margins), capacity_utilization=max(b/c for b, c in zip(sizes, capacities)),
                peak_ratio_to_original=max(sizes)/total, total_ratio_to_original=sum(sizes)/total,
                coupling_ratio=coupling_ratio, owner_cut=owner_cut, residual_cut=residual_cut,
                predicted_messages=messages, predicted_transfer_bytes=payload,
                predicted_link_ms=messages*opt["latency_ms"] + payload*.008/opt["mbps"],
                validation_count=quality["count"], match_rate=quality["matches"]/quality["count"], **quality)


def separation_study(params, ctx):
    """Calibrate on one prompt set and compare every placement on a disjoint set."""
    import torch
    ctx.check()
    opt = _parse_options(params)
    info = models.import_model(opt, ctx)
    if params.get("revision", info["revision"]) != info["revision"]:
        raise ValueError("Model changed. Reimport before studying separation.")
    cfg = info["config"]
    if not info["capabilities"]["hooks"] or cfg.get("family") not in ("tiny", "pythia"):
        raise ValueError("Separation study requires a mapped TINY or Pythia decoder")
    nodes, caps = opt["nodes"], opt["capacities"]
    if opt["tokens"] > cfg["max_positions"]:
        raise ValueError("Prefill exceeds the context limit")
    train, test = _resolve_prompts(info, opt["calibration"], opt["validation"], nodes)
    h, w, m, v = (cfg[k] for k in ("heads", "width", "mlp_width", "vocab"))
    n = max(map(len, train + test))
    horizontal = min(h, m) >= nodes
    if not horizontal and cfg["layers"] < nodes:
        raise ValueError("Too few layers or horizontal units for these computers")
    total = 4 * info["parameters"]
    # Full weights plus one sliced decoder, forward scratch, calibration and immutable references.
    guard(2*total + 4*n*(v + (h+24)*w + 4*m + 4*h*n) + 8*v*(len(test)+6)
          + 8*w*(len(train) + len(test) + nodes)
          + cfg["layers"]*(h+m)*(48*len(train) + 128*(nodes+1)), ctx.memory)

    candidates, details, records, notes = [], {}, {}, []
    groups, routes, permutation, coupling = [], [], [], None
    train_id, test_id = digest(train), digest(test)

    def record(row, **extra):
        candidates.append(row)
        limits = [max(caps)] if row["kind"] == "original" else caps
        details[row["id"]] = dict(host_bytes=row["host_bytes"], host_capacities=limits,
                                  host_fits=[b <= c for b, c in zip(row["host_bytes"], limits)],
                                  grade=row["grade"], **extra)

    with torch.inference_mode():
        config, weights = models.load_model(info.get("model", ""), info["revision"], ctx)
        ctx.progress(.05, "Measuring unmodified reference predictions")
        samples = [torch.tensor([ids]) for ids in test]
        reference = []
        for ids in samples:
            ctx.check()
            reference.append(_log_probs(forward(weights, ids, config)))
        record(_candidate(opt, total, "original", [total], _metrics([_sample(x, x) for x in reference])),
               host=caps.index(max(caps)))

        if cfg["layers"] >= nodes:
            plan = pipeline.plan(info, nodes, opt["tokens"], ctx)
            stages = [s["bytes"] for s in plan["stages"]]
            order = _permute_stages_to_hosts(stages, caps)
            drift = _metrics([_sample(_log_probs(_pipeline_prediction(config, weights, ids, plan, ctx)), ref)
                              for ids, ref in zip(samples, reference, strict=True)])
            record(_candidate(opt, total, "pipeline", [stages[i] for i in order], drift,
                              messages=plan["messages"], payload=plan["payload"]),
                   cuts=plan["cuts"], stage_for_host=order)
        else:
            notes.append("Layer pipeline unavailable with fewer layers than computers.")
        if not horizontal:
            notes.append("Too few attention heads or neurons for horizontal separation.")
        else:
            profiles = specialists._profile(config, weights, train, ctx)
            clusters = specialists._groups(profiles, nodes, ctx)
            raw_demand = np.stack([profiles[cluster].sum(axis=0) for cluster in clusters])
            permutation = _permute_groups_to_hosts(raw_demand, caps)
            groups = [clusters[i] for i in permutation]
            demand = raw_demand[permutation]
            coupling = _functional_coupling(demand)
            embedding = "gpt_neox.embed_in.weight" if cfg["family"] == "pythia" else "tokens"
            routes, centers = specialists._route(weights[embedding], groups, train, test, ctx)
            geometry = _unit_geometry(info)
            shared, head_cost, neuron_cost = geometry
            hs, ms = _allocate_slots(h, m, caps, *geometry)
            zeros = [0] * nodes
            owners, _, cut, matrix = _assign_with_budgets(demand, h, hs, ms, zeros, zeros, ctx)
            coupling.update(owner_cut=cut, owner_cut_matrix=matrix)
            sync = split._sync(info, nodes, opt["tokens"])
            sync_sizes = [shared + a*head_cost + b*neuron_cost for a, b in zip(hs, ms)]
            predicted = [_sample(_log_probs(_sync_prediction(config, weights, ids, owners, nodes, ctx)), ref)
                         for ids, ref in zip(samples, reference, strict=True)]
            record(_candidate(opt, total, "sync", sync_sizes, _metrics(predicted), messages=sync["messages"],
                              payload=sync["payload"], coupling_ratio=coupling["coupling_ratio"]),
                   heads_per_host=hs, neurons_per_host=ms, reductions=sync["reductions"])
            trials = list(_trials(opt, h, m, hs, ms, geometry))
            disk_used = 0
            for i, (cid, pct, extra_h, extra_m) in enumerate(trials):
                ctx.progress(.45 + .4*i/len(trials), f"Checking {cid} against held-out predictions")
                _, machines, residual, deps = _assign_with_budgets(demand, h, hs, ms, extra_h, extra_m, ctx, owners)
                sizes, stats, quality = _evaluate_machines(config, weights, machines, samples, routes, reference, ctx)
                overlap_bytes = sum(extra_h)*head_cost + sum(extra_m)*neuron_cost
                if sum(sizes) != sum(sync_sizes) + overlap_bytes:
                    raise ValueError("Actual compact weight sizes differ from placement costs")
                row = _candidate(opt, total, cid, sizes, quality, covered=len(set(routes)) == nodes, overlap=pct,
                                 overlap_bytes=overlap_bytes, owner_cut=cut, residual_cut=residual,
                                 coupling_ratio=coupling["coupling_ratio"])
                filename = f"specialists/{cid}.json"
                manifest = dict(schema="DEEPTRAINER.specialists/1", revision=info["revision"], id=cid, overlap=pct,
                                sizes=sizes, missing=residual, dependencies=deps, groups=groups, routes=routes,
                                calibration_id=train_id, validation_id=test_id, owners=owners, machines=machines,
                                centroids=centers, route_stats=stats, router="cosine of mean token embeddings",
                                purpose="Experimental approximation assessed on held-out prompts.")
                disk_used += len(canonical(manifest))
                guard(disk_used, ctx.disk)
                ctx.check()
                atomic_json(ctx.work / filename, manifest)
                assignment = dict(assignment_file=filename, assignment_digest=digest(manifest))
                records[cid] = dict(id=cid, sizes=sizes, fits=row["fits"], route_stats=stats, **assignment)
                record(row, heads_per_host=[len(x[0]["heads"]) for x in machines],
                       neurons_per_host=[len(x[0]["neurons"]) for x in machines],
                       residual_cut_matrix=deps, route_stats=stats, **assignment)
        del weights

    distributed = [r for r in candidates if r["kind"] != "original" and r["qualified"]]
    exact = min((r for r in distributed if r["exact"]),
                key=lambda r: (r["predicted_link_ms"], r["peak_bytes"]), default=None)
    routed = min((r for r in distributed if not r["exact"]),
                 key=lambda r: (r["max_tv"], r["residual_cut"], r["peak_bytes"], r["id"]), default=None)
    reasons, compact = [], None
    status = "not_requested"
    if opt["export"]:
        if routed:
            compact = dense.export(info, records[routed["id"]], test, opt["max_drift"], ctx)
            status = "exported" if compact else "refused"
            if not compact:
                routed.update(qualified=False, grade="Serialized decoder failed revalidation")
                details[routed["id"]]["grade"] = routed["grade"]
                reasons.append(routed["grade"])
                routed = None
        else:
            status = "abstained"
    if not routed:
        failures = sorted({r["grade"] for r in candidates if r["kind"] == "routed"})
        reasons.extend(failures or ["Insufficient horizontal units for routing"])
    if not routed and not exact:
        reasons.append("No distributed plan passed the capacity and validation checks.")
    selected = (routed or exact or {}).get("id")
    frontier = _frontier(candidates)
    for row in candidates:
        row["on_frontier"] = row["id"] in frontier
    notes.append("Routed subnetworks approximate next-token inference. Check the chosen layout on fresh prompts.")
    diagnostics = dict(
        decision="recommend_routed" if routed else "fallback_exact" if exact else "abstain",
        abstained=selected is None, routed_abstained=routed is None,
        selected_routed=routed["id"] if routed else None, selected_exact=exact["id"] if exact else None,
        abstain_reasons=reasons, thresholds=dict(max_drift=opt["max_drift"], min_match_rate=1,
                                                require_full_route_coverage=True, exact_max_tv=1e-5),
        capacities_bytes=caps, capacity_unit="FP32 weight bytes, excluding scratch", host_permutation=permutation,
        functional_coupling=coupling, frontier_objectives=list(_OBJECTIVES),
        transfer_model=dict(metric_class="analytical_estimate", tokens=opt["tokens"], mbps=opt["mbps"],
                            latency_ms=opt["latency_ms"],
                            note="Inter-stage FP32 prefill only. Excludes controller traffic and compute."),
        observed_network_traffic=dict(measured=False, bytes=None),
        candidates_detail=details, notes=notes)
    evidence = dict(calibration_count=len(train), validation_count=len(test), calibration_digest=train_id,
                    validation_digest=test_id, groups=groups, validation_routes=routes, export_status=status,
                    measurement_provenance=dict(held_out_drift="Local FP32 next-token distributions",
                                                pipeline="Local stage handoffs",
                                                sync="Local sum of disjoint output projections",
                                                functional_coupling="Calibration contribution proxy"))
    report = dict(schema="DEEPTRAINER.separation/1", model=opt["model"], revision=info["revision"], nodes=nodes,
                  model_bytes=total, candidates=candidates, selected=selected, frontier=frontier,
                  compact=compact, diagnostics=diagnostics, evidence=evidence)
    ctx.check()
    guard(2*len(canonical(report)) + sum(f.stat().st_size for f in ctx.work.rglob("*") if f.is_file()), ctx.disk)
    atomic_json(ctx.work / "separation.json", report)
    ctx.progress(1., "Separation study complete")
    return report


OPERATIONS = {"separation_study": separation_study}
EXAMPLES = {"separation_study": dict(DEFAULTS)}
