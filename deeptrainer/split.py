"""Compare exact stage boundaries, synchronized shards and measured prompt routes."""
import math

from . import dense, models, pipeline, specialists
from .inference import _checked_ids, scratch_bytes, validate_backend
from .common import atomic_json, canonical, guard
from .real import tokenizer

CALIBRATION = ["1 3 7","1 3 5","2 6 4","2 6 8","3 7 9","4 8 10","6 8 12","7 9 13"]
VALIDATION = ["1 3 9","2 6 10","3 7 11","4 8 14","1 3 11","2 6 12","6 8 14","7 9 15"]
TEXT_CALIBRATION = ["The capital of France is","The capital of Japan is","Two plus three equals",
                    "Six plus seven equals","def add(a, b): return","def subtract(x, y): return",
                    "The cat sat on the","The dog ran to the"]
TEXT_VALIDATION = ["The capital of Italy is","The capital of Germany is","Four plus five equals",
                   "Nine plus two equals","def multiply(a, b): return","def divide(x, y): return",
                   "The cat slept on the","The dog jumped over the"]
DEFAULTS = dict(model="",nodes=2,tokens=12,memory_mib=2048,mbps=1000,latency_ms=1,
                profile=True,overlap=50,max_tv=.05,calibration=CALIBRATION,validation=VALIDATION,
                export=False,sweep=False,compact="",compare_ids=[])


def prompts(info,train,test):
    codec = tokenizer(info["model"]) if info["capabilities"]["text"] else None
    result = []
    for rows in (train,test):
        if not isinstance(rows,list) or len(rows)>24:
            raise ValueError("Enter up to 24 prompts per set")
        samples = []
        for text in rows:
            if not isinstance(text,str) or len(text)>4096:
                raise ValueError("Enter short prompts, one per line")
            if codec:
                ids = codec.encode(text).ids
            else:
                try:
                    ids = [int(x) for x in text.replace(","," ").split()]
                except ValueError:
                    raise ValueError("Use space-separated token IDs in each row") from None
            samples.append(ids)
        result.append(samples)
    return result


def _sync(info,nodes,tokens):
    """One owner per projected unit. Replicate all other parameters and reduce outputs."""
    cfg = info["config"]
    h,w,m,l = (cfg[k] for k in ("heads","width","mlp_width","layers"))
    real = cfg["family"]=="pythia"
    head = (4*w+3*real)*cfg["head_width"]
    neuron = 2*w+int(real)
    shared = info["parameters"]-l*(head*h+neuron*m)
    sizes = [4*(shared+l*(head*(h//nodes+int(i<h%nodes))+neuron*(m//nodes+int(i<m%nodes))))
             for i in range(nodes)]
    # Reduce to one computer and broadcast the summed residual after each dependency.
    reductions = l*(1 if cfg.get("parallel") else 2)
    messages = reductions*2*(nodes-1)
    return dict(id="sync",name="Synchronized units",sizes=sizes,shared=4*shared,
                messages=messages,payload=messages*tokens*w*4,reductions=reductions)


def split_model(params,ctx):
    opt = {**DEFAULTS,**params}
    validate_backend(opt)
    for k in ("nodes","tokens","overlap"):
        if type(opt[k])!=int:
            raise ValueError(f"{k} must be an integer")
    for k in ("memory_mib","mbps","latency_ms","max_tv"):
        v = opt[k]
        if type(v) not in (int,float) or not 0 <= v <= 1e9 or not math.isfinite(v):
            raise ValueError(f"Invalid {k}")
    if (opt["memory_mib"]<.001 or opt["mbps"]<.001 or opt["max_tv"]>1 or
            not 0<=opt["overlap"]<=90 or any(type(opt[k])!=bool for k in ("profile","export","sweep"))):
        raise ValueError("Check weight capacity, link speed, overlap and drift limits")
    if not isinstance(opt["compact"], str) or (opt["compact"] and (opt["export"] or not opt["profile"])):
        raise ValueError("Choose one export and measure dependencies for a compact layout")
    ctx.check()
    info = models.import_model(opt,ctx)
    if params.get("revision",info["revision"])!=info["revision"]:
        raise ValueError("Model changed. Reimport the intended revision before planning.")
    cfg = info["config"]
    routed = info["capabilities"]["hooks"]
    if not routed and ("probe" in params or opt["compact"] or opt["sweep"]):
        raise ValueError("Specialist routing studies require TINY or Pythia")
    if opt["compare_ids"] != []:
        if not opt["export"] or "probe" in params or not info["capabilities"]["partition"]:
            raise ValueError("Provide compare_ids with a supported exact pipeline export")
        ids = _checked_ids(opt["compare_ids"], cfg["vocab"], "comparison")
        if len(ids) > cfg["max_positions"]:
            raise ValueError("Comparison exceeds model context")
        guard(4*info["parameters"] + scratch_bytes(cfg, len(ids)), ctx.memory)
    if "probe" in params:
        spec = params["probe"]
        if not isinstance(spec,dict) or opt["compact"] or opt["export"]:
            raise ValueError("A saved decoder check must run separately from export")
        ids = prompts(info,[spec.get("prompt")],[])[0][0]
        return dense.probe(info,spec,ids,ctx)
    nodes,tokens = opt["nodes"],opt["tokens"]
    plan = pipeline.plan(info,nodes,tokens,ctx)
    limit = int(opt["memory_mib"]*2**20)
    total = info["parameters"]*4
    rows = []
    def record(item,grade):
        item.update(peak=max(item["sizes"]),extra=sum(item["sizes"])-total,
                    fits=max(item["sizes"])<=limit,grade=grade,
                    link_ms=item["messages"]*opt["latency_ms"]+item["payload"]*.008/opt["mbps"])
        rows.append(item)
    record(dict(id="pipeline",name="Layer pipeline",sizes=[p["bytes"] for p in plan["stages"]],
                messages=plan["messages"],payload=plan["payload"]),"Exact")
    notes = []
    horizontal = routed and min(cfg["heads"],cfg["mlp_width"])>=nodes
    if horizontal:
        record(_sync(info,nodes,tokens),"Exact math")
    elif not routed:
        notes.append("Only exact layer splits are supported. No specialist routing or horizontal split was evaluated.")
    else:
        notes.append("Too few heads or feed-forward units for a balanced horizontal split.")
    if opt["profile"] and horizontal:
        train,test = prompts(info,opt["calibration"],opt["validation"])
        candidates = specialists.analyze(info,train,test,nodes,opt["overlap"],ctx,sweep=opt["sweep"])
        for c in candidates:
            c.update(name=f"Routed · {c['overlap']}% overlap",messages=0,payload=0,test_count=len(test))
            if not c["covered"]:
                grade = "Untested routes"
            elif c["matches"]!=len(test) or c["max_tv"]>opt["max_tv"]:
                grade = "Drift too high"
            else:
                grade = "Within sample limit"
            record(c,grade)
    elif not opt["profile"] and not opt["compare_ids"]:
        notes.append("Structure only. No predictions or prompt dependencies measured.")
    # The deployed transport relays each boundary through the controller and returns
    # only the last logits. The planner's raw inter-piece metric is kept separate.
    wire = 2*(nodes-1)*4*((tokens*cfg["width"]*4+2)//3)+4*((cfg["vocab"]*4+2)//3)
    possible = [r for r in rows if r["fits"] and r["grade"] in ("Exact","Exact math","Within sample limit")]
    best = min(possible,key=lambda r:(r["link_ms"],r.get("max_tv",0),r.get("missing",0),r["peak"]),default=None)
    if not best:
        notes.append("No eligible split fits the weight limit. Increase capacity or change the computer count.")
    if opt["sweep"] and opt["profile"] and horizontal:
        notes.append("The same checks compare all overlaps. Test fresh prompts before trusting the selection.")
    if opt["export"] and not rows[0]["fits"]:
        raise ValueError("Pipeline exceeds a computer’s weight budget. Adjust capacity or computer count.")
    report = dict(schema="DEEPTRAINER.split/1",revision=info["revision"],model_bytes=total,nodes=nodes,
                  tokens=tokens,limit=limit,latency_ms=opt["latency_ms"],mbps=opt["mbps"],max_tv=opt["max_tv"],
                  plan=plan,candidates=rows,recommended=best["id"] if best else None,
                  notes=notes,controller_base64_bytes=wire,
                  method="Batch one FP32 prefill. Serialized link model, excluding compute. Weight limits exclude scratch.",
                  deployable="pipeline",manifest=None,compact=None)
    if "hub" in info:
        report["hub"] = info["hub"]
    if opt["compact"]:
        choice = next((row for row in rows if row["id"]==opt["compact"] and "routes" in row),None)
        if choice is None:
            raise ValueError("Select an analyzed overlap before exporting")
        if choice["fits"] and choice["grade"]=="Within sample limit":
            report["compact"] = dense.export(info,choice,test,opt["max_tv"],ctx)
        if not report["compact"]:
            report["recommended"] = "pipeline" if rows[0]["fits"] else None
            report["fallback"] = ("Compact export refused. " +
                ("The exact pipeline remains available." if rows[0]["fits"] else
                 "The exact pipeline exceeds your weight limit."))
            notes.append(report["fallback"])
    if opt["export"]:
        ctx.progress(.91,"Writing exact pipeline stages")
        report["manifest"] = pipeline.export(info,plan,ctx)
        if opt["compare_ids"]:
            ctx.progress(.95, "Comparing exported stages with the full model")
            comparison = pipeline.compare(info, ctx.work/report["manifest"], ids, ctx)
            report["comparison"] = comparison
            notes.append(f"Maximum absolute logit difference {comparison['max_abs_error']:.6g}. "
                         f"Next token locally {comparison['local_top']}, split {comparison['split_top']}.")
    ctx.check()
    guard(2*len(canonical(report))+sum(f.stat().st_size for f in ctx.work.rglob('*') if f.is_file()),ctx.disk)
    atomic_json(ctx.work/"split.json",report)
    ctx.progress(1,"Split analysis complete")
    return report


OPERATIONS = {"split_model":split_model}
EXAMPLES = {"split_model":DEFAULTS}
