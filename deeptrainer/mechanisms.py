"""Paired decoder interventions and out-of-sample tests of proposed mechanisms."""
from itertools import combinations
import math
from statistics import fmean
from types import SimpleNamespace

from .common import digest, guard
from .inference import _checked_ids, forward
from .models import inspect_model, load_model


def _integer(v, low, high, key):
    if type(v)!=int or not low<=v<=high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return v


class Probe:
    """The contrast and input position are fixed before testing any component."""
    def __init__(self, p, ctx):
        from .real import tokenizer
        self.ctx=ctx
        self.count=0
        self.source=p.get("model","")
        scan=SimpleNamespace(memory=ctx.memory,check=ctx.check,progress=lambda *_:ctx.check())
        meta=inspect_model(self.source,scan)
        self.revision=meta["revision"]
        if p.get("revision",self.revision)!=self.revision or not meta["capabilities"]["hooks"]:
            raise ValueError("Choose a matching runnable TINY or Pythia checkpoint")
        cfg=meta["config"]
        self.codec=tokenizer(self.source) if meta["capabilities"]["text"] else None
        self.limit=min(64,cfg["max_positions"])
        self.width=cfg["vocab"]
        guard(meta["parameters"]*4+4*self.limit*(self.width*2+32*cfg["width"]+cfg["heads"]*self.limit*3),ctx.memory)
        self.cfg,self.weights=load_model(self.source,self.revision,scan)
        self.target=_integer(p.get("target",-1),-1,self.width-1,"Target")
        self.foil=_integer(p.get("foil",-1),-1,self.width-1,"Foil")
        self.source_position=_integer(p.get("source_position",-1),-1,self.limit-1,"Source position")
        self.position=_integer(p.get("position",-1),-1,self.limit-1,"Prediction position")
        self.identity=p.get("intervention","zero")=="identity"
        if p.get("intervention","zero") not in ("zero","identity"):
            raise ValueError("Choose zero or identity")
        self.nodes={}
        for layer in range(cfg["layers"]):
            for h in range(cfg["heads"]):
                key=f"L{layer}H{h}"
                self.nodes[key]=dict(id=key,label=f"L{layer} · H{h}",layer=layer,kind="head",head=h)
            key=f"L{layer}M"
            self.nodes[key]=dict(id=key,label=f"L{layer} · MLP",layer=layer,kind="mlp",head=None)
        restrict=p.get("components",[])
        if restrict:
            if not isinstance(restrict,list) or not all(isinstance(k,str) and k in self.nodes for k in restrict):
                raise ValueError("Use component IDs such as L0H1 or L1M")
            self.nodes={k:self.nodes[k] for k in dict.fromkeys(restrict)}
        if not 1<=len(self.nodes)<=64:
            raise ValueError("Select at most 64 components")

    def encode(self, item):
        if isinstance(item,str):
            if not self.codec or len(item)>4096:
                raise ValueError("Text needs a local Pythia tokenizer and a short prompt")
            item=self.codec.encode(item).ids
        ids=_checked_ids(item,self.width,"Input")
        if len(ids)>self.limit or max(self.source_position,self.position)>=len(ids):
            raise ValueError("Check input length and selected token positions")
        return ids

    def score(self, ids, remove=(), *, control=False):
        import torch
        self.ctx.check()
        self.count+=1
        cuts={}
        for name in remove:
            node=self.nodes[name]
            path=f"blocks.{node['layer']}."+("down" if node["head"] is None else "head_output")
            cuts.setdefault(path,[]).append(node["head"])
        def edit(key,value):
            if key not in cuts:
                return None
            result=value.clone()
            if not self.identity and not control:
                pos=slice(None) if self.source_position<0 else self.source_position
                for head in cuts[key]:
                    if head is None:
                        result[:,pos,:]=0
                    else:
                        result[:,head,pos,:]=0
            return result
        with torch.inference_mode():
            logits=forward(self.weights,torch.tensor([ids]),self.cfg,edit if cuts else None)[0,self.position]
            if min(self.target,self.foil)<0:
                first,second=logits.topk(2).indices.tolist()
                if self.target<0:
                    self.target=first if first!=self.foil else second
                if self.foil<0:
                    self.foil=first if first!=self.target else second
            if self.target==self.foil:
                raise ValueError("Use two different token IDs")
            value=(logits[self.target]-logits[self.foil]).item()
            if not math.isfinite(value):
                raise ValueError("Nonfinite logit margin")
            return value

    def facts(self):
        return dict(revision=self.revision,target=self.target,foil=self.foil,
                    source_position=self.source_position,evaluations=self.count,
                    intervention="identity" if self.identity else "zero",
                    metric="Logit margin of target over foil. Positive loss supports the target.")


def attribute(p,ctx):
    probe=Probe(p,ctx)
    ids=probe.encode(p.get("text") or p.get("ids",[1,3,7]))
    cap=_integer(p.get("pairs",12),0,128,"Interaction budget")
    ref=probe.score(ids)
    error=abs(probe.score(ids,probe.nodes,control=True)-ref)
    measured={}
    edges=[]
    for i,(name,node) in enumerate(probe.nodes.items()):
        value=probe.score(ids,[name])
        measured[name]=dict(**node,ablated=value,effect=ref-value)
        edges.append(dict(source=name,target="out",effect=ref-value,kind="direct",joint=value))
        ctx.progress(.62*(i+1)/len(probe.nodes),f"Removing {node['label']}")
    pairs=[(a,b) for a,b in combinations(measured,2) if measured[a]["layer"]!=measured[b]["layer"]]
    pairs.sort(key=lambda ab:-sum(abs(measured[k]["effect"]) for k in ab))
    for i,(a,b) in enumerate(pairs[:cap]):
        if measured[a]["layer"]>measured[b]["layer"]:
            a,b=b,a
        joint=probe.score(ids,[a,b])
        excess=ref-joint-measured[a]["effect"]-measured[b]["effect"]
        edges.append(dict(source=a,target=b,kind="interaction",joint=joint,effect=excess))
        ctx.progress(.62+.38*(i+1)/min(cap,len(pairs)),f"Joint effect · {a} and {b}")
    ctx.progress(1.,"Interventions complete")
    return dict(schema="DEEPTRAINER.attribution/1",baseline=ref,identity_error=error,position=probe.position%len(ids),
                input_id=digest(ids),nodes=list(measured.values()),edges=edges,available_pairs=len(pairs),
                notes=["Interactions are excess joint margin losses across layers. They do not locate physical connections.",
                       "Pairs were prioritized by the sum of absolute single effects."],**probe.facts())


def _test(values, direction, rng):
    """Directional paired sign randomization with a bootstrap interval for the observed mean."""
    import numpy as np
    v=np.asarray(values,dtype=float)
    n=len(v)
    low,high=np.percentile(rng.choice(v,size=(2000,n)).mean(axis=1),[2.5,97.5])
    obs=v.sum()*direction
    exact=n<=15
    if exact:
        signs=1.-2.*((np.arange(2**n)[:,None]>>np.arange(n))&1)
    else:
        signs=rng.choice([-1.,1.],size=(8192,n))
    exceed=int(((signs*v).sum(axis=1)>=obs-1e-12).sum())
    p=exceed/len(signs) if exact else (1+exceed)/(1+len(signs))
    return dict(interval=[float(low),float(high)],p=p,exact=exact,randomizations=len(signs))


def search(p,ctx):
    import numpy as np
    probe=Probe(p,ctx)
    seed=_integer(p.get("seed",42),0,2**32-1,"Seed")
    rng=np.random.default_rng(seed)
    cap=_integer(p.get("budget",128),1,2048,"Forward pass budget")
    top=_integer(p.get("top",3),1,len(probe.nodes),"Shortlist")
    discovery,validation=[],[]
    seen=set()
    for key,rows in (("discovery",discovery),("validation",validation)):
        items=p.get(key,EXAMPLES["hypothesis_search"][key])
        if not isinstance(items,list) or not 2<=len(items)<=64:
            raise ValueError("Use 2–64 independent examples in each set")
        for example in items:
            ids=probe.encode(example)
            # The causal context ends at the observed prediction position.
            key_ids=tuple(ids[:1+probe.position%len(ids)])
            if key_ids in seen:
                raise ValueError("Repeated input or overlap between discovery and validation")
            seen.add(key_ids)
            rows.append(ids)
    needed=len(discovery)*(2+len(probe.nodes))+len(validation)*(2+top)
    if needed>cap:
        raise ValueError(f"Need {needed} forward passes. Raise the budget or reduce the sample or candidate count.")
    trace=[]
    def observe(rows, candidates, phase):
        effects={name:[] for name in candidates}
        for index,ids in enumerate(rows):
            base=probe.score(ids)
            replay=probe.score(ids,candidates,control=True)
            for name in candidates:
                ablated=probe.score(ids,[name])
                effects[name].append(replay-ablated)
                trace.append(dict(phase=phase,example=index,component=name,pass_number=probe.count,
                                  baseline=base,control=replay,ablated=ablated,effect=replay-ablated))
                ctx.progress(probe.count/needed,f"{phase.capitalize()} {index+1}/{len(rows)} · {name}")
        return effects
    discovery_effects=observe(discovery,list(probe.nodes),"discovery")
    ranking=sorted(probe.nodes,key=lambda n:-abs(fmean(discovery_effects[n])))
    selected=ranking[:top]
    directions={n:1 if fmean(discovery_effects[n])>=0 else -1 for n in selected}
    frozen=digest([probe.revision,probe.target,probe.foil,discovery,discovery_effects,selected,directions])
    validation_effects=observe(validation,selected,"validation")
    results=[]
    for i,name in enumerate(ranking):
        estimate=fmean(discovery_effects[name])
        row=dict(rank=i+1,component=name,discovery=estimate,validation=None,
                 interval=None,p=None,adjusted=None,status="Not selected")
        if name in selected:
            values=validation_effects[name]
            score=fmean(values)
            stats=_test(values,directions[name],rng)
            corrected=min(1.,top*stats["p"])
            if abs(estimate)<1e-9 or all(abs(x)<1e-9 for x in values):
                outcome="Null"
            elif score*directions[name]<=0:
                outcome="Reversed"
            elif corrected<=.05 and min(abs(x) for x in stats["interval"])>0 and math.prod(stats["interval"])>0:
                outcome="Supported"
            else:
                outcome="Inconclusive"
            text="reduces" if directions[name]>0 else "increases"
            row.update(**stats,validation=score,adjusted=corrected,status=outcome,
                       hypothesis=f"Removing {name} {text} the margin for token {probe.target} over {probe.foil}.")
        results.append(row)
    return dict(schema="DEEPTRAINER.search/1",candidates=results,trace=trace,seed=seed,budget=cap,
                position=probe.position,discovery_id=frozen,validation_id=digest(validation),
                discovery_count=len(discovery),validation_count=len(validation),shortlist=selected,
                identity_error=max(abs(r["baseline"]-r["control"]) for r in trace),
                supported=sum(r["status"]=="Supported" for r in results),
                notes=["Directional paired sign randomization assumes exchangeable signs under the null. Bonferroni across the shortlist.",
                       "95% bootstrap intervals summarize the validation mean. Interpret only with independent representative inputs."],
                **probe.facts())


OPERATIONS={"attribution":attribute,"hypothesis_search":search}
EXAMPLES={"attribution":dict(model="",ids=[1,3,7],target=-1,foil=-1,position=-1,source_position=-1,
                             pairs=12,components=[],intervention="zero"),
          "hypothesis_search":dict(model="",discovery=[[1,i,7] for i in (2,3,4,5,6,8)],
                                   validation=[[2,i,7] for i in range(2,14)],target=-1,foil=-1,
                                   position=-1,source_position=-1,components=[],top=3,budget=128,
                                   seed=42,intervention="zero")}
