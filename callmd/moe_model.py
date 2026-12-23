"""Bounded Mixtral decoder for studying exact expert placement on CPU."""
import hashlib
from .common import digest, guard
from . import models

CALIBRATION = [1,2,3,4,5,6,7,8,9,10,11,12,1,3,5,7,9,11,1,3,7,5,2,4]
VALIDATION = [11,8,3,5,7,2,1,10,12,3,9,4,6,1,7,3,5,9,11,2,4,7,8,1]


def shapes(c):
    d, h, n, v = (c[k] for k in ("hidden_size","intermediate_size","num_local_experts","vocab_size"))
    kv = c["num_key_value_heads"] * (d//c["num_attention_heads"])
    yield "model.embed_tokens.weight", (v,d)
    yield "model.norm.weight", (d,)
    if not c.get("tie_word_embeddings"):
        yield "lm_head.weight", (v,d)
    for l in range(c["num_hidden_layers"]):
        p = f"model.layers.{l}."
        for which in ("input","post_attention"):
            yield p+which+"_layernorm.weight", (d,)
        for projection in "qkvo":
            yield p+f"self_attn.{projection}_proj.weight", (kv if projection in "kv" else d,d)
        yield p+"block_sparse_moe.gate.weight", (n,d)
        for e in range(n):
            for w in (1,2,3):
                yield p+f"block_sparse_moe.experts.{e}.w{w}.weight", (d,h) if w==2 else (h,d)


def fixture():
    """Synthetic untrained decoder with a reproducible, correlated routing workload."""
    import torch
    c = dict(model_type="mixtral",hidden_size=24,num_attention_heads=4,num_key_value_heads=2,
             num_hidden_layers=2,intermediate_size=36,num_local_experts=8,num_experts_per_tok=2,
             vocab_size=64,max_position_embeddings=128,rms_norm_eps=1e-5,rope_theta=10000.)
    rng = torch.Generator().manual_seed(1597)
    weights = {}
    sha = hashlib.sha256()
    for name,shape in shapes(c):
        x = torch.ones(shape) if len(shape)==1 else torch.randn(shape,generator=rng)*.09
        if name.endswith("gate.weight"):
            # Two near-parallel router directions often select experts on opposite hosts.
            x[4:] = x[:4]+.016*torch.randn((4,24),generator=rng)
        sha.update(x.numpy().tobytes())
        weights[name] = x
    return c, weights, digest([c,sha.hexdigest()]), "Synthetic Mixtral · untrained"


def load(path=""):
    if not path:
        return fixture()
    from safetensors import safe_open
    from torch import isfinite
    entries = models.inventory(path)
    guard(4*sum(t["elements"] for t in entries.values()),512<<20)
    info,root,snapshots = models._scan(path,None)
    if info["tensors"]!=entries:
        raise ValueError("Mixtral source changed while loading")
    c = info["config"]
    for k,cap in dict(hidden_size=4096,num_attention_heads=128,num_key_value_heads=128,
                       intermediate_size=16384,num_local_experts=64,num_hidden_layers=32,
                       num_experts_per_tok=8,vocab_size=262144,max_position_embeddings=2**30).items():
        if type(c.get(k))!=int or not 1<=c[k]<=cap:
            raise ValueError(f"Missing or unsupported Mixtral {k}")
    d,heads = c["hidden_size"],c["num_attention_heads"]
    if (c.get("model_type")!="mixtral" or c.get("hidden_act","silu")!="silu" or
            c.get("rope_scaling") or c.get("auto_map") or c.get("quantization_config") or
            c.get("head_dim") not in (None,d//heads) or d%(2*heads) or heads%c["num_key_value_heads"]
            or c["num_experts_per_tok"]>c["num_local_experts"]
            or not 0<c["rms_norm_eps"]<=1 or not 0<c.get("rope_theta",1e6)<1e12):
        raise ValueError("Requires standard Mixtral SiLU experts and unscaled rotary attention")
    expected = dict(shapes(c))
    if (set(expected)!=set(entries) or any(tuple(t["shape"])!=expected[name] or
            t["dtype"] not in ("F16","BF16","F32") for name,t in entries.items())):
        raise ValueError("Weights do not match standard separate Mixtral expert tensors")
    weights = {}
    for name in sorted({t["file"] for t in entries.values()}):
        with safe_open(str(models.contained(root,name)),framework="pt",device="cpu") as f:
            for k in f.keys():
                x = f.get_tensor(k).float()
                if not isfinite(x).all():
                    raise ValueError("Nonfinite Mixtral weights")
                weights[k] = x
    models._verify_paths(root,snapshots)
    return c,weights,info["revision"],"Local Mixtral · FP32 evaluation"


def tensors(weights,layer,expert):
    prefix = f"model.layers.{layer}.block_sparse_moe.experts.{expert}."
    return tuple(weights[prefix+f"w{i}.weight"] for i in (1,2,3))


def evaluate(x, rows, lookup):
    """Apply every selected SwiGLU expert exactly once at its original gate weight."""
    import torch
    from torch.nn.functional import linear,silu
    output = torch.zeros_like(x)
    batches = {}
    for token,row in enumerate(rows):
        for e,gate in row:
            batches.setdefault(e,[]).append((token,gate))
    for e in sorted(batches):
        pos,gate = zip(*batches[e])
        y = x[list(pos)]
        a,b,c = lookup(e)
        y = linear(silu(linear(y,a))*linear(y,c),b)
        output[list(pos)] += y*torch.tensor(gate,dtype=x.dtype)[:,None]
    if not output.isfinite().all():
        raise ValueError("Nonfinite expert result")
    return output


def forward(model,ids,run=None):
    """A full, causal, batch-one prefill. Only the expert matmuls may run remotely."""
    import torch
    from torch.nn.functional import linear,scaled_dot_product_attention
    c,w = model[:2]
    if (not 1<=len(ids)<=min(128,c["max_position_embeddings"]) or
            any(type(i)!=int or not 0<=i<c["vocab_size"] for i in ids)):
        raise ValueError("Enter 1–128 token IDs within the local model's context and vocabulary")
    n,heads,kv = len(ids),c["num_attention_heads"],c["num_key_value_heads"]
    d = c["hidden_size"]//heads
    omega = c.get("rope_theta",1e6)**(-torch.arange(0,d,2).float()/d)
    phase = torch.outer(torch.arange(n).float(),omega).repeat(1,2)
    cos,sin = phase.cos(),phase.sin()
    def norm(x,key):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+c["rms_norm_eps"])*w[key+".weight"]
    trace = []
    with torch.inference_mode():
        x = w["model.embed_tokens.weight"][ids]
        for layer in range(c["num_hidden_layers"]):
            prefix = f"model.layers.{layer}."
            h = norm(x,prefix+"input_layernorm")
            def project(which):
                y = linear(h,w[prefix+f"self_attn.{which}_proj.weight"]).view(n,-1,d).transpose(0,1)
                if which!="v":
                    a,b = y.chunk(2,dim=-1)
                    y = y*cos+torch.cat((-b,a),-1)*sin
                return y if which=="q" else y.repeat_interleave(heads//kv,dim=0)
            window = c.get("sliding_window") or n
            mask = torch.ones(n,n,dtype=torch.bool).tril().triu(1-window)
            attended = scaled_dot_product_attention(project("q"),project("k"),project("v"),attn_mask=mask)
            x = x+linear(attended.transpose(0,1).reshape(n,-1),w[prefix+"self_attn.o_proj.weight"])
            hidden = norm(x,prefix+"post_attention_layernorm")
            scores = linear(hidden,w[prefix+"block_sparse_moe.gate.weight"]).softmax(-1)
            gates,indices = scores.topk(c["num_experts_per_tok"],dim=-1)
            gates = gates/gates.sum(-1,keepdim=True)
            rows = [list(zip(i,g)) for i,g in zip(indices.tolist(),gates.tolist())]
            trace.append(rows)
            if run is None:
                x = x+evaluate(hidden,rows,lambda e:tensors(w,layer,e))
            else:
                x = x+run(layer,hidden,rows)
        logits = linear(norm(x,"model.norm"),w.get("lm_head.weight",w["model.embed_tokens.weight"]))
        if not logits.isfinite().all():
            raise ValueError("Nonfinite logits")
        return logits,trace
