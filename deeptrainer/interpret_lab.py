"""Controlled, local feature interventions on the same decoder across three hook engines."""
from importlib.metadata import version
import random
from types import SimpleNamespace

from .common import VERSION, guard
from .inference import _checked_ids, forward
from .models import inspect_model, load_model


EXAMPLES = {"feature_study": dict(backend="native", model="", clean=[1, 3, 7], corrupt=[1, 3, 4],
                                  layer=0, site="output", position=-1, target=7, foil=4,
                                  top=4, features=[], seed=7, budget=16)}


def _integer(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return value


def _adapter(backend, weights, config, key, pos):
    """Each instance owns its decoder. Only the selected activation is exposed."""
    import torch

    def edit(x, replacement):
        if replacement is None:
            return x
        changed = x.clone()
        changed[0, pos] = replacement
        return changed

    if backend == "native":
        def native(ids, replacement):
            observed = []

            def hook(name, x):
                if name == key:
                    changed = edit(x, replacement)
                    observed.append(changed[0, pos].clone())
                    return changed

            logits = forward(weights, ids, config, hook)
            if len(observed) != 1:
                raise ValueError(f"Expected one hit at {key}, got {len(observed)}")
            return logits[0, -1], observed[0]

        return native, VERSION

    try:
        if backend == "transformer_lens":
            from transformer_lens.hook_points import HookedRootModule, HookPoint
            base, probe = HookedRootModule, HookPoint
            installed = version("transformer-lens")
        else:
            from nnsight import NNsight
            base, probe = torch.nn.Module, torch.nn.Identity
            installed = version("nnsight")
    except ImportError as error:
        raise ValueError(f"{backend} unavailable. Install its local research dependencies. {error}") from error

    class Decoder(base):
        def __init__(self):
            super().__init__()
            self.probe = probe()
            if backend == "transformer_lens":
                self.setup()

        def forward(self, ids):
            def observe(name, x):
                if name == key:
                    return self.probe(x)

            return forward(weights, ids, config, observe)

    decoder = Decoder().eval()
    if backend == "transformer_lens":
        def lens(ids, replacement):
            def intervene(x, hook):
                return edit(x, replacement)

            with decoder.hooks(fwd_hooks=[("probe", intervene)]):
                logits, cache = decoder.run_with_cache(ids, names_filter=["probe"])
            if "probe" not in cache:
                raise ValueError(f"TransformerLens missed {key}")
            return logits[0, -1], cache["probe"][0, pos].clone()

        return lens, installed

    # Plain NNsight wraps an in-memory torch module and traces locally.
    model = NNsight(decoder)

    def trace(ids, replacement):
        with model.trace(ids):
            if replacement is not None:
                model.probe.output[0, pos] = replacement
            observed = model.probe.output[0, pos].clone().save()
            logits = model.output[0, -1].clone().save()
        return logits, observed

    return trace, installed


def feature_study(params, ctx):
    import torch

    defaults = EXAMPLES["feature_study"]
    if set(params) - defaults.keys():
        raise ValueError("Unsupported feature study option. Only local decoder interventions are available.")
    p = {**defaults, **params}
    backend, source = p["backend"], p["model"]
    if backend not in ("native", "transformer_lens", "nnsight"):
        raise ValueError("Unknown local intervention backend")
    if not isinstance(source, str) or "://" in source:
        raise ValueError("Select a local model path or leave it empty for TINY")
    ctx.check()
    scan = SimpleNamespace(memory=ctx.memory, check=ctx.check, progress=lambda *_: ctx.check())
    meta = inspect_model(source, scan)
    if not meta["capabilities"]["hooks"]:
        raise ValueError("Feature hooks unavailable. Choose TINY or a supported local Pythia checkpoint.")
    cfg = meta["config"]
    clean, corrupt = (_checked_ids(p[name], cfg["vocab"], name) for name in ("clean", "corrupt"))
    length = len(clean)
    if length != len(corrupt) or length > min(64, cfg["max_positions"]):
        raise ValueError("Clean and corrupt inputs must have matching lengths within the context and 64 tokens")
    target, foil = _checked_ids([p["target"], p["foil"]], cfg["vocab"], "target/foil")
    if target == foil:
        raise ValueError("Target and foil must differ")
    layer = _integer("layer", p["layer"], 0, cfg["layers"] - 1)
    pos = _integer("position", p["position"], -1, length - 1) % length
    site = p["site"]
    if site not in ("output", "hidden"):
        raise ValueError("Site must be output or hidden")
    width = cfg["width" if site == "output" else "mlp_width"]
    key = f"blocks.{layer}.{site}"
    features = _checked_ids(p["features"], width, "feature", empty=True)
    if len(features) != len(set(features)) or len(features) > 32:
        raise ValueError("Select up to 32 distinct features")
    top = _integer("top", p["top"], 1, min(width, 32))
    seed = _integer("seed", p["seed"], 0, 2**32 - 1)
    required = 4 + 2 * (len(features) or top)
    budget = _integer("budget", p["budget"], 1, 68)
    if required > budget:
        raise ValueError(f"Forward budget too small. Need {required} evaluations")
    guard(4 * (meta["parameters"] + length * (3 * cfg["vocab"] + 4 * length * cfg["heads"]
              + 16 * cfg["width"] + 4 * cfg["mlp_width"])), ctx.memory)
    cfg, weights = load_model(source, meta["revision"], scan)
    run, installed = _adapter(backend, weights, cfg, key, pos)
    trials, rows = [], []

    def trial(kind, ids, replacement=None, feature=None, baseline=None):
        ctx.check()
        ctx.progress(len(trials) / required, f"Measuring {key} · {kind} ({len(trials)+1}/{required})")
        tokens = torch.tensor([ids], dtype=torch.long)
        if kind == "repeat":
            # Uninstrumented replay detects lingering changes to the underlying decoder.
            logits = forward(weights, tokens, cfg)[0, -1]
            vector = None
        else:
            logits, vector = run(tokens, replacement)
            if vector.shape != (width,) or not torch.isfinite(vector).all():
                raise ValueError(f"Invalid activation at {key}")
            if replacement is not None and not torch.equal(vector, replacement):
                raise ValueError(f"Intervention at {key} did not set the requested coordinates")
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite model logits")
        a, b = logits[target].item(), logits[foil].item()
        score = a - b
        trials.append(dict(kind=kind, feature=feature, score=score, target_logit=a, foil_logit=b,
                           delta=score - baseline if baseline is not None else 0.))
        return score, vector, logits

    with torch.no_grad():
        clean_score, x, original = trial("clean", clean)
        corrupt_score, y, contrast = trial("corrupt", corrupt, baseline=clean_score)
        gap = clean_score - corrupt_score
        _, _, identity = trial("identity", corrupt, y.clone(), baseline=corrupt_score)
        identity_error = (contrast - identity).abs().max().item()
        if identity_error > 1e-6:
            raise ValueError("Identity intervention changed the corrupt logits")
        variation = (x.double() - y.double()).abs().tolist()
        ranked = features or list(range(width))
        random.Random(seed).shuffle(ranked)
        ranked.sort(key=variation.__getitem__, reverse=True)
        for feature in ranked[:len(features) or top]:
            patched, ablated = y.clone(), x.clone()
            patched[feature] = x[feature]
            ablated[feature] = 0
            patch, _, _ = trial("patch", corrupt, patched, feature, corrupt_score)
            zero, _, _ = trial("ablate", clean, ablated, feature, clean_score)
            effect = patch - corrupt_score
            rows.append(dict(feature=feature, clean=x[feature].item(), corrupt=y[feature].item(),
                             variation=variation[feature], patched=patch, ablated=zero, effect=effect,
                             ablation_effect=zero - clean_score, recovery=effect / gap if gap else None))
        _, _, replay = trial("repeat", clean, baseline=clean_score)
        repeat_error = (original - replay).abs().max().item()
        if repeat_error > 1e-6:
            raise ValueError("Clean replay changed after intervention")
    ctx.check()
    ctx.progress(1., "Checked identity intervention and unmodified clean replay")
    return dict(schema="DEEPTRAINER.feature-study/1", backend=backend, version=installed,
                method="single-coordinate clean replacement and zero ablation",
                selection="explicit" if features else "largest absolute activation change",
                budget=budget, torch_version=str(torch.__version__),
                revision=meta["revision"], family=meta["config"]["family"], seed=seed,
                inputs=dict(clean=clean, corrupt=corrupt), layer=layer, site=site, position=pos,
                target=target, foil=foil, samples=2, hook=key, clean=clean_score, corrupt=corrupt_score,
                gap=gap, identity_error=identity_error, repeat_error=repeat_error, evaluations=len(trials),
                features=rows, trials=trials,
                notes=["Zero-based coordinates. Output is the block residual and hidden is the activated MLP.",
                       "One matched pair. Absolute activation change ranks coordinates, seed breaks ties.",
                       "Scores are target minus foil logits at the final token. Patch measures change from "
                       "corrupt after clean replacement. Ablation measures change from clean after zeroing.",
                       "Recovery divides patch effect by the clean minus corrupt gap. A zero gap is undefined.",
                       "A single pair cannot establish general selectivity or statistical confidence."])


OPERATIONS = {"feature_study": feature_study}
