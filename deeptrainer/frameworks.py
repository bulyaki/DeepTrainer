"""Explicit, local-only inference adapters. Model directories never supply executable code."""
from hashlib import sha256
from importlib import import_module, metadata
import math
from pathlib import Path

from .common import canonical, digest, file_sha, file_signature, guard
from .models import contained, _header, _parse, _verify_paths

_DECODERS = ("gpt_neox", "gpt2", "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "phi3")
_PIPELINES = ("StableDiffusionPipeline", "StableDiffusionXLPipeline")
_DEVICES = ("cpu", "mps", "cuda")
_PROVIDERS = ("CPUExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider",
              "DmlExecutionProvider", "ROCMExecutionProvider", "OpenVINOExecutionProvider")


def _runtime(name):
    try:
        return import_module(name)
    except (ImportError, OSError) as exc:
        raise ValueError(f"Unavailable {name} runtime. Check the local framework environment.") from exc


def _check_keys(p, op):
    if set(p) - set(EXAMPLES[op]):
        raise ValueError("Unexpected framework option")


def _int(value, low, high, field):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} must be an integer in {low}–{high}")
    return value


def _float(value, low, high, field):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"Invalid {field}")
    return float(value)


def _prompt(value, optional=False):
    if not isinstance(value, str) or (not optional and not value.strip()) or len(value) > 8192:
        raise ValueError("Provide a prompt of up to 8192 characters")
    return value


def _path(p):
    if not isinstance(p.get("model"), str) or not p["model"].strip():
        raise ValueError("Choose a local model")
    return Path(p["model"]).expanduser().resolve(strict=True)


def _devices(torch):
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def _settings(p):
    torch = _runtime("torch")
    device = p.get("device", "cpu")
    if device not in _DEVICES or device not in _devices(torch):
        raise ValueError(f"Unavailable framework device {device}")
    seed = _int(p.get("seed", 0), 0, 2**32 - 1, "seed")
    return torch, device, seed


def capabilities(p, ctx):
    _check_keys(p, "framework_capabilities")
    versions = {}
    for name in ("transformers", "tokenizers", "diffusers", "torch", "Pillow", "onnx", "onnxruntime",
                 "transformer-lens", "nnsight", "mlflow-skinny", "wandb", "nbformat", "ipykernel"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    devices, providers, errors = [], [], {}
    for name in ("torch", "onnxruntime"):
        try:
            if name == "torch":
                devices = _devices(_runtime(name))
            else:
                providers = [p for p in _runtime(name).get_available_providers() if p in _PROVIDERS]
        except (ValueError, RuntimeError) as exc:
            errors[name] = str(exc)
    return dict(schema="DEEPTRAINER.frameworks/1", versions=versions, devices=devices, providers=providers,
                errors=errors, decoders=list(_DECODERS), pipelines=list(_PIPELINES),
                policy="Local SafeTensors and bounded ONNX only. Installed versions require per-model validation.")


def _json(root, name):
    path = contained(root, name)
    guard(path.stat().st_size, 4 << 20)
    return _parse(path.read_bytes(), name)


def _weights(root, ctx, components, scratch):
    """Verify every selected local weight asset before model construction."""
    snapshots, hashes = {}, {}
    total = 0
    for component in components:
        directory = root / component
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"Missing or unsafe model component {component}")
        for path in sorted(directory.iterdir()):
            ctx.check()
            name = path.relative_to(root).as_posix()
            if path.is_symlink() or path.name.lower() in ("adapter_config.json", "custom_generate", "chat_templates"):
                raise ValueError(f"Unsupported checkpoint reference {name}")
            if path.is_dir():
                continue
            if path.suffix.lower() in (".bin", ".pt", ".pth", ".pkl", ".ckpt", ".py"):
                raise ValueError(f"Use a SafeTensors-only local directory without model code ({name})")
            if path.suffix.lower() not in (".safetensors", ".json", ".txt", ".model", ".jinja"):
                continue
            if path.suffix != path.suffix.lower():
                raise ValueError(f"Use lowercase model file extensions ({name})")
            if len(snapshots) >= 2048:
                raise ValueError("Too many model assets")
            path = contained(root, name)
            signature = file_signature(path.stat())
            size = signature[2]
            if path.suffix == ".safetensors":
                with path.open("rb") as stream:
                    tensors = _header(stream, name, size, min(32 << 20, ctx.memory))
                if any(t["dtype"] not in ("F32", "F16", "BF16", "I64", "I32", "U8", "BOOL")
                       for t in tensors.values()):
                    raise ValueError(f"Unsupported weight precision in {name}")
                total += max(size, 4 * sum(t["elements"] for t in tensors.values()))
            else:
                guard(size, 64 << 20)
                total += size
            guard(total + scratch, ctx.memory)
            snapshots[name] = (path, signature)
    if not any(k.endswith(".safetensors") for k in snapshots):
        raise ValueError("Missing local SafeTensors weights")
    for i, (name, (path, _)) in enumerate(snapshots.items()):
        ctx.progress(0.2*i/len(snapshots), f"Verifying {name}")
        if name.endswith(".index.json"):
            mapping = _json(root, name).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("Missing shard mapping")
            for shard in mapping.values():
                if (not isinstance(shard, str) or not shard.endswith(".safetensors")
                        or "/" in shard or "\\" in shard or (Path(name).parent/shard).as_posix() not in snapshots):
                    raise ValueError("Missing or unsafe weight shard")
        elif name.endswith("config.json"):
            cfg = _json(root, name)
            if any(cfg.get(k) for k in ("auto_map", "custom_pipelines", "quantization_config", "custom_op",
                                        "configuration_files", "auto_class")):
                raise ValueError(f"Custom or unsupported loader in {name}")
            if name.startswith("tokenizer") and name.endswith("/tokenizer_config.json"):
                if any(cfg.get(k) for k in ("fast_tokenizer_files", "vocab_file", "merges_file", "tokenizer_file")):
                    raise ValueError(f"Unsupported file override in {name}")
                _int(cfg.get("model_max_length", 77), 1, 2048, "model_max_length")
            if name == "scheduler/scheduler_config.json":
                _int(cfg.get("num_train_timesteps", 1000), 1, 100000, "num_train_timesteps")
        fingerprint = sha256()
        with path.open("rb") as stream:
            while data := stream.read(1 << 20):
                ctx.check()
                fingerprint.update(data)
        hashes[name] = fingerprint.hexdigest()
    _verify_paths(root, snapshots)
    return digest(hashes), snapshots


def generate(p, ctx):
    """Decode directly through the requested Transformers model with explicit greedy or seeded sampling."""
    _check_keys(p, "framework_generate")
    root = _path(p)
    prompt = _prompt(p.get("prompt"))
    steps = _int(p.get("max_new_tokens", 16), 1, 128, "max_new_tokens")
    temperature = _float(p.get("temperature", 0), 0, 5, "temperature")
    cfg = _json(root, "config.json")
    kind = cfg.get("model_type")
    if kind not in _DECODERS:
        raise ValueError("Unsupported local causal decoder. See framework capabilities.")
    if not any((root / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")):
        raise ValueError("Expected model.safetensors or its shard index")
    tokenizer = contained(root, "tokenizer.json")
    width = _int(cfg.get("hidden_size", cfg.get("n_embd")), 1, 32768, "hidden_size")
    vocab = _int(cfg.get("vocab_size"), 1, 1 << 20, "vocab_size")
    layers = _int(cfg.get("num_hidden_layers", cfg.get("n_layer")), 1, 512, "layers")
    context = _int(cfg.get("max_position_embeddings", cfg.get("n_positions")), 1, 2**26, "context")
    guard(4*(width*vocab + layers*width**2), ctx.memory)
    guard(tokenizer.stat().st_size, min(64 << 20, ctx.memory))
    tokens = _runtime("tokenizers").Tokenizer.from_file(str(tokenizer))
    tokens.no_padding()
    tokens.no_truncation()
    ids = tokens.encode(prompt).ids
    length = len(ids) + steps
    if not ids or max(ids) >= vocab or length > min(context, 2048):
        raise ValueError("Invalid token IDs or prompt and generation exceed the supported context")
    revision, snapshots = _weights(root, ctx, [""], 4*length*(vocab + 32*width))
    torch, device, seed = _settings(p)
    transformers = _runtime("transformers")
    ctx.progress(.2, "Loading local Transformers decoder")
    model, loading = transformers.AutoModelForCausalLM.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("Incomplete or incompatible decoder weights")
    model.eval().to(device)
    _verify_paths(root, snapshots)
    eos = model.config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    generated = []
    with torch.inference_mode():
        for i in range(steps):
            ctx.check()
            inputs = torch.tensor([ids + generated], device=device)
            logits = model(input_ids=inputs, use_cache=False).logits[0, -1].float().cpu()
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite decoder output")
            if temperature:
                probs = torch.softmax((logits-logits.max()) / temperature, dim=0)
                token = int(torch.multinomial(probs, 1, generator=generator).item())
            else:
                token = int(logits.argmax().item())
            generated.append(token)
            ctx.progress(.25 + .75*len(generated)/steps, f"Decoded token {i+1}")
            if token in stop:
                break
    _verify_paths(root, snapshots)
    return dict(schema="DEEPTRAINER.generation/1", backend="transformers", version=transformers.__version__,
                device=device, revision=revision, architecture=kind, input_ids=ids, generated_ids=generated,
                text=tokens.decode(generated), seed=seed, temperature=temperature, precision="float32")


_COMPONENTS = {
    "text_encoder": ("transformers", {"CLIPTextModel"}),
    "text_encoder_2": ("transformers", {"CLIPTextModelWithProjection"}),
    "tokenizer": ("transformers", {"CLIPTokenizer", "CLIPTokenizerFast"}),
    "tokenizer_2": ("transformers", {"CLIPTokenizer", "CLIPTokenizerFast"}),
    "feature_extractor": ("transformers", {"CLIPImageProcessor", "CLIPFeatureExtractor"}),
    "image_encoder": ("transformers", {"CLIPVisionModelWithProjection"}),
    "unet": ("diffusers", {"UNet2DConditionModel"}),
    "vae": ("diffusers", {"AutoencoderKL"}),
    "safety_checker": ("stable_diffusion", {"StableDiffusionSafetyChecker"}),
    "scheduler": ("diffusers", {"DDPMScheduler", "PNDMScheduler", "DDIMScheduler", "EulerDiscreteScheduler",
                                  "EulerAncestralDiscreteScheduler", "DPMSolverMultistepScheduler", "LMSDiscreteScheduler"}),
}


def diffuse(p, ctx):
    _check_keys(p, "framework_diffuse")
    root = _path(p)
    prompt = _prompt(p.get("prompt"))
    negative = _prompt(p.get("negative_prompt", ""), True)
    width, height = (_int(p.get(k, 512), 32, 1024, k) for k in ("width", "height"))
    if width % 8 or height % 8:
        raise ValueError("Use multiple-of-eight image dimensions")
    steps = _int(p.get("steps", 20), 1, 100, "steps")
    guidance = _float(p.get("guidance", 7.5), 0, 30, "guidance")
    guard(width * height * 4 + 65536, ctx.disk)
    index = _json(root, "model_index.json")
    kind = index.get("_class_name")
    if kind not in _PIPELINES:
        raise ValueError("Use a complete local Stable Diffusion or SDXL text-to-image pipeline.")
    components = [""]
    for key, value in index.items():
        if key in ("_class_name", "_diffusers_version", "_name_or_path", "requires_safety_checker",
                   "force_zeros_for_empty_prompt", "add_watermarker"):
            continue
        if key not in _COMPONENTS:
            raise ValueError(f"Unsupported pipeline component {key}")
        if value == [None, None]:
            continue
        library, classes = _COMPONENTS[key]
        if not isinstance(value, list) or len(value) != 2 or value[0] != library or value[1] not in classes:
            raise ValueError(f"Unsupported local implementation for {key}")
        components.append(key)
    required = {"text_encoder", "unet", "vae", "tokenizer", "scheduler"}
    if kind == "StableDiffusionXLPipeline":
        required.update(("text_encoder_2", "tokenizer_2"))
    if required.difference(components):
        raise ValueError("Missing pipeline components")
    revision, snapshots = _weights(root, ctx, components, width * height * 2048)
    for component in set(components) & {"text_encoder", "text_encoder_2", "image_encoder", "unet",
                                        "vae", "safety_checker"}:
        base = "diffusion_pytorch_model" if component in ("unet", "vae") else "model"
        if not any(f"{component}/{base}.safetensors{suffix}" in snapshots for suffix in ("", ".index.json")):
            raise ValueError(f"Missing local SafeTensors weights for {component}")
    torch, device, seed = _settings(p)
    diffusers = _runtime("diffusers")
    ctx.progress(.2, "Loading local Diffusers components")
    # Local Diffusers loaders take the pipeline and component classes from model_index.json.
    # Their names were restricted to installed implementations above.
    pipeline = getattr(diffusers, kind).from_pretrained(
        str(root), local_files_only=True, use_safetensors=True, torch_dtype=torch.float32)
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    _verify_paths(root, snapshots)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def update(pipe, i, timestep, state):
        ctx.check()
        ctx.progress(.25 + .7*(i+1)/max(steps, len(pipe.scheduler.timesteps)), f"Denoising step {i+1}")
        return state

    ctx.check()
    with torch.inference_mode():
        output = pipeline(prompt=prompt, negative_prompt=negative, width=width, height=height,
                          num_inference_steps=steps, guidance_scale=guidance,
                          generator=generator, callback_on_step_end=update)
    ctx.check()
    _verify_paths(root, snapshots)
    image = output.images[0]
    if image.size != (width, height):
        raise ValueError("Unexpected output dimensions")
    target = ctx.work / "generation.png"
    image.save(target)
    ctx.progress(1, "Saved generated image")
    return dict(schema="DEEPTRAINER.diffusion/1", backend="diffusers", version=diffusers.__version__,
                device=device, revision=revision, architecture=kind, seed=seed, precision="float32",
                image=target.name, sha256=file_sha(target), width=width, height=height, steps=steps,
                guidance=guidance, filtered=getattr(output, "nsfw_content_detected", None))


_ONNX_TYPES = {"BOOL": "bool", "FLOAT16": "float16", "FLOAT": "float32", "DOUBLE": "float64",
               **{f"{sign}INT{bits}": f"{sign.lower()}int{bits}" for sign in ("", "U") for bits in (8, 16, 32, 64)}}
_ONNX_OPERATORS = frozenset("""
    Abs Add And ArgMax ArgMin AveragePool BatchNormalization Cast Ceil Clip Concat Constant
    Conv Cos Div Elu Equal Erf Exp Flatten Floor Gather GatherElements Gemm GlobalAveragePool
    GlobalMaxPool Greater GreaterOrEqual Identity LayerNormalization LeakyRelu Less LessOrEqual
    Log LogSoftmax MatMul Max MaxPool Mean Min Mul Neg Not Or Pow Reciprocal ReduceMax ReduceMean
    ReduceMin ReduceSum Relu Reshape Round Shape Sigmoid Sin Softmax Sqrt Squeeze Sub Sum Tanh
    Transpose Unsqueeze Where
""".split())


def _spec(onnx, port):
    tensor = port.type.tensor_type
    shape = [d.dim_param or (d.dim_value if d.HasField("dim_value") else None)
             for d in tensor.shape.dim] if tensor.HasField("shape") else None
    return dict(name=port.name, dtype=onnx.TensorProto.DataType.Name(tensor.elem_type), shape=shape)


def _validate_graph(onnx, model, memory):
    g = model.graph
    if len(model.opset_import) != 1 or model.opset_import[0].domain or not 11 <= model.opset_import[0].version <= 23:
        raise ValueError("Expected a standard ONNX graph with a single opset from 11 to 23")
    if model.functions or model.training_info or g.sparse_initializer:
        raise ValueError("Unsupported ONNX functions, training graph or sparse data")
    if len(g.node) > 4096 or len(g.input) > 64 or not 1 <= len(g.output) <= 64:
        raise ValueError("Unsupported ONNX graph size")
    tensors = list(g.initializer)
    for node in g.node:
        if node.domain or node.op_type not in _ONNX_OPERATORS:
            raise ValueError(f"Unsupported ONNX operator {node.domain}.{node.op_type}")
        for attr in node.attribute:
            if (attr.HasField("g") or attr.graphs or attr.sparse_tensors or attr.HasField("sparse_tensor")):
                raise ValueError("Unsupported ONNX subgraph or sparse attribute")
            if attr.HasField("t"):
                tensors.append(attr.t)
            tensors.extend(attr.tensors)
    for t in tensors:
        if t.data_location == onnx.TensorProto.EXTERNAL or t.external_data:
            raise ValueError("External ONNX tensor data is inspection-only")
        if onnx.TensorProto.DataType.Name(t.data_type) not in _ONNX_TYPES:
            raise ValueError("Unsupported ONNX tensor type")
        if len(t.dims) > 8 or any(n <= 0 for n in t.dims):
            raise ValueError("Unsupported ONNX initializer shape")
        guard(math.prod(t.dims), memory)
    onnx.checker.check_model(model)


def _feed(np, spec, values, symbols):
    name, shape = spec["name"], spec["shape"]
    if shape is None or len(shape) > 8 or spec["dtype"] not in _ONNX_TYPES:
        raise ValueError(f"Unsupported tensor type or rank for {name}")
    dtype = np.dtype(_ONNX_TYPES[spec["dtype"]])
    # Validate the JSON scalars before numpy can truncate, coerce booleans or wrap integers.
    limits = np.iinfo(dtype) if dtype.kind in "iu" else None

    def validate(data, axis):
        if axis == len(shape):
            if limits is not None:
                valid = type(data) is int and limits.min <= data <= limits.max
            elif dtype.kind == "b":
                valid = type(data) is bool
            else:
                valid = type(data) in (int, float) and abs(data) <= float(np.finfo(dtype).max)
            if not valid:
                raise ValueError(f"Invalid {dtype} input for {name}")
            return
        if type(data) is not list or not data:
            raise ValueError(f"Invalid rank for {name}")
        dim = shape[axis]
        if type(dim) is str:
            dim = symbols.setdefault(dim, len(data))
        if dim is not None and dim != len(data):
            raise ValueError(f"Incorrect dimension {axis} for {name}")
        for child in data:
            validate(child, axis+1)
    validate(values, 0)
    return np.asarray(values, dtype=dtype)


def _onnx_budget(onnx, np, model, feeds, budget):
    # Infer intermediate storage after resolving dynamic input dimensions. Do not rely on
    # untrusted intermediate shape annotations to establish allocation bounds.
    for port in model.graph.input:
        if port.name in feeds:
            for dim, size in zip(port.type.tensor_type.shape.dim, feeds[port.name].shape):
                dim.dim_value = size
    del model.graph.value_info[:]
    for port in model.graph.output:
        port.type.tensor_type.ClearField("shape")
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True, check_type=True)
    g = inferred.graph
    ports = {p.name: _spec(onnx, p) for p in [*g.input, *g.value_info, *g.output]}
    if any(name and name not in ports for node in g.node for name in node.output):
        raise ValueError("Cannot bound ONNX intermediate storage")
    total = 0
    for port in ports.values():
        shape = port["shape"]
        if (port["dtype"] not in _ONNX_TYPES or shape is None or len(shape) > 8
                or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError(f"Unbounded ONNX tensor {port['name']}")
        total += math.prod(shape) * np.dtype(_ONNX_TYPES[port["dtype"]]).itemsize
    count = sum(math.prod(ports[p.name]["shape"]) for p in g.output)
    guard(count, 65536)
    guard(total + count*32, budget)
    return inferred


def onnx_run(p, ctx):
    _check_keys(p, "framework_onnx")
    path = _path(p)
    inspect = p.get("inspect_only", False)
    if type(inspect) is not bool or not path.is_file() or path.suffix.lower() != ".onnx":
        raise ValueError("Choose a local .onnx model and boolean inspect_only")
    ctx.check()
    cap = min(128 << 20, ctx.memory // 4)
    guard(path.stat().st_size, cap)
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    guard(len(raw), cap)
    onnx = _runtime("onnx")
    model = onnx.load_model_from_string(raw)
    g = model.graph
    initializers = {t.name for t in g.initializer}
    specs = [_spec(onnx, port) for port in g.input if port.name not in initializers]
    report = dict(schema="DEEPTRAINER.onnx/1", backend="onnxruntime", revision=sha256(raw).hexdigest(),
                  executed=False, input_specs=specs, output_specs=[_spec(onnx, port) for port in g.output],
                  opsets={o.domain: o.version for o in model.opset_import}, nodes=len(g.node), diagnostics=[])
    try:
        _validate_graph(onnx, model, ctx.memory)
    except (ValueError, onnx.checker.ValidationError) as exc:
        if not inspect:
            raise ValueError(str(exc)) from exc
        report["diagnostics"].append(str(exc))
    if inspect:
        return report
    ctx.progress(.2, "Checking ONNX inputs")
    inputs = p.get("inputs", {})
    if not isinstance(inputs, dict) or set(inputs) != {s["name"] for s in specs}:
        raise ValueError("Provide exactly the named ONNX inputs. Use inspect_only to list them.")
    guard(len(canonical(inputs)), min(1 << 20, ctx.memory // 16))
    np, ort = _runtime("numpy"), _runtime("onnxruntime")
    provider = p.get("provider", "CPUExecutionProvider")
    if provider not in _PROVIDERS or provider not in ort.get_available_providers():
        raise ValueError(f"Unavailable local ONNX provider {provider}")
    symbols = {}
    feeds = {s["name"]: _feed(np, s, inputs[s["name"]], symbols) for s in specs}
    graph = _onnx_budget(onnx, np, model, feeds, ctx.memory - 4*len(raw))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    if provider != "CPUExecutionProvider":
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    ctx.check()
    ctx.progress(.5, "Loading ONNX graph")
    session = ort.InferenceSession(graph.SerializeToString(), options, providers=[provider])
    session.disable_fallback()
    if session.get_providers() != [provider]:
        raise ValueError("ONNX Runtime did not activate the requested provider exclusively")
    ctx.check()
    ctx.progress(.8, "Executing ONNX graph")
    outputs = session.run(None, feeds)
    ctx.check()
    if any(not np.isfinite(value).all() for value in outputs):
        raise ValueError("Nonfinite ONNX output")
    report.update(executed=True, provider=provider, version=ort.__version__,
                  outputs={port.name: value.tolist() for port, value in zip(g.output, outputs)})
    ctx.progress(1, "Completed ONNX inference")
    return report


OPERATIONS = {"framework_capabilities": capabilities, "framework_generate": generate,
              "framework_diffuse": diffuse, "framework_onnx": onnx_run}
EXAMPLES = {
    "framework_capabilities": {},
    "framework_generate": dict(model="", prompt="The capital of France is", max_new_tokens=8, seed=0,
                               temperature=0.0, device="cpu"),
    "framework_diffuse": dict(model="", prompt="A ceramic teapot in sunlight", negative_prompt="",
                              width=512, height=512, steps=20, guidance=7.5, seed=0, device="cpu"),
    "framework_onnx": dict(model="", inputs={}, provider="CPUExecutionProvider", inspect_only=True),
}
