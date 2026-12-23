"""Inspect native model storage before giving a local runtime access to it."""
from pathlib import Path
import math
import re
import struct

from . import models
from .common import digest, file_sha

_CAP = 32 << 20
_FAMILIES = {"llama", "llama4", "mistral", "mistral3", "mixtral", "gemma", "gemma2",
             "gemma3", "qwen", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "qwen35",
             "qwen35moe", "phi3", "deepseek2", "deepseek3", "deepseekv2", "deepseekv3",
             "gptoss", "starcoder2", "smollm3", "granite", "gemma3n"}


def _read(path):
    with path.open("rb") as f:
        raw = f.read(_CAP + 1)
    if len(raw) > _CAP:
        raise ValueError("Model metadata exceeds 32 MiB")
    return models._parse(raw, path.name)


def _gguf_file(path, inventory=None):
    """Read bounded little-endian GGUF v2/3 metadata without materializing token arrays."""
    import gguf
    size = path.stat().st_size
    formats = {0:"B", 1:"b", 2:"H", 3:"h", 4:"I", 5:"i", 6:"f", 7:"?", 10:"Q", 11:"q", 12:"d"}
    with path.open("rb") as f:
        def block(n, skip=False):
            if f.tell() + n > min(size, _CAP * 4):
                raise ValueError("Truncated or oversize GGUF header")
            if skip:
                f.seek(n, 1)
                return
            data = f.read(n)
            if len(data) != n:
                raise ValueError("Truncated GGUF header")
            return data

        def num(fmt):
            return struct.unpack("<"+fmt, block(struct.calcsize("<"+fmt)))[0]

        def string(skip=False):
            n = num("Q")
            if skip:
                return block(n, True)
            if n > 65536:
                raise ValueError("Oversized GGUF string")
            return block(n).decode("utf-8")

        if block(4) != b"GGUF" or num("I") not in (2, 3):
            raise ValueError("Expected a little-endian GGUF v2 or v3 file")
        count, keys = num("Q"), num("Q")
        if not 0 < count <= 200000 or keys > 100000:
            raise ValueError("Invalid GGUF record count")
        fields = {}
        for _ in range(keys):
            key, kind = string(), num("I")
            if key in fields:
                raise ValueError("Duplicate GGUF key")
            if kind in formats:
                value = num(formats[kind])
            elif kind == 8:
                value = string(key not in ("general.name", "general.architecture", "tokenizer.ggml.model"))
            elif kind == 9:
                typ, length = num("I"), num("Q")
                if typ == 8 and length <= 2_000_000:
                    for _ in range(length):
                        string(True)
                elif typ in formats:
                    block(struct.calcsize("<"+formats[typ])*length, True)
                else:
                    raise ValueError("Unsupported GGUF metadata array")
                value = None
            else:
                raise ValueError("Unknown GGUF metadata type")
            fields[key] = value
        alignment = fields.get("general.alignment", 32)
        if type(alignment) != int or not 1 <= alignment <= 65536 or alignment & (alignment-1):
            raise ValueError("Invalid GGUF alignment")
        spans, names, types = [], set(), set()
        for _ in range(count):
            name, rank = string(), num("I")
            if not 1 <= rank <= 4 or name in names:
                raise ValueError("Invalid GGUF tensor or duplicate name")
            names.add(name)
            shape = [num("Q") for _ in range(rank)]
            quant = gguf.GGMLQuantizationType(num("I"))
            if quant not in gguf.GGML_QUANT_SIZES:
                raise ValueError("Unsupported GGUF tensor type")
            chunk, width = gguf.GGML_QUANT_SIZES[quant]
            offset = num("Q")
            if min(shape) <= 0 or shape[0] % chunk or offset % alignment:
                raise ValueError("Invalid GGUF tensor layout")
            spans.append((offset, offset + math.prod(shape)//chunk*width))
            if inventory is not None:
                inventory[name] = dict(shape=shape[::-1], dtype=quant.name,
                                       bytes=spans[-1][1]-offset, elements=math.prod(shape),
                                       file=path.name, offset=offset)
            types.add(quant.name)
        data_start = ((f.tell()+alignment-1)//alignment)*alignment
        last = 0
        for start, end in sorted(spans):
            if start < last or data_start + end > size:
                raise ValueError("Overlapping or truncated GGUF tensors")
            last = end
    return fields, names, types


def _gguf(path, inventory=None):
    fields, names, types = _gguf_file(path, inventory)
    family = fields.get("general.architecture", "")
    count = fields.get("split.count", 1)
    if not isinstance(family, str) or type(count) != int or not 1 <= count <= 512:
        raise ValueError("Invalid GGUF architecture or shard count")
    files = [path]
    if count > 1:
        suffix = f"-00001-of-{count:05}.gguf"
        if not path.name.endswith(suffix) or fields.get("split.no") != 0:
            raise ValueError("Select the first GGUF storage shard")
        for i in range(1,count):
            leaf = f"{path.name[:-len(suffix)]}-{i+1:05}-of-{count:05}.gguf"
            part = models.contained(path.parent,leaf)
            other, more, quants = _gguf_file(part, inventory)
            if (other.get("split.no") != i or other.get("split.count") != count
                    or other.get("general.architecture",family) != family or names & more):
                raise ValueError("Inconsistent GGUF storage shards")
            files.append(part)
            names.update(more)
            types.update(quants)
        if fields.get("split.tensors.count",len(names)) != len(names):
            raise ValueError("Incomplete GGUF tensor index")
    return files, dict(format="GGUF",family=family,precision=", ".join(sorted(types)),
        tokenizer=fields.get("tokenizer.ggml.model"),layers=fields.get(family+".block_count"),
        experts=fields.get(family+".expert_count"),context=fields.get(family+".context_length"),
        name=fields.get("general.name") or path.stem, internal=False)


def _safe(root):
    cfg = _read(models.contained(root,"config.json"))
    index = root/"model.safetensors.index.json"
    files = [root/"config.json"]
    if index.exists() or index.is_symlink():
        index = models.contained(root,index.name)
        mapping = _read(index).get("weight_map")
        if (not isinstance(mapping,dict) or len(mapping)>250000 or
                any(not isinstance(name,str) for name in mapping.values()) or len(set(mapping.values()))>512):
            raise ValueError("Invalid or oversized weight index")
        files.append(index)
    actual = set()
    for file in root.glob("*.safetensors"):
        actual.add(file.name)
        if len(actual)>512:
            raise ValueError("Too many storage shards")
    if not actual or (index.exists() and actual!=set(mapping.values())) or (not index.exists() and len(actual)!=1):
        raise ValueError("Storage shards do not match index")
    entries = models.inventory(root)
    files.extend(models.contained(root,name) for name in sorted(actual))
    for key in models._ASSETS:
        if key!="config.json" and (root/key).exists():
            files.append(models.contained(root,key))
    quant = cfg.get("quantization",cfg.get("quantization_config",{})) or {}
    if not isinstance(quant,dict):
        raise ValueError("Invalid quantization descriptor")
    bits = quant.get("bits")
    precision = ", ".join(sorted({t["dtype"] for t in entries.values()}))
    if type(bits)==int and bits>0:
        precision = f"{bits}-bit · "+precision
    family = cfg.get("model_type",cfg.get("family","unknown"))
    if not isinstance(family,str):
        raise ValueError("Invalid model type")
    internal = models._mapping(dict(cfg),entries) is None
    return files,dict(format="MLX" if "quantization" in cfg else "SafeTensors",family=family,
        layers=cfg.get("num_hidden_layers",cfg.get("layers")),precision=precision,
        context=cfg.get("max_position_embeddings",cfg.get("max_positions")),
        experts=cfg.get("num_local_experts",cfg.get("num_experts",cfg.get("n_routed_experts"))),
        tokenizer=next((p.name for p in files if p.name in ("tokenizer.json","vocab.json")),None),
        name=root.name,internal=internal,custom_code=bool(cfg.get("auto_map")))


def inspect_model(source):
    path = Path(source).expanduser().resolve(strict=True)
    if path.is_file() and path.suffix.lower()==".gguf":
        files, info = _gguf(path)
        engine = "llama.cpp"
    elif path.is_dir():
        files, info = _safe(path)
        engine = "mlx"
    else:
        raise ValueError("Choose a GGUF file or a local SafeTensors model directory")
    known = re.sub("[_-]", "", info["family"].lower()) in _FAMILIES
    for k in ("layers","context","experts"):
        n = info[k]
        if n is not None and (type(n)!=int or n<0 or n>2**32):
            raise ValueError("Invalid "+k)
    info.update(engines=[engine] if known and info["tokenizer"] and not info.get("custom_code") else [],
                bytes=sum(p.stat().st_size for p in files),
                files=sum(p.suffix in (".safetensors",".gguf") for p in files))
    info["revision"] = digest([[p.name,file_sha(p)] for p in files])
    return info
