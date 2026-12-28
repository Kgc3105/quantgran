"""Preflight memory for one packed text decoder and an explicit generation workload."""
import json
import math
from pathlib import Path

from ._validation import _device
from .errors import CheckpointError, InvalidInputError
from .types import Budget, Checkpoint, Device, RuntimePlan
from .mixed import _read_manifest
from .qwen35 import _budget, _prepare

_MIB = 1 << 20


def _size(value):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str):
        return _budget(value)
    raise InvalidInputError("Expected positive bytes or a size such as 24GiB")


def _dim(config, name, default=None):
    value = config.get(name, default)
    if type(value) is not int or value <= 0:
        raise CheckpointError(f"Missing or invalid {name} for runtime planning")
    return value


def _state(config, length, batch, element):
    """Full-context upper estimate for sliding attention. Count hybrid state separately."""
    layers = _dim(config, "num_hidden_layers")
    hidden = _dim(config, "hidden_size")
    heads = _dim(config, "num_attention_heads")
    width = _dim(config, "head_dim", hidden // heads)
    kv_heads = _dim(config, "num_key_value_heads", heads)
    kinds = config.get("layer_types") or ["full_attention"] * layers
    if (not isinstance(kinds, list) or len(kinds) != layers or
            any(kind not in ("full_attention", "sliding_attention", "linear_attention") for kind in kinds)):
        raise CheckpointError("Unknown decoder attention layout")
    linear = kinds.count("linear_attention")
    kv = 2 * batch * (layers-linear) * length * kv_heads * width * element
    recurrent = 0
    if linear:
        k = _dim(config, "linear_key_head_dim")
        v = _dim(config, "linear_value_head_dim")
        nk = _dim(config, "linear_num_key_heads")
        nv = _dim(config, "linear_num_value_heads")
        conv = _dim(config, "linear_conv_kernel_dim", 4)
        recurrent = batch * linear * (nv * k * v * 4 + (2 * nk * k + nv * v) * conv * element)
    return kv, recurrent


def _folder(checkpoint, revision=None):
    path = Path(checkpoint)
    if path.is_dir():
        if revision is not None:
            raise InvalidInputError("revision only applies to cached Hugging Face model IDs")
        return path
    if isinstance(checkpoint, str) and checkpoint.count("/") == 1:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(checkpoint, revision=revision, local_files_only=True))
    raise InvalidInputError("Provide a local checkpoint or cached Hugging Face model ID")


def plan_runtime(checkpoint: Checkpoint, *, memory_budget: Budget, prompt_tokens: int,
                 new_tokens: int = 32, batch_size: int = 1, device: Device = "cuda",
                 headroom: Budget | None = None, revision: str | None = None) -> RuntimePlan:
    """Estimate runtime bytes from headers or a mixed manifest. No model or GPU allocation.

    For a source, reserve space for the fastest eligible attention cache when possible.
    The payload limit can be passed directly to export_mixed. For a packed directory
    use the actual payload. The budget is a planning target, not an allocator limit.
    """
    budget = _size(memory_budget)
    if any(type(x) is not int or x < 1 for x in (prompt_tokens, new_tokens, batch_size)):
        raise InvalidInputError("Expected positive prompt_tokens, new_tokens and batch_size")
    device = _device(device)
    gpu = device.type == "cuda"
    margin = _size(headroom) if headroom is not None else (max(512*_MIB, budget//10) if gpu else 128*_MIB)
    folder = _folder(checkpoint, revision)
    try:
        cfg = json.loads((folder/"config.json").read_bytes())
    except ValueError as exc:
        raise CheckpointError("Invalid JSON in config.json") from exc
    if not isinstance(cfg, dict) or not isinstance(cfg.get("model_type"), str):
        raise CheckpointError("Missing or invalid model_type in config.json")
    family = cfg["model_type"]
    cfg = cfg.get("text_config", cfg)
    if not isinstance(cfg, dict):
        raise CheckpointError("Invalid text_config in config.json")
    length = prompt_tokens + new_tokens - 1
    if length > _dim(cfg, "max_position_embeddings"):
        raise InvalidInputError("Workload exceeds the context length")
    packed = (folder/"quantgran.json").is_file()
    expansion = 0
    if packed:
        meta = _read_manifest(folder)
        if meta["plan"]["model_type"] != family:
            raise CheckpointError("Mismatched packed model type")
        entries = meta["tensors"]
        width = max(4 if v["dtype"] == "float32" else 2 for v in entries.values())
        attention = sum(math.prod(v["shape"])*2 for k,v in entries.items()
                        if ".self_attn." in k and v["method"] != "original")
        minimum = meta["plan"]["payload_bytes"]
        if type(minimum) is not int or minimum <= 0:
            raise InvalidInputError("Invalid packed payload size")
        tables = 64 * sum(v["method"] == "nf4" for v in entries.values())
        if not gpu:
            expansion = sum(math.prod(v["shape"]) * (4 if v["dtype"] == "float32" else 2)
                            for v in entries.values() if v["method"] != "original")
    else:
        _, tensors, projections, info = _prepare(folder, None, None)
        width = max(v.dtype.itemsize for v in tensors.values())
        attention = sum(math.prod(tensors[n].shape)*2 for n,_,kind in projections if kind == "self_attn")
        minimum = info["retained_bytes"] + info["projection_weights"] * 9 // 16
        tables = 64 * len(projections)
    element = 2 if gpu else width
    kv, recurrent = _state(cfg, length, batch_size, element)
    hidden = _dim(cfg, "hidden_size")
    heads = _dim(cfg, "num_attention_heads")
    intermediate = _dim(cfg, "moe_intermediate_size", cfg.get("intermediate_size", 4*hidden))
    top = _dim(cfg, "num_experts_per_tok", 1)
    tokens = prompt_tokens * batch_size
    # One layer's live activations, a conservative attention score tensor,
    # unpack scratch for a 1M-element chunk, and last-token logits.
    activations = tokens * element * (8*hidden + 3*intermediate + top*(hidden+intermediate))
    scratch = (64*_MIB + activations + 4*tokens*heads*length
               + batch_size*_dim(cfg, "vocab_size")*4)
    grouped = (gpu and batch_size == 1 and family in ("qwen3_moe","qwen3_5_moe","qwen3_5_moe_text")
               and top == 8 and hidden == 2048 and intermediate in (512,768)
               and 8 <= cfg.get("num_experts", 0) <= 256 and cfg.get("hidden_act", "silu") == "silu")
    if not grouped:
        attention = 0
    fixed = kv + recurrent + tables + scratch + margin
    limit = budget - fixed
    cache_fits = bool(attention and minimum + attention <= limit)
    target = max(0, limit - (attention if cache_fits else 0))
    payload = minimum if packed else min(info["checkpoint_bytes"], target)
    payload = max(minimum, payload)
    baseline = payload + fixed
    return dict(model_type=family, packed=packed, device=str(device), budget_bytes=budget,
                prompt_tokens=prompt_tokens, new_tokens=new_tokens, batch_size=batch_size,
                capacity=length, kv_cache_bytes=kv, recurrent_bytes=recurrent, table_bytes=tables,
                workspace_bytes=scratch, headroom_bytes=margin, minimum_payload_bytes=minimum,
                payload_budget_bytes=target, payload_bytes=payload, attention_cache_bytes=attention,
                cpu_cache_bytes=expansion, cpu_cache_fits=bool(expansion and baseline + expansion <= budget),
                cache_fits=cache_fits, estimated_bytes=baseline + (attention if cache_fits else 0),
                without_attention_cache_bytes=baseline, fits=baseline <= budget)
