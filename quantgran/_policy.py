"""Plan batch-one decoder storage and prompt workspace before GPU placement."""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
from importlib.util import find_spec
from typing import Any, Literal

import torch

from ._prefill import validate_chunk
from .errors import BudgetError, InvalidInputError
from .int4_model import _Int4Linear
from .kv import _dynamic
from .mixed import _MixedLinear, _pack
from .packing import pack_weight
from .runtime import _state

Weights = Literal["auto", "original", "int8", "int4", "int4_mse"]
Cache = Literal["auto", "original", "k8v8", "k8v4"]
Prefill = Literal["auto", "full"] | int
DENSE = ("llama", "qwen2", "qwen3", "qwen3_5_text")
MIB = 1 << 20


@dataclass(frozen=True)
class Plan:
    weights: str
    kv_cache: str
    chunk: int | None
    weight_bytes: int
    cache_bytes: int
    workspace_bytes: int
    margin_bytes: int

    @property
    def total(self) -> int:
        return self.weight_bytes + self.cache_bytes + self.workspace_bytes + self.margin_bytes

    def report(self) -> dict[str, Any]:
        return dict(**asdict(self), estimated_bytes=self.total)


def _projections(model):
    if model.config.model_type not in DENSE or getattr(model, "_quantgran_mixed", False):
        return []
    layers = model.get_submodule("model.layers")
    result = [m for m in layers.modules() if isinstance(m, torch.nn.Linear)]
    if (any(type(m) is not torch.nn.Linear or m.in_features % 64 or m.weight.numel() >= 2**31-16384
            for m in result) or any(isinstance(m, (_Int4Linear, _MixedLinear)) for m in layers.modules())
            or len({id(m.weight) for m in result}) != len(result)):
        return []
    return result


@torch.no_grad()
def convert(model, weights, target):
    if weights in ("original", "packed"):
        return model
    # Substitute modules during the copy so the caller's decoder is never patched.
    memo = {}
    refine = weights == "int4_mse"
    fast = (weights in ("int4", "int4_mse") and target.type == "cuda" and not torch.version.hip
            and find_spec("triton") is not None and torch.cuda.get_device_capability(target) >= (7, 5))
    for layer in _projections(model):
        if fast and layer.weight.dtype == torch.float16:
            packed = _Int4Linear(layer, refine_scales=refine)
        else:
            method = "int8" if weights == "int8" else "uniform"
            if method == "int8" and not torch.isfinite(layer.weight).all():
                raise InvalidInputError("Nonfinite weights in decoder projection")
            if refine:
                result = pack_weight(layer.weight.detach(), method, refine_scales=True)
                codes, scales = result.codes, result.scales
            else:
                codes, scales = _pack(layer.weight.detach(), method)
            packed = _MixedLinear(layer, method, codes, scales, layer.weight.dtype)
            if layer.bias is not None:
                packed.bias = copy.deepcopy(layer.bias)
        memo[id(layer)] = packed
    if not memo:
        raise InvalidInputError("No eligible projections to pack")
    return copy.deepcopy(model, memo).eval()


def _chunks(model, prefill, length):
    if prefill == "full":
        return [None]
    if prefill != "auto":
        validate_chunk(model, prefill)
        return [prefill]
    try:
        validate_chunk(model, 2048)
    except InvalidInputError:
        return [None]
    return [None] + [size for size in (4096, 2048, 1024, 512, 256) if size < length]


def candidates(model, length, target, budget, weights, kv_cache, prefill, recent, objective):
    cfg = model.config
    width = model.get_input_embeddings().weight.element_size()
    raw = sum(t.numel() * t.element_size() for group in (model.parameters(), model.buffers()) for t in group)
    layers = _projections(model)
    original = "packed" if getattr(model, "_quantgran_mixed", False) else "original"
    sizes = {original: raw}
    if layers:
        for name, bits in (("int8", 8), ("int4", 4)):
            sizes[name] = raw + sum(m.weight.numel() * bits // 8 + m.weight.numel() // 16
                                    - m.weight.numel() * m.weight.element_size() for m in layers)
    if weights == "int4_mse" and "int4" in sizes:
        sizes[weights] = sizes["int4"]
    if weights != "auto":
        if weights not in sizes:
            raise InvalidInputError("Requested weight format requires a supported unquantized dense decoder with 64-wide groups")
        sizes = {weights: sizes[weights]}
    full, recurrent = _state(cfg.to_dict(), length, 1, width)
    caches = {"original": full}
    heads = cfg.num_attention_heads
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    groups = 0
    if kv_cache != "original":
        try:
            _, indices, _ = _dynamic(model)
            groups = len(indices) * getattr(cfg, "num_key_value_heads", heads)
        except InvalidInputError:
            if kv_cache != "auto":
                raise
    older = max(0, length - recent)
    if groups and (older or kv_cache != "auto"):
        for name, codes in (("k8v8", 2 * dim), ("k8v4", dim + dim // 2)):
            if name == "k8v4" and dim % 2:
                continue
            # Two FP32 scales per head, per compressed token.
            stored = full - groups * older * (2 * dim * width - codes - 8)
            if stored < full or kv_cache == name:
                caches[name] = stored
    if kv_cache != "auto":
        if kv_cache not in caches:
            raise InvalidInputError("Requested KV format requires compatible full-attention layers")
        caches = {kv_cache: caches[kv_cache]}
    chunks = _chunks(model, prefill, length)
    hidden = cfg.hidden_size
    intermediate = getattr(cfg, "moe_intermediate_size", None) or getattr(cfg, "intermediate_size", 4*hidden)
    top = getattr(cfg, "num_experts_per_tok", 1)
    margin = (256 if target.type == "cuda" else 64) * MIB
    # Unmasked grouped attention on older CUDA devices can fall back to
    # materializing FP32 scores, softmax and intermediate storage. One score
    # matrix alone underestimated 16K Qwen3.5 prefill on Turing.
    math_gqa = (target.type == "cuda" and heads > getattr(cfg, "num_key_value_heads", heads)
                and torch.cuda.get_device_capability(target) < (8, 0))
    plans = []
    for w, payload in sizes.items():
        scratch = max((m.weight.numel() * width for m in layers), default=0) if w != "original" else 0
        for k, cache in caches.items():
            for chunk in chunks:
                window = min(length, chunk or length)
                work = width * (length * hidden + window * (8*hidden + 3*intermediate + top*(hidden+intermediate)))
                score_bytes = 12 if math_gqa and chunk is None else 4
                work += score_bytes * heads * window * length + 4 * cfg.vocab_size + scratch
                work += 2 * length * getattr(cfg, "num_key_value_heads", heads) * dim * width
                plans.append(Plan(w, k, chunk, payload, cache + recurrent, work, margin))
    eligible = [p for p in plans if budget is None or p.total <= budget]
    if not eligible:
        raise BudgetError(f"Estimated minimum {min(p.total for p in plans)} bytes exceeds available {budget} bytes")
    # Preserve precision before reducing prompt workspace for balanced requests.
    if objective == "memory":
        eligible.sort(key=lambda p: p.total)
    elif objective == "throughput":
        eligible.sort(key=lambda p: (chunks.index(p.chunk), list(sizes).index(p.weights), list(caches).index(p.kv_cache)))
    else:
        eligible.sort(key=lambda p: (list(sizes).index(p.weights), list(caches).index(p.kv_cache),
                                     chunks.index(p.chunk)))
    return eligible
