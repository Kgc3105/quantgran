"""Bounded, full-attention KV compression for one eager inference request."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any, Literal

import torch

from .errors import InvalidInputError, SessionError
from .inference import _Eager, _Session, _validate
from .types import Session

Bits = int | None


def _valid(bits):
    return bits is None or (type(bits) is int and bits in (4, 8))


@dataclass(frozen=True)
class KVConfig:
    """Widths are 4, 8 or None (original dtype). Overrides are (layer, key, value)."""

    key_bits: Bits = 8
    value_bits: Bits = 8
    recent_tokens: int = 128
    backend: Literal["torch", "triton"] = "torch"
    layer_bits: tuple[tuple[int, Bits, Bits], ...] = ()

    def __post_init__(self) -> None:
        if (not _valid(self.key_bits) or not _valid(self.value_bits)
                or type(self.recent_tokens) is not int or self.recent_tokens < 0
                or self.backend not in ("torch", "triton") or not isinstance(self.layer_bits, tuple)):
            raise InvalidInputError("Invalid KV widths, recent token count or backend")
        seen = set()
        for item in self.layer_bits:
            if (not isinstance(item, tuple) or len(item) != 3 or type(item[0]) is not int
                    or item[0] < 0 or item[0] in seen or not _valid(item[1]) or not _valid(item[2])):
                raise InvalidInputError("Use distinct (layer index, key bits, value bits) tuples")
            seen.add(item[0])


@dataclass(frozen=True)
class KVPlan:
    """Per-layer reconstruction measurements and the resulting configuration."""

    config: KVConfig
    rows: list[dict[str, Any]]


def _pack(x, bits):
    limit = 7 if bits == 4 else 127
    data = x.float()
    scale = data.abs().amax(-1, keepdim=True) / limit
    scale = torch.where(scale > 0, scale, 1.)
    q = (data / scale).round().clamp_(-limit, limit).to(torch.int8)
    if bits == 4:
        if x.size(-1) % 2:
            raise InvalidInputError("INT4 needs an even attention head width")
        q = (q + 8).to(torch.uint8)
        q = (q[..., ::2] << 4) | q[..., 1::2]
    return q, scale


def _unpack(q, scale, bits, dtype):
    if bits == 4:
        codes = torch.stack((q >> 4, q & 15), -1).flatten(-2).float().sub_(8)
    else:
        codes = q.float()
    return codes.mul_(scale).to(dtype)


class _History:
    """Preallocate only the compressed prefix. Keep a separate owned float tail."""

    def __init__(self, bits, config, capacity):
        self.bits = bits
        self.keep = config.recent_tokens
        self.backend = config.backend
        self.capacity = capacity
        self.length = 0
        self.prefix = 0
        self.codes = self.scales = self.tail = None
        self.launches = 0

    def append(self, x):
        if (x.ndim != 4 or not x.numel() or x.dtype not in (torch.float16, torch.float32, torch.bfloat16)
                or self.length + x.size(-2) > self.capacity):
            raise InvalidInputError("Expected [batch, heads, tokens, width] within the KV capacity")
        shape = (x.shape[:2], x.size(-1), x.dtype, x.device)
        if self.length and shape != self.shape:
            raise InvalidInputError("Changing KV dimensions, dtype or device")
        self.shape = shape
        raw = torch.cat((self.tail, x), -2) if self.tail is not None else x
        if self.bits is None:
            self.length += x.size(-2)
            self.tail = raw if self.tail is not None else raw.clone(memory_format=torch.contiguous_format)
            return raw
        # Current attention still sees incoming tokens and the previous tail in full precision.
        full = raw
        if self.prefix:
            p = self.prefix
            if self.backend == "triton":
                from ._kv_triton import expand
                full = expand(self.codes, self.scales, raw, p, self.bits)
                self.launches += 1
            else:
                decoded = _unpack(self.codes[:, :, :p], self.scales[:, :, :p], self.bits, x.dtype)
                full = torch.cat((decoded, raw), -2)
        retire = max(0, raw.size(-2) - self.keep)
        if retire:
            codes, scales = _pack(raw[:, :, :retire], self.bits)
            if self.codes is None:
                shape = (*x.shape[:2], self.capacity - self.keep)
                self.codes = codes.new_empty((*shape, codes.size(-1)))
                self.scales = scales.new_empty((*shape, 1))
            slots = slice(self.prefix, self.prefix + retire)
            self.codes[:, :, slots].copy_(codes)
            self.scales[:, :, slots].copy_(scales)
            self.prefix += retire
        self.tail = (raw[:, :, retire:].clone(memory_format=torch.contiguous_format)
                     if self.keep else None)
        self.length += x.size(-2)
        return full

    def stats(self):
        stored = sum(t.numel() * t.element_size() for t in (self.codes, self.scales, self.tail) if t is not None)
        (batch, heads), width, dtype, _ = self.shape
        return dict(bits=self.bits, compressed_tokens=self.prefix, tokens=self.length,
                    stored_bytes=stored, original_bytes=batch * heads * self.length * width * dtype.itemsize,
                    triton_launches=self.launches)


def _dynamic(model):
    try:
        from transformers.cache_utils import DynamicCache, DynamicLayer
    except ImportError as exc:
        raise ImportError("Install quantgran[mixed] for Transformers cache support") from exc
    cache = DynamicCache(config=model.config)
    indices = [i for i, layer in enumerate(cache.layers) if type(layer) is DynamicLayer]
    if not indices:
        raise InvalidInputError("No supported full-attention DynamicLayer found")
    return cache, indices, DynamicLayer


def _cache(model, config, capacity):
    cache, indices, base = _dynamic(model)
    overrides = {i: (k, v) for i, k, v in config.layer_bits}
    if set(overrides).difference(indices):
        raise InvalidInputError("KV overrides must reference supported full-attention layers")

    class Layer(base):
        is_croppable = False
        _layer_type = None

        def __init__(self, keys, values):
            super().__init__()
            self.widths = keys, values
            self.reset()

        def reset(self):
            self.k, self.v = (_History(bits, config, capacity) for bits in self.widths)
            self.is_initialized = False
            self.keys = self.values = None

        def get_seq_length(self):
            return self.k.length

        def update(self, key_states, value_states, *args, **kwargs):
            if key_states.shape[:3] != value_states.shape[:3]:
                raise InvalidInputError("Incompatible key and value dimensions")
            keys, values = self.k.append(key_states), self.v.append(value_states)
            self.is_initialized = True
            self.dtype, self.device = key_states.dtype, key_states.device
            return keys, values

    for i in indices:
        cache.layers[i] = Layer(*overrides.get(i, (config.key_bits, config.value_bits)))
    return cache, indices


class _KVDecoder(_Eager):
    prefill_chunk_size = None

    def __init__(self, model, config, capacity, measurements):
        super().__init__(model)
        self.config = config
        self.capacity = capacity
        self.measurements = measurements

    def prefill(self, ids):
        self.cache = None
        self.length = 0
        self.measurements.clear()
        cache, self.indices = _cache(self.model, self.config, self.capacity)
        if self.prefill_chunk_size is not None:
            from ._prefill import chunk_prefill
            self.cache = cache
            self.logits = chunk_prefill(self.model, ids, cache, self.prefill_chunk_size)
            self.token = self.logits.argmax(-1, keepdim=True)
            self.length = ids.size(1)
            return self.token
        return self._call(ids, cache)

    def _call(self, ids, cache):
        token = super()._call(ids, cache)
        if self.cache is not cache:
            raise SessionError("Model did not use the supplied KV cache")
        self.length += ids.size(1)
        if self.length == self.capacity:
            rows = []
            for i in self.indices:
                layer = cache.layers[i]
                if layer.get_seq_length() != self.capacity:
                    raise SessionError("Model skipped a full-attention cache layer")
                rows.append(dict(layer=i, keys=layer.k.stats(), values=layer.v.stats()))
            stats = [row[key] for row in rows for key in ("keys", "values")]
            totals = {key: sum(s[key] for s in stats)
                      for key in ("stored_bytes", "original_bytes", "triton_launches")}
            self.measurements["kv"] = dict(**totals, layers=rows, tokens=self.capacity,
                                           excluded_layers=len(cache.layers) - len(rows))
        return token


@contextmanager
def kv_session(model: torch.nn.Module, prompt: torch.Tensor, *, new_tokens: int = 32,
               config: KVConfig = KVConfig()) -> Iterator[Session]:
    """Greedy decoding with independent K/V widths and fresh state for each request."""
    _validate(model, prompt, new_tokens)
    if not isinstance(config, KVConfig):
        raise InvalidInputError("Expected a KVConfig")
    if config.backend == "triton" and (not prompt.is_cuda or torch.version.hip):
        raise InvalidInputError("Triton requires NVIDIA CUDA")
    stats: dict[str, dict[str, Any]] = {}
    with torch.inference_mode():
        decoder = _KVDecoder(model, config, prompt.size(1) + new_tokens - 1, stats)
        session = _Session("kv_" + config.backend, stats, decoder, prompt.shape, prompt.device, new_tokens)
        try:
            yield session
        finally:
            session._decoder = None
            decoder.cache = None


def _choose(x, limit):
    norm = x.float().norm().item()
    if not math.isfinite(norm):
        raise InvalidInputError("Nonfinite KV calibration states")
    errors = {}
    selected = None
    for bits in (4, 8):
        if bits == 4 and x.size(-1) % 2:
            continue
        restored = _unpack(*_pack(x, bits), bits, x.dtype)
        error = (restored.float() - x.float()).norm().item() / (norm or 1.)
        errors[str(bits)] = error
        if selected is None and error <= limit:
            selected = bits
    return selected, errors


@torch.inference_mode()
def plan_kv_cache(model: torch.nn.Module, prompt: torch.Tensor, *, recent_tokens: int = 128,
                  max_relative_l2: float = .025, backend: Literal["torch", "triton"] = "torch") -> KVPlan:
    """Calibrate each full-attention layer on the prompt prefix before the recent window."""
    _validate(model, prompt, 1)
    KVConfig(recent_tokens=recent_tokens, backend=backend)
    if backend == "triton" and (not prompt.is_cuda or torch.version.hip):
        raise InvalidInputError("Triton requires NVIDIA CUDA")
    if (type(max_relative_l2) not in (int, float) or not math.isfinite(max_relative_l2)
            or max_relative_l2 < 0 or prompt.size(1) <= recent_tokens):
        raise InvalidInputError("Use a finite nonnegative error limit and a prompt longer than the recent window")
    cache, indices, _ = _dynamic(model)
    result = model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
    if result.past_key_values is not cache:
        raise SessionError("Model did not retain the calibration cache")
    rows, overrides = [], []
    stop = prompt.size(1) - recent_tokens
    for i in indices:
        layer = cache.layers[i]
        if layer.get_seq_length() != prompt.size(1):
            raise SessionError("Incomplete calibration history")
        k, ek = _choose(layer.keys[:, :, :stop], max_relative_l2)
        v, ev = _choose(layer.values[:, :, :stop], max_relative_l2)
        overrides.append((i, k, v))
        rows.append(dict(layer=i, key_bits=k, value_bits=v, key_relative_l2=ek, value_relative_l2=ev))
    return KVPlan(KVConfig(None, None, recent_tokens, backend, tuple(overrides)), rows)
