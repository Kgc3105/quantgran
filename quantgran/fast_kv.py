"""Fixed-shape FP16 single-query decoding with an INT8 key / INT4 value cache."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from statistics import median
from time import perf_counter
from typing import Literal

import torch

from .decode_graph import _DecodeState
from .errors import InvalidInputError, SessionError
from .evaluation import _scores
from .inference import _Session, _validate
from .kv import KVConfig, _KVDecoder, _pack
from .types import Session


class _Store:
    def __init__(self, device, heads, d, capacity, recent):
        cap = capacity - recent
        self.keys = torch.empty((heads, cap, d), device=device, dtype=torch.int8)
        self.values = torch.empty((heads, cap, d // 2), device=device, dtype=torch.uint8)
        self.ks = torch.empty((heads, cap), device=device, dtype=torch.float32)
        self.vs = torch.empty_like(self.ks)
        self.recent_keys = torch.empty((heads, recent+1, d), device=device, dtype=torch.float16)
        self.recent_values = torch.empty_like(self.recent_keys)

    def prefill(self, keys, values):
        if (keys.shape != values.shape or keys.ndim != 4 or keys.size(0) != 1
                or keys.dtype != torch.float16 or values.dtype != torch.float16
                or keys.size(1) != self.keys.size(0) or keys.size(-1) != self.keys.size(-1)):
            raise InvalidInputError("Unexpected prefill KV layout")
        ring = self.recent_keys.size(1)
        end = keys.size(-2)
        start = end - ring + 1
        if not 0 < start <= self.keys.size(1):
            raise InvalidInputError("Invalid prefill length")
        indices = torch.arange(start, end, device=keys.device) % ring
        for src, codes, scales, tail, bits in (
                (keys[0], self.keys, self.ks, self.recent_keys, 8),
                (values[0], self.values, self.vs, self.recent_values, 4)):
            q, s = _pack(src[:, :start], bits)
            codes[:, :start].copy_(q)
            scales[:, :start].copy_(s.squeeze(-1))
            tail.index_copy_(1, indices, src[:, start:])

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in vars(self).values())


def _prefill_cache(model, stores):
    from transformers.cache_utils import DynamicCache, DynamicLayer

    class Sink(DynamicLayer):
        _layer_type = None
        is_croppable = False

        def __init__(self, storage):
            super().__init__()
            self.storage = storage
            self.length = 0

        def get_seq_length(self):
            return self.length

        def update(self, key_states, value_states, *args, **kwargs):
            if self.length:
                raise SessionError("Expected one prefill call per layer")
            self.storage.prefill(key_states, value_states)
            self.length = key_states.size(-2)
            self.is_initialized = True
            return key_states, value_states

    cache = DynamicCache(config=model.config)
    if len(cache.layers) != len(stores) or any(type(t) is not DynamicLayer for t in cache.layers):
        raise InvalidInputError("Fast KV requires full attention in every layer")
    cache.layers[:] = [Sink(store) for store in stores]
    return cache


def _compatible(model, prompt, recent):
    cfg = model.config
    if (not prompt.is_cuda or torch.version.hip or getattr(cfg, "model_type", "") not in ("qwen2", "llama")
            or prompt.size(1) <= recent or torch.is_autocast_enabled()
            or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
            or any(p.device != prompt.device or p.dtype != torch.float16 for p in model.parameters())):
        raise InvalidInputError("Use an unhooked full-attention FP16 Qwen2 or Llama on one NVIDIA GPU")
    from transformers import Qwen2ForCausalLM, LlamaForCausalLM
    if type(model) not in (Qwen2ForCausalLM, LlamaForCausalLM):
        raise InvalidInputError("Expected a standard Transformers text decoder")
    if cfg.num_attention_heads % cfg.num_key_value_heads or len(model.model.layers) != cfg.num_hidden_layers:
        raise InvalidInputError("Invalid grouped attention dimensions")
    d = model.model.layers[0].self_attn.head_dim
    if d not in (32, 64, 128) or any(
            layer.self_attn.head_dim != d or getattr(layer.self_attn, "sliding_window", None)
            for layer in model.model.layers):
        raise InvalidInputError("Expected full attention with width 32, 64 or 128")


class _DirectState(_DecodeState):
    def __init__(self, model, prompt, steps, recent, block, causal_mask=False):
        _compatible(model, prompt, recent)
        from ._kv_direct import attend
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        self.rotary = apply_rotary_pos_emb
        self.attend = attend
        super().__init__(model, prompt, steps)
        self.cache = None  # Only the decode loop, token and position buffers are reused.
        self.block = block
        if causal_mask and (not self.sdpa or self.length > 4096):
            raise InvalidInputError("Explicit prefill masks require SDPA and at most 4096 prompt tokens")
        self.causal_mask = causal_mask
        cfg = model.config
        heads = cfg.num_attention_heads
        d = model.model.layers[0].self_attn.head_dim
        capacity = self.length + steps
        parts = (capacity - recent + block - 1) // block + (recent + block) // block
        if parts > 1024 or capacity * heads * d >= 2**31 - 16384:
            raise InvalidInputError("KV capacity exceeds this kernel's indexing limits")
        self.stores = [_Store(prompt.device, cfg.num_key_value_heads, d, capacity, recent)
                       for _ in model.model.layers]
        self.scratch = tuple(torch.empty(shape, device=prompt.device, dtype=torch.float32)
                             for shape in ((heads, parts, d), (heads, parts), (heads, parts)))
        self.storage_bytes = sum(layer.nbytes() for layer in self.stores)
        self.workspace_bytes = sum(t.numel()*t.element_size() for t in self.scratch)

    def prefill(self, ids):
        self._check()
        if ids.device != self.device or ids.dtype != torch.long or ids.shape != (1, self.length):
            raise InvalidInputError("Use the planned prompt signature")
        self.steps = 0
        self.position.fill_(self.length)
        cache = _prefill_cache(self.model, self.stores)
        mask = None
        if self.causal_mask:
            pos = self.indices[:self.length]
            allowed = pos.view(1, 1, 1, -1) <= pos.view(1, 1, -1, 1)
            mask = allowed if self.tensor_mask else {"full_attention": allowed}
        result = self.model(input_ids=ids, attention_mask=mask, past_key_values=cache,
                            use_cache=True, logits_to_keep=1)
        if result.past_key_values is not cache or any(t.length != self.length for t in cache.layers):
            raise SessionError("Incomplete cache prefill")
        self.token.copy_(result.logits[:, -1].argmax(-1, keepdim=True))
        return self.token

    def _decode(self):
        base = self.model.model
        x = base.embed_tokens(self.token)
        cos, sin = base.rotary_emb(x, self.position)
        for layer, store in zip(base.layers, self.stores):
            z = layer.input_layernorm(x)
            attn = layer.self_attn
            shape = (1, -1, 1, attn.head_dim)
            q = attn.q_proj(z).view(shape)
            k = attn.k_proj(z).view(shape)
            v = attn.v_proj(z).view(shape)
            q, k = self.rotary(q, k, cos, sin)
            result = self.attend(store, q, k, v, self.position, self.scratch, self.block, attn.scaling)
            x = x + attn.o_proj(result.view(1, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        logits = self.model.lm_head(base.norm(x))[:, -1]
        self.token.copy_(logits.argmax(-1, keepdim=True))
        self.position.add_(1)
        return logits


def _probe(decoder, prompt, count, forced=None):
    token = decoder.prefill(prompt)
    predictions, scores = [], []
    for i in range(count):
        predictions.append(token.clone())
        token = decoder.step(None if forced is None else forced[i])
        scores.append(decoder.logits[0].float().cpu().clone())
    return predictions, torch.stack(scores)


def _time(decoder, prompt, count):
    decoder.prefill(prompt)
    torch.cuda.synchronize(prompt.device)
    start = perf_counter()
    for _ in range(count):
        decoder.step()
    torch.cuda.synchronize(prompt.device)
    return 1000 * (perf_counter() - start) / count


def _tune(model, prompt, count, recent, blocks, repeats, stats, causal_mask=False):
    steps = min(8, count - 1)
    ref = _KVDecoder(model, KVConfig(8, 4, recent), prompt.size(1) + count - 1, {})
    forced, expected = _probe(ref, prompt, steps)
    labels = expected.argmax(-1)
    ref.cache = None
    best = median(_time(ref, prompt, steps) for _ in range(repeats))
    ref.cache = None
    stats["reference"] = dict(ms_per_step=best)
    selected = ref
    for block in blocks:
        row = stats[f"graph_{block}"] = {}
        candidate = None
        try:
            candidate = _DirectState(model, prompt, count - 1, recent, block, causal_mask)
            candidate.capture(prompt)
            tokens, actual = _probe(candidate, prompt, steps, forced)
            quality = _scores(actual, labels, expected)
            row.update(kl=quality["kl_sum"]/steps, top1=quality["correct"]/steps)
            if not torch.equal(tokens[0], forced[0]) or row["kl"] > .005 or row["top1"] < .95:
                row["reason"] = "Failed comparison with K8/V4 reference"
                continue
            ms = median(_time(candidate, prompt, steps) for _ in range(repeats))
            row["ms_per_step"] = ms
            if ms < best:
                best, selected = ms, candidate
        except (RuntimeError, ValueError, ImportError, AssertionError) as exc:
            row["reason"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        finally:
            if candidate is not None and candidate is not selected:
                candidate.graph = None
    return selected


@contextmanager
def fast_kv_session(model: torch.nn.Module, prompt: torch.Tensor, *, new_tokens: int = 32,
                    recent_tokens: int = 64, backend: Literal["auto", "direct", "graph", "reference"] = "auto",
                    block: int = 64, repeats: int = 2, causal_mask: bool = False) -> Iterator[Session]:
    """Opt into K8/V4 single-token attention. Auto verifies and times graph tile sizes."""
    _validate(model, prompt, new_tokens)
    if (backend not in ("auto", "direct", "graph", "reference") or block not in (32, 64, 128)
            or type(block) is not int or type(recent_tokens) is not int or recent_tokens < 1
            or type(repeats) is not int or repeats < 1 or new_tokens < 2 or type(causal_mask) is not bool):
        raise InvalidInputError("Expected a valid backend, positive window/repeats and at least two new tokens")
    cfg = KVConfig(8, 4, recent_tokens)
    if backend == "reference" or (backend == "auto" and
            (not prompt.is_cuda or torch.version.hip or prompt.size(1) <= recent_tokens)):
        from .kv import kv_session
        with kv_session(model, prompt, new_tokens=new_tokens, config=cfg) as fallback:
            yield fallback
        return
    if not prompt.is_cuda or torch.version.hip:
        raise InvalidInputError("Direct KV requires NVIDIA CUDA")
    with torch.inference_mode(), torch.cuda.device(prompt.device):
        stream = torch.cuda.Stream(device=prompt.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            stats = {}
            if backend == "auto":
                decoder = _tune(model, prompt, new_tokens, recent_tokens, (32, 64, 128), repeats, stats, causal_mask)
            else:
                decoder = _DirectState(model, prompt, new_tokens-1, recent_tokens, block, causal_mask)
                if backend == "graph":
                    decoder.capture(prompt)
            selected = "reference"
            if isinstance(decoder, _DirectState):
                selected = "graph" if decoder.graph is not None else "direct"
                stats["kv"] = dict(stored_bytes=decoder.storage_bytes, workspace_bytes=decoder.workspace_bytes,
                                   block=decoder.block, causal_mask=decoder.causal_mask)
            session = _Session("kv_" + selected, stats, decoder, prompt.shape, prompt.device, new_tokens)
            try:
                yield session
            finally:
                session._decoder = None
                stream.synchronize()
                if isinstance(decoder, _DirectState):
                    decoder.closed = True
                    decoder.graph = None
