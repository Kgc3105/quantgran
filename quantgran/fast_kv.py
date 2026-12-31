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
from ._prefill import chunk_prefill, validate_chunk
from ._streams import decode_stream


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

        def reset(self):
            self.length = 0
            self.is_initialized = False

        def update(self, key_states, value_states, *args, **kwargs):
            if self.length:
                raise SessionError("Expected one prefill call per layer")
            self.storage.prefill(key_states, value_states)
            self.length = key_states.size(-2)
            self.is_initialized = True
            return key_states, value_states

    cache = DynamicCache(config=model.config)
    if len(cache.layers) != len(stores):
        raise InvalidInputError("Cache layer count mismatch")
    for i, store in enumerate(stores):
        if store is None:
            from transformers.cache_utils import LinearAttentionLayer
            if type(cache.layers[i]) is not LinearAttentionLayer or cache.layers[i].record_past:
                raise InvalidInputError("Expected in-place linear attention state")
        elif type(cache.layers[i]) is DynamicLayer:
            cache.layers[i] = Sink(store)
        else:
            raise InvalidInputError("Unsupported attention cache layout")
    return cache


def _compatible(model, prompt, recent):
    cfg = model.config
    if (not prompt.is_cuda or torch.version.hip or getattr(cfg, "model_type", "") not in ("qwen2", "qwen3", "qwen3_5_text", "llama")
            or prompt.size(1) <= recent or torch.is_autocast_enabled()
            or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
            or any(p.device != prompt.device or p.dtype != torch.float16 for p in model.parameters())):
        raise InvalidInputError("Use a supported unhooked FP16 text model on one NVIDIA GPU")
    import transformers
    expected = {"qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM",
                "qwen3_5_text": "Qwen3_5ForCausalLM", "llama": "LlamaForCausalLM"}
    if type(model) is not getattr(transformers, expected[cfg.model_type]):
        raise InvalidInputError("Expected a standard Transformers text decoder")
    if cfg.num_attention_heads % cfg.num_key_value_heads or len(model.model.layers) != cfg.num_hidden_layers:
        raise InvalidInputError("Invalid grouped attention dimensions")
    _layout(model)


def _layout(model):
    cfg = model.config
    kinds = (list(cfg.layer_types) if cfg.model_type == "qwen3_5_text"
             else ["full_attention"] * len(model.model.layers))
    if len(kinds) != len(model.model.layers) or "full_attention" not in kinds:
        raise InvalidInputError("Missing full-attention layers")
    d = model.model.layers[kinds.index("full_attention")].self_attn.head_dim
    if d not in (32, 64, 128, 256):
        raise InvalidInputError("Unsupported attention head width")
    for kind, layer in zip(kinds, model.model.layers):
        if kind == "linear_attention" and hasattr(layer, "linear_attn"):
            continue
        if (kind != "full_attention" or not hasattr(layer, "self_attn")
                or layer.self_attn.head_dim != d or getattr(layer.self_attn, "sliding_window", None)):
            raise InvalidInputError("Inconsistent or unsupported attention layout")
    return kinds, d


def _kernel():
    from ._kv_direct import attend
    return attend


class _DirectState(_DecodeState):
    prefill_chunk_size = None

    def __init__(self, model, prompt, steps, recent, block, causal_mask=False):
        _compatible(model, prompt, recent)
        if model.config.model_type == "qwen3_5_text":
            from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        elif model.config.model_type == "llama":
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        else:
            from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        self.rotary = apply_rotary_pos_emb
        self.attend = _kernel()
        super().__init__(model, prompt, steps)
        self.cache = None  # Only the decode loop, token and position buffers are reused.
        self.block = block
        if causal_mask and (not self.sdpa or self.length > 4096):
            raise InvalidInputError("Explicit prefill masks require SDPA and at most 4096 prompt tokens")
        self.causal_mask = causal_mask
        cfg = model.config
        heads = cfg.num_attention_heads
        kinds, d = _layout(model)
        if d == 256 and block > 64:
            raise InvalidInputError("Use 32 or 64 token tiles for 256-wide heads")
        capacity = self.length + steps
        parts = (capacity - recent + block - 1) // block + (recent + block) // block
        if parts > 1024 or capacity * heads * d >= 2**31 - 16384:
            raise InvalidInputError("KV capacity exceeds this kernel's indexing limits")
        self.stores = [_Store(prompt.device, cfg.num_key_value_heads, d, capacity, recent)
                       if kind == "full_attention" else None for kind in kinds]
        # The recurrent buffers must keep their captured addresses across requests.
        self.cache = _prefill_cache(model, self.stores)
        self.recurrent_bytes = 0
        self.scratch = tuple(torch.empty(shape, device=prompt.device, dtype=torch.float32)
                             for shape in ((heads, parts, d), (heads, parts), (heads, parts)))
        self.storage_bytes = sum(layer.nbytes() for layer in self.stores if layer is not None)
        self.workspace_bytes = sum(t.numel()*t.element_size() for t in self.scratch)

    def prefill(self, ids):
        self._check()
        if ids.device != self.device or ids.dtype != torch.long or ids.shape != (1, self.length):
            raise InvalidInputError("Use the planned prompt signature")
        self.steps = 0
        self.position.fill_(self.length)
        cache = self.cache
        cache.reset()
        if self.prefill_chunk_size is not None:
            logits = chunk_prefill(self.model, ids, cache, self.prefill_chunk_size)
            self.token.copy_(logits.argmax(-1, keepdim=True))
            return self.token
        mask = None
        if self.causal_mask:
            pos = self.indices[:self.length]
            allowed = pos.view(1, 1, 1, -1) <= pos.view(1, 1, -1, 1)
            mask = allowed if self.tensor_mask else {"full_attention": allowed}
            if self.hybrid:
                mask["linear_attention"] = None
        result = self.model(input_ids=ids, attention_mask=mask, past_key_values=cache,
                            use_cache=True, logits_to_keep=1)
        if result.past_key_values is not cache or any(t.length != self.length
                for t, store in zip(cache.layers, self.stores) if store is not None):
            raise SessionError("Incomplete cache prefill")
        if self.hybrid:
            buffers = [t for layer, store in zip(cache.layers, self.stores) if store is None
                       for group in (layer.conv_states, layer.recurrent_states) for t in group.values()]
            if any(t is None for t in buffers):
                raise SessionError("Incomplete recurrent prefill")
            addresses = tuple(t.data_ptr() for t in buffers)
            if getattr(self, "_addresses", addresses) != addresses:
                raise SessionError("Recurrent cache moved after prefill")
            self._addresses = addresses
            self.recurrent_bytes = sum(t.numel()*t.element_size() for t in buffers)
        self.token.copy_(result.logits[:, -1].argmax(-1, keepdim=True))
        return self.token

    def _decode(self):
        base = self.model.model
        x = base.embed_tokens(self.token)
        pos = self.position[None].expand(3, -1, -1) if self.hybrid else self.position
        cos, sin = base.rotary_emb(x, pos)
        for layer, store in zip(base.layers, self.stores):
            if store is None:
                x = layer(x, attention_mask=None, position_ids=self.position,
                          position_embeddings=(cos, sin), past_key_values=self.cache, use_cache=True)
                continue
            z = layer.input_layernorm(x)
            attn = layer.self_attn
            shape = (1, -1, 1, attn.head_dim)
            q = attn.q_proj(z)
            if self.hybrid:
                q, gate = q.view(1, 1, -1, 2*attn.head_dim).chunk(2, dim=-1)
            q = q.reshape(shape)
            k = attn.k_proj(z).view(shape)
            v = attn.v_proj(z).view(shape)
            if self.hybrid or self.model.config.model_type == "qwen3":
                q, k = attn.q_norm(q), attn.k_norm(k)
            q, k = self.rotary(q, k, cos, sin)
            result = self.attend(store, q, k, v, self.position, self.scratch, self.block, attn.scaling)
            if self.hybrid:
                result = result * gate.reshape(shape).sigmoid()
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


def _tune(model, prompt, count, recent, blocks, repeats, stats, causal_mask=False, chunk=None):
    steps = min(8, count - 1)
    ref = _KVDecoder(model, KVConfig(8, 4, recent), prompt.size(1) + count - 1, {})
    ref.prefill_chunk_size = chunk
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
            candidate.prefill_chunk_size = chunk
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
                    block: int = 64, repeats: int = 2, causal_mask: bool = False,
                    prefill_chunk_size: int | None = None) -> Iterator[Session]:
    """Opt into K8/V4 single-token attention. Auto verifies and times graph tile sizes."""
    _validate(model, prompt, new_tokens)
    if (backend not in ("auto", "direct", "graph", "reference") or block not in (32, 64, 128)
            or type(block) is not int or type(recent_tokens) is not int or recent_tokens < 1
            or type(repeats) is not int or repeats < 1 or new_tokens < 2 or type(causal_mask) is not bool):
        raise InvalidInputError("Expected a valid backend, positive window/repeats and at least two new tokens")
    validate_chunk(model, prefill_chunk_size)
    if causal_mask and prefill_chunk_size is not None:
        raise InvalidInputError("Chunked prefill already supplies its causal mask")
    cfg = KVConfig(8, 4, recent_tokens)
    if backend == "reference" or (backend == "auto" and
            (not prompt.is_cuda or torch.version.hip or prompt.size(1) <= recent_tokens)):
        if prefill_chunk_size is not None:
            with torch.inference_mode():
                metrics = {}
                decoder = _KVDecoder(model, cfg, prompt.size(1)+new_tokens-1, metrics)
                decoder.prefill_chunk_size = prefill_chunk_size
                session = _Session("kv_torch", metrics, decoder, prompt.shape, prompt.device, new_tokens)
                try:
                    yield session
                finally:
                    session._decoder = None
                    decoder.cache = None
            return
        from .kv import kv_session
        with kv_session(model, prompt, new_tokens=new_tokens, config=cfg) as fallback:
            yield fallback
        return
    if not prompt.is_cuda or torch.version.hip:
        raise InvalidInputError("Direct KV requires NVIDIA CUDA")
    with torch.inference_mode(), torch.cuda.device(prompt.device):
        stream = decode_stream(prompt.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            stats = {}
            if backend == "auto":
                blocks = (32, 64) if getattr(model.config, "head_dim", None) == 256 else (32, 64, 128)
                decoder = _tune(model, prompt, new_tokens, recent_tokens, blocks, repeats, stats,
                                causal_mask, prefill_chunk_size)
            else:
                decoder = _DirectState(model, prompt, new_tokens-1, recent_tokens, block, causal_mask)
                decoder.prefill_chunk_size = prefill_chunk_size
                if backend == "graph":
                    decoder.capture(prompt)
            selected = "reference"
            if isinstance(decoder, _DirectState):
                selected = "graph" if decoder.graph is not None else "direct"
                stats["kv"] = dict(stored_bytes=decoder.storage_bytes, workspace_bytes=decoder.workspace_bytes,
                                   recurrent_bytes=decoder.recurrent_bytes,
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
