"""Bound prompt activations by processing one decoder layer in causal chunks."""
from .errors import InvalidInputError, SessionError
import torch


def validate_chunk(model, size):
    if size is None:
        return
    if type(size) is not int or size < 1:
        raise InvalidInputError("prefill_chunk_size must be a positive integer")
    import transformers as hf
    config = model.config
    families = {"llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM"}
    if (config.model_type not in families or type(model) is not getattr(hf, families[config.model_type])
            or config._attn_implementation != "sdpa"
            or any(getattr(l.self_attn, "sliding_window", None) for l in model.model.layers)
            or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())):
        raise InvalidInputError("Chunked prefill needs an unhooked full-attention Qwen2, Qwen3 or Llama SDPA decoder")


class _LayerHistory:
    """Hold only the current layer's exact keys and values until its last query."""
    def __init__(self, length):
        self.length = length
        self.end = 0

    def update(self, k, v, *args, **kwargs):
        if self.end == 0:
            shape = (*k.shape[:2], self.length, k.size(-1))
            self.keys = k.new_empty(shape)
            self.values = v.new_empty(shape)
        start = self.end
        self.end += k.size(-2)
        self.keys[:, :, start:self.end].copy_(k)
        self.values[:, :, start:self.end].copy_(v)
        return self.keys[:, :, :self.end], self.values[:, :, :self.end]


def chunk_prefill(model, ids, cache, chunk):
    base = model.model
    hidden = base.embed_tokens(ids)
    length = ids.size(1)
    positions = torch.arange(length, device=ids.device)[None]
    cos, sin = base.rotary_emb(hidden, positions)
    if len(cache.layers) != len(base.layers):
        raise SessionError("Unexpected KV layer count")
    for i, layer in enumerate(base.layers):
        history = _LayerHistory(length)
        for start in range(0, length, chunk):
            end = min(length, start + chunk)
            pos = positions[:, start:end]
            allowed = positions[:, None, None, :end] <= pos[:, None, :, None]
            part = hidden[:, start:end]
            out = layer(part, attention_mask=allowed, position_ids=pos,
                        position_embeddings=(cos[:, start:end], sin[:, start:end]),
                        past_key_values=history, use_cache=True)
            part.copy_(out)
            del allowed, out
        if history.end != length:
            raise SessionError("Incomplete layer in chunked prefill")
        # The existing cache copies its tail and encodes the prefix once.
        cache.layers[i].update(history.keys, history.values)
        del history
    return model.lm_head(base.norm(hidden[:, -1:]))[:, -1]
