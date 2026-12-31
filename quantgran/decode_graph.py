"""Fixed-size greedy text decode using a static cache and CUDA graph replay."""
from contextlib import contextmanager, nullcontext
from collections.abc import Iterator

import torch

from .cuda_nf4 import qwen_nf4_decode
from ._streams import decode_stream


FAMILIES = ("qwen2", "qwen3", "qwen3_5_text", "llama", "mistral")


def _check_graph_config(cfg, capacity):
    if cfg.model_type not in (*FAMILIES, "qwen3_moe") or cfg._attn_implementation not in ("sdpa", "eager"):
        raise ValueError("Use SDPA or eager attention with a supported text decoder")
    if cfg.model_type == "qwen3_moe":
        if getattr(cfg, "sliding_window", None) is not None or getattr(cfg, "output_router_logits", False):
            raise ValueError("Qwen3 MoE graphs require full attention and disabled router logits")
    elif cfg.model_type in ("llama", "mistral"):
        window = getattr(cfg, "sliding_window", None)
        if window is not None and capacity > window:
            raise ValueError("Static graph exceeds the sliding window. Use eager inference.")
    else:
        expected = ({"full_attention", "linear_attention"} if cfg.model_type == "qwen3_5_text"
                    else {"full_attention"})
        if set(cfg.layer_types) != expected:
            raise ValueError("Expected full attention or hybrid Qwen3.5 text")


class _DecodeState:
    """Keep the same KV, position and token addresses across steps and prompts."""

    def __init__(self, model, ids, max_steps):
        from transformers import StaticCache

        cfg = model.config
        self.hybrid = cfg.model_type == "qwen3_5_text"
        self.tensor_mask = cfg.model_type in ("llama", "mistral", "qwen3_moe")
        if model.training:
            raise ValueError("Use an eval-mode decoder")
        if (ids.dtype != torch.long or ids.ndim != 2 or ids.size(0) != 1 or ids.size(1) < 2
                or type(max_steps) is not int or max_steps < 1):
            raise ValueError("Provide a [1, length >= 2] long prompt and positive max_steps")
        self.model = model
        self.device = ids.device
        self.dtype = model.get_input_embeddings().weight.dtype
        self.sdpa = cfg._attn_implementation == "sdpa"
        self.length = ids.size(1)
        self.max_steps = max_steps
        capacity = self.length + max_steps
        _check_graph_config(cfg, capacity)
        if capacity > cfg.max_position_embeddings:
            raise ValueError("Prompt plus decode exceeds context length")
        self.cache = StaticCache(config=cfg, max_cache_len=capacity)
        self.indices = torch.arange(capacity, device=ids.device)
        self.position = torch.empty((1, 1), dtype=torch.long, device=ids.device)
        self.token = torch.empty_like(self.position)
        self.steps = 0
        self.graph = None
        self.stats = None
        self.closed = False
        self.stream = torch.cuda.current_stream(ids.device) if ids.is_cuda else None

    def _check(self):
        if self.closed or (self.stream is not None and self.stream != torch.cuda.current_stream()):
            raise RuntimeError("Use this decoder only inside its original stream and context")

    def _forward(self, token, pos):
        allowed = self.indices.view(1, 1, 1, -1) <= pos.view(1, 1, -1, 1)
        mask = allowed if self.sdpa else (~allowed).to(self.dtype) * torch.finfo(self.dtype).min
        masks = {"full_attention": mask}
        if self.hybrid:
            # Recurrent layers consume only real tokens and need no padding mask.
            masks["linear_attention"] = None
        result = self.model(input_ids=token, use_cache=True, past_key_values=self.cache,
                            position_ids=pos, attention_mask=mask if self.tensor_mask else masks, logits_to_keep=1)
        logits = result.logits[:, -1]
        self.token.copy_(logits.argmax(-1, keepdim=True))
        return logits

    def prefill(self, ids):
        """Reset to another unpadded prompt of the same shape. Returns a borrowed token."""
        self._check()
        if ids.device != self.device or ids.dtype != torch.long or ids.shape != (1, self.length):
            raise ValueError("Prompt must match capture shape, dtype and device")
        self.cache.reset()
        self.position.fill_(self.length)
        self.steps = 0
        self._forward(ids, self.indices[:self.length].view(1, -1))
        return self.token

    def _decode(self):
        logits = self._forward(self.token, self.position)
        self.position.add_(1)
        return logits

    def step(self, token=None):
        """Consume one token, greedy by default. Returned storage is reused at each step."""
        self._check()
        if self.steps >= self.max_steps:
            raise ValueError("Decode capacity reached. Start a new prefill.")
        if token is not None:
            if token.shape != (1, 1) or token.device != self.device or token.dtype != torch.long:
                raise ValueError("Expected a [1, 1] long token on the decoder device")
            self.token.copy_(token)
        if self.graph is None:
            self.logits = self._decode()
        else:
            self.graph.replay()
        self.steps += 1
        return self.token

    def capture(self, ids):
        for _ in range(3):
            self.prefill(ids)
            self.step()
        self.prefill(ids)
        self.graph = torch.cuda.CUDAGraph()
        if self.stats:
            extra = self.stats.delta_calls, self.stats.norm_calls
            before = (self.stats.fused_calls, self.stats.qkv_calls, self.stats.output_calls)
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.logits = self._decode()
        if self.stats:
            self.extra_counts = (self.stats.delta_calls - extra[0], self.stats.norm_calls - extra[1])
            self.capture_counts = tuple(v - u for v, u in zip(
                (self.stats.fused_calls, self.stats.qkv_calls, self.stats.output_calls), before))
        self.prefill(ids)


@contextmanager
def qwen_decode_graph(model: torch.nn.Module, ids: torch.Tensor, *, max_steps: int = 64,
                      backend: str = "stock") -> Iterator[_DecodeState]:
    """Capture one greedy decode step for a fixed-length Qwen, Llama or Mistral text prompt.

    The yielded decoder starts prefilled. Its token and logits are reused on
    replay. Clone any values you need to retain. No padding or EOS stopping.
    Keep the model idle and unchanged for this context's entire lifetime.
    """
    if backend not in ("stock", "mlp", "attention", "delta", "delta_norm"):
        raise ValueError("Expected stock, mlp, attention, delta or delta_norm")
    delta = backend in ("delta", "delta_norm")
    norm = backend == "delta_norm"
    if not ids.is_cuda or any(t.device != ids.device for t in model.parameters()):
        raise ValueError("Use one CUDA device for the model and prompt")
    if model.config.model_type == "qwen3_moe":
        raise ValueError("Use inference_session with backend='moe_graph' for packed MoE models")
    with torch.cuda.device(ids.device), torch.inference_mode():
        stream = decode_stream(ids.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            kernels = (nullcontext() if backend == "stock" else
                       qwen_nf4_decode(model, custom_attention=backend != "mlp", _delta=delta, _norm=norm))
            with kernels as stats:
                state = _DecodeState(model, ids, max_steps)
                state.stats = stats
                try:
                    state.capture(ids)
                    if stats:
                        layers = stats.layers
                        expected = (layers, 0, 0) if backend == "mlp" else (layers, layers, layers)
                        if state.capture_counts != expected:
                            raise RuntimeError(f"Unexpected captured kernels {state.capture_counts}")
                        if delta and (stats.delta_layers != 24 or state.extra_counts != (24, 64 if norm else 0)):
                            raise RuntimeError(f"Unexpected recurrent or RMSNorm counts {state.extra_counts}")
                        if model.config.model_type == "qwen3" and backend == "attention" and state.extra_counts != (0, 160):
                            raise RuntimeError(f"Unexpected Qwen3-14B RMSNorm counts {state.extra_counts}")
                    yield state
                finally:
                    state.closed = True
                    stream.synchronize()
                    state.graph = None
