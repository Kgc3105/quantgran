"""Opt-in CUDA execution for top-eight packed Qwen MoE experts."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from collections.abc import Iterator

import torch

from ._cuda_driver import PointerKernels
from ._moe import EXPERT_KEYS, RoutedExperts
from .cuda_nf4 import _check_close, _install
from .mixed import _MixedLinear, _unpack
from .packing import _NF4


def _descriptor(layer, shape, device):
    if (layer.bias is not None or layer.training or
            (layer.out_features, layer.in_features) != shape):
        raise ValueError("Expected an eval-mode bias-free expert with matching dimensions")
    if isinstance(layer, _MixedLinear):
        fmt = {"nf4": 0, "uniform": 1, "int8": 2}[layer.method]
        data, scale = layer.codes, layer.scales
        if (layer.dtype != torch.float16 or scale.dtype != torch.float32
                or tuple(scale.shape) != (shape[0], shape[1] // 64)
                or data.dtype != (torch.int8 if fmt == 2 else torch.uint8)
                or tuple(data.shape) != (shape[0], shape[1] if fmt == 2 else shape[1] // 2)):
            raise ValueError("Expected QuantGran FP16 compute with FP32 group-64 scales")
        refs = (data.detach(), scale.detach())
    elif type(layer) is torch.nn.Linear and layer.weight.dtype == torch.float16 and layer.weight.shape == shape:
        fmt = 3
        refs = (layer.weight.detach(),)
    else:
        raise ValueError("Unsupported routed projection type or precision")
    if any(t.device != device or not t.is_contiguous() or not t.data_ptr() or t.data_ptr() % 4 for t in refs):
        raise ValueError("Expert tensors must be aligned and contiguous on one device")
    return (refs[0].data_ptr(), refs[1].data_ptr() if len(refs) > 1 else 0, fmt), refs


def _layout(experts, device):
    if (not isinstance(experts, RoutedExperts) or experts.training or experts.num_experts < 8
            or not (isinstance(experts.act_fn, torch.nn.SiLU)
                    or type(experts.act_fn).__name__ == "SiLUActivation")):
        raise ValueError("Expected packed top-eight SiLU experts in evaluation mode")
    mid = getattr(experts, "0").gate_proj.out_features
    if mid not in (512, 768):
        raise ValueError("Expected 512 or 768 intermediate units")
    pointers, keep = [experts.num_experts, mid], []
    for i in range(experts.num_experts):
        expert = getattr(experts, str(i))
        for key in EXPERT_KEYS:
            shape = (2048, mid) if key == "down_proj" else (mid, 2048)
            values, refs = _descriptor(getattr(expert, key), shape, device)
            pointers.extend(values)
            keep.extend(refs)
    return pointers, keep


@dataclass
class MoEStats:
    layers: int = 0
    grouped_calls: int = 0
    fallback_calls: int = 0
    max_relative_l2: float = 0.
    prefill_calls: int = 0
    attention_cache_bytes: int = 0


def _cache_attention(model, stack, device):
    """Expand only attention weights, retaining the exact packed state for restoration."""
    total = 0
    for name, layer in model.named_modules():
        if ".self_attn." not in name or not isinstance(layer, _MixedLinear):
            continue
        if layer.dtype != torch.float16 or layer.codes.device != device or layer.training:
            raise ValueError("Expected packed FP16 attention in evaluation mode on one device")
        weight = _unpack(layer.method, layer.codes, layer.scales, layer.dtype)
        total += weight.numel() * weight.element_size()

        def forward(x, w=weight, bias=layer.bias):
            return torch.nn.functional.linear(x, w, bias)

        _install(stack, layer, forward)
    return total


class _Grouped:
    def __init__(self, experts, stream, stats, prefill=False):
        self.stream, self.device = stream, stream.device
        self.experts, self.stats = experts, stats
        self.reference = experts.forward
        pointers, self.keep = _layout(experts, self.device)
        self.mid = pointers[1]
        self.desc = torch.tensor(pointers, dtype=torch.int64, device=self.device)
        self.table = torch.tensor(_NF4, dtype=torch.float32, device=self.device)
        self.prefill = prefill
        if prefill:
            if experts.num_experts > 256:
                raise ValueError("Prompt kernels support at most 256 routed experts")
            for i in range(2, len(pointers), 3):
                if pointers[i] % (4, 4, 8, 16)[pointers[i+2]]:
                    raise ValueError("Misaligned expert weights for prompt kernels")
        self.kernels = PointerKernels(stream, moe=True, prefill=prefill)
        self.active = True

    def _prompt(self, x, ids, weights):
        assignments = x.size(0) * 8
        experts = self.experts.num_experts
        # An expert can waste at most one partial tile. Only the GPU reads
        # the actual number of jobs. No host copies of counts or expert IDs.
        capacity = experts + (assignments + 31) // 32
        counts = ids.new_zeros(experts + 2, dtype=torch.int32)
        slots = ids.new_empty((experts, assignments), dtype=torch.int32)
        jobs = ids.new_empty((capacity, 4), dtype=torch.int32)
        hidden = x.new_empty((assignments, self.mid))
        partial = x.new_empty((assignments, 2048))
        output = torch.empty_like(x)
        self.kernels("route_prompt", (assignments + 127) // 128, ids, self.desc, counts, slots, jobs,
                     count=assignments)
        args = self.desc, self.table, counts, slots, jobs
        self.kernels("prompt_gate_up", capacity * (self.mid // 32), x, hidden, *args)
        self.kernels("prompt_down", capacity * 64, hidden, partial, *args)
        self.kernels("prompt_combine", x.size(0) * 16, partial, weights, output, self.desc, counts)
        self.stats.prefill_calls += 1
        return output

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        x, ids, weights = hidden_states, top_k_index, top_k_weights
        if not self.active:
            raise RuntimeError("Grouped expert context is closed")
        tokens = x.size(0) if x.ndim == 2 else 0
        if (self.experts.training or not 1 <= tokens <= (2048 if self.prefill else 1)
                or x.shape[-1] != 2048 or x.device != self.device or x.dtype != torch.float16
                or torch.is_grad_enabled() or not x.is_contiguous() or x.data_ptr() % 16
                or ids.shape != (tokens, 8) or ids.dtype != torch.int64 or ids.device != self.device
                or weights.shape != (tokens, 8) or weights.device != self.device
                or weights.dtype not in (torch.float32, torch.float16)
                or torch.cuda.current_device() != self.device.index
                or torch.cuda.current_stream(self.device) != self.stream):
            self.stats.fallback_calls += 1
            return self.reference(x, ids, weights)
        ids = ids.contiguous()
        weights = weights.float().contiguous()
        if tokens > 1:
            return self._prompt(x, ids, weights)
        hidden = x.new_empty((8, self.mid))
        partial = x.new_empty((8, 2048))
        output = torch.empty_like(x)
        self.kernels("moe_gate_up", 8 * self.mid // 4, x, hidden, self.desc, ids, self.table)
        self.kernels("moe_down", 8 * 2048 // 4, hidden, partial, self.desc, ids, self.table)
        self.kernels("moe_combine", 16, partial, weights, output)
        self.stats.grouped_calls += 1
        return output

    def close(self):
        self.active = False


@contextmanager
def moe_decode(model: torch.nn.Module, *, prefill: bool = False,
               cache_attention: bool = False) -> Iterator[MoEStats]:
    """Group top-eight projections on one CUDA stream for an idle QuantGran FP16-compute model.

    Keep the model and its storage unchanged. Set prefill=True for grouped
    prompts up to 2048 tokens and cache_attention=True for reusable FP16
    attention weights. Both optimizations are opt-in and scoped to the context.
    """
    cfg = model.config
    if type(prefill) is not bool or type(cache_attention) is not bool:
        raise ValueError("prefill and cache_attention must be boolean")
    if (model.training or not getattr(model, "_quantgran_mixed", False)
            or cfg.model_type not in ("qwen3_moe", "qwen3_5_moe_text")
            or cfg.num_experts_per_tok != 8 or cfg.hidden_size != 2048 or cfg.hidden_act != "silu"):
        raise ValueError("Expected an eval-mode QuantGran Qwen MoE model with hidden size 2048 and top-k 8")
    embedding = model.get_input_embeddings().weight
    if embedding.dtype != torch.float16:
        raise ValueError("Load the packed model with compute_dtype=torch.float16 for grouped decoding")
    device = embedding.device
    if device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device) < (7, 5):
        raise ValueError("Requires NVIDIA CUDA with compute capability 7.5 or newer")
    if getattr(model, "_quantgran_active", False):
        raise ValueError("A QuantGran kernel context is already active")
    layers = [m for m in model.modules() if isinstance(m, RoutedExperts)]
    if not layers:
        raise ValueError("No packed routed layers found")
    stats = MoEStats(layers=len(layers))
    with torch.cuda.device(device), torch.inference_mode(), ExitStack() as stack:
        stream = torch.cuda.current_stream(device)
        rng = torch.Generator(device=device).manual_seed(703)
        model._quantgran_active = True
        stack.callback(delattr, model, "_quantgran_active")
        try:
            if cache_attention:
                stats.attention_cache_bytes = _cache_attention(model, stack, device)
            for index, experts in enumerate(layers):
                grouped = _Grouped(experts, stream, stats, prefill)
                stack.callback(grouped.close)
                for _ in range(2):
                    x = torch.randn(1, 2048, dtype=torch.float16, device=device, generator=rng)
                    ids = torch.randperm(experts.num_experts, device=device, generator=rng)[:8].view(1, 8)
                    probs = torch.randn(1, 8, device=device, generator=rng).softmax(-1)
                    error = _check_close(grouped(x, ids, probs), experts(x, ids, probs))
                    stats.max_relative_l2 = max(stats.max_relative_l2, error)
                if prefill:
                    # Cross the 16 and 32 assignment boundaries on the first layer.
                    n = 33 if index == 0 else 3
                    x = torch.randn(n, 2048, dtype=torch.float16, device=device, generator=rng)
                    ids = ids.expand(n, -1).contiguous()
                    probs = torch.randn(n, 8, device=device, generator=rng).softmax(-1).half()
                    error = _check_close(grouped(x, ids, probs), experts(x, ids, probs))
                    stats.max_relative_l2 = max(stats.max_relative_l2, error)
                _install(stack, experts, grouped)
            if stats.grouped_calls != len(layers) * 2 or stats.prefill_calls != len(layers) * int(prefill):
                raise RuntimeError("Grouped expert startup checks fell back")
            stats.grouped_calls = 0
            stats.prefill_calls = 0
            yield stats
        finally:
            stream.synchronize()
