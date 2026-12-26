"""Fixed-layout, single-token Qwen3.5-4B recurrent cache updates for CUDA graphs."""

import torch
import torch.nn.functional as F

from .cuda_nf4 import _check_close, _eligible


def _require(tensor, shape, device, dtype=torch.float16):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.device != device
            or tensor.dtype != dtype or not tensor.is_contiguous() or tensor.data_ptr() % tensor.element_size()):
        raise ValueError(f"Expected a contiguous {dtype} tensor of shape {shape} on {device}")


def _current(stream):
    return (not torch.is_grad_enabled() and torch.cuda.current_device() == stream.device.index
            and torch.cuda.current_stream(stream.device) == stream)


def norm_wrapper(module, kernels, stream, stats):
    """Fuse Qwen's unit-offset RMSNorm, including unpadded multi-token prefills."""
    if type(module).__name__ != "Qwen3_5RMSNorm" or module.eps != 1e-6:
        raise ValueError("Expected Qwen3.5 RMSNorm with eps=1e-6")
    _require(module.weight, (2560,), stream.device)
    original = module.forward

    def forward(x):
        if (module.training or not _current(stream) or x.ndim != 3 or x.shape[0] != 1
                or not 0 < x.shape[1] <= 65536 or x.shape[-1] != 2560 or not x.is_contiguous()
                or x.device != stream.device or x.dtype != torch.float16):
            return original(x)
        out = torch.empty_like(x)
        kernels("rms35", x.shape[1], x, module.weight, out)
        stats.norm_calls += 1
        return out

    return module, forward


def _update(kernels, projected, history, state, weights):
    conv, log_a, bias, norm = weights
    tmp = projected.new_empty(8256, dtype=torch.float32)
    out = projected.new_empty((1, 1, 4096))
    kernels("prepare35", 64, projected, history, conv, log_a, bias, tmp)
    kernels("recurrent35", 512, tmp, state, out)
    kernels("gated35", 32, out, projected, norm)
    return out


def _reference(projected, history, state, weights):
    """Independent PyTorch reference for checking the three kernels at startup."""
    conv, log_a, bias, norm = weights
    raw, z, b, a = projected.flatten().split((8192, 4096, 32, 32))
    history = torch.cat((history[..., 1:], raw.view(1, -1, 1)), -1)
    filtered = F.silu((history.float() * conv.view(1, -1, 4).float()).sum(-1).half())
    q, k, v = filtered.float().view(64, 128).split((16, 16, 32))
    def normalize(x):
        return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(2, 0)
    q, k = normalize(q) / (128 ** .5), normalize(k)
    decay = (-log_a.exp() * F.softplus(a.float() + bias)).exp()
    decayed = state * decay.view(1, 32, 1, 1)
    diff = (v - (decayed * k.unsqueeze(-1)).sum(-2)) * b.sigmoid().float().view(32, 1)
    updated = decayed + k.unsqueeze(-1) * diff.unsqueeze(-2)
    y = (updated * q.unsqueeze(-1)).sum(-2).half().float()
    y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).half() * norm
    return (y * F.silu(z.view(32, 128).float())).half().view(1, 1, -1), history, updated


def _probe(kernels, projected, weights, rng, stats):
    history = torch.randn((1, 8192, 4), device=projected.device, dtype=torch.float16, generator=rng)
    state = torch.randn((1, 32, 128, 128), device=projected.device, generator=rng, dtype=torch.float32)
    expected = _reference(projected, history, state, weights)
    y = _update(kernels, projected, history, state, weights)
    errors = [_check_close(got, want) for got, want in zip((y, history, state), expected)]
    stats.max_relative_error = max(stats.max_relative_error, *errors)


def delta_wrapper(attn, fused, out, stream, stats, kernels, projected, rng):
    device = stream.device
    if ((attn.num_k_heads, attn.num_v_heads, attn.head_k_dim, attn.head_v_dim) != (16, 32, 128, 128)
            or attn.activation != "silu" or attn.conv1d.bias is not None
            or type(attn.norm).__name__ != "Qwen3_5RMSNormGated" or attn.norm.variance_epsilon != 1e-6):
        raise ValueError("Unsupported Qwen3.5 recurrent layer")
    weights = (attn.conv1d.weight, attn.A_log.float(), attn.dt_bias.float(), attn.norm.weight)
    _require(weights[0], (8192, 1, 4), device)
    for w in weights[1:3]:
        _require(w, (32,), device, torch.float32)
    _require(weights[3], (128,), device)
    if stats.delta_layers == 0:
        _probe(kernels, projected, weights, rng, stats)
    stats.delta_layers += 1
    original = attn.forward

    def forward(hidden_states, *args, **kwargs):
        cache = kwargs.get("cache_params")
        if (attn.training or args or cache is None or kwargs.get("attention_mask") is not None
                or hidden_states.shape != (1, 1, 2560) or not _eligible(hidden_states, device, 2560)
                or not _current(stream) or type(cache).__name__ != "StaticCache"
                or not cache.has_previous_state(attn.layer_idx)):
            return original(hidden_states, *args, **kwargs)
        layer = cache.layers[attn.layer_idx]
        if getattr(layer, "record_past", True):
            raise ValueError("DeltaNet requires an in-place non-recording cache")
        history, state = layer.conv_states[0], layer.recurrent_states[0]
        _require(history, (1, 8192, 4), device)
        _require(state, (1, 32, 128, 128), device, torch.float32)
        y = _update(kernels, fused(hidden_states, stream.cuda_stream), history, state, weights)
        stats.delta_calls += 1
        stats.qkv_calls += 1
        stats.output_calls += 1
        return out(y, stream.cuda_stream)

    return [(attn, forward)]
