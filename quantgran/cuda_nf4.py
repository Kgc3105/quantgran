"""Opt-in single-token MLP and attention fusion for bitsandbytes Qwen2.5-1.5B."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import math

import torch

from ._cuda_driver import Launch
from .packing import _NF4


@dataclass
class DecodeStats:
    layers: int = 0
    fused_calls: int = 0
    qkv_calls: int = 0
    output_calls: int = 0
    fallback_calls: int = 0
    max_relative_error: float = 0.0


def _buffers(layer, shape, device, *, bias=False):
    w = layer.weight
    state = getattr(w, "quant_state", None)
    if (state is None or state.quant_type != "nf4" or state.nested or state.blocksize != 64
            or tuple(state.shape) != shape or (layer.bias is not None) != bias
            or layer.compute_dtype != torch.float16):
        raise ValueError(f"Expected FP16-compute NF4 {shape}, bias={bias}, group 64, no double quantization")
    s = state.absmax
    size = math.prod(shape)
    if (w.dtype != torch.uint8 or w.numel() * 2 != size
            or s.dtype != torch.float32 or s.numel() * 64 != size
            or any(t.device != device or not t.is_contiguous() or t.data_ptr() % 4 for t in (w, s))):
        raise ValueError("Incompatible packed weights or scales")
    if bias:
        b = layer.bias
        if (b.dtype != torch.float16 or b.device != device or tuple(b.shape) != (shape[0],)
                or not b.is_contiguous() or b.data_ptr() % 2):
            raise ValueError("Incompatible attention bias")
        return w.detach(), s.detach(), b.detach()
    return w.detach(), s.detach()


def _check_close(candidate, reference):
    diff = torch.linalg.vector_norm(candidate.float() - reference.float())
    norm = torch.linalg.vector_norm(reference.float()).clamp_min(1e-6)
    error = (diff / norm).item()
    if not math.isfinite(error) or error > 0.005:
        raise ValueError(f"NF4 kernel failed relative L2 check ({error:.6g}, limit 0.005)")
    return error


def _eligible(x, device):
    return (not torch.is_grad_enabled() and x.device == device and x.dtype == torch.float16
            and x.ndim in (2, 3) and x.numel() == 1536 and x.shape[-1] == 1536
            and x.is_contiguous() and x.data_ptr() % 16 == 0)


def _wrapper(mlp, gate, down, stream, stats):
    original = mlp.forward
    device = stream.device
    handle = stream.cuda_stream

    def forward(x):
        if (mlp.training or not _eligible(x, device) or torch.cuda.current_device() != device.index
                or torch.cuda.current_stream(device).cuda_stream != handle):
            stats.fallback_calls += 1
            return original(x)
        stats.fused_calls += 1
        hidden = gate(x, handle)
        return down(hidden, handle) if down is not None else mlp.down_proj(hidden)

    return forward


def _install(stack, module, replacement):
    if "forward" in vars(module):
        stack.callback(setattr, module, "forward", module.forward)
    else:
        stack.callback(delattr, module, "forward")
    module.forward = replacement


def _attention_wrappers(attn, qkv, out, stream, stats):
    """Share one QKV result only within its parent call. Keep HF RoPE, cache and SDPA."""
    original = attn.forward
    output = attn.o_proj.forward
    device, handle = stream.device, stream.cuda_stream
    active = None

    def eligible(x):
        return (not attn.training and _eligible(x, device) and torch.cuda.current_device() == device.index
                and torch.cuda.current_stream(device).cuda_stream == handle)

    def attention(hidden_states, *args, **kwargs):
        nonlocal active
        if active is not None or not eligible(hidden_states):
            return original(hidden_states, *args, **kwargs)
        parts = qkv(hidden_states, handle).split((1536, 256, 256), dim=-1)
        active = (hidden_states, parts)
        try:
            return original(hidden_states, *args, **kwargs)
        finally:
            active = None

    def view(index, fallback):
        def project(x):
            if active is None or x is not active[0]:
                return fallback(x)
            if index == 0:
                stats.qkv_calls += 1
            return active[1][index]
        return project

    def project_out(x):
        if active is None or not eligible(x):
            return output(x)
        stats.output_calls += 1
        return out(x, handle)

    return [(attn, attention), (attn.o_proj, project_out)] + [
        (projection, view(i, projection.forward))
        for i, projection in enumerate((attn.q_proj, attn.k_proj, attn.v_proj))]


def _prepare_attention(attn, table, stream, stats, x, linear_class):
    inputs = (attn.q_proj, attn.k_proj, attn.v_proj)
    if (type(attn).__name__ != "Qwen2Attention" or attn.training
            or any(not isinstance(m, linear_class) for m in (*inputs, attn.o_proj))):
        raise ValueError("Expected Qwen2Attention with four Linear4bit projections")
    sizes = (1536, 256, 256)
    params = [t for m, n in zip(inputs, sizes)
              for t in _buffers(m, (n, 1536), stream.device, bias=True)]
    qkv = Launch("qkv", table, params)
    out = Launch("attn_out", table, _buffers(attn.o_proj, (1536, 1536), stream.device))
    parts = qkv(x, stream.cuda_stream).split(sizes, -1)
    errors = [_check_close(y, m(x)) for y, m in zip(parts, inputs)]
    errors.append(_check_close(out(x, stream.cuda_stream), attn.o_proj(x)))
    stats.max_relative_error = max(stats.max_relative_error, *errors)
    return _attention_wrappers(attn, qkv, out, stream, stats)


@contextmanager
def qwen_nf4_decode(model, *, custom_down=True, custom_attention=False):
    """Temporarily accelerate eligible single-token Qwen2.5-1.5B calls.

    Requires an idle, eval-mode, FP16-compute bitsandbytes NF4 model on the
    current Linux CUDA sm_75 device. Do not move, train, modify, or share the
    model between threads inside this context. Use torch.inference_mode().
    Multi-token prompts and other unsupported inputs use the original path.
    A failed startup check raises before modified forwards are installed.
    """
    cfg = model.config
    if (model.training or cfg.model_type != "qwen2" or cfg.hidden_size != 1536
            or cfg.intermediate_size != 8960 or cfg.hidden_act != "silu"
            or cfg.num_hidden_layers != 28):
        raise ValueError("Expected eval-mode Qwen2.5-1.5B")
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() != (7, 5):
        raise ValueError("Requires an NVIDIA CUDA device with compute capability 7.5")
    from bitsandbytes.nn import Linear4bit

    stream = torch.cuda.current_stream()
    device = stream.device
    layers = [layer.mlp for layer in model.model.layers]
    if len(layers) != 28 or any(type(m).__name__ != "Qwen2MLP" or m.training for m in layers):
        raise ValueError("Expected 28 Qwen2MLP layers in evaluation mode")
    if getattr(model, "_quantgran_active", False):
        raise ValueError("An NF4 kernel context is already active")
    stats = DecodeStats(layers=len(layers))
    prepared = []
    with torch.inference_mode():
        table = torch.tensor(_NF4, dtype=torch.float32, device=device)
        rng = torch.Generator(device=device).manual_seed(701)
        for block, mlp in zip(model.model.layers, layers):
            projections = (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
            if any(not isinstance(m, Linear4bit) for m in projections):
                raise ValueError("Expected bitsandbytes Linear4bit projections")
            g = _buffers(mlp.gate_proj, (8960, 1536), device)
            u = _buffers(mlp.up_proj, (8960, 1536), device)
            d = _buffers(mlp.down_proj, (1536, 8960), device)
            gate = Launch("gate_up", table, g + u)
            down = Launch("down", table, d) if custom_down else None
            x = torch.randn(1, 1, 1536, generator=rng, dtype=torch.float16, device=device)
            expected = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
            hidden = gate(x, stream.cuda_stream)
            errors = [_check_close(hidden, expected)]
            if down is not None:
                errors.append(_check_close(down(hidden, stream.cuda_stream), mlp.down_proj(expected)))
            stats.max_relative_error = max(stats.max_relative_error, *errors)
            prepared.append((mlp, _wrapper(mlp, gate, down, stream, stats)))
            if custom_attention:
                prepared.extend(_prepare_attention(block.self_attn, table, stream, stats, x, Linear4bit))
    with ExitStack() as stack:
        model._quantgran_active = True
        stack.callback(delattr, model, "_quantgran_active")
        for module, replacement in prepared:
            _install(stack, module, replacement)
        yield stats
