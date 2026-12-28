"""Opt-in single-token NF4 projection fusion for supported text decoders."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import math
from collections.abc import Iterator

import torch

from ._cuda_driver import Launch, PointerKernels
from .packing import _NF4


@dataclass
class DecodeStats:
    layers: int = 0
    fused_calls: int = 0
    qkv_calls: int = 0
    output_calls: int = 0
    fallback_calls: int = 0
    max_relative_error: float = 0.0
    delta_layers: int = 0
    delta_calls: int = 0
    norm_calls: int = 0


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


def _eligible(x, device, width=1536):
    return (not torch.is_grad_enabled() and x.device == device and x.dtype == torch.float16
            and x.ndim in (2, 3) and x.numel() == width and x.shape[-1] == width
            and x.is_contiguous() and x.data_ptr() % 16 == 0)


def _wrapper(mlp, gate, down, stream, stats, width=1536):
    original = mlp.forward
    device = stream.device
    handle = stream.cuda_stream

    def forward(x):
        if (mlp.training or not _eligible(x, device, width) or torch.cuda.current_device() != device.index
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


def _attention_wrappers(attn, qkv, out, stream, stats, *, sizes=(1536, 256, 256),
                        inputs=None, output_module=None, width=1536, out_input=1536):
    """Share only within one call. Leave attention, gates and cache updates to HF."""
    original = attn.forward
    if inputs is None:
        inputs = (attn.q_proj, attn.k_proj, attn.v_proj)
    if output_module is None:
        output_module = attn.o_proj
    output = output_module.forward
    device, handle = stream.device, stream.cuda_stream
    active = None
    pending = object()

    def eligible(x, size):
        return (not attn.training and _eligible(x, device, size) and torch.cuda.current_device() == device.index
                and torch.cuda.current_stream(device).cuda_stream == handle)

    def attention(hidden_states, *args, **kwargs):
        nonlocal active
        if active is not None or not eligible(hidden_states, width):
            return original(hidden_states, *args, **kwargs)
        # DeltaNet can apply a padding mask before calling the projections.
        # Bind to the actual first projection input rather than the parent input.
        active = pending
        try:
            return original(hidden_states, *args, **kwargs)
        finally:
            active = None

    def view(index, fallback):
        def project(x):
            nonlocal active
            if active is pending and index == 0 and _eligible(x, device, width):
                active = (x, qkv(x, handle).split(sizes, dim=-1))
            if active is None or active is pending or x is not active[0]:
                return fallback(x)
            if index == 0:
                stats.qkv_calls += 1
            return active[1][index]
        return project

    def project_out(x):
        if active is None or active is pending or not eligible(x, out_input):
            return output(x)
        stats.output_calls += 1
        return out(x, handle)

    return [(attn, attention), (output_module, project_out)] + [
        (projection, view(i, projection.forward))
        for i, projection in enumerate(inputs)]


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


def _attention35(block, table, stream, stats, x, linear_class, delta=None, rng=None):
    attn = getattr(block, "linear_attn", None)
    if attn is not None:
        kind = "Qwen3_5GatedDeltaNet"
        inputs = (attn.in_proj_qkv, attn.in_proj_z, attn.in_proj_b, attn.in_proj_a)
        output, sizes, kernel = attn.out_proj, (8192, 4096, 32, 32), "delta35"
    else:
        attn = block.self_attn
        kind = "Qwen3_5Attention"
        inputs = (attn.q_proj, attn.k_proj, attn.v_proj)
        output, sizes, kernel = attn.o_proj, (8192, 1024, 1024), "qkv35"
    if (type(attn).__name__ != kind or attn.training
            or any(not isinstance(m, linear_class) for m in (*inputs, output))):
        raise ValueError(f"Expected eval-mode {kind} with NF4 projections")
    params = [t for m, n in zip(inputs, sizes) for t in _buffers(m, (n, 2560), stream.device)]
    fused = Launch(kernel, table, params)
    out = Launch("out35", table, _buffers(output, (2560, 4096), stream.device))
    packed = fused(x, stream.cuda_stream)
    parts = packed.split(sizes, -1)
    errors = [_check_close(y, m(x)) for y, m in zip(parts, inputs)]
    probe = torch.cat((x, x[..., :1536]), dim=-1)
    errors.append(_check_close(out(probe, stream.cuda_stream), output(probe)))
    stats.max_relative_error = max(stats.max_relative_error, *errors)
    if delta is not None and kernel == "delta35":
        from ._qwen_delta import delta_wrapper
        return delta_wrapper(attn, fused, out, stream, stats, delta, packed, rng)
    return _attention_wrappers(attn, fused, out, stream, stats, sizes=sizes, inputs=inputs,
                               output_module=output, width=2560, out_input=4096)


def _norm14(module, width, kernels, stream, stats):
    w = module.weight
    if (type(module).__name__ != "Qwen3RMSNorm" or module.variance_epsilon != 1e-6
            or w.shape != (width,) or w.dtype != torch.float16 or not w.is_contiguous()
            or w.device != stream.device or width not in (128, 5120)):
        raise ValueError("Expected Qwen3 FP16 RMSNorm with eps=1e-6")
    original = module.forward

    def forward(x):
        if (module.training or torch.is_grad_enabled() or x.dtype != torch.float16
                or x.device != stream.device or not x.is_contiguous() or x.shape[-1] != width
                or x.ndim not in (3, 4) or x.shape[0] != 1 or not 0 < x.numel() <= 5120*65536
                or torch.cuda.current_device() != stream.device.index
                or torch.cuda.current_stream(stream.device) != stream):
            return original(x)
        result = torch.empty_like(x)
        kernels("rms14" if width == 5120 else "head_rms14", x.numel() // width, x, w, result)
        stats.norm_calls += 1
        return result
    return module, forward


def _bias_free_attention(block, table, stream, stats, x, linear_class, kernels, suffix):
    attn = block.self_attn
    inputs = (attn.q_proj, attn.k_proj, attn.v_proj)
    width = 5120 if suffix == "14" else 4096
    classes = ("Qwen3Attention",) if suffix == "14" else ("LlamaAttention", "MistralAttention")
    sizes = (width, 1024, 1024)
    if (type(attn).__name__ not in classes or attn.training
            or any(not isinstance(m, linear_class) for m in (*inputs, attn.o_proj))):
        raise ValueError(f"Expected {classes} with NF4 projections")
    params = [t for m, n in zip(inputs, sizes) for t in _buffers(m, (n, width), stream.device)]
    fused = Launch("qkv" + suffix, table, params)
    out = Launch("out" + suffix, table, _buffers(attn.o_proj, (width, width), stream.device))
    parts = fused(x, stream.cuda_stream).split(sizes, -1)
    errors = [_check_close(y, m(x)) for y, m in zip(parts, inputs)]
    errors.append(_check_close(out(x, stream.cuda_stream), attn.o_proj(x)))
    prepared = _attention_wrappers(attn, fused, out, stream, stats, sizes=sizes, width=width, out_input=width)
    if suffix != "14":
        stats.max_relative_error = max(stats.max_relative_error, *errors)
        return prepared
    for norm, probe in ((block.input_layernorm, x), (block.post_attention_layernorm, x),
                        (attn.q_norm, parts[0].view(1, 1, 40, 128)), (attn.k_norm, parts[1].view(1, 1, 8, 128))):
        pair = _norm14(norm, probe.shape[-1], kernels, stream, stats)
        errors.append(_check_close(pair[1](probe), norm(probe)))
        prepared.append(pair)
    stats.max_relative_error = max(stats.max_relative_error, *errors)
    return prepared


def _layout(model):
    cfg = model.config
    if not model.training and getattr(cfg, "hidden_act", None) == "silu":
        dims = (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers)
        if cfg.model_type == "qwen2" and dims == (1536, 8960, 28):
            return "Qwen2MLP", ""
        if cfg.model_type == "qwen3_5_text" and dims == (2560, 9216, 32):
            return "Qwen3_5MLP", "35"
        if (cfg.model_type in ("llama", "mistral") and dims == (4096, 14336, 32)
                and (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (32, 8, 128)
                and not getattr(cfg, "attention_bias", False) and not getattr(cfg, "mlp_bias", False)):
            return ("LlamaMLP" if cfg.model_type == "llama" else "MistralMLP"), "4096"
        if (cfg.model_type == "qwen3" and dims == (5120, 17408, 40)
                and (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (40, 8, 128)
                and set(cfg.layer_types) == {"full_attention"} and not cfg.attention_bias):
            return "Qwen3MLP", "14"
    raise ValueError("Unsupported NF4 layout. Expected Qwen2.5-1.5B, Qwen3-14B, Qwen3.5-4B, Llama 3 8B or Mistral 7B")


@contextmanager
def qwen_nf4_decode(model: torch.nn.Module, *, custom_down: bool = True, custom_attention: bool = False,
                    _delta: bool = False, _norm: bool = False) -> Iterator[DecodeStats]:
    """Temporarily accelerate eligible Qwen, Llama or Mistral calls.

    Requires an idle, eval-mode, FP16-compute bitsandbytes NF4 model on the
    current NVIDIA GPU (sm_75 or newer and matching NVRTC). Do not move, train, modify, or share the
    model between threads inside this context. Use torch.inference_mode().
    Multi-token projections use their original path. Eligible RMSNorms also run at prefill.
    A failed startup check raises before modified forwards are installed.
    """
    mlp_class, suffix = _layout(model)
    width, intermediate = model.config.hidden_size, model.config.intermediate_size
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (7, 5):
        raise ValueError("Requires an NVIDIA CUDA device with compute capability 7.5 or newer")
    from bitsandbytes.nn import Linear4bit

    stream = torch.cuda.current_stream()
    device = stream.device
    layers = [layer.mlp for layer in model.model.layers]
    if len(layers) != model.config.num_hidden_layers or any(type(m).__name__ != mlp_class or m.training for m in layers):
        raise ValueError(f"Expected {model.config.num_hidden_layers} {mlp_class} layers in evaluation mode")
    if getattr(model, "_quantgran_active", False):
        raise ValueError("An NF4 kernel context is already active")
    stats = DecodeStats(layers=len(layers))
    prepared = []
    kernels = None
    if _delta or _norm:
        from ._qwen_delta import norm_wrapper
        if suffix != "35" or not custom_attention:
            raise ValueError("Additional fusions require Qwen3.5-4B and custom attention")
        kernels = PointerKernels(stream)
    if suffix == "14" and custom_attention:
        kernels = PointerKernels(stream, qwen14=True)
    with torch.inference_mode():
        table = torch.tensor(_NF4, dtype=torch.float32, device=device)
        rng = torch.Generator(device=device).manual_seed(701)
        for block, mlp in zip(model.model.layers, layers):
            projections = (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
            if any(not isinstance(m, Linear4bit) for m in projections):
                raise ValueError("Expected bitsandbytes Linear4bit projections")
            g = _buffers(mlp.gate_proj, (intermediate, width), device)
            u = _buffers(mlp.up_proj, (intermediate, width), device)
            d = _buffers(mlp.down_proj, (width, intermediate), device)
            gate = Launch("gate_up" + suffix, table, g + u)
            down = Launch("down" + suffix, table, d) if custom_down else None
            x = torch.randn(1, 1, width, generator=rng, dtype=torch.float16, device=device)
            expected = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
            hidden = gate(x, stream.cuda_stream)
            errors = [_check_close(hidden, expected)]
            if down is not None:
                errors.append(_check_close(down(hidden, stream.cuda_stream), mlp.down_proj(expected)))
            stats.max_relative_error = max(stats.max_relative_error, *errors)
            prepared.append((mlp, _wrapper(mlp, gate, down, stream, stats, width)))
            if custom_attention:
                if suffix in ("14", "4096"):
                    prepared.extend(_bias_free_attention(block, table, stream, stats, x, Linear4bit, kernels, suffix))
                elif suffix == "35":
                    prepared.extend(_attention35(block, table, stream, stats, x, Linear4bit,
                                                 kernels if _delta else None, rng))
                    if _norm:
                        for norm in (block.input_layernorm, block.post_attention_layernorm):
                            pair = norm_wrapper(norm, kernels, stream, stats)
                            errors = _check_close(pair[1](x), norm(x))
                            stats.max_relative_error = max(stats.max_relative_error, errors)
                            prepared.append(pair)
                else:
                    prepared.extend(_prepare_attention(block.self_attn, table, stream, stats, x, Linear4bit))
    with ExitStack() as stack:
        model._quantgran_active = True
        stack.callback(delattr, model, "_quantgran_active")
        for module, replacement in prepared:
            _install(stack, module, replacement)
        yield stats
