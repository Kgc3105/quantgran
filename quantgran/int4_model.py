"""Groupwise INT4 decoder projections for use with either FP16 or packed KV."""
from __future__ import annotations

import copy
import torch
from torch import nn
from torch.nn import functional as F

from .errors import InvalidInputError
from .packing import _decode4, pack_weight


class _Int4Linear(nn.Module):
    """Store high nibble first with one FP32 scale per group of 64 weights."""

    def __init__(self, linear: nn.Linear, *, refine_scales: bool = False):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.dtype = linear.weight.dtype
        self.method = "uniform"
        self.table = None
        packed = pack_weight(linear.weight.detach(), self.method, group=64, refine_scales=refine_scales)
        self.register_buffer("codes", packed.codes)
        self.register_buffer("scales", packed.scales)
        bias = None if linear.bias is None else linear.bias.detach().clone()
        self.register_buffer("bias", bias)
        self.eval()

    def forward(self, x):
        if (x.dtype != self.dtype or x.device != self.codes.device or x.size(-1) != self.in_features
                or self.scales.dtype != torch.float32 or self.training):
            raise InvalidInputError("Keep the packed model in eval mode with its original compute and scale dtypes")
        if x.is_cuda:
            if x.numel() == self.in_features:
                from ._triton_fusion import _run
                return _run("packed_linear", self, x.contiguous())
            # For prefill, use one temporary projection for the entire GEMM.
            from . import _triton_ops as ops
            weight = x.new_empty((self.out_features, self.in_features))
            ops.expand_int4[(ops.triton.cdiv(weight.numel(), 1024),)](
                self.codes, self.scales, weight, weight.numel(), 1024)
        else:
            weight = _decode4(self.codes, self.scales, None).to(self.dtype)
        return F.linear(x, weight, self.bias)


@torch.no_grad()
def pack_int4_model(model: nn.Module) -> nn.Module:
    """Return an independent eval-only copy with packed decoder linear weights.

    Use a standard dense Transformers Qwen2, Qwen3, Qwen3.5 text or Llama
    model. Keep FP16 on one NVIDIA GPU with Triton or use CPU for reference.
    Embeddings, output head, norms, biases and convolutions retain their dtype.
    The original model remains unchanged. Release it to reclaim its memory.
    """
    import transformers as hf

    families = {"qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM",
                "qwen3_5_text": "Qwen3_5ForCausalLM", "llama": "LlamaForCausalLM"}
    family = getattr(getattr(model, "config", None), "model_type", None)
    if family not in families or type(model) is not getattr(hf, families[family]):
        raise InvalidInputError("Expected a standard dense Transformers text decoder")
    first = next(model.parameters())
    if (first.device.type not in ("cpu", "cuda") or first.dtype not in (torch.float16, torch.float32)
            or (first.is_cuda and (torch.version.hip or first.dtype != torch.float16))
            or any(p.device != first.device or p.dtype != first.dtype for p in model.parameters())
            or any(m.training or m._forward_hooks or m._forward_pre_hooks or isinstance(m, _Int4Linear)
                   for m in model.modules())):
        raise InvalidInputError("Use an unhooked, unpacked eval model in one dtype on one device")
    if first.is_cuda:
        from . import _triton_ops  # Fail before packing if the optional backend is unavailable.
    blocks = model.get_submodule("model.layers")
    projections = [layer for layer in blocks.modules() if isinstance(layer, nn.Linear)]
    if not projections or any(type(m) is not nn.Linear or m.in_features % 64
                              or m.weight.numel() >= 2**31 - 16384 for m in projections):
        raise InvalidInputError("Expected ordinary projections with input widths divisible by 64")
    # Substitute modules as the model is copied. Avoid a second full FP16 model.
    memo = {id(m): _Int4Linear(m) for m in projections}
    return copy.deepcopy(model, memo).eval()
