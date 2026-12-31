"""Activation-calibrated, in-memory precision policies for ordinary linear layers."""
from __future__ import annotations

from collections import Counter
import copy
import math

import torch
from torch import nn

from .errors import SessionError
from .mixed import _MixedLinear, _pack
from .packing import pack_weight


FORMATS = ("uniform", "nf4", "int8", "float16", "bfloat16")
SUPPORTED = (*FORMATS, "gptq", "awq")


class _Reduced(nn.Module):
    def __init__(self, layer, dtype):
        super().__init__()
        self.register_buffer("weight", layer.weight.to(dtype))
        self.register_buffer("bias", None if layer.bias is None else layer.bias.to(dtype))

    def forward(self, input):
        return nn.functional.linear(input.to(self.weight.dtype), self.weight, self.bias).to(input.dtype)


class _Packed(_MixedLinear):
    def __init__(self, layer, method, sample):
        scale = None
        if method in ("gptq", "awq"):
            packed = pack_weight(layer.weight, method, calibration=sample)
            codes, scales, scale = packed.codes, packed.scales, packed.input_scale
        else:
            codes, scales = _pack(layer.weight, method)
        super().__init__(layer, method, codes, scales, layer.weight.dtype)
        self.register_buffer("input_scale", scale)

    def forward(self, input):
        if self.input_scale is not None:
            input = (input.float() / self.input_scale).to(input.dtype)
        return super().forward(input)


def _replacement(layer, method, sample):
    if method in ("float16", "bfloat16"):
        return _Reduced(layer, getattr(torch, method)).eval()
    return _Packed(layer, method, sample).eval()


def _clone(model):
    # Copy module structure only. Unchanged parameters and buffers remain shared.
    return copy.deepcopy(model, {id(t): t for t in (*model.parameters(), *model.buffers())})


def _observe(model, args, kwargs):
    if any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise SessionError("Precision calibration requires a model without forward hooks")
    probe = _clone(model)
    counts = Counter(p.untyped_storage().data_ptr() for _, p in probe.named_parameters(remove_duplicate=False))
    samples = {}
    handles = []

    def observer(name):
        def capture(layer, a, k):
            if name not in samples:
                x = a[0] if a else k["input"]
                samples[name] = x.reshape(-1, layer.in_features)[:128].to("cpu", copy=True)
        return capture

    try:
        for name, layer in probe.named_modules():
            if (type(layer) is nn.Linear and layer.in_features and layer.out_features
                    and layer.weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    and all(counts[p.untyped_storage().data_ptr()] == 1 for p in layer.parameters())):
                handles.append(layer.register_forward_pre_hook(observer(name), with_kwargs=True))
        probe(*args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    return samples


def _size(m):
    return sum(t.numel() * t.element_size() for t in (*m.parameters(), *m.buffers()))


def calibrate(model, args, kwargs, methods, tolerance):
    samples = _observe(model, args, kwargs)
    rows = []
    policies = {"mixed": {}}
    for name, sample in samples.items():
        layer = model.get_submodule(name)
        x = sample.to(layer.weight.device)
        ref = layer(x).float()
        norm = ref.norm().item()
        costs = []
        errors = {}
        failures = {}
        for method in methods:
            if method in ("float16", "bfloat16"):
                if layer.weight.dtype != torch.float32:
                    continue
                if method == "bfloat16" and x.is_cuda and torch.cuda.get_device_capability(x.device)[0] < 8:
                    continue
            elif layer.in_features % 64:
                continue
            try:
                test = _replacement(layer, method, x)
                size = _size(test)
                delta = (ref - test(x).float()).norm().item()
                del test
                if not math.isfinite(delta) or not math.isfinite(norm) or (norm == 0 and delta):
                    failures[method] = "Invalid relative error"
                    continue
                loss = delta / norm if norm else 0.
                errors[method] = loss
                if loss <= tolerance and size < _size(layer):
                    costs.append((size, loss, method))
                    if method in ("float16", "bfloat16"):
                        policies.setdefault(method, {})[name] = method
            except (RuntimeError, ValueError, NotImplementedError) as exc:
                failures[method] = str(exc)[:120]
        best = min(costs)[2] if costs else "original"
        if costs:
            policies["mixed"][name] = best
        rows.append(dict(module=name, selected=best, rows=len(sample), errors=errors, failures=failures))
    unique = {}
    for policy, changes in policies.items():
        if changes and changes not in unique.values():
            unique[policy] = changes
    return unique, rows, samples


def materialize(model, changes, samples):
    variant = _clone(model)
    for name, method in changes.items():
        layer = model.get_submodule(name)
        x = samples[name].to(layer.weight.device) if method in ("gptq", "awq") else None
        replacement = _replacement(layer, method, x)
        if not name:
            return replacement
        parent, _, attr = name.rpartition(".")
        setattr(variant.get_submodule(parent), attr, replacement)
    return variant
