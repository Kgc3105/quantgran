"""FX matching and checked dispatch for optional CUDA kernels."""
from __future__ import annotations

import operator
import torch
from torch import fx, nn

from .errors import SessionError
from .kernels import RotaryQK, TopKRouter
from ._precision import _Packed, _Reduced
from .mixed import _MixedLinear


_DIRECT = {RotaryQK: "rotary_qk", TopKRouter: "topk_router",
           _Packed: "packed_linear", _MixedLinear: "packed_linear"}


def _require(condition):
    if not condition:
        raise SessionError("Unsupported shape, layout or dtype for Triton")


def _run(kind, layer, x, *args):
    from . import _triton_ops as ops
    _require(x.is_cuda and not torch.version.hip and x.ndim and x.is_contiguous()
             and 0 < x.numel() < 2**31 - 16384 and x.dtype in (torch.float16, torch.bfloat16, torch.float32))
    if x.dtype == torch.bfloat16:
        _require(torch.cuda.get_device_capability(x.device)[0] >= 8)
    for t in args:
        _require(t.device == x.device and t.is_contiguous() and 0 < t.numel() < 2**31 - 16384
                 and (t.dtype == torch.bool if kind == "masked_softmax" else t.dtype == x.dtype))
    d = x.shape[-1]
    block = 1 << (d - 1).bit_length()
    rows = x.numel() // d
    if kind == "packed_linear":
        n = layer.out_features
        _require(d == layer.in_features and d % 64 == 0 and d * n < 2**31 - 16384
                 and rows <= 16 and layer.dtype == x.dtype and layer.codes.is_contiguous()
                 and layer.scales.is_contiguous() and layer.scales.shape == (n, d // 64)
                 and (layer.bias is None or layer.bias.is_contiguous()))
        scale = getattr(layer, "input_scale", None)
        y = x.new_empty((*x.shape[:-1], n))
        ops.packed_linear[lambda meta: (ops.triton.cdiv(n, meta["ROWS"]), rows)](
            x, layer.codes, layer.scales, layer.table, scale, layer.bias, y,
            rows, n, d, layer.method == "int8", layer.method == "nf4",
            scale is not None, layer.bias is not None)
        return y
    if kind == "swiglu":
        _require(args[0].shape == x.shape)
        y = torch.empty_like(x)
        ops.swiglu[(ops.triton.cdiv(x.numel(), 256),)](x, args[0], y, x.numel(), 256)
        return y
    _require(d <= 16384)
    if kind == "rotary_qk":
        k, cos, sin = args
        _require(x.ndim == k.ndim == 4 and d % 2 == 0 and x.shape[0] == k.shape[0]
                 and x.shape[2:] == k.shape[2:] and cos.shape == sin.shape == (x.shape[0], *x.shape[2:]))
        qout, kout = torch.empty_like(x), torch.empty_like(k)
        ops.rotary_pair[(rows + k.numel() // d,)](
            x, k, cos, sin, qout, kout, x.shape[1], k.shape[1], x.shape[2], d, block)
        return qout, kout
    if kind == "topk_router":
        _require(layer.k <= d <= 1024)
        shape = (*x.shape[:-1], layer.k)
        weights = x.new_empty(shape, dtype=torch.float32)
        indices = x.new_empty(shape, dtype=torch.int64)
        ops.router[(rows,)](x, weights, indices, d, layer.k, block)
        return weights, indices
    _require(args[0].shape == x.shape)
    y = torch.empty_like(x)
    if kind == "masked_softmax":
        ops.masked_softmax[(rows,)](x, args[0], y, d, block)
    elif kind == "residual_norm":
        _require(layer.normalized_shape == (d,) and layer.weight is not None
                 and layer.weight.is_contiguous() and layer.weight.dtype == x.dtype)
        eps = torch.finfo(x.dtype).eps if layer.eps is None else float(layer.eps)
        ops.residual_norm[(rows,)](x, args[0], layer.weight, y, eps, d, block)
    else:
        raise SessionError("Unknown kernel")
    return y


class _Kernel(nn.Module):
    def __init__(self, kind, layer):
        super().__init__()
        self.kind = kind
        self.source = layer
        self.training = False

    def forward(self, *args, **kwargs):
        if kwargs:
            import inspect
            args = inspect.signature(self.source.forward).bind(*args, **kwargs).args
        with torch.cuda.device(args[0].device):
            return _run(self.kind, self.source, *args)


class _Tracer(fx.Tracer):
    def is_leaf_module(self, module, name):
        return (type(module) in _DIRECT or type(module) is _Reduced
                or super().is_leaf_module(module, name))


def _module(gm, node):
    if isinstance(node, fx.Node) and node.op == "call_module":
        return gm.get_submodule(node.target)
    return None


def _match(gm, node):
    layer = _module(gm, node)
    if type(layer) in _DIRECT:
        return _DIRECT[type(layer)], layer, node.args, node.kwargs, None
    if (node.op == "call_function" and node.target in (operator.mul, torch.mul)
            and len(node.args) == 2 and not node.kwargs):
        for act, up in (node.args, node.args[::-1]):
            if not isinstance(act, fx.Node) or len(act.users) != 1 or not isinstance(up, fx.Node):
                continue
            sub = _module(gm, act)
            if ((type(sub) is nn.SiLU and not sub.inplace) or
                    (act.op == "call_function" and act.target is nn.functional.silu
                     and not act.kwargs.get("inplace", False))):
                if len(act.args) == 1:
                    return "swiglu", None, (act.args[0], up), {}, act
    if type(layer) is getattr(nn, "RMSNorm", None) and len(node.args) == 1:
        add = node.args[0]
        if (isinstance(add, fx.Node) and add.op == "call_function" and add.target in (torch.add, operator.add)
                and len(add.users) == 1 and len(add.args) == 2 and not add.kwargs
                and all(isinstance(a, fx.Node) for a in add.args)):
            return "residual_norm", layer, add.args, {}, add
    if ((node.op == "call_function" and node.target in (torch.softmax, nn.functional.softmax))
            or (node.op == "call_method" and node.target == "softmax")):
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        if (dim == -1 and 1 <= len(node.args) <= 2 and node.kwargs.get("dtype") is None
                and node.kwargs.get("out") is None):
            fill = node.args[0]
            if (isinstance(fill, fx.Node) and fill.op == "call_method" and fill.target == "masked_fill"
                    and len(fill.users) == 1 and len(fill.args) == 3 and fill.args[2] == -torch.inf):
                return "masked_softmax", None, fill.args[:2], {}, fill
    return None


def rewrite(model):
    if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise SessionError("Triton requires eval modules without hooks")
    if type(model) in _DIRECT:
        kind = _DIRECT[type(model)]
        return _Kernel(kind, model), [dict(pattern=kind, node="root")]
    gm = fx.GraphModule(model, _Tracer().trace(model))
    graph = gm.graph
    changes = []
    for node in list(graph.nodes):
        matched = _match(gm, node)
        if matched is None:
            continue
        kind, layer, args, kwargs, consumed = matched
        name = f"_quantgran_kernel_{len(changes)}"
        while hasattr(gm, name):
            name += "_"
        gm.add_module(name, _Kernel(kind, layer))
        with graph.inserting_before(node):
            output = graph.call_module(name, args, kwargs)
        changes.append(dict(pattern=kind, node=node.name))
        node.replace_all_uses_with(output)
        graph.erase_node(node)
        if consumed is not None:
            graph.erase_node(consumed)
    if not changes:
        raise SessionError("No supported Triton pattern")
    graph.lint()
    gm.recompile()
    return gm, changes
