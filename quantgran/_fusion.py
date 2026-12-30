"""Conservative, inference-only FX rewrites for ordinary PyTorch modules."""
from itertools import groupby
from operator import getitem

import torch
from torch import nn
from torch.fx import Node, symbolic_trace

from .errors import SessionError


class _Projections(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.sizes = tuple(layer.out_features for layer in layers)
        self.register_buffer("weight", torch.cat([layer.weight for layer in layers]))
        bias = None if layers[0].bias is None else torch.cat([layer.bias for layer in layers])
        self.register_buffer("bias", bias)
        self.eval()

    def forward(self, x):
        packed = nn.functional.linear(x, self.weight, self.bias)
        # Separate storage preserves independent, contiguous projection outputs.
        return tuple(t.clone(memory_format=torch.contiguous_format)
                     for t in packed.split(self.sizes, dim=-1))


def _input(node):
    if node.op != "call_module":
        return None
    if len(node.args) == 1 and not node.kwargs:
        value = node.args[0]
    elif not node.args and set(node.kwargs) == {"input"}:
        value = node.kwargs["input"]
    else:
        return None
    return value if isinstance(value, Node) else None


def fuse(model):
    if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise SessionError("Fusion requires eval modules without forward hooks")
    traced = symbolic_trace(model)
    graph = traced.graph
    changes = []

    def insert(layer, before, args):
        name = f"_quantgran_fused_{len(changes)}"
        while hasattr(traced, name):
            name += "_"
        traced.add_module(name, layer)
        with graph.inserting_before(before):
            return graph.call_module(name, args)

    pairs = {nn.Conv1d: nn.BatchNorm1d, nn.Conv2d: nn.BatchNorm2d, nn.Conv3d: nn.BatchNorm3d}
    for bn in list(graph.nodes):
        conv = _input(bn)
        if conv is None or _input(conv) is None or len(conv.users) != 1:
            continue
        layer, norm = traced.get_submodule(conv.target), traced.get_submodule(bn.target)
        if type(norm) is not pairs.get(type(layer)) or not norm.track_running_stats:
            continue
        folded = nn.utils.fusion.fuse_conv_bn_eval(layer, norm)
        output = insert(folded, conv, (_input(conv),))
        changes.append(dict(pattern="conv_bn", modules=[conv.target, bn.target]))
        bn.replace_all_uses_with(output)
        graph.erase_node(bn)
        graph.erase_node(conv)

    def projection_key(node):
        source = _input(node)
        if source is not None:
            layer = traced.get_submodule(node.target)
            if type(layer) is nn.Linear:
                return source, layer.in_features, layer.weight.dtype, layer.bias is None
        return None

    # Only consecutive projections can be moved together without crossing a mutation.
    for key, group in groupby(list(graph.nodes), projection_key):
        nodes = list(group)
        if key is None or len(nodes) < 2:
            continue
        layers = [traced.get_submodule(node.target) for node in nodes]
        packed = insert(_Projections(layers), nodes[0], (_input(nodes[0]),))
        changes.append(dict(pattern="parallel_linear", modules=[n.target for n in nodes]))
        for index, node in enumerate(nodes):
            with graph.inserting_before(node):
                result = graph.call_function(getitem, (packed, index))
            node.replace_all_uses_with(result)
            graph.erase_node(node)
    if not changes:
        raise SessionError("No supported fusion pattern found")
    graph.lint()
    traced.recompile()
    return traced, changes
