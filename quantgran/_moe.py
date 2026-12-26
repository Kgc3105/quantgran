"""Routed projection layouts for Transformers Qwen MoE and Mixtral checkpoints."""
from dataclasses import replace
import re

import torch


MOE_TEXT = ("qwen2_moe", "qwen3_moe", "qwen3_5_moe_text", "mixtral")
MOE_TYPES = (*MOE_TEXT, "qwen3_5_moe")
EXPERT_KEYS = ("gate_proj", "up_proj", "down_proj")
MIXTRAL_KEYS = ("w1", "w3", "w2")


def expert_id(name):
    match = re.search(r"\.experts\.(\d+)\.", name)
    return int(match[1]) if match else None


def _require(tensors, name, shape):
    if name not in tensors or tensors[name].shape != shape:
        raise ValueError(f"Expected {name} with shape {shape}")


def _expand_stack(tensors, prefix, count, hidden, mid):
    # Expose contiguous slices through the same byte-range interface as split weights.
    for suffix, keys, rows, cols in (("gate_up_proj", EXPERT_KEYS[:2], mid, hidden),
                                     ("down_proj", EXPERT_KEYS[2:], hidden, mid)):
        original = prefix + "." + suffix
        _require(tensors, original, (count, len(keys) * rows, cols))
        spec = tensors.pop(original)
        size = rows * cols * spec.dtype.itemsize
        for expert in range(count):
            for part, key in enumerate(keys):
                name = f"{prefix}.{expert}.{key}.weight"
                if name in tensors:
                    raise ValueError(f"Conflicting expert layouts at {name}")
                index = expert * len(keys) + part
                tensors[name] = replace(spec, offset=spec.offset + index * size, size=size,
                                        shape=(rows, cols), stack=original, index=index)


def prepare_experts(model_type, config, tensors, prefix, layers):
    """Validate routers and routed/shared experts. Return layer-specific projection lists."""
    count = config.get("num_experts", config.get("num_local_experts"))
    top_k = config.get("num_experts_per_tok")
    hidden = config.get("hidden_size")
    mid = config.get("intermediate_size" if model_type == "mixtral" else "moe_intermediate_size")
    step = config.get("decoder_sparse_step", 1)
    dense = config.get("mlp_only_layers") or []
    if (any(type(x) is not int or x <= 0 for x in (count, top_k, hidden, mid, step))
            or top_k > count or count > 4096 or not isinstance(dense, list)
            or any(type(n) is not int or not 0 <= n < layers for n in dense)):
        raise ValueError("Invalid MoE dimensions or top-k routing configuration")
    shared = model_type in ("qwen2_moe", "qwen3_5_moe", "qwen3_5_moe_text")
    shared_mid = config.get("shared_expert_intermediate_size")
    if shared and (type(shared_mid) is not int or shared_mid <= 0):
        raise ValueError("Invalid shared expert width")
    result = {}
    router_weights = 0
    stacks = 0
    for layer in range(layers):
        root = f"{prefix}.layers.{layer}"
        base = root + ".mlp"
        if model_type == "mixtral" and root + ".block_sparse_moe.gate.weight" in tensors:
            base = root + ".block_sparse_moe"
        router = base + ".gate.weight"
        if layer in dense or (layer + 1) % step:
            if router in tensors:
                raise ValueError(f"Unexpected router on dense layer {layer}")
            continue
        _require(tensors, router, (count, hidden))
        router_weights += count * hidden
        routed = base + ".experts"
        if routed + ".gate_up_proj" in tensors or routed + ".down_proj" in tensors:
            _expand_stack(tensors, routed, count, hidden, mid)
            stacks += 1
        keys = MIXTRAL_KEYS if model_type == "mixtral" and routed + ".0.w1.weight" in tensors else EXPERT_KEYS
        matrices = result[layer] = []
        for i in range(count):
            for key in keys:
                name = f"{routed}.{i}.{key}.weight"
                _require(tensors, name, (hidden, mid) if key == keys[-1] else (mid, hidden))
                matrices.append((name, "experts"))
        if shared:
            _require(tensors, base + ".shared_expert_gate.weight", (1, hidden))
            router_weights += hidden
            for key in EXPERT_KEYS:
                name = f"{base}.shared_expert.{key}.weight"
                _require(tensors, name, (hidden, shared_mid) if key == "down_proj" else (shared_mid, hidden))
                matrices.append((name, "shared_expert"))
    if not result:
        raise ValueError("MoE configuration has no routed layers")
    expected = {name for rows in result.values() for name, _ in rows}
    for name in tensors:
        if name.startswith(prefix + ".layers.") and ".experts." in name and name not in expected:
            raise ValueError(f"Unexpected expert tensor {name}")
    routed_weights = len(result) * count * 3 * hidden * mid
    summary = dict(routed_layers=len(result), stacked_layers=stacks, experts_per_layer=count,
                   experts_per_token=top_k, router_weights=router_weights,
                   routed_expert_weights=routed_weights,
                   active_routed_weights_per_token=routed_weights // count * top_k,
                   shared_expert_weights=3 * len(result) * hidden * shared_mid if shared else 0)
    return result, summary


class RoutedExperts(torch.nn.Module):
    """Eager reference backend. Expand only projections of experts selected by the original router."""

    def __init__(self, module):
        count, twice_mid, hidden = module.gate_up_proj.shape
        mid = twice_mid // 2
        if twice_mid % 2 or tuple(module.down_proj.shape) != (count, hidden, mid):
            raise ValueError("Unexpected Transformers expert layout")
        super().__init__()
        self.num_experts = count
        for i in range(count):
            expert = torch.nn.Module()
            expert.gate_proj = torch.nn.Linear(hidden, mid, bias=False, device="meta")
            expert.up_proj = torch.nn.Linear(hidden, mid, bias=False, device="meta")
            expert.down_proj = torch.nn.Linear(mid, hidden, bias=False, device="meta")
            self.add_module(str(i), expert)
        self.act_fn = module.act_fn

    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states)
        for idx in top_k_index.unique().tolist():
            if not 0 <= idx < self.num_experts:
                raise ValueError("Router returned an invalid expert index")
            token, slot = torch.where(top_k_index == idx)
            expert = getattr(self, str(idx))
            x = hidden_states[token]
            y = expert.down_proj(self.act_fn(expert.gate_proj(x)) * expert.up_proj(x))
            output.index_add_(0, token, (y * top_k_weights[token, slot, None]).to(output.dtype))
        return output


def install_experts(model):
    for block in model.model.layers:
        mlp = block.mlp
        if hasattr(mlp, "experts"):
            mlp.experts = RoutedExperts(mlp.experts)


def mixtral_name(name):
    name = name.replace(".block_sparse_moe.", ".mlp.")
    for old, new in zip(MIXTRAL_KEYS, EXPERT_KEYS):
        if name.endswith(f".{old}.weight") and ".experts." in name:
            return name.removesuffix(old + ".weight") + new + ".weight"
    return name
