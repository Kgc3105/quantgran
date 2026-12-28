"""Measure expert use and routing agreement on unpadded text samples."""
from contextlib import ExitStack
from collections.abc import Iterable
from typing import Any

import torch

from .errors import InvalidInputError
from ._moe import MOE_TEXT, expert_id


def _routers(model):
    if model.training or model.config.model_type not in MOE_TEXT:
        raise InvalidInputError("Use a supported MoE text decoder in eval mode")
    routers = {i: block.mlp.gate for i, block in enumerate(model.model.layers)
               if hasattr(block.mlp, "experts")}
    if not routers:
        raise InvalidInputError("No routed layers found")
    return routers


def _routes(model, routers, ids):
    seen = {}

    def capture(layer):
        def hook(module, inputs, output):
            if not isinstance(output, tuple) or len(output) != 3 or layer in seen:
                raise InvalidInputError("Expected one top-k router output per layer")
            chosen = output[2]
            if (chosen.shape != (ids.numel(), module.top_k)
                    or chosen.dtype not in (torch.int32, torch.int64)):
                raise InvalidInputError("Unexpected router output shape or dtype")
            seen[layer] = chosen.detach().to(device="cpu", dtype=torch.long).clone()
        return hook

    with ExitStack() as stack:
        for layer, router in routers.items():
            stack.callback(router.register_forward_hook(capture(layer)).remove)
        model(input_ids=ids.to(model.get_input_embeddings().weight.device), use_cache=False, logits_to_keep=1)
    if seen.keys() != routers.keys():
        raise InvalidInputError("Some routed layers were skipped")
    for layer, picks in seen.items():
        ordered = picks.sort(dim=-1).values
        if ((picks < 0).any() or (picks >= routers[layer].num_experts).any()
                or (ordered[:, :-1] == ordered[:, 1:]).any()):
            raise InvalidInputError("Invalid or repeated expert ID")
    return seen


@torch.inference_mode()
def profile_routing(model: torch.nn.Module, samples: Iterable[torch.Tensor], *,
                    reference: torch.nn.Module | None = None) -> dict[str, Any]:
    """Count top-k assignments by layer and optionally compare expert sets on identical tokens.

    Pass eval-mode text decoders with matching expert order and tokenizer. Samples are
    individual unpadded [1, length] integer tensors. No token IDs are stored in the report.
    """
    routers = _routers(model)
    baseline = None if reference is None else _routers(reference)
    if baseline is not None:
        def layout(items):
            return {i: (r.num_experts, r.top_k) for i, r in items.items()}
        if layout(routers) != layout(baseline):
            raise InvalidInputError("Reference must have the same routed layers, expert counts and top-k")
    counts = {i: torch.zeros(r.num_experts, dtype=torch.long) for i, r in routers.items()}
    matches = {i: 0 for i in routers}
    tokens = 0
    for ids in samples:
        if (not isinstance(ids, torch.Tensor) or ids.dtype not in (torch.int32, torch.int64)
                or ids.ndim != 2 or ids.size(0) != 1 or not ids.numel() or (ids < 0).any()):
            raise InvalidInputError("Provide unpadded [1, length] nonnegative token IDs")
        tokens += ids.numel()
        actual = _routes(model, routers, ids)
        if baseline is not None:
            expected = _routes(reference, baseline, ids)
        for layer, chosen in actual.items():
            counts[layer] += torch.bincount(chosen.flatten(), minlength=len(counts[layer]))
            if baseline is not None:
                common = (chosen.unsqueeze(-1) == expected[layer].unsqueeze(-2)).any(dim=-1)
                matches[layer] += int(common.sum())
    if not tokens:
        raise InvalidInputError("Supply at least one sample")
    rows = []
    for layer, hist in counts.items():
        row = dict(layer=layer, top_k=routers[layer].top_k, counts=hist.tolist(),
                   experts_used=int(hist.count_nonzero()))
        if baseline is not None:
            row["top_k_overlap"] = matches[layer] / (tokens * routers[layer].top_k)
        rows.append(row)
    return dict(model_type=model.config.model_type, tokens=tokens, layers=rows)


def _routing_weights(profile, report, projections):
    """Validate an observed route histogram and estimate each projection's use per token."""
    if "moe" not in report or not isinstance(profile, dict):
        raise InvalidInputError("Routing-aware allocation requires an MoE checkpoint and a routing profile")
    model_type = report["model_type"]
    if model_type == "qwen3_5_moe":
        model_type = "qwen3_5_moe_text"
    if profile.get("model_type", model_type) != model_type:
        raise InvalidInputError("Routing profile model type differs from checkpoint")
    tokens, rows = profile.get("tokens"), profile.get("layers")
    if type(tokens) is not int or not 0 < tokens <= 2**63 - 1 or not isinstance(rows, list):
        raise InvalidInputError("Invalid routing profile tokens or layers")
    experts = report["moe"]["experts_per_layer"]
    k = report["moe"]["experts_per_token"]
    layers = {layer for _, layer, component in projections if component == "experts"}
    rates = {}
    for row in rows:
        if not isinstance(row, dict):
            raise InvalidInputError("Expected a routing histogram per layer")
        layer, counts = row.get("layer"), row.get("counts")
        if (type(layer) is not int or layer not in layers or layer in rates
                or type(row.get("top_k")) is not int or row["top_k"] != k
                or not isinstance(counts, list) or len(counts) != experts
                or any(type(n) is not int or not 0 <= n <= tokens for n in counts)
                or sum(counts) != k * tokens):
            raise InvalidInputError(f"Incompatible routing histogram at layer {layer}")
        # One synthetic token distributed evenly keeps unseen experts eligible.
        rates[layer] = [(n + k / experts) / (tokens + 1) for n in counts]
    if rates.keys() != layers:
        raise InvalidInputError("Missing routed layers in routing profile")
    return {name: rates[layer][expert_id(name)] if component == "experts" else 1.
            for name, layer, component in projections}
