"""Calibrate and compare alternative packings of selected linear projections."""

from contextlib import ExitStack
from functools import partial
from collections.abc import Iterable
from typing import Any

import torch
from torch.func import functional_call

from .errors import InvalidInputError
from .evaluation import compare_models
from .packing import METHODS, pack_weight


def _validate_samples(samples):
    tokens = list(samples)
    if not tokens or any(t.ndim != 2 or t.shape[0] != 1 or t.shape[1] < 2
                         or t.dtype not in (torch.int32, torch.int64) for t in tokens):
        raise InvalidInputError("Supply unpadded token tensors of shape [1, length >= 2]")
    return tokens


def _capture(model, modules, samples, device, max_tokens):
    captured = {name: [] for name in modules}
    remaining = dict.fromkeys(modules, max_tokens)

    def record(name, module, args):
        if remaining[name]:
            x = args[0].detach().reshape(-1, module.in_features)[:remaining[name]]
            captured[name].append(x.clone())
            remaining[name] -= len(x)

    with ExitStack() as stack:
        for name, module in modules.items():
            hook = module.register_forward_pre_hook(partial(record, name))
            stack.callback(hook.remove)
        for tokens in samples:
            model(input_ids=tokens[:, :-1].to(device), use_cache=False)
            if not any(remaining.values()):
                break
    for name, rows in captured.items():
        if not rows:
            raise InvalidInputError(f"Projection was never called during calibration: {name}")
    return {name: torch.cat(rows) for name, rows in captured.items()}


def _replace(model, replacements, *, input_ids, use_cache):
    first = next(iter(replacements.values()))
    return functional_call(model, replacements, (), dict(
        input_ids=input_ids.to(first.device), use_cache=use_cache))


@torch.no_grad()
def compare_projections(model: torch.nn.Module, names: Iterable[str], calibration: Iterable[torch.Tensor],
                        evaluation: Iterable[torch.Tensor], *, group: int = 64, max_tokens: int = 256,
                        nf4_backend: str = "torch", methods: Iterable[str] = METHODS) -> dict[str, Any]:
    """Pack selected weights independently, then evaluate them jointly for each method.

    Expects an eager, single-device model in evaluation mode. Names are complete
    parameter paths ending in .weight. Use small selections to bound RAM usage.
    """
    names, methods = list(names), list(methods)
    if any(m.training for m in model.modules()):
        raise InvalidInputError("Call model.eval() before comparison")
    if not names or len(set(names)) != len(names):
        raise InvalidInputError("Supply distinct projection weight names")
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise InvalidInputError(f"Choose distinct methods from {METHODS}")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise InvalidInputError("max_tokens must be a positive integer")
    if len({p.device for p in model.parameters()}) != 1:
        raise InvalidInputError("Use a single-device model")
    params = dict(model.named_parameters())
    modules = {}
    for name in names:
        if name not in params or not name.endswith(".weight"):
            raise InvalidInputError(f"Unknown projection weight {name}")
        module = model.get_submodule(name.removesuffix(".weight"))
        if not isinstance(module, torch.nn.Linear):
            raise InvalidInputError(f"Expected a dense nn.Linear projection for {name}")
        modules[name] = module
    evaluation = _validate_samples(evaluation)
    inputs = {}
    if {"gptq", "awq"}.intersection(methods):
        inputs = _capture(model, modules, _validate_samples(calibration), params[names[0]].device,
                          max_tokens)
    payloads, candidates, projections = {}, {}, {}
    total_weights = sum(params[name].numel() for name in names)
    for method in methods:
        replacements = {}
        payloads[method] = 0
        for name in names:
            w = params[name]
            packed = pack_weight(w, method, group=group, calibration=inputs.get(name),
                                 backend=nf4_backend if method == "nf4" else "torch")
            effective = packed.dequantize().to(w)
            replacements[name] = effective
            payloads[method] += packed.payload_bytes
            row = projections.setdefault(name, dict(shape=list(w.shape),
                                         calibration_positions=len(inputs[name]) if inputs else 0,
                                         methods={}))
            row["methods"][method] = dict(
                payload_bytes=packed.payload_bytes, bpw=packed.bpw,
                mse=(w.float() - effective.float()).square().mean().item())
        candidates[method] = partial(_replace, model, replacements)
    bpw = {k: 8 * v / total_weights for k, v in payloads.items()}
    result = compare_models(model, candidates, evaluation, bits_per_weight=bpw)
    for method, size in payloads.items():
        result["results"][method]["payload_bytes"] = size
    result.update(group=group, selected_weights=total_weights, projections=projections,
                  nf4_backend=nf4_backend if "nf4" in methods else None)
    return result
