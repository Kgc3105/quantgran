"""Calibration and one-matrix interventions for eager PyTorch causal LMs."""

from collections.abc import Iterable, Mapping

import torch
from torch.func import functional_call

from .types import SensitivityRow
from .errors import InvalidInputError


def _inputs(model, samples, names):
    if any(module.training for module in model.modules()):
        raise InvalidInputError("Call model.eval() before calibration")
    if not samples or not names:
        raise InvalidInputError("Expected samples and at least one parameter")
    for tokens in samples:
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.shape[0] != 1 or tokens.shape[1] < 2:
            raise InvalidInputError("Supply unpadded token tensors of shape [1, length >= 2]")
    params = dict(model.named_parameters())
    if len(names) != len(set(names)):
        raise InvalidInputError("Duplicate parameter names")
    if any(n not in params or params[n].ndim != 2 or not params[n].is_floating_point()
           for n in names):
        raise InvalidInputError("Expected named floating-point weight matrices")
    return {n: params[n].detach() for n in names}


def _logp(model, tokens, replacements):
    kwargs = dict(input_ids=tokens[:, :-1], use_cache=False)
    out = functional_call(model, replacements, (), kwargs)
    return out.logits[0].float().log_softmax(-1)


@torch.enable_grad()
def empirical_fisher(model: torch.nn.Module, samples: Iterable[torch.Tensor],
                     names: Iterable[str]) -> dict[str, torch.Tensor]:
    """Diagonal mean square score for the final observed token of each sequence.

    Use independent examples. Each unpadded [1, T] tensor contributes one gradient.
    Memory grows with selected weights. Pass small groups for larger models.
    """
    samples, names = list(samples), list(names)
    weights = _inputs(model, samples, names)
    targets = {n: x.requires_grad_(True) for n, x in weights.items()}
    fisher = {n: torch.zeros_like(x, dtype=torch.float32) for n, x in weights.items()}
    for tokens in samples:
        log_prob = _logp(model, tokens, targets)[-1, tokens[0, -1]]
        grads = torch.autograd.grad(log_prob, tuple(targets.values()))
        for n, grad in zip(names, grads):
            fisher[n].add_(grad.float().square())
    return {n: v.div_(len(samples)) for n, v in fisher.items()}


@torch.no_grad()
def layer_sensitivity(model: torch.nn.Module, samples: Iterable[torch.Tensor],
                      candidates: Mapping[str, Mapping[str, torch.Tensor]], *,
                      fisher: Mapping[str, torch.Tensor] | None = None) -> list[SensitivityRow]:
    """Measure forward KL after replacing one matrix at a time.

    candidates maps parameter names to {trial name: replacement tensor}.
    Weights, training configuration and accumulated gradients remain unchanged.
    """
    samples = list(samples)
    weights = _inputs(model, samples, list(candidates))
    reference = [_logp(model, t, {}) for t in samples]
    positions = sum(len(p) for p in reference)
    rows: list[SensitivityRow] = []
    for name, trials in candidates.items():
        base = weights[name]
        if not trials:
            raise InvalidInputError(f"No candidates for {name}")
        if fisher is not None:
            if name not in fisher or fisher[name].shape != base.shape:
                raise InvalidInputError(f"Missing or mismatched Fisher diagonal for {name}")
            f = fisher[name].to(device=base.device, dtype=torch.float32)
            if not torch.isfinite(f).all() or (f < 0).any():
                raise InvalidInputError(f"Invalid Fisher diagonal for {name}")
        for trial, value in trials.items():
            value = value.to(base)
            if value.shape != base.shape or not torch.isfinite(value).all():
                raise InvalidInputError(f"Invalid replacement for {name}")
            total = 0.0
            for t, p in zip(samples, reference):
                q = _logp(model, t, {name: value})
                total += (p.exp() * (p - q)).sum(dtype=torch.float64).item()
            delta2 = (base.float() - value.float()).square()
            row: SensitivityRow = dict(name=name, trial=trial, kl=total / positions,
                                       mse=delta2.mean().item(), positions=positions)
            if fisher is not None:
                row["fisher_score"] = 0.5 * (f * delta2).sum(dtype=torch.float64).item()
            rows.append(row)
    return rows
