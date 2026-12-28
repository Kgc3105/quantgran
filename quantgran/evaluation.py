"""Compare loaded causal LMs without importing their quantization backends."""

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from .errors import InvalidInputError


def _forward(model, ids, name):
    if isinstance(model, torch.nn.Module):
        if model.training:
            raise InvalidInputError(f"Call eval() on {name} before comparison")
        embeddings = getattr(model, "get_input_embeddings", None)
        param = embeddings().weight if callable(embeddings) else next(model.parameters(), None)
        if param is not None and param.device.type != "meta":
            ids = ids.to(param.device)
    output = model(input_ids=ids, use_cache=False)
    logits = getattr(output, "logits", output)
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 3
            or logits.shape[:2] != ids.shape or not logits.is_floating_point()
            or logits.shape[-1] < 2):
        raise InvalidInputError(f"{name} must return floating logits shaped [1, positions, vocabulary]")
    return logits[0]


def _scores(logits, targets, reference=None):
    # Bound the extra memory for float64 normalization and KL on large vocabularies.
    nll, kl, hits = 0.0, 0.0, 0
    for start in range(0, len(targets), 32):
        chunk = slice(start, start + 32)
        q = logits[chunk].to(device="cpu", dtype=torch.float64).log_softmax(-1)
        if not torch.isfinite(q).all():
            raise InvalidInputError("Nonfinite log probabilities")
        labels = targets[chunk]
        nll -= q.gather(1, labels[:, None]).sum().item()
        hits += int((q.argmax(-1) == labels).sum())
        if reference is not None:
            p = reference[chunk].double().log_softmax(-1)
            kl += (p.exp() * (p - q)).sum().item()
    return dict(positions=len(targets), nll_sum=nll, kl_sum=max(0., kl), correct=hits)


@torch.inference_mode()
def compare_models(reference: Callable[..., Any], candidates: Mapping[str, Callable[..., Any]],
                   samples: Iterable[torch.Tensor], *,
                   bits_per_weight: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Measure forward KL, perplexity and next-token accuracy on identical inputs.

    Pass evaluation-mode causal LMs or callables accepting input_ids and use_cache.
    Candidates are a mapping of labels to models. Samples are unpadded [1, T]
    integer tensors with identical token meanings across the models. Optional
    bits_per_weight must cover all candidate labels using the same cost basis.
    """
    if (not isinstance(candidates, Mapping) or not candidates
            or any(not isinstance(k, str) or not k.strip() for k in candidates)):
        raise InvalidInputError("Supply at least one named candidate")
    if bits_per_weight is not None:
        if set(bits_per_weight) != set(candidates) or any(
            not math.isfinite(v) or v <= 0 for v in bits_per_weight.values()
        ):
            raise InvalidInputError("Provide positive finite bits per weight for every candidate")
    rows = {name: [] for name in candidates}
    baseline = []
    for tokens in samples:
        if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.shape[0] != 1
                or tokens.shape[1] < 2 or tokens.dtype not in (torch.int32, torch.int64)
                or (tokens < 0).any()):
            raise InvalidInputError("Use unpadded nonnegative integer token IDs shaped [1, T >= 2]")
        ids = tokens[:, :-1].long()
        labels = tokens[0, 1:].cpu().long()
        ref = _forward(reference, ids, "reference").cpu()
        if labels.max() >= ref.shape[1]:
            raise InvalidInputError("Target outside the reference vocabulary")
        baseline.append(_scores(ref, labels))
        for name, model in candidates.items():
            logits = _forward(model, ids, name)
            if logits.shape != ref.shape:
                raise InvalidInputError(f"Vocabulary mismatch for {name}")
            rows[name].append(_scores(logits, labels, ref))
            del logits
        del ref
    if not baseline:
        raise InvalidInputError("Supply at least one sample")

    def pool(records):
        n = sum(r["positions"] for r in records)
        return dict(positions=n, kl=sum(r["kl_sum"] for r in records) / n,
                    perplexity=math.exp(sum(r["nll_sum"] for r in records) / n),
                    next_token_accuracy=sum(r["correct"] for r in records) / n,
                    samples=records)

    results = {name: pool(records) for name, records in rows.items()}
    if bits_per_weight is not None:
        for name in results:
            results[name]["bpw"] = float(bits_per_weight[name])
    return dict(baseline=pool(baseline), results=results)
