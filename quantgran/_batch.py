"""Greedy packed-model inference with one KV cache per bounded batch."""
from collections.abc import Sequence
from typing import Any

import torch

from .errors import InvalidInputError


def _limits(value: int | Sequence[int] | None, count: int, maximum: int) -> list[int]:
    if value is None:
        return [maximum] * count
    if isinstance(value, int):
        value = [value] * count
    if (not isinstance(value, Sequence) or len(value) != count
            or any(type(n) is not int or not 1 <= n <= maximum for n in value)):
        raise InvalidInputError(f"Use a new_tokens limit from 1 to {maximum} for each prompt")
    return list(value)


def _stop_ids(value: int | Sequence[int] | None, vocab: int) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        value = [value]
    if (not isinstance(value, Sequence) or not value
            or any(type(i) is not int or not 0 <= i < vocab for i in value)):
        raise InvalidInputError("Supply one or more valid EOS token IDs")
    return list(value)


@torch.no_grad()
def _decode(model: Any, prompts: list[torch.Tensor], limits: list[int],
            stop_ids: list[int]) -> list[torch.Tensor]:
    """Left pad for prefill. Logical positions exclude padding on every step."""
    width = max(p.size(1) for p in prompts)
    steps = max(limits)
    batch = len(prompts)
    ids = prompts[0].new_zeros((batch, width))
    mask = ids.new_zeros((batch, width + steps - 1))
    for i, p in enumerate(prompts):
        start = width - p.size(1)
        ids[i, start:] = p[0]
        mask[i, start:width] = 1
    if ((ids < 0) | (ids >= model.config.vocab_size)).any():
        raise InvalidInputError("Token ID outside the model vocabulary")
    positions = (mask[:, :width].cumsum(1) - 1).clamp_min_(0)
    lengths = ids.new_tensor(limits)
    stops = ids.new_tensor(stop_ids)
    output = ids.new_empty((batch, steps))
    cache = None
    for i in range(steps):
        result = model(input_ids=ids, attention_mask=mask[:, :width+i], position_ids=positions,
                       use_cache=True, past_key_values=cache, logits_to_keep=1)
        cache = result.past_key_values
        if cache is None and i + 1 < steps:
            raise InvalidInputError("Batch generation requires a working KV cache")
        token = result.logits[:, -1].argmax(-1)
        del result
        output[:, i] = token
        if stop_ids:
            done = (token[:, None] == stops).any(1)
            lengths.masked_fill_(done & (lengths > i+1), i+1)
            if (lengths <= i+1).all():
                break
        if i + 1 < steps:
            # Keep cache rows aligned while longer sequences finish.
            active = lengths > i+1
            mask[:, width+i] = active
            ids = torch.where(active, token, 0)[:, None]
            positions = positions[:, -1:] + active[:, None]
    return [output[i:i+1, :n].clone() for i, n in enumerate(lengths.tolist())]
