"""Cached generation and fixed-window quality measurements on pretokenized inputs."""
from collections.abc import Callable
from typing import Any
import inspect
import math
from statistics import median
import time

import torch
import torch.nn.functional as F

from .types import ThroughputReport, PerplexityReport
from .errors import InvalidInputError


def _positive(*values):
    if any(type(v) is not int or v < 1 for v in values):
        raise InvalidInputError("Expected positive integers")


def _check_model(model, ids, ndim):
    if getattr(model, "training", False):
        raise InvalidInputError("Call eval() before measuring inference")
    if not isinstance(ids, torch.Tensor) or ids.ndim != ndim or ids.dtype != torch.long or not ids.numel():
        raise InvalidInputError(f"Expected a nonempty {ndim}-D torch.long token tensor")


@torch.inference_mode()
def measure_throughput(model: Callable[..., Any], ids: torch.Tensor, *, steps: int = 32,
                       repeats: int = 3, last_only: bool = True) -> ThroughputReport:
    """Time one equal-length batch. Decode rates count cached steps, excluding prefill.

    One untimed warmup precedes the measured trials. No EOS stopping or padding.
    Inputs and model must already reside on the same device.
    """
    _positive(steps, repeats)
    _check_model(model, ids, 2)
    batch, length = ids.shape
    opts = {}
    if last_only and "logits_to_keep" in inspect.signature(getattr(model, "forward", model)).parameters:
        opts["logits_to_keep"] = 1

    def sync():
        if ids.is_cuda:
            torch.cuda.synchronize(ids.device)

    prefill, decode = [], []
    for trial in range(repeats + 1):
        sync()
        start = time.perf_counter()
        output = model(input_ids=ids, use_cache=True, **opts)
        token = output.logits[:, -1].argmax(-1, keepdim=True)
        cache = output.past_key_values
        if cache is None:
            raise InvalidInputError("Model did not return a KV cache")
        del output
        sync()
        mid = time.perf_counter()
        for _ in range(steps):
            output = model(input_ids=token, use_cache=True, past_key_values=cache, **opts)
            token = output.logits[:, -1].argmax(-1, keepdim=True)
            cache = output.past_key_values
        sync()
        end = time.perf_counter()
        if not torch.isfinite(output.logits).all():
            raise InvalidInputError("Nonfinite generation logits")
        if trial:
            prefill.append(1000 * (mid - start))
            decode.append(batch * steps / (end - mid))
        del output, cache, token
    total = median(decode)
    return dict(batch_size=batch, prompt_tokens=length, decode_steps=steps, repeats=repeats,
                warmup_runs=1, last_logits_only=bool(opts), prefill_ms=median(prefill),
                decode_tokens_s=total, per_sequence_tokens_s=total / batch,
                ms_per_step=1000 * batch / total,
                raw_prefill_ms=prefill, raw_decode_tokens_s=decode)


@torch.inference_mode()
def window_perplexity(model: Callable[..., Any], tokens: torch.Tensor, *,
                      windows: int = 32, length: int = 512) -> PerplexityReport:
    """Score evenly spaced windows with fresh context and disjoint prediction targets.

    tokens is a flat token stream. Each window uses length + 1 tokens, with
    length scored positions. No BOS, EOS or padding is inserted.
    """
    _positive(windows, length)
    _check_model(model, tokens, 1)
    if tokens.numel() < windows * length + 1:
        raise InvalidInputError("Insufficient tokens for disjoint targets")
    last = tokens.numel() - length - 1
    starts = [i * last // max(1, windows - 1) for i in range(windows)]
    scores = []
    for start in starts:
        sample = tokens[start:start + length + 1]
        logits = model(input_ids=sample[:-1].unsqueeze(0), use_cache=False).logits
        if logits.ndim != 3 or logits.shape[:2] != (1, length):
            raise InvalidInputError("Expected one logit vector per input token")
        losses = []
        for i in range(0, length, 64):
            scores_chunk = logits[0, i:i + 64].float()
            labels = sample[i + 1:i + 1 + len(scores_chunk)]
            losses.append(F.cross_entropy(scores_chunk, labels, reduction="none"))
        loss = torch.cat(losses).double().sum().item()
        if not math.isfinite(loss):
            raise InvalidInputError("Nonfinite next-token loss")
        scores.append(loss)
        del logits, scores_chunk, losses
    nll = math.fsum(scores) / (windows * length)
    return dict(positions=windows * length, window_length=length, starts=starts,
                nll_sums=scores, mean_nll=nll, perplexity=math.exp(nll))
