"""Full-model cached decode measurements for QuantGran packed MoE decoders."""
from dataclasses import asdict
import math
from statistics import median
import time
from collections.abc import Iterable
from typing import Any

import torch

from ._moe import MOE_TEXT
from .evaluation import _scores
from .moe_cuda import moe_decode
from .throughput import _positive, measure_throughput


def _trace(model, tokens, steps):
    # The prefill itself never exercises the single-token grouped path.
    prompt = tokens[:, :-steps-1]
    cache = model(input_ids=prompt, use_cache=True, logits_to_keep=1).past_key_values
    logits = []
    for token in tokens[:, -steps-1:-1].split(1, dim=1):
        if cache is None:
            raise ValueError("Expected a KV cache for every teacher-forced step")
        out = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logits.append(out.logits[0, -1].detach().to("cpu", copy=True))
    return torch.stack(logits)


def _trial(model, ids, steps, repeats, reference=None):
    prompt = ids[:, :-steps-1]
    if ids.is_cuda:
        torch.cuda.synchronize(ids.device)
        torch.cuda.reset_peak_memory_stats(ids.device)
    metrics = measure_throughput(model, prompt, steps=steps, repeats=repeats)
    if ids.is_cuda:
        metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(ids.device)
        metrics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(ids.device)
    logits = _trace(model, ids, steps)
    targets = ids[0, -steps:].cpu()
    scores = _scores(logits, targets, reference)
    quality = dict(positions=steps, correct=scores["correct"], accuracy=scores["correct"] / steps,
                   mean_nll=scores["nll_sum"] / steps)
    if reference is not None:
        quality["kl_from_packed_eager"] = scores["kl_sum"] / steps
        quality["top1_agreement"] = (logits.argmax(-1) == reference.argmax(-1)).sum().item() / steps
    metrics["teacher_forced"] = quality
    return metrics, logits


@torch.inference_mode()
def benchmark_moe(model: torch.nn.Module, samples: Iterable[torch.Tensor], *, steps: int = 16,
                  repeats: int = 3, grouped: bool = True) -> dict[str, Any]:
    """Compare packed eager and grouped execution on the same idle eval model.

    Each unpadded long tensor of shape [1, prompt length + steps + 1] supplies
    a prompt of at least two tokens, then held-out continuation tokens.
    Greedy timing and teacher-forced quality use separate fresh caches.
    Pass grouped=False for an eager-only baseline, including on CPU.
    CUDA peak memory counters on the model device are reset before timing.
    """
    _positive(steps, repeats)
    if (model.training or not getattr(model, "_quantgran_mixed", False)
            or model.config.model_type not in MOE_TEXT or type(grouped) is not bool):
        raise ValueError("Expected a packed MoE decoder in eval mode and a boolean grouped option")
    device = model.get_input_embeddings().weight.device
    inputs = []
    for ids in samples:
        if (not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.size(0) != 1
                or ids.dtype != torch.long or ids.size(1) < steps + 3
                or ids.size(1) - 1 > model.config.max_position_embeddings
                or (ids < 0).any() or (ids >= model.config.vocab_size).any()):
            raise ValueError("Expected unpadded [1, prompt + steps + 1] long token IDs within context and vocabulary")
        inputs.append(ids.to(device))
    if not inputs:
        raise ValueError("Provide at least one prompt and continuation")
    if grouped and device.type != "cuda":
        raise ValueError("Grouped decode requires CUDA. Set grouped=False for an eager baseline.")
    return _benchmark(model, inputs, device, steps, repeats, grouped)


def _benchmark(model, inputs, device, steps, repeats, grouped):
    result = dict(model_type=model.config.model_type, device=str(device), steps=steps,
                  repeats=repeats, rows=[])
    references = []
    for ids in inputs:
        metrics, logits = _trial(model, ids, steps, repeats)
        references.append(logits)
        result["rows"].append(dict(prompt_tokens=metrics["prompt_tokens"], eager=metrics))
    if not grouped:
        return result

    start = time.perf_counter()
    with moe_decode(model) as stats:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result["setup_seconds"] = time.perf_counter() - start
        for ids, ref, row in zip(inputs, references, result["rows"]):
            before = stats.grouped_calls, stats.fallback_calls
            metrics, _ = _trial(model, ids, steps, repeats, ref)
            # One warmup, measured repeats and a teacher-forced quality pass.
            expected = (repeats + 2) * stats.layers
            if (stats.layers <= 0 or stats.grouped_calls - before[0] != expected * steps
                    or stats.fallback_calls - before[1] != expected):
                raise RuntimeError("Unexpected grouped decode or prefill fallback count")
            row["grouped"] = metrics
        result["dispatch"] = asdict(stats)
    # Bracket the candidate with the same baseline to expose drift and
    # confirm the original expert forwards work again after context exit.
    for ids, ref, row in zip(inputs, references, result["rows"]):
        after, _ = _trial(model, ids, steps, repeats, ref)
        row["eager_after"] = after
        baseline = median(row["eager"]["raw_decode_tokens_s"] + after["raw_decode_tokens_s"])
        if not math.isfinite(baseline) or baseline <= 0:
            raise RuntimeError("Invalid decode timing")
        row["decode_speedup"] = row["grouped"]["decode_tokens_s"] / baseline
    return result
