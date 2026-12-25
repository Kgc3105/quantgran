"""Screen measured alternatives under explicit size and quality constraints."""

import math


def recommend(results, *, max_kl, max_bpw=None, max_perplexity=None):
    """Return the smallest feasible measured candidate, or None if none passes.

    Compare only trials on the same model, examples, exclusions and tokenization.
    Break ties using forward KL, then name. No extrapolation beyond these data.
    """
    limits = {"kl": max_kl}
    if max_bpw is not None:
        limits["bpw"] = max_bpw
    if max_perplexity is not None:
        limits["perplexity"] = max_perplexity
    if any(not math.isfinite(v) or v < 0 for v in limits.values()):
        raise ValueError("Limits must be finite and nonnegative")
    eligible = []
    for name, metrics in results.items():
        for key in {"bpw", *limits}:
            if key not in metrics or not math.isfinite(metrics[key]) or metrics[key] < 0:
                raise ValueError(f"Invalid or missing {key} for {name}")
        if all(metrics[k] <= limit for k, limit in limits.items()):
            eligible.append((metrics["bpw"], metrics["kl"], name))
    return min(eligible)[2] if eligible else None
