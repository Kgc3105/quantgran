"""CPU scalar codebooks, extreme-weight diagnostics and fixed-grid interventions."""

import math
import random

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .errors import InvalidInputError


def _histogram(weight):
    if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
        raise InvalidInputError("Expected a nonempty floating-point matrix")
    x = weight.detach().cpu()
    x = (x.float() if x.dtype == torch.bfloat16 else x).numpy().reshape(-1)
    if not np.isfinite(x).all():
        raise InvalidInputError("Nonfinite weight")
    values, counts = np.unique(x, return_counts=True)
    if len(values) > 65536:
        raise InvalidInputError("Exact codebooks support at most 65,536 distinct values per matrix")
    return values.astype(np.float64), counts


def _optimal(x, counts, k):
    """Optimal contiguous partition of sorted weighted points by squared error.

    For each number of centers, the best last cut is monotone in the endpoint.
    Evaluate all middle endpoints at the same recursion depth together.
    """
    n = len(x)
    if n <= k:
        return x.copy(), 0.0
    moments = np.vstack((counts, counts * x, counts * x * x))
    prefix = np.pad(moments.cumsum(axis=1), ((0, 0), (1, 0)))
    prev = np.full(n + 1, np.inf)
    prev[0] = 0
    cuts = np.zeros((k, n + 1), dtype=np.int64)
    for j in range(k):
        curr = np.full_like(prev, np.inf)
        lo, hi = np.array([j + 1]), np.array([n])
        first, last = np.array([j]), np.array([n - 1])
        while len(lo):
            mid = (lo + hi) // 2
            sizes = np.minimum(last, mid - 1) - first + 1
            starts = sizes.cumsum() - sizes
            left = np.repeat(first - starts, sizes) + np.arange(sizes.sum())
            mass, total, sq = prefix[:, np.repeat(mid, sizes)] - prefix[:, left]
            scores = prev[left] + np.maximum(0, sq - total * total / mass)
            best = np.minimum.reduceat(scores, starts)
            choice = np.minimum.reduceat(
                np.where(scores == np.repeat(best, sizes), left, n), starts
            )
            curr[mid], cuts[j, mid] = best, choice
            a, b = lo < mid, mid < hi
            lo, hi = np.r_[lo[a], mid[b] + 1], np.r_[mid[a] - 1, hi[b]]
            first, last = np.r_[first[a], choice[b]], np.r_[choice[a], last[b]]
        prev = curr
    centers = np.empty(k)
    end = n
    for j in reversed(range(k)):
        start = cuts[j, end]
        # Recompute the final means locally to avoid subtracting close moments.
        centers[j] = np.average(x[start:end], weights=counts[start:end])
        end = start
    ids = np.searchsorted((centers[1:] + centers[:-1]) / 2, x)
    return centers, float(np.sum(counts * (x - centers[ids]) ** 2))


def optimal_codebook(weight: torch.Tensor, levels: int = 16) -> dict[str, Any]:
    """Return unrounded scalar centers and the minimum total squared error."""
    if type(levels) is not int or not 1 <= levels <= 256:
        raise InvalidInputError("Expected 1 to 256 integer levels")
    centers, sse = _optimal(*_histogram(weight), levels)
    return dict(levels=centers.tolist(), sse=sse)


def inspect_codebook(weight: torch.Tensor) -> dict[str, Any]:
    """Test the bulk/spike criterion and measure an optimized 16-level grid."""
    x, counts = _histogram(weight)
    # Match the first absolute maximum in row-major order when signs tie.
    sign = 1 if x[-1] >= -x[0] else -1
    if x[-1] == -x[0] and x[-1] > 0:
        flat = weight.detach().reshape(-1)
        sign = 1 if flat[flat.abs().argmax()].item() > 0 else -1
    if sign < 0:
        x, counts = -x[::-1], counts[::-1]
    peak = float(x[-1])
    centers, sse = _optimal(x, counts, 16)
    energy = float(np.sum(counts * x ** 2))
    split = int(np.searchsorted(x, peak / 2))
    nb = int(counts[:split].sum())
    result = dict(levels=(centers if sign > 0 else -centers[::-1]).tolist(),
                  relative_mse=sse / energy if energy else 0.0,
                  peak_retained=float(centers[-1] / peak) if peak else None,
                  extreme_count=int(counts[split:].sum()) if peak else 0,
                  reaches_extremes=bool(centers[-1] >= peak / 2) if peak else None,
                  spiky=False, predicted_reach=None, gain=None, cost=None,
                  reason="no separate bulk")
    if not nb or not peak:
        return result
    bulk, mass = x[:split], counts[:split]
    order = np.argsort(abs(bulk))
    median = abs(bulk[order[np.searchsorted(mass[order].cumsum(), (nb + 1) // 2)]])
    if median == 0:
        return dict(result, reason="zero bulk median")
    if peak < 2 * math.sqrt(2 * math.log(max(nb, 2))) * median / 0.6745:
        return dict(result, reason="below spike threshold")
    result["spiky"] = True
    full, d16 = _optimal(bulk, mass, 16)
    if abs(full[-1]) >= peak / 2:
        return dict(result, reason="bulk overlaps extremes")
    _, d15 = _optimal(bulk, mass, 15)
    extremes, freq = x[split:], counts[split:]
    mean = np.average(extremes, weights=freq)
    gain = float(np.sum(freq * ((extremes - full[-1]) ** 2 - (extremes - mean) ** 2)))
    cost = max(0.0, d15 - d16)
    return dict(result, gain=gain, cost=cost, predicted_reach=gain > cost, reason=None)


def exception_count(size, ppm):
    """Integer ceiling of the per-matrix parts-per-million budget."""
    if type(ppm) is not int or not 0 <= ppm <= 1_000_000:
        raise InvalidInputError("ppm must be an integer from 0 to 1,000,000")
    return (size * ppm + 999_999) // 1_000_000


@torch.no_grad()
def simulate_codebook(weight: torch.Tensor, levels: Sequence[float] | torch.Tensor, *,
                      ppm: int = 0, random_seed: int | None = None) -> torch.Tensor:
    """Hold centers fixed. Restore largest magnitudes or a matched random set."""
    if weight.ndim != 2 or not weight.is_floating_point() or not weight.numel():
        raise InvalidInputError("Expected a nonempty floating-point matrix")
    x = weight.float().reshape(-1)
    c = torch.as_tensor(levels, device=x.device, dtype=torch.float32)
    if (c.ndim != 1 or not 1 <= c.numel() <= 256 or not torch.isfinite(c).all()
            or (c[1:] < c[:-1]).any() or not torch.isfinite(x).all()):
        raise InvalidInputError("Expected finite weights and 1 to 256 sorted finite centers")
    n = exception_count(x.numel(), ppm)
    y = c[torch.bucketize(x, (c[:-1] + c[1:]) / 2)]
    if n:
        if random_seed is None:
            mag = x.abs()
            threshold = torch.topk(mag, n).values[-1]
            above = torch.where(mag > threshold)[0]
            tied = torch.where(mag == threshold)[0][:n - above.numel()]
            ids = torch.cat([above, tied])
        else:
            ids = random.Random(random_seed).sample(range(x.numel()), n)
        y[ids] = x[ids]
    return y.reshape_as(weight)


def summarize_codebooks(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    fits = [row["codebook"] for row in rows]
    eligible = [fit for fit in fits if fit["predicted_reach"] is not None]
    n = sum(row["weights"] for row in rows)
    # Dense 4-bit array, 16 FP16 centers, 32-bit count per matrix.
    # Each sparse override carries its own 32-bit index and 16-bit value.
    storage = {}
    for ppm in (0, 10, 100):
        kept = sum(exception_count(row["weights"], ppm) for row in rows)
        bits = 4 * n + (256 + (32 if ppm else 0)) * len(rows) + kept * 48
        storage[str(ppm)] = dict(exceptions=kept, bpw=bits / n)
    return dict(eligible=len(eligible),
                agreements=sum(f["predicted_reach"] == f["reaches_extremes"] for f in eligible),
                missed_extremes=sum(not f["reaches_extremes"] for f in eligible),
                storage=storage)
