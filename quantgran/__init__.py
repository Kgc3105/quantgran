"""Diagnostics and mixed-precision export for dense and routed transformer projections."""

from collections.abc import Iterable, Iterator
from typing import Any
import math
from pathlib import Path
import re

import torch
from safetensors import safe_open

from ._version import __version__
from .diagnosis import Diagnosis, diagnose
from .enhance import EnhancedModel, enhance
from .planner import InferencePlan, plan
from .types import Checkpoint
from .errors import (QuantGranError, InvalidInputError, BudgetError, CheckpointError,
                     QualityError, SessionError, DeviceMemoryError)
from . import experimental as experimental
from .codebook import inspect_codebook, optimal_codebook, simulate_codebook, summarize_codebooks
from .sensitivity import empirical_fisher, layer_sensitivity
from .selection import recommend
from .hardware import load_benchmark, recommend_hardware
from .throughput import measure_throughput, window_perplexity
from .experimental import qwen_nf4_decode, qwen_decode_graph, moe_decode, benchmark_moe
from .inference import inference_options, inference_session, qwen_inference
from .kv import KVConfig, KVPlan, kv_session, plan_kv_cache
from .fast_kv import fast_kv_session
from .int4_model import pack_int4_model
from .evaluation import compare_models
from .packing import PackedWeight, pack_weight
from .mixed import export_mixed, load_mixed, plan_mixed, restore_mixed
from .routing import profile_routing
from .runtime import plan_runtime
from .unified import InferenceEngine, detect_hardware
from .serving import TextModel, load
from .optimizer import optimize, OptimizedModel
from .projections import compare_projections
from .checkpoints import read_packed_linear
from .qwen35 import analyze_model, plan_model, ModelReport

__all__ = [
    "load", "TextModel",
    "fast_kv_session",
    "pack_int4_model",
    "KVConfig", "KVPlan", "kv_session", "plan_kv_cache",
    "InferencePlan", "plan",
    "enhance", "EnhancedModel", "diagnose", "Diagnosis",
    "QuantGranError", "InvalidInputError", "BudgetError", "CheckpointError",
    "QualityError", "SessionError", "DeviceMemoryError",
    "__version__", "DEFAULT_PATTERN", "matrices", "analyze", "inspect_matrix", "simulate",
    "minimum_bits", "inspect_codebook", "optimal_codebook", "simulate_codebook",
    "summarize_codebooks", "empirical_fisher", "layer_sensitivity", "recommend",
    "load_benchmark", "recommend_hardware", "measure_throughput", "window_perplexity",
    "qwen_nf4_decode", "qwen_decode_graph", "qwen_inference", "compare_models", "PackedWeight", "pack_weight",
    "compare_projections", "read_packed_linear",
    "analyze_model", "plan_model", "ModelReport",
    "inference_options", "inference_session",
    "InferenceEngine", "detect_hardware", "plan_runtime", "optimize", "OptimizedModel",
    "export_mixed", "load_mixed", "plan_mixed", "restore_mixed",
    "profile_routing", "moe_decode", "benchmark_moe",
]


DEFAULT_PATTERN = r"(?:^|\.)(?:layers|h|blocks)\.\d+\..*\.weight$"


def matrices(path: Checkpoint, pattern: str = DEFAULT_PATTERN) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream selected 2-D weights. Do not execute checkpoint code."""
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    try:
        match = re.compile(pattern).search
    except re.error as exc:
        raise InvalidInputError(f"Invalid weight name pattern ({exc})") from exc
    if not files:
        raise InvalidInputError(f"No safetensors files in {path}")
    seen = set()
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            for name in sorted(f.keys()):
                if match(name) and len(f.get_slice(name).get_shape()) == 2:
                    if name in seen:
                        raise InvalidInputError(f"Duplicate weight {name}. Select only one checkpoint.")
                    seen.add(name)
                    yield name, f.get_tensor(name)


@torch.no_grad()
def simulate(weight: torch.Tensor, bits: int = 4, group: int | None = None) -> torch.Tensor:
    """Symmetric round-to-nearest with one FP32 scale per tensor or input group."""
    if type(bits) is not int or not 2 <= bits <= 16:
        raise InvalidInputError("Expected 2 to 16 integer bits")
    if weight.ndim != 2 or not weight.is_floating_point() or not weight.numel():
        raise InvalidInputError("Expected a nonempty floating-point matrix")
    if group is not None and (type(group) is not int or group < 1 or weight.shape[1] % group):
        raise InvalidInputError("Group size must divide the input width")
    x = weight.float().reshape(-1, group or weight.numel())
    limit = (1 << (bits - 1)) - 1
    scale = x.abs().amax(dim=1, keepdim=True) / limit
    scale.masked_fill_(scale == 0, 1)
    return (x / scale).round_().clamp_(-limit, limit).mul_(scale).reshape_as(weight)


@torch.no_grad()
def minimum_bits(weight: torch.Tensor, *, max_relative_mse: float,
                 candidates: Iterable[int] = range(2, 9), group: int | None = 64) -> int | None:
    """Find the lowest tested precision meeting a relative squared weight error limit.

    Measures symmetric round-to-nearest reconstruction. Returns None if no
    candidate passes. A passing bit width does not guarantee prediction quality.
    """
    if (type(max_relative_mse) not in (int, float) or not math.isfinite(max_relative_mse)
            or max_relative_mse < 0):
        raise InvalidInputError("Use a finite nonnegative relative MSE limit")
    widths = list(candidates)
    if not widths or any(type(v) is not int or not 2 <= v <= 16 for v in widths):
        raise InvalidInputError("Supply one or more integer widths from 2 to 16")
    if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
        raise InvalidInputError("Expected a nonempty floating-point matrix")
    x = weight.float()
    if not torch.isfinite(x).all():
        raise InvalidInputError("Nonfinite weight")
    energy = x.double().square_().sum().item()
    for bits in sorted(set(widths)):
        error = (x - simulate(x, bits=bits, group=group)).double().square_().sum().item()
        if error <= max_relative_mse * energy:
            return bits
    return None


def _rho(blocks):
    # Lower median, matching torch.median in the scaling experiment.
    med = blocks.median(dim=1).values
    if (med <= 0).any():
        return None
    return (blocks.amax(dim=1).double() / med).mean().item()


def _equivalent(tensor, grouped):
    if tensor is None or grouped is None:
        return None
    return 1 + math.log2(1 + 7 * tensor / grouped)


@torch.no_grad()
def inspect_matrix(weight: torch.Tensor, *, codebook: bool = False) -> dict[str, Any]:
    """Return INT4 reconstruction diagnostics. Abstain on undefined ratios."""
    if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
        raise InvalidInputError("Expected a nonempty floating-point matrix")
    if weight.shape[1] % 64:
        raise InvalidInputError("Input width must be divisible by 64")
    x = weight.float()
    a = x.abs()
    if not torch.isfinite(a).all():
        raise InvalidInputError("Nonfinite weight")
    rt = _rho(a.reshape(1, -1))
    rg = _rho(a.reshape(-1, 64))
    peak = int(a.argmax())
    row, col = divmod(peak, x.shape[1])
    result = dict(shape=list(x.shape), weights=x.numel(), peak_index=[row, col],
                  peak_value=x[row, col].item(), rho_tensor=rt, rho_g64=rg,
                  equivalent_bits=_equivalent(rt, rg))
    energy = x.square().sum(dtype=torch.float64).item()
    for key, group in (("tensor", None), ("g64", 64)):
        y = simulate(x, group=group)
        sse = (x - y).square_().sum(dtype=torch.float64).item()
        result[key] = dict(relative_mse=sse / energy if energy else 0.0,
                           zero_fraction=(y == 0).double().mean().item())
    if codebook:
        result["codebook"] = inspect_codebook(weight)
    return result


def analyze(items: Iterable[tuple[str, torch.Tensor]], *, codebook: bool = False,
            max_relative_mse: float | None = None) -> dict[str, Any]:
    """Consume a stream of (name, matrix) pairs. Aggregate by parameter count."""
    rows = []
    for name, weight in items:
        try:
            row = dict(name=name, **inspect_matrix(weight, codebook=codebook))
            if max_relative_mse is not None:
                row["minimum_bits_g64"] = minimum_bits(weight, max_relative_mse=max_relative_mse)
            rows.append(row)
        except ValueError as error:
            raise InvalidInputError(f"{name} - {error}") from error
    if not rows:
        raise InvalidInputError("No matching projection matrices. Check path and pattern.")
    n = sum(r["weights"] for r in rows)

    def mean(key):
        if any(r[key] is None for r in rows):
            return None
        return sum(r[key] * r["weights"] for r in rows) / n

    t, g = mean("rho_tensor"), mean("rho_g64")
    result = dict(matrices=len(rows), weights=n, rho_tensor=t, rho_g64=g,
                  equivalent_bits=_equivalent(t, g),
                  tensor_int4_bpw=4 + 16 * len(rows) / n, g64_int4_bpw=4.25,
                  rows=rows)
    if codebook:
        result["codebook"] = summarize_codebooks(rows)
    if max_relative_mse is not None:
        result["max_relative_mse"] = max_relative_mse
        result["no_passing_width"] = sum(r["minimum_bits_g64"] is None for r in rows)
    return result
