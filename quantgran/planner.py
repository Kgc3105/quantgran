"""Select an inference pipeline on one device for a fixed tensor signature."""
from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from statistics import median
from threading import RLock
from time import perf_counter
from typing import Any, Literal

import torch

from .enhance import _Graph, _eligible, _inputs, _key, _map, _probe
from .errors import BudgetError, InvalidInputError, QualityError, SessionError
from ._fusion import fuse
from ._precision import FORMATS, SUPPORTED, calibrate, materialize


_DEFAULT = ("cuda_graph", "fusion", "fusion+cuda_graph")
_PIPELINES = (*_DEFAULT, "compile", "fusion+compile", "triton", "triton+cuda_graph")
Example = torch.Tensor | tuple[torch.Tensor, ...] | dict[str, torch.Tensor]


def _storage(model, values):
    unique = {}
    for t in (*model.parameters(), *model.buffers(), *values):
        storage = t.untyped_storage()
        unique[storage.data_ptr()] = storage.nbytes()
    return sum(unique.values())


def _error(ref, out, limit):
    if isinstance(ref, torch.Tensor):
        if (not isinstance(out, torch.Tensor) or ref.shape != out.shape
                or ref.dtype != out.dtype or ref.device != out.device or not ref.numel()):
            raise QualityError("Output signature mismatch or empty tensor")
        if not ref.is_floating_point() and not ref.is_complex():
            if not torch.equal(ref, out):
                raise QualityError("Non-floating output changed")
            return 0.
        dtype = torch.complex128 if ref.is_complex() else torch.float64
        x, y = ref.to(dtype), out.to(dtype)
        delta = torch.linalg.vector_norm(x - y).item()
        norm = torch.linalg.vector_norm(x).item()
        if not math.isfinite(delta) or not math.isfinite(norm) or (not norm and delta):
            raise QualityError("Nonfinite output or nonzero error on a zero reference")
        error = delta / norm if norm else 0.
        if not math.isfinite(error):
            raise QualityError("Relative error overflow")
        if limit is None:
            torch.testing.assert_close(out, ref)
        return error
    if type(ref) is not type(out) or type(ref) not in (tuple, list, dict) or not ref or len(ref) != len(out):
        raise QualityError("Output must have the same nonempty tensor structure")
    if isinstance(ref, dict):
        if ref.keys() != out.keys():
            raise QualityError("Output keys changed")
        return max(_error(ref[k], out[k], limit) for k in ref)
    return max(_error(a, b, limit) for a, b in zip(ref, out))


def _measure(fn, args, kwargs, device, count, repeats):
    gpu = device.type == "cuda"
    samples = []
    if gpu:
        torch.cuda.synchronize(device)
    for _ in range(repeats):
        start = perf_counter()
        for _ in range(count):
            fn(*args, **kwargs)
        if gpu:
            torch.cuda.synchronize(device)
        samples.append((perf_counter() - start) * 1000 / count)
    return median(samples)


def _prepare(model, variant, pipeline, examples, limit, budget, row, count, repeats):
    start = perf_counter()
    args, kwargs = examples[0]
    values = (*args, *kwargs.values())
    device = values[0].device
    gpu = device.type == "cuda"
    if pipeline.startswith("fusion"):
        variant, row["fusions"] = fuse(variant)
        # Include replaced submodules retained by FX in the storage accounting.
    elif pipeline.startswith("triton"):
        if not gpu or torch.version.hip:
            raise SessionError("Triton pipelines require NVIDIA CUDA")
        from ._triton_fusion import rewrite
        variant, row["kernels"] = rewrite(variant)
    resident = _storage(variant, values)
    row["resident_bytes"] = resident
    if budget is not None and resident > budget:
        raise BudgetError("Resident tensors exceed budget")
    before = torch.cuda.memory_allocated(device) if gpu else 0
    fn = variant
    if pipeline.endswith("cuda_graph"):
        reason = _eligible(variant, values)
        if reason:
            raise SessionError(reason)
        fn = _Graph(variant, args, kwargs, device)
    elif pipeline.endswith("compile"):
        fn = torch.compile(variant, fullgraph=True, dynamic=False)
    worst = 0.
    for a, k in examples:
        expected = model(*a, **k)
        actual = fn(*a, **k)
        worst = max(worst, _error(expected, actual, limit))
        del expected, actual
    row["relative_l2"] = worst
    if limit is not None and worst > limit:
        raise QualityError(f"Relative L2 {worst:.5g} exceeds {limit:.5g}")
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    row["setup_ms"] = (perf_counter() - start) * 1000
    row["median_ms"] = _measure(fn, args, kwargs, device, count, repeats)
    extra = max(0, torch.cuda.max_memory_allocated(device) - before) if gpu else 0
    row["budget_bytes"] = resident + extra
    if budget is not None and row["budget_bytes"] > budget:
        raise BudgetError("Measured warm allocation exceeds budget")
    return fn


def _autocast(device):
    try:
        return torch.is_autocast_enabled(device.type)
    except TypeError:  # PyTorch 2.2
        return torch.is_autocast_enabled() if device.type == "cuda" else torch.is_autocast_cpu_enabled()


class InferencePlan:
    """Callable winner of a fixed-signature search. Use as a context manager."""

    def __init__(self, fn, key, report):
        self._fn = fn
        self._key = key
        self._report = report
        self._lock = RLock()

    @property
    def selected(self) -> str:
        return self._report["selected"]

    @torch.inference_mode()
    def __call__(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> Any:
        with self._lock:
            if self._fn is None:
                raise SessionError("Plan is closed")
            if _key(args, kwargs) != self._key:
                raise InvalidInputError("Use the planned input signature")
            if _autocast(torch.device(self._report["device"])):
                raise SessionError("Disable autocast when running the plan")
            if isinstance(self._fn, torch.nn.Module) and self._fn.training:
                raise SessionError("Keep the module in evaluation mode")
            return self._fn(*args, **kwargs)

    def report(self) -> dict[str, Any]:
        return copy.deepcopy(self._report)

    def show(self) -> None:
        print(f"Selected {self.selected} on {self._report['device']} ({self._report['objective']})")
        for row in self._report["trials"]:
            if row["status"] == "ok":
                print(f"{row['name']}  {row['median_ms']:.4f} ms/call  "
                      f"{row['budget_bytes']} bytes  relative L2 {row['relative_l2']:.4g}")
            else:
                print(f"{row['name']}  {row['reason']}")

    def close(self) -> None:
        with self._lock:
            self._fn = None

    def __enter__(self) -> InferencePlan:
        if self._fn is None:
            raise SessionError("Plan is closed")
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


@torch.inference_mode()
def plan(model: torch.nn.Module, example_inputs: Example, *,
         objective: Literal["latency", "throughput", "memory"] = "latency",
         candidates: tuple[str, ...] = _DEFAULT, repeats: int = 5,
         max_memory_gib: float | None = None, max_relative_l2: float | None = None,
         validation_inputs: tuple[Example, ...] = (),
         precision: Literal["original", "auto"] = "original",
         methods: tuple[str, ...] = FORMATS,
         max_layer_relative_l2: float = 0.01) -> InferencePlan:
    """Time eager and optional pipelines. Keep only the fastest feasible implementation.

    The memory objective minimizes budgeted bytes first. CPU counts resident tensor
    storage only. CUDA adds live setup allocations and temporary warm allocations.
    Use deterministic, stateless evaluation modules and immutable tensor inputs.
    Opt into activation-calibrated Linear replacements with precision="auto"
    and an explicit max_relative_l2 for the whole model.
    """
    start = perf_counter()
    if not isinstance(model, torch.nn.Module) or any(m.training for m in model.modules()):
        raise InvalidInputError("Call model.eval() before planning")
    if type(repeats) is not int or repeats < 1 or objective not in ("latency", "throughput", "memory"):
        raise InvalidInputError("Invalid objective or repeat count")
    if (not isinstance(candidates, tuple) or any(c not in _PIPELINES for c in candidates)
            or len(set(candidates)) != len(candidates) or not isinstance(validation_inputs, tuple)):
        raise InvalidInputError("Use distinct supported pipeline names and a tuple of validation inputs")
    if (precision not in ("original", "auto") or not isinstance(methods, tuple)
            or not methods or any(m not in SUPPORTED for m in methods)
            or len(set(methods)) != len(methods) or max_layer_relative_l2 is None):
        raise InvalidInputError("Invalid precision policy, methods or layer tolerance")
    if precision == "auto" and max_relative_l2 is None:
        raise InvalidInputError("Set max_relative_l2 when enabling automatic precision")
    for limit in (max_memory_gib, max_relative_l2, max_layer_relative_l2):
        if limit is not None and (type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0):
            raise InvalidInputError("Expected finite nonnegative limits")
    if max_memory_gib == 0:
        raise InvalidInputError("Use a positive memory budget")
    budget = None if max_memory_gib is None else int(max_memory_gib * (1 << 30))
    args, kwargs = _inputs(example_inputs)
    key = _key(args, kwargs)
    values = (*args, *kwargs.values())
    device = values[0].device
    if device.type not in ("cpu", "cuda") or any(
            t.device != device for t in (*values, *model.parameters(), *model.buffers())):
        raise InvalidInputError("Use one CPU or CUDA device")
    if _autocast(device) or any(not t.numel() or not t.is_contiguous() for t in values):
        raise InvalidInputError("Disable autocast and use nonempty contiguous inputs")
    examples = [(args, kwargs)]
    for item in validation_inputs:
        pair = _inputs(item)
        if _key(*pair) != key:
            raise InvalidInputError("Validation signature must match the example")
        examples.append(pair)
    if not validation_inputs:
        examples.append(_map(_probe, (args, kwargs)))
    count = 10 if objective == "throughput" else 1
    trials = []
    policies, layers, samples = {}, [], {}
    calibration_error = ""
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        if precision == "auto":
            try:
                policies, layers, samples = calibrate(model, args, kwargs, methods, max_layer_relative_l2)
            except Exception as exc:
                calibration_error = f"{type(exc).__name__}: {str(exc)[:200]}"

        def build(policy):
            if policy == "original":
                return model
            return materialize(model, policies[policy], samples)

        for policy in ("original", *policies):
            try:
                variant = build(policy)
            except Exception as exc:
                trials.append(dict(name=policy, status="rejected", reason=f"Conversion failed: {str(exc)[:200]}"))
                continue
            for pipeline in ("eager", *candidates):
                name = pipeline if policy == "original" else policy + "+" + pipeline
                row = dict(name=name, status="ok", precision=policy, pipeline=pipeline)
                trials.append(row)
                try:
                    _prepare(model, variant, pipeline, examples, max_relative_l2, budget, row, count, repeats)
                except Exception as exc:
                    if name == "eager" and not isinstance(exc, (BudgetError, torch.cuda.OutOfMemoryError)):
                        raise
                    row.update(status="budget" if isinstance(exc, (BudgetError, torch.cuda.OutOfMemoryError))
                               else "rejected", reason=f"{type(exc).__name__}: {str(exc)[:200]}")
            del variant
        ranked = sorted((r for r in trials if r["status"] == "ok"),
                        key=lambda r: (r["budget_bytes"] if objective == "memory" else 0, r["median_ms"]))
        # Rebuild one winner at a time so competing graph pools need not coexist.
        for winner in ranked:
            try:
                final = {}
                fn = _prepare(model, build(winner["precision"]), winner["pipeline"], examples,
                              max_relative_l2, budget, final, count, 1)
                break
            except Exception as exc:
                winner.update(status="rejected", reason=f"Recheck failed: {str(exc)[:200]}")
        else:
            if any(row["status"] == "budget" for row in trials):
                raise BudgetError("No verified pipeline fits the memory budget")
            raise SessionError("No inference pipeline passed verification")
    report = dict(selected=winner["name"], objective=objective, device=str(device), trials=trials,
                  layer_calibration=layers, calibration_error=calibration_error, precision_policies=policies,
                  selected_layers=policies.get(winner["precision"], {}),
                  budget_limit_bytes=budget, memory_scope="resident+warm" if device.type == "cuda" else "resident",
                  repeats=repeats, calls_per_sample=count, validation_count=len(examples),
                  final_budget_bytes=final["budget_bytes"], planning_ms=(perf_counter() - start) * 1000)
    return InferencePlan(fn, key, report)
