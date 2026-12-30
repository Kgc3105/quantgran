"""Operator self times and independently measured inference latency."""
from __future__ import annotations

from statistics import median
from time import perf_counter
from typing import Any

import torch

from .enhance import _inputs, _key, _map
from .errors import InvalidInputError


class Diagnosis(dict[str, Any]):
    """JSON-compatible inference profile."""

    def show(self) -> None:
        print(f"{self['device']} median {self['median_ms']:.4f} ms")
        for axis in ("cpu", "cuda"):
            for row in self[axis]:
                print(f"{axis} {row['self_us']:10.2f} us {row['share_pct']:5.1f}% "
                      f"{row['calls']:5d} calls  {row['operator']}")
        for message in self["notes"]:
            print(message)


def _rank(events, attribute, limit):
    rows = []
    for event in events:
        value = float(getattr(event, attribute, 0))
        if value > 0:
            rows.append(dict(operator=str(event.key), self_us=value, calls=int(event.count)))
    total = sum(row["self_us"] for row in rows)
    for row in rows:
        row["share_pct"] = 100 * row["self_us"] / total
    return sorted(rows, key=lambda row: -row["self_us"])[:limit]


@torch.inference_mode()
def diagnose(model: torch.nn.Module,
             example_inputs: torch.Tensor | tuple[torch.Tensor, ...] | dict[str, torch.Tensor],
             *, repeats: int = 5, top_k: int = 10) -> Diagnosis:
    """Profile one warm forward separately from synchronized latency samples."""
    if not isinstance(model, torch.nn.Module) or any(m.training for m in model.modules()):
        raise InvalidInputError("Call model.eval() before diagnosis")
    if any(type(n) is not int or n < 1 for n in (repeats, top_k)):
        raise InvalidInputError("Use positive integers for repeats and top_k")
    args, kwargs = _inputs(example_inputs)
    _key(args, kwargs)
    values = (*args, *kwargs.values())
    device = values[0].device
    if device.type not in ("cpu", "cuda") or any(
            x.device != device for x in (*values, *model.parameters(), *model.buffers())):
        raise InvalidInputError("Use a single CPU or CUDA device")
    args, kwargs = _map(torch.clone, (args, kwargs))

    def forward():
        model(*args, **kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    forward()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        forward()
        samples.append((perf_counter() - start) * 1000)
    notes: list[str] = []
    result = Diagnosis(device=str(device), repeats=repeats, median_ms=median(samples),
                       cpu=[], cuda=[], notes=notes)
    activity = torch.profiler.ProfilerActivity
    activities = [activity.CPU]
    if device.type == "cuda" and activity.CUDA in torch.profiler.supported_activities():
        activities.append(activity.CUDA)
    try:
        with torch.profiler.profile(activities=activities) as profile:
            model(*args, **kwargs)
        events = list(profile.key_averages())
        result["cpu"] = _rank(events, "self_cpu_time_total", top_k)
        if device.type == "cuda":
            result["cuda"] = _rank(events, "self_device_time_total", top_k) or _rank(
                events, "self_cuda_time_total", top_k)
    except (RuntimeError, AssertionError) as exc:
        notes.append(f"Profiler incomplete: {str(exc)[:160]}")
    if device.type == "cuda" and not result["cuda"]:
        notes.append("No CUDA counters available. CPU self times exclude GPU execution.")
    for row in result["cuda"] or result["cpu"]:
        name = row["operator"]
        if row["share_pct"] < 10:
            break
        if name in {"aten::mm", "aten::addmm", "aten::bmm", "aten::matmul"}:
            notes.append(f"{name}: benchmark larger batches or lower precision.")
        elif name in {"aten::copy_", "aten::_to_copy", "aten::contiguous", "aten::clone"}:
            notes.append(f"{name}: check conversions and input layout.")
        elif name.startswith("cudaLaunch"):
            notes.append(f"{name}: compare CUDA Graph replay for fixed shapes.")
    return result
