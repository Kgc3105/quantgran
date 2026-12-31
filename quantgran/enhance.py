"""Inference-only acceleration for deterministic, stateless torch modules."""
from __future__ import annotations

import copy
from collections import OrderedDict
from pathlib import Path
from statistics import median
from threading import RLock
from time import perf_counter
from typing import Any, Literal

import torch

from .errors import InvalidInputError, SessionError
from ._tuning import Decisions, fingerprint


def _inputs(example):
    if isinstance(example, torch.Tensor):
        return (example,), {}
    if isinstance(example, tuple):
        return example, {}
    if isinstance(example, dict) and all(isinstance(k, str) for k in example):
        return (), dict(example)
    raise InvalidInputError("Use a tensor, tuple of positional tensors or dict of keyword tensors")


def _key(args, kwargs):
    values = (*args, *kwargs.values())
    if not values or any(not isinstance(x, torch.Tensor) or x.layout != torch.strided for x in values):
        raise InvalidInputError("Provide one or more dense tensor inputs")
    return (tuple(kwargs), tuple((tuple(x.shape), tuple(x.stride()), str(x.dtype), str(x.device))
                                  for x in values))


def _map(fn, obj):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if type(obj) in (tuple, list):
        return type(obj)(_map(fn, x) for x in obj)
    if type(obj) is dict and all(isinstance(k, str) for k in obj):
        return {k: _map(fn, v) for k, v in obj.items()}
    raise TypeError("CUDA Graph outputs must be tensors or plain tensor lists, tuples or string-keyed dicts")


def _probe(x):
    # A second input exercises the copy path without inventing new token IDs.
    if x.is_floating_point():
        return x * 0.875
    return x.flip(tuple(range(x.ndim)))


class _Graph:
    def __init__(self, model, args, kwargs, device):
        # Replay reads the captured parameter addresses, including temporary FX modules.
        self._model = model
        self.args, self.kwargs = _map(torch.clone, (args, kwargs))
        self.inputs = (*self.args, *self.kwargs.values())
        self.stream = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(self.stream)
        try:
            with torch.cuda.stream(side):
                for _ in range(3):
                    model(*self.args, **self.kwargs)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=side):
                    self.output = model(*self.args, **self.kwargs)
        finally:
            self.stream.wait_stream(side)

    def __call__(self, *args, **kwargs):
        if self._model.training:
            raise SessionError("Keep the captured module in evaluation mode")
        if torch.cuda.current_stream(self.stream.device) != self.stream:
            raise SessionError("Use the original CUDA stream for this graph")
        for dest, src in zip(self.inputs, (*args, *kwargs.values())):
            dest.copy_(src)
        self.graph.replay()
        # Outputs must survive a later replay, including when the model returns a view.
        return _map(torch.clone, self.output)


def _verify(model, graph, args, kwargs):
    for a, k in ((args, kwargs), _map(_probe, (args, kwargs))):
        expected = model(*a, **k)
        actual = graph(*a, **k)
        torch.testing.assert_close(actual, expected, check_device=True, check_dtype=True)


def _time_pair(model, candidates, args, kwargs, device, repeats, objective):
    pair = (("eager", model), *candidates.items())
    samples = {name: [] for name, _ in pair}
    count = 1 if objective == "latency" else 10
    # Alternate ordering and include the graph's input copies and output clones.
    for i in range(repeats):
        for name, fn in (pair if i % 2 == 0 else reversed(pair)):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            for _ in range(count):
                fn(*args, **kwargs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples[name].append((perf_counter() - start) * 1000 / count)
    return {name: median(times) for name, times in samples.items()}


def _eligible(model, values):
    device = values[0].device
    if device.type != "cuda" or torch.version.hip:
        return "CUDA Graphs require NVIDIA CUDA"
    if torch.is_autocast_enabled():
        return "Disable autocast and use explicit dtypes"
    if any(x.device != device for x in (*values, *model.parameters(), *model.buffers())):
        return "The model and all inputs must share one CUDA device"
    if any(not x.is_contiguous() or not x.numel() for x in values):
        return "CUDA Graph inputs must be nonempty and contiguous"
    return None


class EnhancedModel:
    """Callable inference handle returned by enhance. Keep the source model unchanged."""

    def __init__(self, model, backend, objective, repeats, verify, dynamic, max_shapes, cache, cache_key, candidates):
        self._candidates = candidates
        self._model = model
        self._backend = backend
        self._objective = objective
        self._repeats = repeats
        self._verify = verify
        self._lock = RLock()
        self._closed = False
        self._entries = OrderedDict()
        self._dynamic = dynamic
        self._max_shapes = max_shapes
        self._cache = Decisions(cache) if cache else None
        self._namespace = cache_key
        self._evictions = 0
        self._fallbacks = 0

    def _prepare(self, key, args, kwargs):
        start = perf_counter()
        values = (*args, *kwargs.values())
        device = values[0].device
        info = dict(backend="eager", shapes=[list(x.shape) for x in values],
                    dtypes=[str(x.dtype) for x in values], device=str(device),
                    keywords=list(kwargs), verified=False, median_ms={}, reason="", calls=0,
                    cache_hit=False, cache_written=False, timing_repeats=0)
        fn = self._model
        names = self._candidates if self._backend == "auto" else (self._backend,)
        failures = info["failures"] = {}
        eligible = _eligible(self._model, values) if "cuda_graph" in names else None
        digest = choice = None
        if self._cache and self._backend == "auto" and not eligible:
            digest = fingerprint(self._model, key, device, self._objective,
                                 self._repeats, self._namespace)
            choice = self._cache.get(digest)
            info["cache_hit"] = choice is not None
        if self._backend == "eager" or choice == "eager":
            info["reason"] = "Requested eager" if choice is None else "Cached eager choice"
        else:
            candidates = {}
            for name in names:
                try:
                    if name == "cuda_graph" and eligible:
                        raise SessionError(eligible)
                    if device.type not in ("cpu", "cuda") or any(
                            x.device != device for x in (*values, *fn.parameters(), *fn.buffers())):
                        raise SessionError("Use a single CPU or CUDA device")
                    a, k = _map(torch.clone, (args, kwargs))
                    if name == "cuda_graph":
                        with torch.cuda.device(device):
                            candidate = _Graph(fn, a, k, device)
                    elif name == "fusion":
                        from ._fusion import fuse
                        candidate, info["fusions"] = fuse(fn)
                    else:
                        candidate = torch.compile(fn, fullgraph=True, dynamic=False)
                    if self._verify:
                        _verify(fn, candidate, a, k)
                    else:
                        candidate(*a, **k)
                    candidates[name] = candidate
                except Exception as exc:
                    if self._backend != "auto":
                        raise SessionError(f"{name} setup failed: {exc}") from exc
                    failures[name] = f"{type(exc).__name__}: {str(exc)[:240]}"
            if not candidates:
                info["reason"] = "; ".join(failures.values())
            else:
                info["verified"] = self._verify
                winner = self._backend
                if winner == "auto":
                    repeats = min(3, self._repeats) if choice == "cuda_graph" else self._repeats
                    times = _time_pair(fn, candidates, a, k, device, repeats, self._objective)
                    info.update(timing_repeats=repeats, median_ms=times)
                    winner = min(times, key=times.get)
                    if winner == "eager":
                        info["reason"] = "Eager won or tied the warm benchmark"
                fn = candidates.get(winner, fn)
                info["backend"] = winner
                if digest is not None:
                    info["cache_written"] = self._cache.put(digest, winner)
        info["setup_ms"] = (perf_counter() - start) * 1000
        self._entries[key] = (fn, info)

    @torch.inference_mode()
    def __call__(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> Any:
        with self._lock:
            if self._closed or self._model.training:
                raise SessionError("Use an open handle and keep the model in eval mode")
            key = _key(args, kwargs)
            if key not in self._entries:
                if self._dynamic:
                    if len(self._entries) >= self._max_shapes:
                        self._entries.popitem(last=False)
                        self._evictions += 1
                    self._prepare(key, args, kwargs)
                elif self._backend not in ("eager", "auto"):
                    raise InvalidInputError("Input signature differs from the capture example")
                else:
                    self._fallbacks += 1
                    return self._model(*args, **kwargs)
            self._entries.move_to_end(key)
            fn, info = self._entries[key]
            if info["backend"] == "cuda_graph" and torch.is_autocast_enabled():
                raise SessionError("Autocast changed after CUDA Graph capture")
            info["calls"] += 1
            return fn(*args, **kwargs)

    def report(self) -> dict[str, Any]:
        """Return a detached snapshot of setup times, warm timings and decisions."""
        with self._lock:
            return dict(objective=self._objective, closed=self._closed, fallbacks=self._fallbacks,
                        dynamic=self._dynamic, evictions=self._evictions, max_shapes=self._max_shapes,
                        signatures=copy.deepcopy([info for _, info in self._entries.values()]))

    def close(self) -> None:
        """Release captured graphs without modifying the caller's model."""
        with self._lock:
            self._closed = True
            self._entries.clear()

    def __enter__(self) -> EnhancedModel:
        if self._closed:
            raise SessionError("Handle is closed")
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def enhance(model: torch.nn.Module, example_inputs: torch.Tensor | tuple[torch.Tensor, ...] | dict[str, torch.Tensor],
            *, backend: Literal["auto", "eager", "cuda_graph", "compile", "fusion"] = "auto",
            objective: Literal["latency", "throughput"] = "latency",
            verify: bool = True, repeats: int = 5, dynamic: bool = False, max_shapes: int = 4,
            cache: bool | str | Path = False, cache_key: str = "",
            candidates: tuple[Literal["cuda_graph", "compile", "fusion"], ...] = ("cuda_graph",)) -> EnhancedModel:
    """Prepare stateless inference. Dynamic mode tunes each exact signature on first use.

    cache=True or a directory persists only measured automatic backend choices.
    Use a distinct cache_key for model revisions sharing the same architecture.
    """
    if not isinstance(model, torch.nn.Module) or any(m.training for m in model.modules()):
        raise InvalidInputError("Call model.eval() before enhance")
    if backend not in ("auto", "eager", "cuda_graph", "compile", "fusion") or objective not in ("latency", "throughput"):
        raise InvalidInputError("Invalid backend or objective")
    if type(repeats) is not int or repeats < 1 or type(verify) is not bool:
        raise InvalidInputError("Use positive integer repeats and a boolean verify flag")
    if not verify and backend == "auto":
        raise InvalidInputError("Automatic selection requires verification")
    if type(dynamic) is not bool or type(max_shapes) is not int or max_shapes < 1:
        raise InvalidInputError("Use a boolean dynamic flag and a positive max_shapes")
    if not isinstance(cache, (bool, str, Path)) or cache == "" or not isinstance(cache_key, str):
        raise InvalidInputError("Use a boolean or directory for cache and a string cache_key")
    if (not isinstance(candidates, tuple) or not candidates
            or any(n not in ("cuda_graph", "compile", "fusion") for n in candidates)
            or len(set(candidates)) != len(candidates)):
        raise InvalidInputError("Supply a nonempty tuple of distinct candidate names")
    if candidates != ("cuda_graph",) and (backend != "auto" or cache):
        raise InvalidInputError("Custom candidates require automatic selection with cache disabled")
    args, kwargs = _inputs(example_inputs)
    key = _key(args, kwargs)
    handle = EnhancedModel(model, backend, objective, repeats, verify, dynamic, max_shapes, cache, cache_key, candidates)
    with torch.inference_mode():
        handle._prepare(key, args, kwargs)
    return handle
