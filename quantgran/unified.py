"""Hardware-aware inference for a caller-owned, single-device text decoder."""
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from copy import deepcopy
from statistics import median
from typing import Any, Literal

import torch

from .errors import InvalidInputError, SessionError
from ._moe import MOE_TEXT
from .decode_graph import FAMILIES
from .inference import _tune, inference_options, inference_session
from .types import InferenceOptions, Session

Goal = Literal["balanced", "throughput", "memory"]


def detect_hardware(model: torch.nn.Module | None = None) -> dict[str, Any]:
    """Report the model device, or the current CUDA device if available, else CPU."""
    if model is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    else:
        if not isinstance(model, torch.nn.Module):
            raise InvalidInputError("Expected a PyTorch module")
        devices = {p.device for p in model.parameters()} | {b.device for b in model.buffers()}
        if len(devices) != 1:
            raise InvalidInputError("Expected model tensors on one device")
        device = devices.pop()
    if device.type == "cpu":
        return dict(device="cpu", threads=torch.get_num_threads())
    if device.type != "cuda":
        raise InvalidInputError("Expected CPU or CUDA tensors")
    free, total = torch.cuda.mem_get_info(device)
    return dict(device=str(device), name=torch.cuda.get_device_name(device),
                capability=list(torch.cuda.get_device_capability(device)),
                free_bytes=free, total_bytes=total, reserved_bytes=torch.cuda.memory_reserved(device),
                allocated_bytes=torch.cuda.memory_allocated(device))


def _budget(hardware: dict[str, Any]) -> int:
    margin = max(256 << 20, hardware["total_bytes"] // 20)
    return int(hardware["reserved_bytes"] + hardware["free_bytes"] - margin)


def _select(model: torch.nn.Module, prompt: torch.Tensor, count: int, repeats: int,
            objective: Goal, options: InferenceOptions, hardware: dict[str, Any]
            ) -> tuple[str, dict[str, dict[str, Any]], str]:
    paths = options["candidates"]
    if objective == "memory":
        return "eager", {}, "Memory policy skips extra backend setup"
    if len(paths) == 1:
        return "eager", {}, options.get("reason", "Only eager is available")
    # Include this process's existing allocator pool in its reservation limit.
    budget = _budget(hardware)
    if budget <= hardware["allocated_bytes"]:
        return "eager", {}, "Insufficient free memory for tuning"
    best, results = _tune(model, prompt, count, repeats, paths, budget=budget)
    if objective == "balanced" and best != "eager" and "raw_ms" in results["eager"]:
        if median(results[best]["raw_ms"]) > .95 * median(results["eager"]["raw_ms"]):
            return "eager", results, "Measured latency reduction below 5%"
    return best, results, "Lowest validated median latency within tuning budget"


class InferenceEngine:
    """Lazy selection for one loaded decoder. Use session() to reuse graph setup."""

    def __init__(self, model: torch.nn.Module, *, objective: Goal = "balanced",
                 new_tokens: int = 32, repeats: int = 3) -> None:
        family = getattr(getattr(model, "config", None), "model_type", None)
        if (family not in (*FAMILIES, *MOE_TEXT) or model.training
                or not callable(getattr(model, "get_input_embeddings", None))):
            raise InvalidInputError("Expected a supported eval-mode text decoder")
        if objective not in ("balanced", "throughput", "memory"):
            raise InvalidInputError("Expected balanced, throughput or memory")
        if any(type(n) is not int or n < 1 for n in (new_tokens, repeats)):
            raise InvalidInputError("Expected positive new_tokens and repeats")
        self._model: torch.nn.Module | None = model
        self._count, self._repeats, self._objective = new_tokens, repeats, objective
        self._active = False
        self._key: tuple[int, int, str, tuple[str, ...]] | None = None
        self._report: dict[str, Any] = dict(model_type=family, objective=objective, hardware=detect_hardware(model),
                            backend=None, measurements={}, reason="Awaiting first prompt")

    def summary(self) -> dict[str, Any]:
        """Return a detached snapshot of the most recent selection."""
        return deepcopy(self._report)

    @contextmanager
    def session(self, prompt: torch.Tensor, *, max_new_tokens: int | None = None) -> Iterator[Session]:
        model = self._model
        if model is None or self._active:
            raise SessionError("Engine is closed or already serving a request")
        count = self._count if max_new_tokens is None else max_new_tokens
        options = inference_options(model, prompt, new_tokens=count)
        hardware = detect_hardware(model)
        key = (prompt.size(1), count, hardware["device"], tuple(options["candidates"]))
        last = self._report
        peak = last["measurements"].get(last["backend"], {}).get("peak_reserved_bytes")
        reuse = key == self._key and peak is not None and peak <= _budget(hardware)
        self._active = True
        try:
            if reuse:
                backend, timings, reason = last["backend"], last["measurements"], last["reason"]
            else:
                with torch.inference_mode():
                    backend, timings, reason = _select(model, prompt, count, self._repeats,
                                                       self._objective, options, hardware)
            with inference_session(model, prompt, new_tokens=count, backend=backend) as run:
                self._key = key
                self._report.update(hardware=hardware, backend=backend, reason=reason,
                                    measurements=timings, reused=reuse, prompt_tokens=key[0],
                                    new_tokens=count, candidates=options["candidates"])
                yield run
        finally:
            self._active = False

    def generate(self, prompt: torch.Tensor, *, max_new_tokens: int | None = None) -> torch.Tensor:
        """Return only the new greedy IDs."""
        with self.session(prompt, max_new_tokens=max_new_tokens) as run:
            return run.generate(prompt)

    def stream(self, prompt: torch.Tensor, *, max_new_tokens: int | None = None) -> Generator[torch.Tensor, None, None]:
        """Yield one ID at a time. Close the generator to cancel."""
        inference = torch.is_inference_mode_enabled()
        grad = torch.is_grad_enabled()
        with self.session(prompt, max_new_tokens=max_new_tokens) as run:
            for token in run.stream(prompt):
                with torch.inference_mode(inference), torch.set_grad_enabled(grad):
                    yield token

    def close(self) -> None:
        if self._active:
            raise SessionError("Finish the session or close the stream first")
        self._model = None

    def __enter__(self) -> "InferenceEngine":
        if self._model is None:
            raise SessionError("Engine is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
