"""Measured backend selection for fixed-size, unpadded greedy requests."""
from collections.abc import Generator, Iterator
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import dataclass
from statistics import median
import time
from typing import Any, Protocol

import torch

from .errors import InvalidInputError, SessionError
from .types import InferenceOptions, Session
from .cuda_nf4 import _install, _layout
from .mixed import _MixedLinear, _chunks, _unpack
from ._moe import MOE_TEXT
from .decode_graph import FAMILIES, _check_graph_config, _DecodeState, qwen_decode_graph
from .moe_cuda import moe_decode
from .evaluation import _scores
from ._streams import decode_stream

_MOE_PATHS = ("moe", "moe_cached", "moe_graph")


class _Eager:
    def __init__(self, model):
        self.model = model

    def _call(self, ids, cache):
        result = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        self.cache = result.past_key_values
        if self.cache is None:
            raise InvalidInputError("Expected a model with a working cache")
        self.logits = result.logits[:, -1]
        self.token = self.logits.argmax(-1, keepdim=True)
        return self.token

    def prefill(self, ids):
        self.cache = None
        return self._call(ids, None)

    def step(self, token=None):
        return self._call(self.token if token is None else token, self.cache)


def _options(model, prompt, count):
    paths = ["eager"]
    result = dict(model_type=model.config.model_type, device=str(prompt.device), candidates=paths)
    cfg = model.config
    if (getattr(model, "_quantgran_mixed", False) and cfg.model_type in ("qwen3_moe", "qwen3_5_moe_text")
            and not getattr(model, "_quantgran_active", False) and prompt.is_cuda and not torch.version.hip
            and getattr(cfg, "hidden_size", None) == 2048 and getattr(cfg, "num_experts_per_tok", None) == 8
            and 8 <= getattr(cfg, "num_experts", 0) <= 256
            and getattr(cfg, "moe_intermediate_size", None) in (512, 768)
            and getattr(cfg, "hidden_act", None) == "silu"
            and model.get_input_embeddings().weight.dtype == torch.float16
            and torch.cuda.get_device_capability(prompt.device) >= (7, 5)):
        paths.extend(("moe", "moe_cached"))
        if cfg.model_type == "qwen3_moe" and 2 <= prompt.size(1) <= 2048 and count > 1:
            try:
                _check_graph_config(cfg, prompt.size(1) + count - 1)
                paths.append("moe_graph")
            except (AttributeError, ValueError) as exc:
                result["reason"] = str(exc)
    elif getattr(model, "_quantgran_mixed", False):
        result["reason"] = "QuantGran packed weights use eager reference inference"
    elif model.config.model_type in MOE_TEXT:
        result["reason"] = "MoE routing uses eager inference"
    elif not prompt.is_cuda or torch.version.hip:
        result["reason"] = "CUDA Graphs require NVIDIA CUDA"
    elif prompt.size(1) < 2 or count == 1:
        result["reason"] = "Graph replay requires at least two prompt and two generated tokens"
    elif any(p.device != prompt.device for p in model.parameters()):
        result["reason"] = "Graph replay requires one GPU for all model parameters"
    else:
        try:
            _check_graph_config(model.config, prompt.size(1) + count - 1)
            paths.append("stock")
            capability = torch.cuda.get_device_capability(prompt.device)
            result["capability"] = list(capability)
            if capability < (7, 5):
                result["reason"] = "Fused NF4 needs compute capability 7.5 or newer"
            elif not getattr(model, "is_loaded_in_4bit", False):
                result["reason"] = "Fused NF4 requires a bitsandbytes four-bit model"
            else:
                _, suffix = _layout(model)
                paths.extend(("mlp", "attention"))
                if suffix == "35":
                    paths.extend(("delta", "delta_norm"))
        except (AttributeError, TypeError, ValueError) as exc:
            result["reason"] = str(exc)
    return result


@contextmanager
def _moe_backend(model, prompt, count, name):
    if name != "moe_graph":
        with moe_decode(model, prefill=True, cache_attention=name == "moe_cached") as stats:
            decoder = _Eager(model)
            decoder.stats = stats
            yield decoder
        return
    if (model.config.model_type != "qwen3_moe" or not prompt.is_cuda or count < 2
            or not 2 <= prompt.size(1) <= 2048):
        raise InvalidInputError("MoE graph requires a CUDA Qwen3-MoE prompt of length 2 to 2048 and at least two tokens")
    with torch.cuda.device(prompt.device):
        stream = decode_stream(prompt.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), moe_decode(model, prefill=True, cache_attention=True) as stats:
            state = _DecodeState(model, prompt, count - 1)
            try:
                state.capture(prompt)
                # Three warmup steps and one captured step execute Python.
                if stats.grouped_calls != 4 * stats.layers or stats.fallback_calls:
                    raise RuntimeError("Expected one captured expert kernel group per routed layer")
                state.stats = stats
                yield state
            finally:
                state.closed = True
                stream.synchronize()
                state.graph = None


@contextmanager
def _cpu_cache(model):
    """Cache dequantized projection weights for repeated CPU requests."""
    if getattr(model, "_quantgran_active", False) or not getattr(model, "_quantgran_mixed", False):
        raise InvalidInputError("Expected an idle QuantGran packed model")
    with torch.inference_mode(), ExitStack() as stack:
        model._quantgran_active = True
        stack.callback(delattr, model, "_quantgran_active")
        for layer in model.modules():
            if not isinstance(layer, _MixedLinear):
                continue
            if layer.codes.device.type != "cpu" or layer.training:
                raise InvalidInputError("Expected eval-mode CPU projections")
            weight = torch.empty(layer.out_features, layer.in_features, dtype=layer.dtype, device="cpu")
            start = 0
            for chunk in _chunks(weight):
                end = start + len(chunk)
                chunk.copy_(_unpack(layer.method, layer.codes[start:end], layer.scales[start:end], layer.dtype))
                start = end

            def forward(x, w=weight, bias=layer.bias):
                return torch.nn.functional.linear(x, w, bias)
            _install(stack, layer, forward)
        yield _Eager(model)


def _open(model, prompt, count, name):
    if name == "eager":
        return nullcontext(_Eager(model))
    if name == "cpu_cached":
        return _cpu_cache(model)
    if name in _MOE_PATHS:
        return _moe_backend(model, prompt, count, name)
    return qwen_decode_graph(model, prompt, max_steps=max(1, count - 1), backend=name)


def _trace(decoder, prompt, count, forced=None):
    token = decoder.prefill(prompt).clone()
    logits = []
    for i in range(min(32, count - 1)):
        decoder.step(None if forced is None else forced[i:i+1].view(1, 1))
        logits.append(decoder.logits[0].float().cpu().clone())
    return token, torch.stack(logits) if logits else None


def _quality(decoder, prompt, count, reference):
    first, expected = reference
    forced = None
    if expected is not None:
        forced = torch.cat((first.flatten(), expected.argmax(-1)[:-1].to(prompt.device)))
    token, actual = _trace(decoder, prompt, count, forced)
    if not torch.equal(token, first):
        raise InvalidInputError("Prefill top prediction changed")
    if actual is None:
        return {"positions": 0}
    targets = expected.argmax(-1)
    kl = _scores(actual, targets, expected)["kl_sum"] / len(actual)
    match = (actual.argmax(-1) == targets).float().mean().item()
    if kl > .005 or match < .95:
        raise InvalidInputError(f"Cached output check failed (KL {kl}, agreement {match})")
    decoder.prefill(prompt)
    decoder.step(first)
    if not torch.allclose(decoder.logits[0].float().cpu(), actual[0], rtol=1e-4, atol=1e-5):
        raise InvalidInputError("Cache reset check failed")
    return dict(positions=len(actual), kl=kl, top1_agreement=match)


def _generate(decoder, prompt, count):
    output = prompt.new_empty((1, count))
    output[:, :1].copy_(decoder.prefill(prompt))
    for i in range(1, count):
        output[:, i:i+1].copy_(decoder.step())
    return output


def _time_requests(decoder, prompt, count, repeats):
    samples = []
    _generate(decoder, prompt, count)
    if prompt.is_cuda:
        torch.cuda.synchronize(prompt.device)
    for _ in range(repeats):
        start = time.perf_counter()
        _generate(decoder, prompt, count)
        if prompt.is_cuda:
            torch.cuda.synchronize(prompt.device)
        samples.append((time.perf_counter() - start) * 1000)
    return samples


class _Decoder(Protocol):
    def prefill(self, ids: torch.Tensor) -> torch.Tensor: ...
    def step(self) -> torch.Tensor: ...


@dataclass
class _Session:
    backend: str
    measurements: dict
    _decoder: _Decoder | None
    _shape: torch.Size
    _device: torch.device
    _count: int
    _streaming: bool = False

    def _check_request(self, prompt: torch.Tensor) -> _Decoder:
        if self._decoder is None:
            raise SessionError("Inference session is closed")
        if self._streaming:
            raise SessionError("Finish or close the active token stream first")
        if (not isinstance(prompt, torch.Tensor) or prompt.device != self._device
                or prompt.dtype != torch.long or prompt.shape != self._shape):
            raise InvalidInputError("Prompt must have the original shape, device and torch.long dtype")
        return self._decoder

    def generate(self, prompt: torch.Tensor) -> torch.Tensor:
        """Return just the new token IDs, in owned storage. Does not stop on EOS."""
        return _generate(self._check_request(prompt), prompt, self._count)

    def stream(self, prompt: torch.Tensor) -> Generator[torch.Tensor, None, None]:
        """Yield one owned [1, 1] tensor per new token. Close the iterator to cancel."""
        decoder = self._check_request(prompt)
        self._streaming = True
        try:
            first = decoder.prefill(prompt).clone()
            del decoder  # A suspended stream must not keep the session's cache alive.
            yield first
            for _ in range(1, self._count):
                if self._decoder is None:
                    raise SessionError("Inference session is closed")
                yield self._decoder.step().clone()
        finally:
            self._streaming = False


def _tune(model: torch.nn.Module, prompt: torch.Tensor, count: int, repeats: int,
          paths: list[str], *, budget: int | None = None) -> tuple[str, dict[str, dict[str, Any]]]:
    measurements: dict[str, dict[str, Any]] = {}
    def start():
        if budget is not None:
            # A previously rejected path may have left a large unused cache.
            with torch.cuda.device(prompt.device):
                torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(prompt.device)

    def record(samples, **details):
        if budget is not None:
            peak = torch.cuda.max_memory_reserved(prompt.device)
            details["peak_reserved_bytes"] = peak
            if peak > budget:
                return dict(error="Peak reserved memory exceeds budget", **details)
        return dict(raw_ms=samples, **details)

    start()
    with _open(model, prompt, count, "eager") as baseline:
        reference = _trace(baseline, prompt, count)
        if reference[1] is not None and not torch.isfinite(reference[1]).all():
            raise InvalidInputError("Nonfinite reference logits")
        measurements["eager"] = record(_time_requests(baseline, prompt, count, repeats))
    del baseline
    for path in paths[1:]:
        try:
            start()
            with _open(model, prompt, count, path) as decoder:
                quality = _quality(decoder, prompt, count, reference)
                samples = _time_requests(decoder, prompt, count, repeats)
                measurements[path] = record(samples, quality=quality)
        except (ValueError, RuntimeError, TypeError, LookupError, AttributeError, OSError, ImportError) as exc:
            measurements[path] = dict(error=str(exc))
        finally:
            decoder = None  # Release graph pools before timing the next candidate.
    accepted = [name for name in paths if "raw_ms" in measurements[name]]
    if not accepted:
        raise RuntimeError("No validated inference path fits the reserved memory budget")
    return min(accepted, key=lambda name: median(measurements[name]["raw_ms"])), measurements


def _validate(model, prompt, new_tokens):
    if (not isinstance(prompt, torch.Tensor) or model.training or model.config.model_type not in (*FAMILIES, *MOE_TEXT)
            or prompt.ndim != 2 or prompt.size(0) != 1 or not prompt.size(1) or prompt.dtype != torch.long
            or prompt.device != model.get_input_embeddings().weight.device):
        raise InvalidInputError("Expected a supported eval-mode decoder and [1, length] long IDs on its embedding device")
    if type(new_tokens) is not int or new_tokens < 1:
        raise InvalidInputError("Expected positive new_tokens")
    if prompt.size(1) + new_tokens - 1 > model.config.max_position_embeddings:
        raise InvalidInputError("Prompt and generation exceed the context length")


def inference_options(model: torch.nn.Module, prompt: torch.Tensor, *,
                      new_tokens: int = 32) -> InferenceOptions:
    """List candidate paths without executing the model. Setup and quality checks still apply."""
    _validate(model, prompt, new_tokens)
    return _options(model, prompt, new_tokens)


@contextmanager
def inference_session(model: torch.nn.Module, prompt: torch.Tensor, *, new_tokens: int = 32,
                      backend: str = "auto", repeats: int = 3) -> Iterator[Session]:
    """Select a backend for repeated fixed-size text requests, including packed Qwen MoE.

    Auto times warm prefill plus greedy generation, excluding tuning and graph setup.
    Explicit backends skip tuning. Keep the model idle and call generate or stream inside this
    context only. Prompts must contain one unpadded sequence. CPU uses eager PyTorch.
    """
    _validate(model, prompt, new_tokens)
    if type(repeats) is not int or repeats < 1:
        raise InvalidInputError("Expected positive repeats")
    if backend in _MOE_PATHS and backend not in _options(model, prompt, new_tokens)["candidates"]:
        raise InvalidInputError("Requested MoE backend is unavailable for this model, device or shape")
    if backend == "cpu_cached" and (not getattr(model, "_quantgran_mixed", False) or prompt.device.type != "cpu"):
        raise InvalidInputError("cpu_cached requires a packed CPU model")
    if getattr(model, "_quantgran_mixed", False) and backend not in ("auto", "eager", "cpu_cached", *_MOE_PATHS):
        raise InvalidInputError("Packed weights require eager inference or a compatible MoE backend")
    if getattr(model, "config").model_type in MOE_TEXT and backend not in ("auto", "eager", "cpu_cached", *_MOE_PATHS):
        raise InvalidInputError("MoE routing requires eager inference")
    with torch.inference_mode():
        measurements = {}
        if backend == "auto":
            paths = _options(model, prompt, new_tokens)["candidates"]
            backend = "eager"
            if len(paths) > 1:
                backend, measurements = _tune(model, prompt, new_tokens, repeats, paths)
        with _open(model, prompt, new_tokens, backend) as decoder:
            session = _Session(backend, measurements, decoder, prompt.shape, prompt.device, new_tokens)
            try:
                yield session
            finally:
                session._decoder = None


qwen_inference = inference_session
