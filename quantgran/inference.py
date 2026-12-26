"""Measured backend selection for fixed-size, unpadded greedy requests."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from statistics import median
import time

import torch

from .cuda_nf4 import _layout
from ._moe import MOE_TEXT
from .decode_graph import FAMILIES, _check_graph_config, qwen_decode_graph
from .evaluation import _scores


class _Eager:
    def __init__(self, model):
        self.model = model

    def _call(self, ids, cache):
        result = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        self.cache = result.past_key_values
        if self.cache is None:
            raise ValueError("Expected a model with a working cache")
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
    if getattr(model, "_quantgran_mixed", False):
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


def _open(model, prompt, count, name):
    if name == "eager":
        return nullcontext(_Eager(model))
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
        raise ValueError("Prefill top prediction changed")
    if actual is None:
        return {"positions": 0}
    targets = expected.argmax(-1)
    kl = _scores(actual, targets, expected)["kl_sum"] / len(actual)
    match = (actual.argmax(-1) == targets).float().mean().item()
    if kl > .005 or match < .95:
        raise ValueError(f"Cached output check failed (KL {kl}, agreement {match})")
    decoder.prefill(prompt)
    decoder.step(first)
    if not torch.allclose(decoder.logits[0].float().cpu(), actual[0], rtol=1e-4, atol=1e-5):
        raise ValueError("Cache reset check failed")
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
    torch.cuda.synchronize(prompt.device)
    for _ in range(repeats):
        start = time.perf_counter()
        _generate(decoder, prompt, count)
        torch.cuda.synchronize(prompt.device)
        samples.append((time.perf_counter() - start) * 1000)
    return samples


@dataclass
class _Session:
    backend: str
    measurements: dict
    _decoder: object
    _shape: torch.Size
    _device: torch.device
    _count: int

    def generate(self, prompt):
        """Return just the new token IDs, in owned storage. Does not stop on EOS."""
        if self._decoder is None:
            raise RuntimeError("Inference session is closed")
        if prompt.device != self._device or prompt.dtype != torch.long or prompt.shape != self._shape:
            raise ValueError("Prompt must have the original shape, device and torch.long dtype")
        return _generate(self._decoder, prompt, self._count)


def _tune(model, prompt, count, repeats, paths):
    measurements = {}
    with _open(model, prompt, count, "eager") as baseline:
        reference = _trace(baseline, prompt, count)
        if reference[1] is not None and not torch.isfinite(reference[1]).all():
            raise ValueError("Nonfinite reference logits")
        measurements["eager"] = dict(raw_ms=_time_requests(baseline, prompt, count, repeats))
    del baseline
    for path in paths[1:]:
        try:
            with _open(model, prompt, count, path) as decoder:
                quality = _quality(decoder, prompt, count, reference)
                samples = _time_requests(decoder, prompt, count, repeats)
                measurements[path] = dict(quality=quality, raw_ms=samples)
        except (ValueError, RuntimeError, TypeError, LookupError, AttributeError, OSError, ImportError) as exc:
            measurements[path] = dict(error=str(exc))
        finally:
            decoder = None  # Release graph pools before timing the next candidate.
    accepted = [name for name in paths if "raw_ms" in measurements[name]]
    return min(accepted, key=lambda name: median(measurements[name]["raw_ms"])), measurements


def _validate(model, prompt, new_tokens):
    if (model.training or model.config.model_type not in (*FAMILIES, *MOE_TEXT)
            or prompt.ndim != 2 or prompt.size(0) != 1 or not prompt.size(1) or prompt.dtype != torch.long
            or prompt.device != model.get_input_embeddings().weight.device):
        raise ValueError("Expected a supported eval-mode decoder and [1, length] long IDs on its embedding device")
    if type(new_tokens) is not int or new_tokens < 1:
        raise ValueError("Expected positive new_tokens")
    if prompt.size(1) + new_tokens - 1 > model.config.max_position_embeddings:
        raise ValueError("Prompt and generation exceed the context length")


def inference_options(model, prompt, *, new_tokens=32):
    """List candidate paths without executing the model. Setup and quality checks still apply."""
    _validate(model, prompt, new_tokens)
    return _options(model, prompt, new_tokens)


@contextmanager
def inference_session(model, prompt, *, new_tokens=32, backend="auto", repeats=3):
    """Select a backend for repeated fixed-size text requests. MoE uses eager execution.

    Auto times warm prefill plus greedy generation, excluding tuning and graph setup.
    Explicit backends skip tuning. Keep the model idle and call generate inside this
    context only. Prompts must contain one unpadded sequence. CPU uses eager PyTorch.
    """
    _validate(model, prompt, new_tokens)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Expected positive repeats")
    if getattr(model, "_quantgran_mixed", False) and backend not in ("auto", "eager"):
        raise ValueError("QuantGran packed weights require eager reference inference")
    if model.config.model_type in MOE_TEXT and backend not in ("auto", "eager"):
        raise ValueError("MoE routing requires eager inference")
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
