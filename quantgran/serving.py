"""End-to-end greedy text inference on a single CPU or CUDA device."""
from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import gc
import weakref
from importlib.util import find_spec
import json
import math
from pathlib import Path
from typing import Any, overload

import torch

from ._batch import _stop_ids
from ._dispatch import (choices, choose_backend, decoder_for, fingerprint, read_profile,
                        score, write_profile)
from ._moe import MOE_TEXT
from ._policy import Cache, Plan, Prefill, Weights, candidates, convert
from ._validation import _device
from .decode_graph import FAMILIES
from .errors import (BudgetError, CheckpointError, DeviceMemoryError, InvalidInputError,
                     QualityError, SessionError)
from .mixed import load_mixed
from .runtime import _size
from .types import Budget, Checkpoint, Device
from .unified import Goal, detect_hardware


def _resolve(source: Checkpoint, revision: str | None, local: bool) -> Path:
    folder = Path(source)
    if folder.is_dir():
        if revision is not None:
            raise InvalidInputError("Use revision only with a Hugging Face model ID")
        return folder.resolve()
    if (not isinstance(source, str) or source.count("/") != 1 or source.startswith((".", "/", "~"))
            or "\\" in source or ":" in source):
        raise InvalidInputError("Expected a checkpoint directory or owner/model ID")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(source, revision=revision, local_files_only=local,
                                 allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"]))


def _source(folder: Path, gpu: bool) -> Any:
    if (folder / "quantgran.json").is_file():
        return load_mixed(folder, compute_dtype=torch.float16 if gpu else None)
    from transformers import AutoModelForCausalLM
    config = json.loads((folder / "config.json").read_bytes())
    cfg = config.get("text_config") or config
    if (cfg.get("model_type") not in (*FAMILIES, *MOE_TEXT)
            or config.get("quantization_config") or cfg.get("quantization_config")):
        raise CheckpointError("Use a supported floating-point decoder or QuantGran export")
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float16 if gpu else torch.float32, attn_implementation="sdpa")
    return model.eval()


def _ids(value: torch.Tensor, vocab: int, limit: int, minimum: int = 1) -> None:
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.long or value.ndim != 2
            or value.size(0) != 1 or not minimum <= value.size(1) <= limit
            or value.min().item() < 0 or value.max().item() >= vocab):
        raise InvalidInputError(f"Expected unpadded [1, T] long IDs in vocabulary with {minimum} <= T <= {limit}")


def _available(device: torch.device, resident: int = 0) -> int | None:
    if device.type == "cpu":
        return None
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) + resident


def _release(target):
    # Run outside the exception handler so a traceback cannot pin the failed decoder.
    gc.collect()
    if target.type == "cuda":
        with torch.cuda.device(target):
            torch.cuda.empty_cache()


def _choose_model(source, target, plans, samples, limits, recent, probe, objective, repeats, budget, failures):
    host = source.get_input_embeddings().weight.device
    remaining = list(plans)
    while remaining:
        stage = {}
        try:
            return _attempt(source, target, remaining, samples, limits, recent, probe, objective, repeats,
                            budget, stage)
        except torch.cuda.OutOfMemoryError:
            failed = stage.get("plan")
            if failed is None:
                raise DeviceMemoryError("Insufficient memory for the validation baseline or probe") from None
        failures.append(dict(stage=stage["phase"], plan=failed.report()))
        if host != target:
            # Module.to() may have moved only a prefix of the source's layers.
            source.to(host)
        _release(target)
        remaining = [p for p in remaining if p != failed and
                     (stage["phase"] != "placement" or p.weights != failed.weights)]
    raise DeviceMemoryError("No allowed plan could be loaded within available memory")


def _attempt(source, target, plans, samples, limits, recent, probe, objective, repeats, budget, stage):
    # The baseline stays on the host for file inputs, even when only a packed
    # destination fits the GPU. Stage one candidate at a time.
    host = source.get_input_embeddings().weight.device
    max_loss, max_increase = limits
    if samples:
        baseline, total, source_ppl = score(source, samples, None, recent)
        if source_ppl is None:
            raise QualityError("Could not compute finite reference perplexity")
    current = candidate = None
    attempts = []
    trials = []
    winners = []
    seen = set()
    if probe is not None:
        probe = probe.to(target)
    for plan in plans:
        if plan.kv_cache != "original" and any(x.size(1) < recent + 3 for x in samples):
            continue
        pair = (plan.weights, plan.kv_cache)
        if pair in seen:
            continue
        stage.update(plan=plan, phase="placement")
        if plan.weights != current:
            if candidate is source and host != target:
                source.to(host)
            candidate = None
            candidate = convert(source, plan.weights, target)
            if host != target:
                candidate.to(target)
            current = plan.weights
        quality = None
        if samples:
            stage["phase"] = "validation"
            correct, _, candidate_ppl = score(candidate, samples, plan, recent)
            loss = (baseline - correct) / total
            increase = None if candidate_ppl is None else (candidate_ppl - source_ppl) / source_ppl
            rejected = []
            if max_loss is not None and loss > max_loss:
                rejected.append("accuracy_loss")
            if increase is None or (max_increase is not None and increase > max_increase):
                rejected.append("perplexity_increase")
            attempts.append(dict(weights=current, kv_cache=plan.kv_cache, chunk=plan.chunk,
                                 accuracy_loss=loss, perplexity=candidate_ppl,
                                 perplexity_increase=increase, rejected=rejected))
            if rejected:
                continue
            quality = dict(positions=total, baseline_correct=baseline, candidate_correct=correct,
                           accuracy_loss=loss, max_accuracy_loss=max_loss, attempts=attempts,
                           baseline_perplexity=source_ppl, candidate_perplexity=candidate_ppl,
                           perplexity_increase=increase, max_perplexity_increase=max_increase,
                           reference_device=str(host), device=str(target))
        if probe is None:
            return candidate, plan, quality, trials
        # One feasible chunk per format keeps the search bounded at nine combinations.
        paths = choices(candidate, probe, 8, plan, recent, objective, bool(samples))
        cap = budget
        if probe.is_cuda and cap is not None:
            cap += max(0, torch.cuda.memory_allocated(target) - plan.weight_bytes)
        try:
            name, results, _ = choose_backend(candidate, probe, 8, plan, recent, paths,
                                              objective, repeats, None, cap, benchmark=True)
        except (BudgetError, torch.cuda.OutOfMemoryError):
            trials.append(dict(plan=plan.report(), rejected="memory"))
            continue
        seen.add(pair)
        elapsed = results[name]["median_ms"]
        trials.append(dict(plan=plan.report(), backend=name, median_ms=elapsed, measurements=results))
        winners.append((elapsed, plan, quality))
        if objective == "memory":
            break
    if not winners:
        if trials:
            raise BudgetError("No calibration trial fit the GPU budget")
        if not attempts:
            raise InvalidInputError("Compressed cache validation requires at least recent_tokens + 3 IDs per sample")
        raise QualityError(f"No eligible plan passed the requested validation limit over {total} positions")
    best = min(winners, key=lambda w: w[0])
    if objective == "balanced":
        # Keep the highest precision within 5% of the minimum measured latency.
        best = next(row for row in winners if row[0] <= best[0] * 1.05)
    _, plan, quality = best
    if plan.weights != current:
        stage.update(plan=plan, phase="placement")
        if candidate is source and host != target:
            source.to(host)
        candidate = None
        candidate = convert(source, plan.weights, target)
        if host != target:
            candidate.to(target)
    return candidate, plan, quality, trials


class TextModel:
    """An owned checkpoint or a borrowed module. Use load() to construct one."""

    def __init__(self, model: Any, plan: Plan, folder: Path | None, tokenizer: Any, report: dict[str, Any],
                 profile_dir: Path | None, repeats: int, recent: int, *, alternatives: list[Plan],
                 source: Any, samples: list[torch.Tensor], limits: tuple[float | None, float | None]) -> None:
        self._model = model
        self._borrowed = weakref.ref(source) if folder is None else None
        self._alternatives = alternatives
        self._samples = [x.detach().cpu().clone() for x in samples]
        self._limits = limits
        self._reference_only = False
        self._plan = plan
        self._folder = folder
        self._tokenizer = tokenizer
        self._report = report
        self._device = model.get_input_embeddings().weight.device
        self._directory = profile_dir
        self._profile = fingerprint(folder, report["hardware"], {
            "plan": plan.report(), "objective": report["objective"], "recent": recent,
            "capacity": report["max_context"], "dtype": report["dtype"], "repeats": repeats,
            "budget": report["memory_budget"], "guarded": report["validation"] is not None,
        }) if folder is not None and profile_dir is not None else ""
        self._repeats = repeats
        self._recent = recent
        self._active = False
        self._last: tuple[str, str] | None = None

    def summary(self) -> dict[str, Any]:
        """Return a JSON-compatible copy of the plan and most recent execution decision."""
        return deepcopy(self._report)

    def _ready(self) -> None:
        if self._model is None:
            raise SessionError("Text model is closed")
        if self._active:
            raise SessionError("Finish or close the active stream first")

    @property
    def tokenizer(self) -> Any:
        if self._model is None:
            raise SessionError("Text model is closed")
        if self._tokenizer is None:
            if self._folder is None:
                raise InvalidInputError("Supply tokenizer= for string prompts with a loaded model")
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self._folder, local_files_only=True,
                                                           trust_remote_code=False)
        return self._tokenizer

    def _select(self, ids: torch.Tensor, count: int) -> tuple[str, str]:
        report = self._report
        paths = choices(self._model, ids, count, self._plan, self._recent, report["objective"],
                        report["validation"] is not None)
        if self._reference_only:
            paths = ["reference"]
        key = hashlib.sha256(json.dumps([self._profile, self._plan.report(), ids.size(1), count, paths]).encode()).hexdigest()
        cached = self._last[1] if self._last and self._last[0] == key else read_profile(self._directory, key, paths)
        budget = report["memory_budget"]
        if ids.is_cuda:
            available = _available(self._device, self._plan.weight_bytes)
            if available is not None and self._plan.total > available:
                raise DeviceMemoryError("Available GPU memory dropped below the estimated workload")
            if budget is not None:
                budget += max(0, torch.cuda.memory_allocated(self._device) - self._plan.weight_bytes)
        name, measurements, reused = choose_backend(self._model, ids, count, self._plan, self._recent,
                                                    paths, report["objective"], self._repeats, cached, budget)
        report.update(backend=name, measurements=measurements, profile_reused=reused, generated_tokens=0,
                      prompt_tokens=ids.size(1), max_new_tokens=count, candidates=paths)
        return key, name

    def _recover(self, reason: str) -> None:
        report = self._report
        report["recoveries"].append(dict(stage=reason, plan=self._plan.report()))
        del report["recoveries"][:-64]
        self._last = None
        _release(self._device)
        if not self._reference_only and reason == "prefill":
            self._reference_only = True
            return
        smaller = [p for p in self._alternatives if p.total < self._plan.total
                   and p.weight_bytes <= self._plan.weight_bytes]
        available = _available(self._device, self._plan.weight_bytes)
        if available is not None:
            smaller = [p for p in smaller if p.total <= available]
        if not smaller:
            if reason == "budget":
                raise BudgetError("Measured allocation exceeded the budget and no smaller allowed plan remains")
            raise DeviceMemoryError("No smaller allowed plan. Reduce max_context or free device memory")
        if self._samples or smaller[0].weights != self._plan.weights:
            # A weight change always starts from the original source. Never requantize a copy.
            source = self._borrowed() if self._borrowed is not None else None
            if self._folder is not None:
                source = _source(self._folder, self._device.type == "cuda")
            if source is None:
                raise DeviceMemoryError("The original model is required to retry under the quality policy")
            self._model = None
            _release(self._device)
            try:
                model, plan, quality, _ = _choose_model(
                    source, self._device, smaller, self._samples, self._limits, self._recent,
                    None, report["objective"], self._repeats, report["memory_budget"], report["recoveries"])
            except Exception:
                self._samples.clear()
                raise
            self._model = model
            report["validation"] = quality
        else:
            plan = smaller[0]
        self._plan = plan
        self._reference_only = True
        report.update(plan=plan.report(), plan_reused=False, profile_reused=False,
                      hardware=detect_hardware(self._model))

    def stream(self, prompt: str | torch.Tensor, *, max_new_tokens: int = 32,
               stop_on_eos: bool = True) -> Generator[torch.Tensor, None, None]:
        """Yield one owned [1,1] ID at a time. Close the generator to cancel."""
        self._ready()
        count = max_new_tokens
        if type(count) is not int or count < 1 or type(stop_on_eos) is not bool:
            raise InvalidInputError("Expected positive integer max_new_tokens and boolean stop_on_eos")
        capacity = self._report["max_context"]
        if count >= capacity:
            raise InvalidInputError("Leave at least one token of max_context for the prompt")
        encoded: torch.Tensor = (self.tokenizer(prompt, return_tensors="pt").input_ids
                                 if isinstance(prompt, str) else prompt)
        vocab = self._model.config.vocab_size
        _ids(encoded, vocab, capacity - count)
        ids = encoded.to(self._device)
        eos = getattr(getattr(self._model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            eos = getattr(self._model.config, "eos_token_id", None)
        stops = _stop_ids(eos, vocab) if stop_on_eos else []
        self._active = True
        try:
            self._report["generated_tokens"] = 0
            self._reference_only = False
            while True:
                try:
                    yield from self._emit(ids, count, stops)
                    return
                except (torch.cuda.OutOfMemoryError, DeviceMemoryError, BudgetError) as exc:
                    reason = "capacity" if isinstance(exc, DeviceMemoryError) else "prefill"
                    if isinstance(exc, BudgetError):
                        reason = "budget"
                    if self._report["generated_tokens"]:
                        raise DeviceMemoryError("Memory exhausted after partial output. Stream was not replayed") from None
                self._recover(reason)
        finally:
            self._active = False

    def _emit(self, ids: torch.Tensor, count: int, stops: list[int]) -> Generator[torch.Tensor, None, None]:
        caller = torch.cuda.current_stream(ids.device) if ids.is_cuda else None
        grad, inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
        key, name = self._select(ids, count)
        cap = self._report["memory_budget"] if ids.is_cuda else None
        if cap is not None:
            cap += max(0, torch.cuda.memory_allocated(ids.device) - self._plan.weight_bytes)
            torch.cuda.reset_peak_memory_stats(ids.device)
        with torch.inference_mode(), decoder_for(self._model, ids, count, self._plan, self._recent, name) as dec:
            for i in range(count):
                token = (dec.prefill(ids) if i == 0 else dec.step()).clone()
                if cap is not None:
                    peak = torch.cuda.max_memory_allocated(ids.device)
                    self._report["execution_peak_allocated_bytes"] = peak
                    if peak > cap:
                        raise BudgetError("CUDA execution exceeded the memory budget")
                self._report["generated_tokens"] = i + 1
                done = bool(stops and token.item() in stops)
                if caller is not None:
                    caller.wait_stream(torch.cuda.current_stream(ids.device))
                    token.record_stream(caller)
                with (torch.cuda.stream(caller) if caller is not None else nullcontext()), \
                        torch.inference_mode(inference), torch.set_grad_enabled(grad):
                    yield token
                if done:
                    break
        if self._last != (key, name):
            try:
                write_profile(self._directory, key, name)
            except OSError as exc:
                self._report["profile_write_error"] = type(exc).__name__
        self._last = key, name

    @overload
    def generate(self, prompt: str, *, max_new_tokens: int = 32, stop_on_eos: bool = True) -> str: ...

    @overload
    def generate(self, prompt: torch.Tensor, *, max_new_tokens: int = 32,
                 stop_on_eos: bool = True) -> torch.Tensor: ...

    def generate(self, prompt: str | torch.Tensor, *, max_new_tokens: int = 32,
                 stop_on_eos: bool = True) -> str | torch.Tensor:
        """Return just the generated continuation, with the same text or tensor type as prompt."""
        tokens = torch.cat(list(self.stream(prompt, max_new_tokens=max_new_tokens, stop_on_eos=stop_on_eos)), 1)
        if isinstance(prompt, str):
            return str(self.tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True))
        return tokens

    def close(self) -> None:
        if self._active:
            raise SessionError("Close the active stream first")
        self._model = self._tokenizer = None
        self._samples.clear()

    def __enter__(self) -> TextModel:
        self._ready()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load(checkpoint: Checkpoint | torch.nn.Module, *, device: Device = "auto",
         memory_budget: Budget | None = None, max_context: int | None = None, objective: Goal = "balanced",
         weights: Weights = "auto", kv_cache: Cache = "auto", prefill: Prefill = "auto",
         recent_tokens: int = 64, validation: Iterable[torch.Tensor] | None = None,
         max_accuracy_loss: float | None = None, max_perplexity_increase: float | None = None,
         tokenizer: Any = None, revision: str | None = None,
         local_files_only: bool = False, profile_dir: Checkpoint | None = None, repeats: int = 2,
         tune_prompt: torch.Tensor | None = None) -> TextModel:
    """Load a safetensors folder, HF ID, QuantGran export or eval-mode text decoder.

    max_context includes prompt and output. The memory budget estimates serving memory,
    excluding source loading, packing and validation. Use validation to bound observed
    accuracy loss and relative perplexity increase (0.05 allows 5%). Remote model IDs
    may download weights unless local_files_only is set.
    """
    if (objective not in ("memory", "balanced", "throughput") or type(local_files_only) is not bool
            or weights not in ("auto", "original", "int4", "int4_mse", "int8")
            or kv_cache not in ("auto", "original", "k8v8", "k8v4")
            or (prefill not in ("auto", "full") and (type(prefill) is not int or prefill < 1))
            or any(type(n) is not int or n < 1 for n in (recent_tokens, repeats))
            or (max_context is not None and (type(max_context) is not int or max_context < 2))):
        raise InvalidInputError("Invalid inference policy, context length, recent_tokens or repeats")
    if max_accuracy_loss is not None and (type(max_accuracy_loss) not in (int, float)
            or not 0 <= max_accuracy_loss <= 1 or validation is None):
        raise InvalidInputError("max_accuracy_loss requires validation samples and a limit in [0, 1]")
    if max_perplexity_increase is not None and (
            type(max_perplexity_increase) not in (int, float) or validation is None
            or not 0 <= max_perplexity_increase < math.inf):
        raise InvalidInputError("max_perplexity_increase requires validation and a finite nonnegative limit")
    limits = (max_accuracy_loss, max_perplexity_increase)
    budget = _size(memory_budget) if memory_budget is not None else None
    folder = None
    if isinstance(checkpoint, torch.nn.Module):
        if revision is not None or profile_dir is not None:
            raise InvalidInputError("Revision and disk profiles require a checkpoint identity")
        source: Any = checkpoint
        target = torch.device(detect_hardware(source)["device"])
        if device != "auto" and _device(device) not in (target, torch.device(target.type)):
            raise InvalidInputError("Move a borrowed decoder to its intended device before loading")
    else:
        target = _device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        if target.type == "cuda":
            if not torch.cuda.is_available() or (target.index or 0) >= torch.cuda.device_count():
                raise InvalidInputError("Requested CUDA device unavailable")
            if target.index is None:
                target = torch.device("cuda", torch.cuda.current_device())
        if find_spec("transformers") is None:
            raise ImportError("Install quantgran[mixed] to load a text checkpoint")
        folder = _resolve(checkpoint, revision, local_files_only)
        source = _source(folder, target.type == "cuda")
    cfg = getattr(source, "config", None)
    if (cfg is None or getattr(cfg, "model_type", None) not in (*FAMILIES, *MOE_TEXT)
            or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in source.modules())
            or getattr(cfg, "quantization_config", None)):
        raise InvalidInputError("Expected an unhooked supported eval decoder or QuantGran mixed export")
    length = min(4096, cfg.max_position_embeddings) if max_context is None else max_context
    if length > cfg.max_position_embeddings:
        raise InvalidInputError("max_context exceeds the model's context length")
    samples = [] if validation is None else list(validation)
    if validation is not None and (not samples or getattr(source, "_quantgran_mixed", False)):
        raise InvalidInputError("Use nonempty validation samples with an original source")
    for sample in samples:
        _ids(sample, cfg.vocab_size, length, 2)
    resident = sum(p.numel()*p.element_size() for p in source.parameters()) if folder is None else 0
    available = _available(target, resident)
    limit = min(budget, available) if budget is not None and available is not None else budget or available
    plans = candidates(source, length, target, limit, weights, kv_cache, prefill, recent_tokens, objective)
    if tune_prompt is not None:
        if length < 9:
            raise InvalidInputError("Tuning needs a prompt plus eight output tokens")
        _ids(tune_prompt, cfg.vocab_size, length - 8)
    directory = None if profile_dir is None else Path(profile_dir).resolve()
    if directory is not None and directory == folder:
        raise InvalidInputError("Use a separate profile directory outside the checkpoint files")
    saved = key = None
    alternatives = plans
    if directory is not None and folder is not None and tune_prompt is not None and not samples:
        if target.type == "cuda":
            with torch.cuda.device(target):
                info = detect_hardware()
        else:
            info = detect_hardware(source)
        keys = {f"{p.weights}/{p.kv_cache}/{p.chunk}": p for p in plans}
        key = fingerprint(folder, info, dict(search=list(keys), budget=budget, objective=objective,
                          recent=recent_tokens, repeats=repeats, prompt_tokens=tune_prompt.size(1),
                          capacity=length, dtype=str(source.get_input_embeddings().weight.dtype)))
        saved = read_profile(directory, key, keys, "plan")
        if saved is not None:
            plans = [keys[saved]] + [p for p in plans if p.total < keys[saved].total]
            tune_prompt = None
    failures: list[dict[str, Any]] = []
    model, plan, quality, trials = _choose_model(source, target, plans, samples, limits,
                                                recent_tokens, tune_prompt, objective, repeats, budget, failures)
    report = dict(model_type=cfg.model_type, max_context=length, objective=objective,
                  hardware=detect_hardware(model), memory_budget=budget, validation=quality,
                  dtype=str(model.get_input_embeddings().weight.dtype), plan=plan.report(),
                  backend=None, profile_reused=False, plan_reused=saved is not None and not failures,
                  recoveries=failures,
                  measurements={}, trials=trials)
    if key is not None and saved is None and not failures:
        try:
            write_profile(directory, key, f"{plan.weights}/{plan.kv_cache}/{plan.chunk}", "plan")
        except OSError as exc:
            report["profile_write_error"] = type(exc).__name__
    return TextModel(model, plan, folder, tokenizer, report, directory, repeats, recent_tokens,
                     alternatives=alternatives, source=source, samples=samples, limits=limits)
