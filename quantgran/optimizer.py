"""Budget-aware mixed export and measured execution on one device."""
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, overload
import json
from os import PathLike
from pathlib import Path
import tempfile

import torch

from .errors import BudgetError, DeviceMemoryError, InvalidInputError, QualityError, SessionError
from .unified import Goal, InferenceEngine
from .types import Budget, Checkpoint, Device, Objective, OptimizationReport, Progress, Session
from .evaluation import compare_models
from .inference import _tune, inference_options, inference_session
from .mixed import _read_manifest, export_mixed, load_mixed
from .runtime import _folder, plan_runtime
from ._validation import _device
from ._batch import _decode, _limits, _stop_ids


def _reference(folder):
    from transformers import AutoModelForCausalLM
    config = json.loads((folder/"config.json").read_bytes())
    if config["model_type"] == "qwen3_moe":
        # Mapping individual expert weights keeps the original on the host and
        # avoids building a second set of stacked 30B weights in memory.
        from accelerate import init_empty_weights
        from transformers import AutoConfig
        from ._moe import install_experts
        from .mixed import _weights
        from .qwen35 import _prepare
        cfg = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        _, tensors, _, _ = _prepare(folder, None, None)
        with init_empty_weights(include_buffers=False):
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False, attn_implementation="eager")
        install_experts(model)
        state = dict(_weights(folder, tensors, tensors))
        if cfg.tie_word_embeddings and "lm_head.weight" not in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        model.load_state_dict(state, strict=True, assign=True)
        return model.requires_grad_(False).eval()
    if config["model_type"] in ("qwen3_5", "qwen3_5_moe"):
        from transformers import AutoModelForImageTextToText
        cls = AutoModelForImageTextToText
    else:
        cls = AutoModelForCausalLM
    return cls.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                               dtype="auto", use_safetensors=True).eval()


def _check_quality(reference, model, samples, limit):
    scores = compare_models(reference, {"packed": model}, samples)
    baseline = scores["baseline"]
    candidate = scores["results"]["packed"]
    loss = (sum(r["correct"] for r in baseline["samples"]) -
            sum(r["correct"] for r in candidate["samples"])) / baseline["positions"]
    if limit is not None and loss > limit:
        raise QualityError(f"Observed next-token accuracy loss {loss:.6f} exceeds {limit:.6f} "
                         f"over {baseline['positions']} predictions")
    return dict(positions=baseline["positions"], accuracy_loss=loss, max_accuracy_loss=limit,
                source_accuracy=baseline["next_token_accuracy"], packed_accuracy=candidate["next_token_accuracy"],
                source_perplexity=baseline["perplexity"], packed_perplexity=candidate["perplexity"],
                kl=candidate["kl"])


def _fits_device(plan, device):
    if not plan["fits"]:
        raise BudgetError(f"Workload needs an estimated {plan['estimated_bytes']} bytes including headroom")
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if free + reusable < plan["estimated_bytes"]:
            raise DeviceMemoryError("Insufficient free GPU memory for the estimated workload")


class OptimizedModel:
    """An owned packed model. Use a context manager to release a temporary export."""

    def __init__(self, model: torch.nn.Module, folder: Path, temporary: tempfile.TemporaryDirectory | None,
                 report: OptimizationReport, repeats: int) -> None:
        self.model: torch.nn.Module | None = model
        self.path, self._temporary = folder, temporary
        self.report, self.repeats = report, repeats
        self._tokenizer: Any = None
        self._active = False

    @property
    def tokenizer(self) -> Any:
        if self.model is None:
            raise SessionError("Optimizer is closed")
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        return self._tokenizer

    def _ids(self, prompt: str | torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise SessionError("Optimizer is closed")
        if isinstance(prompt, str):
            prompt = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        if not isinstance(prompt, torch.Tensor) or prompt.ndim != 2 or prompt.size(0) != 1:
            raise InvalidInputError("Provide text or unpadded [1, length] token IDs")
        if prompt.dtype != torch.long:
            raise InvalidInputError("Use torch.long token IDs")
        if not prompt.size(1):
            raise InvalidInputError("The prompt contains no tokens")
        if prompt.size(1) > self.report["runtime"]["prompt_tokens"]:
            raise InvalidInputError("Prompt exceeds the planned prompt_tokens capacity")
        embeddings = getattr(self.model, "get_input_embeddings")()
        return prompt.to(embeddings.weight.device)

    @torch.inference_mode()
    def _select(self, ids):
        plan = self.report["runtime"]
        count = plan["new_tokens"]
        choices = inference_options(self.model, ids, new_tokens=count)["candidates"]
        if not plan["cache_fits"] or self.report["objective"] == "memory":
            choices = [c for c in choices if c not in ("moe_cached", "moe_graph")]
        if not ids.is_cuda:
            if plan["cpu_cache_fits"] and self.report["objective"] == "throughput":
                return _tune(self.model, ids, count, self.repeats, ["eager", "cpu_cached"])
            return "eager", {}
        return _tune(self.model, ids, count, self.repeats, choices, budget=plan["budget_bytes"])

    @contextmanager
    def session(self, prompt: str | torch.Tensor) -> Iterator[tuple[Session, torch.Tensor]]:
        """Yield (session, prompt_ids) for repeated requests of the same shape."""
        if self._active:
            raise SessionError("A session is already active")
        if self.model is None:
            raise SessionError("Optimizer is closed")
        ids = self._ids(prompt)
        count = self.report["runtime"]["new_tokens"]
        key = str(ids.size(1))
        runs = self.report["selections"]
        if key not in runs:
            backend, rows = self._select(ids)
            runs[key] = dict(backend=backend, measurements=rows)
        self._active = True
        try:
            with inference_session(self.model, ids, new_tokens=count, backend=runs[key]["backend"]) as session:
                session.measurements = runs[key]["measurements"]
                yield session, ids
        finally:
            self._active = False

    @overload
    def generate(self, prompt: str) -> str: ...

    @overload
    def generate(self, prompt: torch.Tensor) -> torch.Tensor: ...

    def generate(self, prompt: str | torch.Tensor) -> str | torch.Tensor:
        """Return generated text for a string, or new token IDs for a tensor."""
        with self.session(prompt) as (session, ids):
            result = session.generate(ids)
        if isinstance(prompt, str):
            return self.tokenizer.decode(result[0], skip_special_tokens=True)
        return result

    @overload
    def generate_batch(self, prompts: Sequence[str], *, new_tokens: int | Sequence[int] | None = None,
                       eos_token_id: int | Sequence[int] | None = None) -> list[str]: ...

    @overload
    def generate_batch(self, prompts: Sequence[torch.Tensor] | torch.Tensor, *,
                       new_tokens: int | Sequence[int] | None = None,
                       eos_token_id: int | Sequence[int] | None = None) -> list[torch.Tensor]: ...

    def generate_batch(self, prompts: Sequence[str] | Sequence[torch.Tensor] | torch.Tensor, *,
                       new_tokens: int | Sequence[int] | None = None,
                       eos_token_id: int | Sequence[int] | None = None) -> list[str] | list[torch.Tensor]:
        """Generate in input order, in groups up to the planned batch size.

        Supply strings, unpadded [1, length] long tensors, or one unpadded
        [batch, length] long tensor. Each returned tensor includes its first
        requested EOS, if encountered. No EOS stopping by default.
        """
        if self._active:
            raise SessionError("A session is already active")
        if self.model is None:
            raise SessionError("Optimizer is closed")
        if isinstance(prompts, torch.Tensor):
            if prompts.ndim != 2 or not prompts.numel():
                raise InvalidInputError("Expected unpadded [batch, length] token IDs")
            prompts = prompts.split(1, dim=0)
        if isinstance(prompts, str) or not isinstance(prompts, Sequence) or not prompts:
            raise InvalidInputError("Supply a nonempty sequence of prompts")
        text = isinstance(prompts[0], str)
        kind = str if text else torch.Tensor
        if not all(isinstance(p, kind) for p in prompts):
            raise InvalidInputError("Use either all text or all token tensors")
        plan = self.report["runtime"]
        limits = _limits(new_tokens, len(prompts), plan["new_tokens"])
        vocab = getattr(self.model, "config").vocab_size
        stops = _stop_ids(eos_token_id, vocab)
        size = plan["batch_size"]
        outputs: list[torch.Tensor] = []
        self._active = True
        try:
            for i in range(0, len(prompts), size):
                rows = [self._ids(p) for p in prompts[i:i+size]]
                outputs.extend(_decode(self.model, rows, limits[i:i+size], stops))
            if text:
                return [self.tokenizer.decode(row[0], skip_special_tokens=True) for row in outputs]
            return outputs
        finally:
            self._active = False

    def close(self) -> None:
        if self._active:
            raise SessionError("Close the active inference session first")
        self.model = self._tokenizer = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def __enter__(self) -> "OptimizedModel":
        if self.model is None:
            raise SessionError("Optimizer is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@overload
def optimize(checkpoint: torch.nn.Module, *, objective: Goal = "throughput",
             new_tokens: int = 32, repeats: int = 3) -> InferenceEngine: ...


@overload
def optimize(checkpoint: Checkpoint, *, memory_budget: Budget, prompt_tokens: int = 512,
             new_tokens: int = 32, device: Device | None = None, destination: Checkpoint | None = None,
             objective: Objective = "throughput", headroom: Budget | None = None,
             max_relative_mse: float | None = None, routing_profile: dict[str, Any] | None = None,
             max_accuracy_loss: float | None = None, validation: Iterable[torch.Tensor] | None = None,
             reference: Checkpoint | torch.nn.Module | None = None, repeats: int = 3,
             revision: str | None = None, progress: Progress | None = None, batch_size: int = 1) -> OptimizedModel: ...


def optimize(checkpoint: Checkpoint | torch.nn.Module, *, memory_budget: Budget | None = None, prompt_tokens: int = 512,
             new_tokens: int = 32, device: Device | None = None, destination: Checkpoint | None = None,
             objective: Goal = "throughput", headroom: Budget | None = None,
             max_relative_mse: float | None = None, routing_profile: dict[str, Any] | None = None,
             max_accuracy_loss: float | None = None, validation: Iterable[torch.Tensor] | None = None,
             reference: Checkpoint | torch.nn.Module | None = None, repeats: int = 3,
             revision: str | None = None, progress: Progress | None = None, batch_size: int = 1) -> OptimizedModel | InferenceEngine:
    """Select inference for a loaded decoder or plan and pack a checkpoint.

    Loaded eval models accept objective, new_tokens and repeats only.
    Checkpoint paths require memory_budget.

    The budget includes generation overhead. A quality limit requires independent
    validation samples [1, length] and measures absolute next-token accuracy loss.
    CUDA selection runs on the first request for each prompt length.
    batch_size reserves capacity for generate_batch, which uses eager cached decoding.
    """
    if isinstance(checkpoint, torch.nn.Module):
        if (prompt_tokens != 512 or batch_size != 1 or any(x is not None for x in (
                memory_budget, device, destination, headroom, max_relative_mse, routing_profile,
                max_accuracy_loss, validation, reference, revision, progress))):
            raise InvalidInputError("Loaded models accept only objective, new_tokens and repeats")
        return InferenceEngine(checkpoint, objective=objective, new_tokens=new_tokens, repeats=repeats)
    if memory_budget is None:
        raise TypeError("Checkpoint optimization requires memory_budget")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable")
    if objective not in ("throughput", "memory") or type(repeats) is not int or repeats < 1:
        raise InvalidInputError("Expected objective throughput or memory and positive repeats")
    if max_accuracy_loss is not None and (type(max_accuracy_loss) not in (float, int)
            or not 0 <= max_accuracy_loss <= 1 or validation is None):
        raise InvalidInputError("max_accuracy_loss requires a limit in [0, 1] and validation samples")
    device = _device(("cuda" if torch.cuda.is_available() else "cpu") if device is None else device)
    if device.type == "cuda" and (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()):
        raise InvalidInputError("CUDA is unavailable on the selected device")
    folder = _folder(checkpoint, revision)

    def estimate(path: Path):
        return plan_runtime(path, memory_budget=memory_budget, prompt_tokens=prompt_tokens,
                            new_tokens=new_tokens, device=device, headroom=headroom, batch_size=batch_size)

    preflight = estimate(folder)
    packed = preflight["packed"]
    if packed and any(x is not None for x in (destination, routing_profile, max_relative_mse)):
        raise InvalidInputError("Existing exports cannot be reallocated. Use the original source.")
    if validation is not None:
        if packed and reference is None:
            raise InvalidInputError("Supply the original reference when validating an existing export")
        validation = list(validation)
        if not validation or any(not isinstance(x, torch.Tensor) or x.ndim != 2 or x.size(0) != 1
                                 or x.dtype not in (torch.long, torch.int32) or (x < 0).any()
                                 or not 2 <= x.size(1) <= prompt_tokens+1 for x in validation):
            raise InvalidInputError("Use nonempty [1, T] validation windows within prompt_tokens + 1")
    _fits_device(preflight, device)
    temporary = None
    model = None
    dest = Path(destination) if destination is not None else None
    try:
        path = folder
        if not packed:
            if dest is not None:
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = tempfile.TemporaryDirectory(prefix="quantgran-", dir=dest.parent if dest else None)
            path = Path(temporary.name) / "packed"
            limit = preflight["payload_budget_bytes"]
            if objective == "memory" and routing_profile is not None:
                raise InvalidInputError("A routing profile requires the throughput objective for upgrades")
            export_mixed(folder, path, memory_budget=limit, max_relative_mse=max_relative_mse,
                         routing_profile=routing_profile, progress=progress, minimize_size=objective == "memory")
        runtime = estimate(path)
        _fits_device(runtime, device)
        model = load_mixed(path, device=device, compute_dtype=torch.float16 if device.type == "cuda" else None)
        report: OptimizationReport = dict(runtime=runtime, objective=objective, reused=packed,
                                          counts=_read_manifest(path)["plan"]["counts"], selections={})
        if validation is not None:
            if reference is None or isinstance(reference, (str, PathLike)):
                original = folder if reference is None else _folder(reference)
                if (original/"config.json").read_bytes() != (path/"config.json").read_bytes():
                    raise InvalidInputError("Source and export configurations differ")
                reference = _reference(original)
            report["quality"] = _check_quality(reference, model, validation, max_accuracy_loss)
        if dest is not None and temporary is not None:
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
            path.rename(dest)
            path = dest
            temporary.cleanup()
            temporary = None
        return OptimizedModel(model, path, temporary, report, repeats)
    except BaseException:
        model = None
        if temporary is not None:
            temporary.cleanup()
        raise
