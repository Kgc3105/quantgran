"""Budget-aware mixed export and measured execution on one device."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

import torch

from .evaluation import compare_models
from .inference import _tune, inference_options, inference_session
from .mixed import _read_manifest, export_mixed, load_mixed
from .runtime import _folder, plan_runtime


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
        raise ValueError(f"Observed next-token accuracy loss {loss:.6f} exceeds {limit:.6f} "
                         f"over {baseline['positions']} predictions")
    return dict(positions=baseline["positions"], accuracy_loss=loss, max_accuracy_loss=limit,
                source_accuracy=baseline["next_token_accuracy"], packed_accuracy=candidate["next_token_accuracy"],
                source_perplexity=baseline["perplexity"], packed_perplexity=candidate["perplexity"],
                kl=candidate["kl"])


def _fits_device(plan, device):
    if not plan["fits"]:
        raise ValueError(f"Workload needs an estimated {plan['estimated_bytes']} bytes including headroom")
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if free + reusable < plan["estimated_bytes"]:
            raise MemoryError("Insufficient free GPU memory for the estimated workload")


class OptimizedModel:
    """An owned packed model. Use a context manager to release a temporary export."""

    def __init__(self, model, folder, temporary, report, repeats):
        self.model, self.path, self._temporary = model, folder, temporary
        self.report, self.repeats = report, repeats
        self._tokenizer = None
        self._active = False

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        return self._tokenizer

    def _ids(self, prompt):
        if self.model is None:
            raise RuntimeError("Optimizer is closed")
        if isinstance(prompt, str):
            prompt = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        if not isinstance(prompt, torch.Tensor) or prompt.ndim != 2 or prompt.size(0) != 1:
            raise ValueError("Provide text or unpadded [1, length] token IDs")
        if not prompt.size(1):
            raise ValueError("The prompt contains no tokens")
        if prompt.size(1) > self.report["runtime"]["prompt_tokens"]:
            raise ValueError("Prompt exceeds the planned prompt_tokens capacity")
        return prompt.to(self.model.get_input_embeddings().weight.device)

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
    def session(self, prompt):
        """Yield (session, prompt_ids) for repeated requests of the same shape."""
        if self._active:
            raise RuntimeError("A session is already active")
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

    def generate(self, prompt):
        """Return generated text for a string, or new token IDs for a tensor."""
        with self.session(prompt) as (session, ids):
            result = session.generate(ids)
        if isinstance(prompt, str):
            return self.tokenizer.decode(result[0], skip_special_tokens=True)
        return result

    def close(self):
        if self._active:
            raise RuntimeError("Close the active inference session first")
        self.model = self._tokenizer = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def __enter__(self):
        if self.model is None:
            raise RuntimeError("Optimizer is closed")
        return self

    def __exit__(self, *_):
        self.close()


def optimize(checkpoint, *, memory_budget, prompt_tokens=512, new_tokens=32, device=None, destination=None,
             objective="throughput", headroom=None, max_relative_mse=None, routing_profile=None,
             max_accuracy_loss=None, validation=None, reference=None, repeats=3, revision=None, progress=None):
    """Plan and pack a local or cached decoder, or reuse a QuantGran mixed export.

    The budget includes generation overhead. A quality limit requires independent
    validation samples [1, length] and measures absolute next-token accuracy loss.
    CUDA selection runs on the first request for each prompt length.
    """
    if objective not in ("throughput", "memory") or type(repeats) is not int or repeats < 1:
        raise ValueError("Expected objective throughput or memory and positive repeats")
    if max_accuracy_loss is not None and (type(max_accuracy_loss) not in (float, int)
            or not 0 <= max_accuracy_loss <= 1 or validation is None):
        raise ValueError("max_accuracy_loss requires a limit in [0, 1] and validation samples")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    folder = _folder(checkpoint, revision)
    opts = dict(memory_budget=memory_budget, prompt_tokens=prompt_tokens, new_tokens=new_tokens,
                device=device, headroom=headroom)
    preflight = plan_runtime(folder, **opts)
    packed = preflight["packed"]
    if packed and any(x is not None for x in (destination, routing_profile, max_relative_mse)):
        raise ValueError("Existing exports cannot be reallocated. Use the original source.")
    if validation is not None:
        if packed and reference is None:
            raise ValueError("Supply the original reference when validating an existing export")
        validation = list(validation)
        if not validation or any(not isinstance(x, torch.Tensor) or x.ndim != 2 or x.size(0) != 1
                                 or x.dtype not in (torch.long, torch.int32) or (x < 0).any()
                                 or not 2 <= x.size(1) <= prompt_tokens+1 for x in validation):
            raise ValueError("Use nonempty [1, T] validation windows within prompt_tokens + 1")
    _fits_device(preflight, device)
    temporary = None
    model = None
    try:
        path = folder
        if not packed:
            if destination is not None:
                destination = Path(destination)
                if destination.exists() or destination.is_symlink():
                    raise FileExistsError(destination)
                destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = tempfile.TemporaryDirectory(prefix="quantgran-", dir=destination.parent if destination else None)
            path = Path(temporary.name) / "packed"
            limit = preflight["payload_budget_bytes"]
            if objective == "memory" and routing_profile is not None:
                raise ValueError("A routing profile requires the throughput objective for upgrades")
            export_mixed(folder, path, memory_budget=limit, max_relative_mse=max_relative_mse,
                         routing_profile=routing_profile, progress=progress, minimize_size=objective=="memory")
        runtime = plan_runtime(path, **opts)
        _fits_device(runtime, device)
        model = load_mixed(path, device=device, compute_dtype=torch.float16 if device.type == "cuda" else None)
        report = dict(runtime=runtime, objective=objective, reused=packed,
                      counts=_read_manifest(path)["plan"]["counts"], selections={})
        if validation is not None:
            if reference is None or isinstance(reference, (str, Path)):
                original = folder if reference is None else _folder(reference)
                if (original/"config.json").read_bytes() != (path/"config.json").read_bytes():
                    raise ValueError("Source and export configurations differ")
                reference = _reference(original)
            report["quality"] = _check_quality(reference, model, validation, max_accuracy_loss)
        if destination is not None:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            path.rename(destination)
            path = destination
            temporary.cleanup()
            temporary = None
        return OptimizedModel(model, path, temporary, report, repeats)
    except BaseException:
        model = None
        if temporary is not None:
            temporary.cleanup()
        raise
