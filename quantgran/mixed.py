"""Plan and export local checkpoints with per-projection storage formats."""
from collections import Counter
from typing import Any
from contextlib import contextmanager, ExitStack
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .errors import BudgetError, CheckpointError, InvalidInputError
from .types import Budget, Checkpoint, Device, MixedPlan, Progress
from ._version import __version__
from ._validation import _packed_file
from ._moe import MOE_TEXT, install_experts, mixtral_name
from .packing import PackedWeight, _decode4, _NF4, pack_weight
from .qwen35 import _budget, _prepare
from .routing import _routing_weights

_GROUP = 64
_SHARD_BYTES = 128 << 20
_FORMATS = ("uniform", "nf4", "int8", "original")
_DTYPES = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
_FORMAT = "quantgran-mixed-v1"
_SIDECARS = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
             "tokenizer.model", "chat_template.jinja", "preprocessor_config.json",
             "processor_config.json", "video_preprocessor_config.json")


def _pack(w, method):
    if method == "int8":
        x = w.float().reshape(-1, _GROUP)
        peak = x.abs().amax(1, keepdim=True)
        scales = torch.where(peak == 0, 1., peak / 127)
        codes = (x / scales).round().clamp_(-127, 127).to(torch.int8)
        return codes.reshape(w.shape), scales.reshape(len(w), -1)
    packed = pack_weight(w, method, group=_GROUP)
    return packed.codes, packed.scales


def _unpack(method, codes, scales, dtype):
    if method == "int8":
        w = codes.view(-1, _GROUP).float().mul_(scales.reshape(-1, 1)).view_as(codes)
    else:
        w = PackedWeight(method, codes, scales).dequantize()
    return w.to(dtype=dtype)


def _sizes(shape, dtype, method):
    n = math.prod(shape)
    if method == "original":
        return n * dtype.itemsize
    return (n if method == "int8" else n // 2) + 4 * (n // _GROUP)


def _chunks(w):
    return w.split(max(1, (1 << 20) // w.size(1)))


def _measure(w):
    """Score reconstructed weights after casting to the original checkpoint dtype."""
    losses = {m: 0. for m in _FORMATS}
    energy = 0.
    for chunk in _chunks(w):
        if not torch.isfinite(chunk).all():
            raise CheckpointError("Nonfinite weights in projection")
        original = chunk.double()
        energy += original.square().sum().item()
        for method in _FORMATS[:-1]:
            codes, scales = _pack(chunk, method)
            decoded = _unpack(method, codes, scales, chunk.dtype)
            losses[method] += (decoded.double() - original).square().sum().item()
    return [dict(method=m, bytes=_sizes(w.shape, w.dtype, m), squared_error=loss,
                 relative_mse=loss / energy if energy else 0.)
            for m, loss in losses.items() if math.isfinite(loss)]


def _allocate(options, retained, budget, limit, weights=None):
    # Start with the cheapest passing choice for every matrix. At each iteration
    # spend remaining bytes on the largest marginal squared error reduction per byte.
    selected, heap = {}, []
    used = retained

    def upgrades(name):
        current = selected[name]
        for row in options[name]:
            cost = row["bytes"] - current["bytes"]
            gain = current["squared_error"] - row["squared_error"]
            if weights is not None:
                gain *= weights[name]
            if cost > 0 and gain > 0:
                heappush(heap, (-gain / cost, cost, name, current["method"], row["method"]))

    for name, rows in options.items():
        passing = [r for r in rows if limit is None or r["relative_mse"] <= limit]
        choice = min(passing, key=lambda r: (r["bytes"], r["squared_error"], r["method"]))
        selected[name] = choice
        used += choice["bytes"]
        if budget is not None:
            upgrades(name)
    if budget is not None and used > budget:
        raise BudgetError(f"Budget of {budget} bytes is infeasible. Need at least {used} payload bytes.")
    while heap:
        _, cost, name, previous, method = heappop(heap)
        if selected[name]["method"] != previous or used + cost > budget:
            continue
        selected[name] = next(r for r in options[name] if r["method"] == method)
        used += cost
        upgrades(name)
    return used, selected


def _weights(folder, tensors, names):
    # Thousands of experts can share one shard. Parse each header only once per pass.
    with ExitStack() as stack:
        opened = {}
        for name in names:
            spec = tensors[name]
            if spec.file not in opened:
                opened[spec.file] = stack.enter_context(safe_open(folder / spec.file, framework="pt", device="cpu"))
            yield name, spec.matrix(opened[spec.file], name)


@torch.no_grad()
def _plan(checkpoint, memory_budget, max_relative_mse, routing_profile, progress=None, minimize_size=False):
    if type(minimize_size) is not bool or (minimize_size and routing_profile is not None):
        raise InvalidInputError("minimize_size must be boolean and cannot use routing upgrades")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable")
    if routing_profile is not None and memory_budget is None:
        raise InvalidInputError("Routing-aware allocation requires a memory budget")
    if memory_budget is None and max_relative_mse is None:
        raise InvalidInputError("Supply a memory_budget or max_relative_mse")
    budget = memory_budget if type(memory_budget) is int else _budget(memory_budget)
    if budget is not None and budget <= 0:
        raise InvalidInputError("Expected a positive budget in bytes, GB or GiB")
    if max_relative_mse is not None and (type(max_relative_mse) not in (int, float)
            or not math.isfinite(max_relative_mse) or max_relative_mse < 0):
        raise InvalidInputError("Expected a finite nonnegative relative MSE limit")
    folder = Path(checkpoint)
    if not folder.is_dir():
        raise InvalidInputError("Use a local checkpoint directory")
    _, tensors, projections, report = _prepare(folder, None, None)
    rates = None if routing_profile is None else _routing_weights(routing_profile, report, projections)
    retained = report["retained_bytes"]
    minimum = retained + sum(_sizes(tensors[n].shape, tensors[n].dtype, "uniform")
                             for n, _, _ in projections)
    if budget is not None and budget < minimum:
        raise BudgetError(f"Budget is infeasible. Need at least {minimum} payload bytes.")
    names = (name for name, _, _ in projections)
    options = {}
    for name, weight in _weights(folder, tensors, names):
        options[name] = _measure(weight)
        if progress is not None:
            progress("measure", len(options), len(projections))
    total, chosen = _allocate(options, retained, None if minimize_size else budget, max_relative_mse, rates)
    if budget is not None and total > budget:
        raise BudgetError(f"Budget is infeasible for the error limit. Need at least {total} payload bytes.")
    rows = [dict(name=name, **choice, candidates=options[name]) for name, choice in chosen.items()]
    plan = dict(model_type=report["model_type"], checkpoint_bytes=report["checkpoint_bytes"],
                retained_bytes=retained, payload_bytes=total, budget_bytes=budget,
                max_relative_mse=max_relative_mse, group=_GROUP,
                counts=dict(Counter(r["method"] for r in rows)), rows=rows)
    if "moe" in report:
        plan["moe"] = report["moe"]
    if rates is not None:
        for row in rows:
            row["routing_weight"] = rates[row["name"]]
        plan["routing"] = dict(tokens=routing_profile["tokens"], uniform_prior_tokens=1,
                               weighted_squared_error=sum(r["routing_weight"] * r["squared_error"] for r in rows))
    return plan, tensors


def plan_mixed(checkpoint: Checkpoint, *, memory_budget: Budget | None = None,
               max_relative_mse: float | None = None, routing_profile: dict[str, Any] | None = None,
               progress: Progress | None = None, minimize_size: bool = False) -> MixedPlan:
    """Choose formats under a tensor budget. Optionally call progress('measure', done, total)."""
    return _plan(checkpoint, memory_budget, max_relative_mse, routing_profile, progress, minimize_size)[0]


@contextmanager
def _destination(source, destination):
    source, dest = Path(source), Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "checkpoint"
        staging.mkdir()
        for name in _SIDECARS:
            if name == "config.json" or (source / name).is_file():
                shutil.copyfile(source / name, staging / name)
        yield staging
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        staging.rename(dest)


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def _encode(weight, method):
    if method == "original":
        return [weight]
    pairs = [_pack(chunk, method) for chunk in _chunks(weight)]
    return [torch.cat(parts) for parts in zip(*pairs)]


def _save_shards(folder, items, packed):
    """Bound pending output to one 128 MiB shard plus the current tensor."""
    pending, index, size, part = {}, {}, 0, 0

    def flush():
        nonlocal size, part
        part += 1
        filename = f"quantgran-{part:05d}.safetensors" if packed else f"model-{part:05d}.safetensors"
        save_file(pending, folder / filename, metadata={"format": _FORMAT if packed else "pt"})
        index.update(dict.fromkeys(pending, filename))
        pending.clear()
        size = 0

    for name, values in items:
        for key, value in zip((name, name + ".scales"), values):
            if key in pending or key in index:
                raise CheckpointError(f"Duplicate export key {key}")
            pending[key] = value
            size += value.numel() * value.element_size()
        if size >= _SHARD_BYTES:
            flush()
    if pending:
        flush()
    return index


@torch.no_grad()
def export_mixed(checkpoint: Checkpoint, destination: Checkpoint, *, memory_budget: Budget | None = None,
                 max_relative_mse: float | None = None, routing_profile: dict[str, Any] | None = None,
                 progress: Progress | None = None, minimize_size: bool = False) -> MixedPlan:
    """Pack a new checkpoint. Optional progress(stage, done, total) tracks measurement and encoding."""
    folder = Path(checkpoint)
    with _destination(folder, destination) as out:
        plan, tensors = _plan(folder, memory_budget, max_relative_mse, routing_profile, progress, minimize_size)
        choices = {row["name"]: row["method"] for row in plan["rows"]}
        entries = {}

        def items():
            for name, weight in _weights(folder, tensors, tensors):
                spec = tensors[name]
                method = choices.get(name, "original")
                entries[name] = dict(method=method, dtype=str(spec.dtype).split(".")[-1], shape=spec.shape)
                if spec.stack is not None:
                    entries[name].update(stack=spec.stack, index=spec.index)
                yield name, _encode(weight, method)
                if progress is not None:
                    progress("encode", len(entries), len(tensors))

        index = _save_shards(out, items(), True)
        for name, entry in entries.items():
            entry["file"] = index[name]
        _write(out / "quantgran.json", dict(format=_FORMAT, version=__version__, tensors=entries, plan=plan))
    return plan


def _read_manifest(folder):
    # The file format is independent of the producing package version.
    try:
        meta = json.loads((folder / "quantgran.json").read_bytes())
    except ValueError as exc:
        raise CheckpointError("Invalid JSON in quantgran.json") from exc
    if (not isinstance(meta, dict) or meta.get("format") != _FORMAT
            or not isinstance(meta.get("plan"), dict) or meta["plan"].get("group") != _GROUP
            or not isinstance(meta.get("tensors"), dict) or not meta["tensors"]):
        raise CheckpointError("Expected a QuantGran mixed v1 checkpoint")
    plan = meta["plan"]
    if (not isinstance(plan.get("model_type"), str) or not isinstance(plan.get("counts"), dict)
            or any(type(plan.get(k)) is not int or plan[k] <= 0 for k in ("payload_bytes", "checkpoint_bytes"))):
        raise CheckpointError("Invalid model type, counts or payload size in quantgran.json")
    for name, info in meta["tensors"].items():
        if (not isinstance(info, dict) or not name or info.get("method") not in _FORMATS
                or not isinstance(info.get("dtype"), str) or info["dtype"] not in _DTYPES):
            raise CheckpointError(f"Invalid tensor metadata for {name}")
        shape = info.get("shape")
        if not isinstance(shape, list) or any(type(i) is not int or i < 0 for i in shape):
            raise CheckpointError(f"Invalid shape for {name}")
        if "stack" in info:
            moe = plan.get("moe")
            if (not isinstance(info["stack"], str) or type(info.get("index")) is not int
                    or not isinstance(moe, dict) or type(moe.get("experts_per_layer")) is not int):
                raise CheckpointError(f"Invalid expert stack metadata for {name}")
    return meta


def _stored(folder, meta):
    """Read each shard by its generated basename. Validate before decoding any codes."""
    shards = {}
    for name, info in meta["tensors"].items():
        filename = info.get("file")
        if not isinstance(filename, str) or not re.fullmatch(r"quantgran-[0-9]{5}\.safetensors", filename):
            raise CheckpointError("Invalid shard name")
        shards.setdefault(filename, []).append(name)
    total = 0
    for filename, names in shards.items():
        path = folder / filename
        if path.is_symlink():
            raise CheckpointError("Expected regular shard files")
        with _packed_file(path) as f:
            remaining = set(f.keys())
            if (f.metadata() or {}).get("format") != _FORMAT:
                raise CheckpointError("Invalid mixed checkpoint shard")
            for name in names:
                info = meta["tensors"][name]
                method = info["method"]
                dtype = _DTYPES.get(info.get("dtype"))
                if name not in remaining or dtype is None:
                    raise CheckpointError(f"Missing tensor or invalid dtype for {name}")
                remaining.remove(name)
                data = f.get_tensor(name)
                shape = info.get("shape")
                scales = None
                if method == "original":
                    if list(data.shape) != shape or data.dtype != dtype:
                        raise CheckpointError(f"Original shape or dtype mismatch for {name}")
                else:
                    key = name + ".scales"
                    if (key not in remaining or len(shape) != 2 or not all(shape)
                            or shape[1] % _GROUP or not name.endswith(".weight")):
                        raise CheckpointError(f"Invalid packed entry for {name}")
                    remaining.remove(key)
                    scales = f.get_tensor(key)
                    if (scales.shape != (shape[0], shape[1] // _GROUP) or scales.dtype != torch.float32
                            or not torch.isfinite(scales).all() or (scales < 0).any()):
                        raise CheckpointError(f"Invalid scales for {name}")
                    if method == "int8":
                        if data.dtype != torch.int8 or list(data.shape) != shape or (data == -128).any():
                            raise CheckpointError(f"Invalid INT8 data for {name}")
                    else:
                        try:
                            actual = PackedWeight(method, data, scales).shape
                        except InvalidInputError as exc:
                            raise CheckpointError(f"Invalid INT4 data for {name} ({exc})") from exc
                        if list(actual) != shape:
                            raise CheckpointError(f"Invalid INT4 data for {name}")
                total += _sizes(shape, dtype, method)
                yield name, method, dtype, data, scales
            if remaining:
                raise CheckpointError(f"Unexpected tensors in {filename}")
    if total != meta["plan"].get("payload_bytes"):
        raise CheckpointError("Mismatched payload size")


def _reassemble(items, meta):
    """Rebuild one original expert stack at a time, including across packed shard boundaries."""
    counts = Counter(v["stack"] for v in meta["tensors"].values() if "stack" in v)
    current = None
    for name, values in items:
        entry = meta["tensors"][name]
        stack = entry.get("stack")
        if current is not None and stack != current:
            raise CheckpointError("Interrupted expert stack")
        if stack is None:
            yield name, values
            continue
        weight, = values
        if current is None:
            if not stack.endswith((".experts.gate_up_proj", ".experts.down_proj")) or weight.ndim != 2:
                raise CheckpointError("Invalid expert stack")
            parts = 2 if stack.endswith(".gate_up_proj") else 1
            count = counts[stack]
            if count != parts * meta["plan"]["moe"]["experts_per_layer"]:
                raise CheckpointError("Incomplete expert stack")
            current, position = stack, 0
            combined = weight.new_empty((count, *weight.shape))
        if (entry.get("index") != position or weight.shape != combined.shape[1:]
                or weight.dtype != combined.dtype):
            raise CheckpointError("Invalid expert slice")
        combined[position].copy_(weight)
        position += 1
        if position == count:
            yield stack, [combined.view(count // parts, -1, weight.size(1))]
            current = combined = None
    if current is not None:
        raise CheckpointError("Incomplete expert stack")


def restore_mixed(checkpoint: Checkpoint, destination: Checkpoint) -> int:
    """Write standard dense sharded safetensors with the reconstructed weights."""
    folder = Path(checkpoint)
    meta = _read_manifest(folder)
    total = 0

    def items():
        nonlocal total
        for name, method, dtype, data, scales in _stored(folder, meta):
            if method == "original":
                weight = data
            else:
                weight = torch.empty(meta["tensors"][name]["shape"], dtype=dtype)
                start = 0
                for chunk in _chunks(weight):
                    rows = slice(start, start + len(chunk))
                    chunk.copy_(_unpack(method, data[rows], scales[rows], dtype))
                    start += len(chunk)
            total += weight.numel() * weight.element_size()
            yield name, [weight]

    with _destination(folder, destination) as out:
        index = _save_shards(out, _reassemble(items(), meta), False)
        if total != meta["plan"].get("checkpoint_bytes"):
            raise CheckpointError("Mismatched reconstructed size")
        _write(out / "model.safetensors.index.json", dict(metadata={"total_size": total}, weight_map=index))
    return total


class _MixedLinear(torch.nn.Module):
    """Reference inference, with packed buffers and bounded temporary weight blocks."""

    def __init__(self, linear, method, codes, scales, dtype):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias
        self.method = method
        self.dtype = dtype
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("table", scales.new_tensor(_NF4) if method == "nf4" else None, persistent=False)

    def forward(self, x):
        parts = []
        batch = max(1, (1 << 20) // self.in_features)
        for start in range(0, self.out_features, batch):
            rows = slice(start, start + batch)
            if self.method == "int8":
                w = _unpack(self.method, self.codes[rows], self.scales[rows], self.dtype)
            else:
                w = _decode4(self.codes[rows], self.scales[rows], self.table).to(self.dtype)
            bias = None if self.bias is None else self.bias[rows]
            parts.append(torch.nn.functional.linear(x, w, bias))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def load_mixed(checkpoint: Checkpoint, *, device: Device = "cpu",
               compute_dtype: torch.dtype | None = None) -> torch.nn.Module:
    """Load a text decoder. Optional FP16 compute keeps group scales and NF4 tables in FP32."""
    if compute_dtype not in (None, torch.float16):
        raise InvalidInputError("Use compute_dtype=torch.float16 or leave it unset")
    folder = Path(checkpoint)
    meta = _read_manifest(folder)
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    from .decode_graph import FAMILIES

    config = AutoConfig.from_pretrained(folder, trust_remote_code=False, local_files_only=True)
    multimodal = config.model_type in ("qwen3_5", "qwen3_5_moe")
    if config.model_type != meta["plan"].get("model_type") or getattr(config, "quantization_config", None):
        raise CheckpointError("Expected the original model configuration")
    if multimodal:
        config = config.text_config
    if config.model_type not in (*FAMILIES, *MOE_TEXT) or getattr(config, "quantization_config", None):
        raise CheckpointError("Direct loading requires a supported text decoder")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    if config.model_type in MOE_TEXT:
        install_experts(model)
    state = {}
    for name, method, dtype, data, scales in _stored(folder, meta):
        shape = meta["tensors"][name]["shape"]
        if multimodal:
            if name.startswith(("model.visual.", "mtp.", "model.mtp.")):
                continue
            name = name.replace("model.language_model.", "model.", 1)
        if config.model_type == "mixtral":
            name = mixtral_name(name)
        if method == "original":
            if compute_dtype is not None and not name.endswith((".linear_attn.A_log", ".linear_attn.norm.weight")):
                data = data.to(dtype=compute_dtype)
            state[name] = data
            continue
        module_name = name.removesuffix(".weight")
        parent, _, field = module_name.rpartition(".")
        linear = model.get_submodule(module_name)
        if type(linear) is not torch.nn.Linear or list(linear.weight.shape) != shape:
            raise CheckpointError(f"Expected a matching linear projection at {name}")
        setattr(model.get_submodule(parent), field, _MixedLinear(linear, method, data, scales, compute_dtype or dtype))
        state[module_name + ".codes"] = data
        state[module_name + ".scales"] = scales
    if config.tie_word_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    model._quantgran_mixed = True
    model.requires_grad_(False)
    return model.to(device=device).eval()
