"""Read dense and routed decoder projections from local or public safetensors checkpoints."""

from collections import Counter
from collections.abc import Iterable
from typing import Any
from dataclasses import dataclass
import http.client
import json
import math
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch

from .errors import CheckpointError, InvalidInputError
from .types import Checkpoint, Device
from ._validation import _device
from ._moe import MOE_TYPES, expert_id, prepare_experts


_COMPONENTS = {
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "linear_attn": ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"),
}
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
_MAX_HEADER = 16 << 20
_MAX_MATRIX = 1 << 30


def _remote(url, start=None, size=None):
    """Never fall back to a whole shard if a proxy ignores a byte range."""
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        span = f"{start}-{start + size - 1}"
        headers["Range"] = f"bytes={span}"
    try:
        with urlopen(Request(url, headers=headers), timeout=60) as response:
            if start is None:
                data = response.read(_MAX_HEADER + 1)
                if len(data) > _MAX_HEADER:
                    raise ValueError("Checkpoint metadata too large")
                return json.loads(data)
            prefix = f"bytes {span}/"
            interval = response.headers.get("Content-Range", "")
            if response.status != 206 or not interval.startswith(prefix):
                raise ValueError("Expected HTTP byte ranges. Use a local checkpoint directory instead.")
            data = response.read(size + 1)
            if len(data) != size:
                raise ValueError("Incomplete range from the checkpoint")
            return data, int(interval[len(prefix):])
    except (HTTPError, URLError, TimeoutError, http.client.HTTPException) as exc:
        raise OSError(f"Cannot read {url} ({exc}). Check the revision or use local files.") from exc


class _Source:
    def __init__(self, model, revision):
        self.path = Path(model)
        self.url = None
        self.revision = None
        if self.path.is_dir():
            if revision is not None:
                raise ValueError("Use revision only with a Hugging Face model ID")
            self.name = self.path.resolve().name
            self.files = {f.name for f in self.path.iterdir() if f.is_file()}
        else:
            if not isinstance(model, str) or not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", model):
                raise ValueError("Expected a local directory or a public model ID such as Qwen/Qwen3-14B")
            rev = revision or "main"
            if not re.fullmatch(r"[\w.-]+", rev) or rev in (".", ".."):
                raise ValueError("Expected a branch, tag or commit SHA")
            info = _remote(f"https://huggingface.co/api/models/{model}/revision/{rev}")
            self.revision = info["sha"]
            if not re.fullmatch("[0-9a-f]{40}", self.revision):
                raise ValueError("Could not pin the model revision")
            self.url = f"https://huggingface.co/{model}/resolve/{self.revision}/"
            self.name = model
            self.files = {f["rfilename"] for f in info["siblings"]}

    def metadata(self, file):
        if self.url:
            return _remote(self.url + file)
        return json.loads((self.path / file).read_bytes())

    def read(self, file, start, size):
        if self.url:
            return _remote(self.url + file, start, size)
        path = self.path / file
        with path.open("rb") as f:
            f.seek(start)
            data = f.read(size)
        if len(data) != size:
            raise ValueError(f"Incomplete shard {file}")
        return data, path.stat().st_size

    def tensors(self):
        index = "model.safetensors.index.json"
        mapping = self.metadata(index)["weight_map"] if index in self.files else None
        shards = set(mapping.values()) if mapping is not None else {"model.safetensors"}
        if not shards or not shards <= self.files:
            raise ValueError("Missing safetensors shard. Supply a complete local checkpoint.")
        found = {}
        for file in sorted(shards):
            if not re.fullmatch(r"[\w.-]+\.safetensors", file):
                raise ValueError("Expected safetensors shards in the checkpoint root")
            first, total = self.read(file, 0, 8)
            length = int.from_bytes(first, "little")
            if not 0 < length <= min(_MAX_HEADER, total - 8):
                raise ValueError(f"Invalid safetensors header in {file}")
            raw, _ = self.read(file, 8, length)
            header = json.loads(raw)
            header.pop("__metadata__", None)
            intervals = []
            for name, entry in header.items():
                start, end = entry["data_offsets"]
                dims = entry["shape"]
                dtype = _DTYPES.get(entry["dtype"])
                if (not dtype or any(type(x) is not int or x < 0 for x in dims)
                        or type(start) is not int or type(end) is not int
                        or math.prod(dims) * dtype.itemsize != end - start):
                    raise ValueError(f"Invalid tensor or unsupported dtype for {name}. Use dense FP16, BF16 or FP32.")
                if name in found or (mapping is not None and mapping.get(name) != file):
                    raise ValueError(f"Duplicate or misindexed tensor {name}")
                intervals.append((start, end))
                found[name] = _Tensor(file, 8 + length + start, end - start, tuple(dims), dtype)
            cursor = 0
            for start, end in sorted(intervals):
                if start != cursor:
                    raise ValueError(f"Invalid tensor offsets in {file}")
                cursor = end
            if 8 + length + cursor != total:
                raise ValueError(f"Shard length mismatch in {file}")
        if mapping is not None and mapping.keys() != found.keys():
            raise ValueError("Incomplete weight index")
        return found


@dataclass(frozen=True)
class _Tensor:
    file: str
    offset: int
    size: int
    shape: tuple
    dtype: torch.dtype
    stack: str | None = None
    index: int | None = None

    def matrix(self, shard, name):
        if self.stack is None:
            return shard.get_tensor(name)
        rows, width = self.shape
        return shard.get_tensor(self.stack).view(-1, rows, width)[self.index]


def _projections(config, tensors, moe):
    family = config.get("model_type")
    hybrid = family in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")
    if not hybrid and family not in (*MOE_TYPES, "llama", "mistral", "qwen2", "qwen3"):
        raise ValueError("Expected a supported Qwen, Llama, Mistral or Mixtral decoder")
    text = config.get("text_config", config)
    if (config.get("quantization_config") or text.get("quantization_config")
            or (family not in MOE_TYPES and (text.get("num_local_experts") or text.get("num_experts")))):
        raise ValueError("Expected a supported unquantized checkpoint")
    count = text["num_hidden_layers"]
    if type(count) is not int or not 0 < count <= 512:
        raise ValueError("Invalid number of decoder layers")
    kinds = text["layer_types"] if hybrid else text.get("layer_types") or ["full_attention"] * count
    if len(kinds) != count:
        raise ValueError("Invalid number of decoder layers")
    prefix = "model.language_model" if any(k.startswith("model.language_model.") for k in tensors) else "model"
    routed = {}
    if family in MOE_TYPES:
        routed, summary = prepare_experts(family, text, tensors, prefix, count)
        moe.update(summary)
    for layer, kind in enumerate(kinds):
        if kind in ("full_attention", "sliding_attention"):
            attn = "self_attn"
        elif hybrid and kind == "linear_attention":
            attn = "linear_attn"
        else:
            raise ValueError(f"Unsupported attention type {kind}")
        for name, component in routed.get(layer, ()):
            if tensors[name].shape[1] % 64 or tensors[name].size > _MAX_MATRIX:
                raise ValueError(f"Unsupported expert group width or size for {name}")
            yield name, layer, component
        for component in ((attn,) if layer in routed else ("mlp", attn)):
            for key in _COMPONENTS[component]:
                name = f"{prefix}.layers.{layer}.{component}.{key}.weight"
                tensor = tensors.get(name)
                if (not tensor or len(tensor.shape) != 2 or not tensor.size
                        or tensor.shape[1] % 64 or tensor.size > _MAX_MATRIX):
                    raise ValueError(f"Missing or incompatible projection {name}")
                yield name, layer, component


def _budget(value):
    if value is None:
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(GB|GiB)", str(value).strip(), re.I)
    if match:
        size = float(match[1]) * (10**9 if match[2].lower() == "gb" else 2**30)
        if math.isfinite(size) and size >= 1:
            return int(size)
    raise InvalidInputError("Use a positive memory budget with units such as 4GB or 4GiB")


class ModelReport(dict[str, Any]):
    """JSON-compatible report with a short text summary."""

    def show(self) -> None:
        print(f"{self['model']} | {self['projection_count']} text projections")
        if "moe" in self:
            m = self["moe"]
            print(f"{m['routed_layers']} routed layers, {m['experts_per_token']} of {m['experts_per_layer']} "
                  "experts per token. Storage includes all experts.")
        for option in self["storage"]:
            label = "fits" if option["fits"] else "over budget"
            print(f"{option['bits']:2} bits   {option['bytes']/2**30:.3f} GiB",
                  label if option["fits"] is not None else "")
        print("Weight storage only. Runtime buffers and caches excluded.")
        if "width_summary" in self:
            print(self["width_summary"])
        if "rows" in self:
            print(f"Analyzed {self['matrices']} matrices. Largest grouped INT4 errors")
            for row in sorted(self["rows"], key=lambda r: r["g64"]["relative_mse"], reverse=True)[:5]:
                print(f"{row['g64']['relative_mse']:.3%}  {row['name']}")


def _storage(retained, weights, budget):
    storage = []
    for bits in range(2, 9):
        size = retained + weights * bits // 8 + weights // 64 * 2
        storage.append(dict(bits=bits, bytes=size, fits=None if budget is None else size <= budget))
    return storage


def _prepare(model, revision, memory_budget):
    budget = _budget(memory_budget)
    try:
        source = _Source(model, revision)
        config = source.metadata("config.json")
        tensors = source.tensors()
        moe = {}
        projections = list(_projections(config, tensors, moe))
    except ValueError as e:
        raise CheckpointError(str(e)) from e
    except (KeyError, TypeError, AttributeError) as e:
        raise CheckpointError("Malformed decoder configuration or checkpoint metadata") from e
    total = sum(t.size for t in tensors.values())
    retained = total - sum(tensors[name].size for name, _, _ in projections)
    weights = sum(math.prod(tensors[name].shape) for name, _, _ in projections)
    storage = _storage(retained, weights, budget)
    highest = max((s["bits"] for s in storage if s["fits"]), default=None)
    report = ModelReport(model=source.name, model_type=config["model_type"], revision=source.revision, checkpoint_bytes=total,
                         retained_bytes=retained, projection_count=len(projections),
                         projection_weights=weights, components=dict(Counter(c for _, _, c in projections)),
                         budget_bytes=budget, storage=storage, highest_fitting_bits=highest)
    if moe:
        report["moe"] = moe
    return source, tensors, projections, report


def plan_model(model: Checkpoint, *, memory_budget: str | None = None,
               revision: str | None = None) -> ModelReport:
    """Estimate storage for all decoder projections using headers alone."""
    return _prepare(model, revision, memory_budget)[-1]


def _width_summary(report):
    """Per-matrix minima only give a lower bound for a common precision."""
    if report["no_passing_width"]:
        return "At least one scanned projection exceeds the error limit at every tested width."
    lower = max(row["minimum_bits_g64"] for row in report["rows"])
    highest = report["highest_fitting_bits"]
    note = (f"The scanned projections require at least {lower} bits for a common width "
            f"at {report['max_relative_mse']:.2%} relative weight error.")
    if report["budget_bytes"] is not None and (highest is None or highest < lower):
        return note + " No tested common width can meet both limits."
    return note + " This lower bound does not guarantee all projections pass at that width."


def analyze_model(model: Checkpoint, *, layers: Iterable[int] | None = None,
                  components: Iterable[str] | None = None, experts: Iterable[int] | None = None,
                  memory_budget: str | None = None, revision: str | None = None,
                  max_relative_mse: float | None = None, device: Device = "cpu",
                  codebook: bool = False) -> ModelReport:
    """Analyze selected text projections, one matrix at a time. Storage covers the entire checkpoint."""
    from . import analyze

    device = _device(device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and
            (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count())):
        raise InvalidInputError("Choose cpu or an available CUDA device")
    if max_relative_mse is not None and (type(max_relative_mse) not in (int, float)
            or not math.isfinite(max_relative_mse) or max_relative_mse < 0):
        raise InvalidInputError("Use a finite nonnegative relative MSE limit")
    source, tensors, projections, report = _prepare(model, revision, memory_budget)
    requested = {i for _, i, _ in projections} if layers is None else set(layers)
    allowed = set(_COMPONENTS) | {"experts", "shared_expert"}
    groups = allowed if components is None else set(components)
    if not requested or any(type(i) is not int for i in requested) or requested - {i for _, i, _ in projections}:
        raise InvalidInputError("Select valid zero-based decoder layers")
    if not groups or groups - allowed:
        raise InvalidInputError(f"Choose components from {sorted(allowed)}")
    indices = None
    if experts is not None:
        indices = set(experts)
        count = report.get("moe", {}).get("experts_per_layer", 0)
        if not indices or any(type(i) is not int or not 0 <= i < count for i in indices):
            raise InvalidInputError("Choose valid zero-based routed expert IDs for an MoE checkpoint")
        if components is not None and groups != {"experts"}:
            raise InvalidInputError("Expert IDs select routed experts only")
        groups = {"experts"}
    selected = [name for name, i, group in projections if i in requested and group in groups
                and (indices is None or expert_id(name) in indices)]
    if not selected:
        raise InvalidInputError("No matching projections for those layers and attention types")

    def items():
        for name in selected:
            t = tensors[name]
            data, _ = source.read(t.file, t.offset, t.size)
            value = torch.frombuffer(bytearray(data), dtype=t.dtype).reshape(t.shape)
            del data
            yield name, value.to(device)
            del value

    report.update(analyze(items(), codebook=codebook, max_relative_mse=max_relative_mse))
    report["device"] = str(device)
    report["analyzed_bytes"] = sum(tensors[name].size for name in selected)
    if max_relative_mse is not None:
        report["width_summary"] = _width_summary(report)
    return report
