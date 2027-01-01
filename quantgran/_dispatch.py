"""Checked decoder dispatch and opt-in JSON profiles. No model or token data is serialized."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
import sys
from typing import Any

import torch

from ._version import __version__
from .errors import BudgetError, InvalidInputError
from .fast_kv import fast_kv_session
from .inference import _Eager, _open, _quality, _time_requests, _trace, inference_options
from .kv import KVConfig, _KVDecoder


def fingerprint(folder: Path, hardware: dict[str, Any], settings: dict[str, Any]) -> str:
    files = []
    for p in sorted(folder.iterdir()):
        if p.suffix in (".json", ".safetensors", ".model", ".txt") and p.is_file():
            stat = p.stat()
            files.append((p.name, stat.st_size, stat.st_mtime_ns))
    platform = {k: hardware.get(k) for k in ("name", "device", "threads", "capability", "total_bytes")}
    packages: dict[str, str | None] = {}
    for name in ("transformers", "triton", "accelerate"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    key = [__version__, str(torch.__version__), torch.version.cuda, torch.version.hip, sys.platform,
           sys.version_info[:3], packages, str(folder.resolve()), files, platform, settings]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def read_profile(directory, key, paths, field="backend"):
    if directory is None:
        return None
    try:
        with (directory / (key + ".json")).open("rb") as f:
            record = json.loads(f.read(8193))
        if (isinstance(record, dict) and record.get("key") == key
                and isinstance(record.get(field), str) and record[field] in paths
                and record.get("version") == __version__):
            return record[field]
    except (OSError, ValueError, RecursionError):
        pass
    return None


def write_profile(directory, key, name, field="backend"):
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=directory, delete=False)
    path = Path(temp.name)
    try:
        with temp:
            temp.write(json.dumps({"key": key, field: name, "version": __version__}).encode())
        path.replace(directory / (key + ".json"))
    finally:
        path.unlink(missing_ok=True)


def reference(model, plan, capacity, recent):
    if plan is None or (plan.kv_cache == "original" and plan.chunk is None):
        return _Eager(model)
    bits = {"original": (None, None), "k8v8": (8, 8), "k8v4": (8, 4)}[plan.kv_cache]
    decoder = _KVDecoder(model, KVConfig(*bits, recent_tokens=recent), capacity, {})
    decoder.prefill_chunk_size = plan.chunk
    return decoder


@torch.inference_mode()
def score(model, samples, plan, recent):
    """Count hits and average token NLL over the same teacher-forced suffixes."""
    device = model.get_input_embeddings().weight.device
    correct = total = 0
    nll = torch.zeros((), device=device, dtype=torch.float64)
    for sample in samples:
        ids = sample.to(device)
        start = max(1, ids.size(1) - 32)
        decoder = reference(model, plan, ids.size(1) - 1, recent)
        predictions = []
        for pos in range(start, ids.size(1)):
            predicted = (decoder.prefill(ids[:, :start]) if pos == start
                         else decoder.step(ids[:, pos-1:pos]))
            predictions.append(predicted.clone())
            nll.add_(torch.nn.functional.cross_entropy(decoder.logits.float(), ids[:, pos]))
        correct += int((torch.cat(predictions, 1) == ids[:, start:]).sum())
        total += len(predictions)
        del decoder
    mean = nll.item() / total
    # Keep summaries JSON-safe and never accept an unscorable candidate.
    return correct, total, math.exp(mean) if 0 <= mean <= 709 else None


def choices(model, ids, count, plan, recent, objective, guarded):
    options = inference_options(model, ids, new_tokens=count)
    paths = ["reference"]
    if objective == "memory" or guarded or not ids.is_cuda or torch.version.hip:
        return paths
    if plan.kv_cache == "original" and plan.chunk is None:
        paths.extend(options["candidates"][1:])
    elif (plan.kv_cache == "k8v4" and ids.size(1) > recent and count > 1 and
          model.config.model_type in ("llama", "qwen2", "qwen3", "qwen3_5_text")):
        paths.append("kv_graph")
    return paths


@contextmanager
def decoder_for(model, ids, count, plan, recent, name):
    if name == "reference":
        yield reference(model, plan, ids.size(1) + count - 1, recent)
    elif name == "kv_graph":
        with fast_kv_session(model, ids, new_tokens=count, backend="graph", recent_tokens=recent,
                             prefill_chunk_size=plan.chunk) as session:
            yield session._decoder
    else:
        with _open(model, ids, count, name) as decoder:
            yield decoder


@torch.inference_mode()
def choose_backend(model, ids, count, plan, recent, paths, objective, repeats, cached, budget, *, benchmark=False):
    """Time the same bounded prompt + decode workload across implementations."""
    results = {}
    if (len(paths) == 1 and not benchmark) or cached == "reference":
        return "reference", results, cached is not None
    steps = min(8, count)
    # Open each decoder for its full requested capacity, even for short timing probes.
    def measure(name, trace=None, reuse=False):
        if ids.is_cuda:
            torch.cuda.reset_peak_memory_stats(ids.device)
        with decoder_for(model, ids, count, plan, recent, name) as decoder:
            row = {}
            if trace is None:
                trace = _trace(decoder, ids, steps)
                if trace[1] is not None and not torch.isfinite(trace[1]).all():
                    raise InvalidInputError("Nonfinite decoder logits")
            else:
                row["quality"] = _quality(decoder, ids, steps, trace)
            if not reuse:
                row["median_ms"] = median(_time_requests(decoder, ids, steps, repeats))
            if ids.is_cuda:
                row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(ids.device)
                if budget is not None and row["peak_allocated_bytes"] > budget:
                    raise BudgetError("CUDA allocation exceeded the planned budget")
            results[name] = row
            return trace

    trace = measure("reference", reuse=cached is not None)
    for name in paths[1:]:
        if cached is not None and cached != name:
            continue
        try:
            measure(name, trace, cached is not None)
            if cached:
                return name, results, True
        except (RuntimeError, ValueError, TypeError, LookupError, AttributeError, ImportError,
                AssertionError, OSError) as exc:
            results[name] = {"rejected": type(exc).__name__}
    if cached:
        return "reference", results, False
    best = min((k for k in results if "median_ms" in results[k]), key=lambda k: results[k]["median_ms"])
    if objective == "balanced" and results[best]["median_ms"] > .95 * results["reference"]["median_ms"]:
        best = "reference"
    return best, results, False
