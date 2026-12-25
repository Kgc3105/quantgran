"""Validate and screen measurements from one FP16 / NF4 CUDA run."""

import json
import math
from pathlib import Path
from statistics import median

GIB = 2**30
WORKLOAD = ("prompt_tokens", "decode_steps", "warmup_runs", "repeats", "positions")
# Each rule carries the metric, direction and display label used by both front ends.
RULES = {
    "max_gib": ("reserved_gib", "max", "Reserved GiB"),
    "min_tokens_s": ("decode_tokens_s", "min", "Decode tokens/s"),
    "max_prefill_ms": ("prefill_ms", "max", "Prefill ms"),
    "max_kl": ("forward_kl", "max", "Forward KL"),
    "min_accuracy": ("next_token_accuracy", "min", "Next-token accuracy"),
}


def _number(value, key, *, positive=False, integer=False):
    if (type(value) not in (int, float) or (integer and type(value) is not int)
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"Invalid {key}")
    return value


def _validate(run):
    manifest, rows = run["manifest"], run["benchmark"]
    env = manifest["environment"]
    if (manifest["device"] != "cuda" or env["cuda_available"] is not True
            or manifest["mode"] not in ("benchmark", "run")):
        raise ValueError("Expected a CUDA benchmark or run")
    for field in (manifest["model"], manifest["snapshot"], env["gpu"]):
        if not isinstance(field, str) or not field.strip():
            raise ValueError("Missing model, snapshot or GPU")
    if not isinstance(rows, dict) or set(rows) != {"fp16", "nf4"}:
        raise ValueError("Expected a complete fp16 and nf4 pair")
    for name, row in rows.items():
        for key in WORKLOAD:
            _number(row[key], key, positive=key != "warmup_runs", integer=True)
            if row[key] != rows["fp16"][key]:
                raise ValueError(f"Mismatched {key}")
        for key in ("prefill_ms", "decode_tokens_s"):
            raw = row["raw_" + key]
            if not isinstance(raw, list) or len(raw) != row["repeats"]:
                raise ValueError(f"Wrong repeat count for {key}")
            for value in raw:
                _number(value, key, positive=True)
            if not math.isclose(_number(row[key], key, positive=True), median(raw), rel_tol=1e-9):
                raise ValueError(f"Incorrect median for {key}")
        before, allocated, reserved = (
            _number(row[k], k, positive=True, integer=True)
            for k in ("allocated_before_forward_bytes", "peak_forward_allocated_bytes",
                      "peak_forward_reserved_bytes")
        )
        if not before <= allocated <= reserved:
            raise ValueError("Inconsistent CUDA memory counters")
        count = _number(row["linear4bit_modules"], "linear4bit_modules", integer=True)
        if bool(count) != (name == "nf4"):
            raise ValueError(f"Unexpected 4-bit module count for {name}")
        for key in ("forward_kl", "next_token_accuracy", "mean_nll"):
            _number(row[key], key)
        if row["next_token_accuracy"] > 1 or (name == "fp16" and row["forward_kl"] != 0):
            raise ValueError(f"Invalid accuracy or reference KL for {name}")


def _projection_summary(run, data):
    """Check that the optional projection experiment belongs to this benchmark."""
    manifest = run["manifest"]
    fp16 = run["benchmark"]["fp16"]
    baseline = data["baseline"]
    if (data["checkpoint_folder"] != manifest["snapshot"] or data["device"] != manifest["device"]
            or data["calibration"] + data["evaluation"] != manifest["probe_names"]
            or baseline["positions"] != fp16["positions"]
            or baseline["next_token_accuracy"] != fp16["next_token_accuracy"]
            or not math.isclose(math.log(baseline["perplexity"]), fp16["mean_nll"],
                                rel_tol=1e-5, abs_tol=1e-6)):
        raise ValueError("Projection experiment disagrees with the FP16 baseline or manifest")
    layers = data["projections"]
    if not isinstance(layers, dict) or not layers or not isinstance(data["nf4_backend"], str):
        raise ValueError("Invalid projection metadata")
    weights = _number(data["selected_weights"], "selected_weights", positive=True, integer=True)
    if sum(math.prod(layer["shape"]) for layer in layers.values()) != weights:
        raise ValueError("Invalid projection weight count")
    methods = {}
    for method in ("uniform", "nf4", "gptq", "awq"):
        result = data["results"][method]
        samples = result["samples"]
        positions = [_number(s["positions"], "positions", integer=True, positive=True) for s in samples]
        if (positions != [s["positions"] for s in baseline["samples"]]
                or sum(positions) != fp16["positions"] or result["positions"] != fp16["positions"]):
            raise ValueError(f"Inconsistent projection samples for {method}")
        kl = sum(_number(s["kl_sum"], "kl_sum") for s in samples) / fp16["positions"]
        size = sum(_number(layer["methods"][method]["payload_bytes"], "payload_bytes",
                           positive=True, integer=True) for layer in layers.values())
        bpw = 8 * size / weights
        if (size != result["payload_bytes"] or not math.isclose(bpw, result["bpw"])
                or not math.isclose(kl, result["kl"])):
            raise ValueError(f"Inconsistent projection metrics for {method}")
        methods[method] = dict(kl=kl, bpw=bpw)
    return dict(methods=methods, layers=list(layers), nf4_backend=data["nf4_backend"],
                group=_number(data["group"], "group", integer=True, positive=True))


def load_benchmark(directory):
    """Load one completed server run. Check raw trials and any per-format copies."""
    directory = Path(directory)

    def read(name):
        return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))

    try:
        run = dict(run_id=directory.name, manifest=read("manifest"), benchmark=read("benchmark"))
        _validate(run)
        for name, row in run["benchmark"].items():
            if (directory / f"{name}.json").exists() and read(name) != row:
                raise ValueError(f"{name}.json disagrees with benchmark.json")
        if (directory / "projections.json").is_file():
            run["projection_check"] = _projection_summary(run, read("projections"))
        return run
    except (KeyError, TypeError, OSError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid run {directory} ({exc})") from exc


def recommend_hardware(run, *, max_gib=None, min_tokens_s=None, max_prefill_ms=None,
                       max_kl=None, min_accuracy=None, objective="speed"):
    """Select a measured format for one workload, returning reasons for every exclusion.

    max_gib caps peak PyTorch reserved memory during forward passes only.
    Accuracy is a fraction. Limits are inclusive. No match gives selected=None.
    """
    if objective not in ("speed", "memory"):
        raise ValueError("Choose speed or memory")
    limits = dict(max_gib=max_gib, min_tokens_s=min_tokens_s, max_prefill_ms=max_prefill_ms,
                  max_kl=max_kl, min_accuracy=min_accuracy)
    for key, value in limits.items():
        if value is not None:
            _number(value, key)
    if min_accuracy is not None and min_accuracy > 1:
        raise ValueError("min_accuracy must be a fraction")
    _validate(run)
    metrics, excluded = {}, {}
    for name, row in run["benchmark"].items():
        m = dict(row, reserved_gib=row["peak_forward_reserved_bytes"] / GIB,
                 allocated_gib=row["peak_forward_allocated_bytes"] / GIB)
        metrics[name] = m
        failed = []
        for key, (field, direction, _) in RULES.items():
            limit = limits[key]
            if limit is not None and (m[field] > limit if direction == "max" else m[field] < limit):
                failed.append(key)
        if failed:
            excluded[name] = failed

    def rank(name, by):
        row = metrics[name]
        pair = (-row["decode_tokens_s"], row["reserved_gib"])
        return (*(pair if by == "speed" else pair[::-1]), row["forward_kl"], name)

    orders = {by: sorted(metrics, key=lambda name: rank(name, by)) for by in ("speed", "memory")}
    selected = next((n for n in orders[objective] if n not in excluded), None)
    return dict(run_id=run["run_id"], manifest=run["manifest"], limits=limits, objective=objective,
                selected=selected, excluded=excluded, metrics=metrics, orders=orders)
