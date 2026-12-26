"""Compare Qwen FP16, stock NF4, and two single-token CUDA MLP paths."""
import argparse
from dataclasses import asdict
import gc
import gzip
import hashlib
from importlib import resources
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from statistics import median
import time
import traceback

import torch

from quantgran import measure_throughput, qwen_nf4_decode, qwen_decode_graph
from quantgran.evaluation import _scores
from examples.gpu import MODELS, environment, find_model, load_model, save


@torch.inference_mode()
def trace(model, ids, n=64):
    """Teacher-force the same 64 cached steps so each backend sees identical prefixes."""
    output = model(input_ids=ids[:, :n], use_cache=True, logits_to_keep=1)
    logits = []
    for i in range(n, n + 64):
        output = model(input_ids=ids[:, i:i + 1], use_cache=True,
                       past_key_values=output.past_key_values)
        logits.append(output.logits[0, -1].float().cpu())
    return torch.stack(logits)


def compare_logits(candidate, reference, targets):
    if candidate.shape != reference.shape or not torch.isfinite(reference).all():
        raise ValueError("Invalid stock reference or mismatched logits")
    scores = _scores(candidate, targets, reference)
    kl = scores["kl_sum"] / scores["positions"]
    match = (candidate.argmax(-1) == reference.argmax(-1)).float().mean().item()
    return dict(positions=scores["positions"], kl_from_stock=kl, top1_agreement=match,
                accepted=kl <= 0.005 and match >= 0.95)


@torch.inference_mode()
def mlp_time(model):
    """Time a complete repeated MLP call, including any GPU idle time between launches."""
    layer = model.model.layers[5].mlp
    x = torch.ones(1, 1, model.config.hidden_size, device="cuda", dtype=torch.float16)
    for _ in range(10):
        layer(x)
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            layer(x)
        end.record()
        end.synchronize()
        samples.append(1000 * start.elapsed_time(end) / 100)
    return dict(layer=5, calls_per_trial=100, raw_us=samples, median_us=median(samples))


def timings(model, tokens, label, steps, repeats, stats=None, attention=False):
    rows = {}
    for n in (64, 512):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        previous = stats.fused_calls if stats else 0
        if attention:
            qkv, out = stats.qkv_calls, stats.output_calls
        row = measure_throughput(model, tokens[:, :n], steps=steps, repeats=repeats)
        if stats and stats.fused_calls - previous != stats.layers * steps * (repeats + 1):
            raise RuntimeError("Custom MLP did not run on every measured decode step")
        if attention and (stats.qkv_calls - qkv != stats.fused_calls - previous
                          or stats.output_calls - out != stats.fused_calls - previous):
            raise RuntimeError("Custom attention did not run on every measured decode step")
        row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        rows[str(n)] = row
        print(f"{label:16} prompt {n:3}  {row['decode_tokens_s']:.2f} tokens/s", flush=True)
    return rows


def summarize(data):
    """Pool the two stock runs to bracket the candidate timings."""
    rows = []
    for n in ("64", "512"):
        stock = [v for k in ("stock_before", "stock_after")
                 for v in data[k][n]["raw_decode_tokens_s"]]
        base = median(stock)
        fp = data["fp16"][n]["decode_tokens_s"]
        for label, experiment in data["candidates"].items():
            if not experiment.get("quality", {}).get("accepted") or "timings" not in experiment:
                continue
            trials = experiment["timings"][n]["raw_decode_tokens_s"]
            speed = median(trials)
            rows.append(dict(prompt_tokens=int(n), kernel=label, fp16_tps=fp, stock_tps=base,
                             custom_tps=speed, change_vs_stock_pct=100 * (speed / base - 1),
                             change_vs_fp16_pct=100 * (speed / fp - 1),
                             all_trials_faster_than_stock=min(trials) > max(stock)))
    return rows


def graph_trial(model, ids, n, reference, backend, steps, repeats):
    """Measure warm steady-state replay. Time cold preparation separately."""
    prompt = ids[:, :n]
    if model.config.model_type in ("qwen3", "qwen3_5_text"):
        with torch.inference_mode():
            expected = model(input_ids=prompt, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with qwen_decode_graph(model, prompt, max_steps=max(64, steps), backend=backend) as decoder:
        torch.cuda.synchronize()
        result = dict(setup_ms=1000 * (time.perf_counter() - start),
                      captured_calls=getattr(decoder, "capture_counts", (0, 0, 0)))
        if backend in ("delta", "delta_norm") or (model.config.model_type == "qwen3" and backend == "attention"):
            result["delta_calls"], result["norm_calls"] = decoder.extra_counts
            result["probe_relative_l2"] = decoder.stats.max_relative_error
        first = decoder.token.clone()
        logits = []
        for i in range(n, n + 64):
            decoder.step(ids[:, i:i + 1])
            logits.append(decoder.logits[0].float().cpu())
        result["quality"] = compare_logits(torch.stack(logits), reference, ids[0, n + 1:n + 65].cpu())
        if model.config.model_type in ("qwen3", "qwen3_5_text"):
            result["quality"]["prefill_top1"] = torch.equal(first, expected)
            result["quality"]["accepted"] &= result["quality"]["prefill_top1"]
            # A stale recurrent state can pass a single trace but break subsequent requests.
            decoder.prefill(prompt)
            decoder.step(ids[:, n:n + 1])
            reset_ok = torch.allclose(decoder.logits[0].float().cpu(), logits[0], atol=1e-5, rtol=1e-4)
            result["quality"]["reset_ok"] = reset_ok
            result["quality"]["accepted"] &= reset_ok
        if not result["quality"]["accepted"]:
            return result
        prefill, decode = [], []
        for trial in range(repeats + 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            decoder.prefill(prompt)
            torch.cuda.synchronize()
            mid = time.perf_counter()
            for _ in range(steps):
                decoder.step()
            torch.cuda.synchronize()
            end = time.perf_counter()
            if not torch.isfinite(decoder.logits).all() or decoder.position.item() != n + steps:
                raise RuntimeError("Nonfinite logits or incorrect position during replay")
            if trial:
                prefill.append(1000 * (mid - start))
                decode.append(steps / (end - mid))
        result.update(raw_decode_tokens_s=decode, decode_tokens_s=median(decode),
                      raw_prefill_ms=prefill, prefill_ms=median(prefill), decode_steps=steps,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
        return result


def graph_trials(data, model, tokens, references, paths, steps, repeats):
    for label, backend in paths:
        rows = data.setdefault("graphs", {})[label] = {}
        for n in (64, 512):
            try:
                row = graph_trial(model, tokens, n, references[n], backend, steps, repeats)
                rows[str(n)] = row
                print(f"{label:20} L={n}  {row.get('decode_tokens_s', 'rejected')} tokens/s",
                      row["quality"], flush=True)
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError, LookupError) as exc:
                rows[str(n)] = dict(error=str(exc))
                traceback.print_exc()


def compare_paths(data):
    """Separate faster execution from changes to the actual NF4 kernels."""
    comparisons = []
    for n in ("64", "512"):
        rates = {"fp16": data["fp16"][n]["decode_tokens_s"],
                 "stock": median([v for k in ("stock_before", "stock_after")
                                  for v in data[k][n]["raw_decode_tokens_s"]])}
        for key, candidate in data["candidates"].items():
            if candidate.get("quality", {}).get("accepted") and "timings" in candidate:
                rates[key] = median(candidate["timings"][n]["raw_decode_tokens_s"])
        for key, runs in data.get("graphs", {}).items():
            row = runs.get(n, {})
            if row.get("quality", {}).get("accepted") and "raw_decode_tokens_s" in row:
                rates[key] = median(row["raw_decode_tokens_s"])
        for key in ("mlp_attention", "fp16_graph", "stock_graph", "mlp_graph", "attention_graph"):
            if key not in rates:
                continue
            changes = {base: 100 * (rates[key] / rates[base] - 1)
                       for base in ("gate_up_down", "stock", "fp16", "stock_graph", "fp16_graph")
                       if base in rates and base != key}
            if data.get("model") in ("qwen35-4b", "qwen3-14b") and "mlp_attention" in rates and key.endswith("_graph"):
                changes["mlp_attention"] = 100 * (rates[key] / rates["mlp_attention"] - 1)
            comparisons.append(dict(prompt_tokens=int(n), path=key, tokens_s=rates[key],
                                    change_pct=changes))
    return comparisons


def run(corpus, steps, repeats, optimize=False, qwen35=None, qwen14=None):
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (7, 5):
        raise RuntimeError("Use an NVIDIA CUDA GPU with compute capability 7.5 or newer")
    path = qwen14 or qwen35 or find_model("qwen")
    if not path or (not qwen35 and not qwen14 and path.name != MODELS["qwen"][1]):
        raise ValueError("Missing pinned Qwen snapshot")
    if qwen14:
        from transformers import AutoConfig
        from quantgran.cuda_nf4 import _layout
        from types import SimpleNamespace
        cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if _layout(SimpleNamespace(config=cfg, training=False))[1] != "14":
            raise ValueError("Expected Qwen3-14B")
        if torch.cuda.mem_get_info()[0] < 31 * 2**30:
            raise RuntimeError("Insufficient free memory for the 14B FP16 baseline plus workspace")
        optimize = True
    if corpus is None:
        from examples.validate import PROBES
        text = "\n\n".join(PROBES.values()) * 8
    else:
        text = gzip.decompress(corpus.read_bytes()).decode("utf-8")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    size = 577 if optimize or qwen35 else 512
    ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)[:size]
    if len(ids) != size:
        raise ValueError(f"Provide at least {size} test tokens")
    tokens = torch.tensor([ids], dtype=torch.long, device="cuda")
    source = resources.files("quantgran").joinpath("qwen_nf4.cu").read_bytes()
    if qwen14:
        source += b"\n" + resources.files("quantgran").joinpath("qwen14.cu").read_bytes()
    try:
        compiler = version("nvidia-cuda-nvrtc-cu12")
    except PackageNotFoundError:
        compiler = None
    label = "qwen3-14b" if qwen14 else ("qwen35-4b" if qwen35 else "qwen")
    data = dict(model=label, snapshot=path.name, environment=environment(torch),
                nvrtc=compiler,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                cuda_source_sha256=hashlib.sha256(source).hexdigest(), candidates={})
    print(f"Loading {label} FP16 with {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB free", flush=True)
    model = load_model(path, "cuda")
    data["fp16"] = timings(model, tokens, "fp16", steps, repeats)
    data["fp16_mlp"] = mlp_time(model)
    if optimize:
        graph_trials(data, model, tokens, {n: trace(model, tokens, n) for n in (64, 512)},
                     [("fp16_graph", "stock")], steps, repeats)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Loading {label} NF4 with {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB free", flush=True)
    model = load_model(path, "cuda", nf4=True)
    if any(t.device != tokens.device for t in model.parameters()):
        raise RuntimeError("NF4 model must fit entirely on the current GPU")
    reference = trace(model, tokens)
    data["stock_before"] = timings(model, tokens, "stock_before", steps, repeats)
    data["stock_mlp"] = mlp_time(model)
    variants = [("gate_up_down", True), ("mlp_attention", True)] if optimize or qwen35 else [
        ("gate_up", False), ("gate_up_down", True)]
    if optimize or qwen35:
        references = {64: reference, 512: trace(model, tokens, 512)}
    for label, custom_down in variants:
        result = data["candidates"][label] = {}
        attention = label == "mlp_attention"
        try:
            with qwen_nf4_decode(model, custom_down=custom_down, custom_attention=attention) as stats:
                logits = trace(model, tokens)
                quality = compare_logits(logits, reference, tokens[0, 65:129].cpu())
                result["quality"] = quality
                if optimize or qwen35:
                    long_check = compare_logits(trace(model, tokens, 512), references[512],
                                                tokens[0, 513:577].cpu())
                    result["quality_512"] = long_check
                    quality["accepted"] = quality["accepted"] and long_check["accepted"]
                print(label, quality, flush=True)
                if quality["accepted"]:
                    result["timings"] = timings(model, tokens, label, steps, repeats, stats, attention)
                    result["mlp"] = mlp_time(model)
                result["stats"] = asdict(stats)
        except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
            result["error"] = str(exc)
            traceback.print_exc()
    if optimize:
        graph_trials(data, model, tokens, references,
                     [("stock_graph", "stock"), ("mlp_graph", "mlp"), ("attention_graph", "attention")],
                     steps, repeats)
    data["stock_after"] = timings(model, tokens, "stock_after", steps, repeats)
    data["comparison"] = summarize(data)
    if optimize:
        data["optimization"] = compare_paths(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, nargs="?", help="Optional gzipped text. Defaults to built-in sample text.")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--qwen35", type=Path, help="Complete local Qwen3.5-4B snapshot")
    family.add_argument("--qwen14", type=Path, help="Local Qwen3-14B snapshot, includes graph replay")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--optimize", action="store_true", help="Compare attention fusion and CUDA graphs")
    parser.add_argument("--output", type=Path, default=Path("results/kernel.json"))
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1 or args.output.exists():
        parser.error("Use positive steps and repeats and a fresh output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.qwen35 and not args.qwen35.is_dir():
        parser.error("Supply a local Qwen3.5-4B directory")
    if args.qwen14:
        if not args.qwen14.is_dir():
            parser.error("Supply a local Qwen3-14B directory")
        args.optimize = True
    data = run(args.corpus, args.steps, args.repeats, args.optimize, args.qwen35, args.qwen14)
    save(args.output, data)
    for row in data["comparison"]:
        print(f"{row['kernel']} L={row['prompt_tokens']}  vs stock {row['change_vs_stock_pct']:+.1f}%"
              f"  vs FP16 {row['change_vs_fp16_pct']:+.1f}%")
    for row in data.get("optimization", []):
        print(f"{row['path']} L={row['prompt_tokens']}  {row['tokens_s']:.2f} tokens/s",
              " ".join(f"vs {k} {v:+.1f}%" for k, v in row["change_pct"].items()))
    if len(data["comparison"]) != 4 or (args.optimize and len(data["optimization"]) != 10):
        raise SystemExit(f"Some candidates failed validation. Check {args.output} for details.")


if __name__ == "__main__":
    main()
