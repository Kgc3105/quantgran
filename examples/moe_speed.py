"""Compare the 0.8 grouped decoder with prompt kernels, attention caching and graph replay."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
from importlib.resources import files
import json
from pathlib import Path
from statistics import median
import time

import torch

from examples.gpu import environment, save
from quantgran import __version__, inference_options, inference_session, load_mixed, moe_decode
from quantgran.evaluation import _scores
from quantgran.inference import _Eager, _open

PATHS = ("grouped08", "moe", "moe_cached", "moe_graph")


@torch.inference_mode()
def mixed_prompts():
    """Exercise both supported widths and all four projection formats."""
    from examples.moe_kernels import Block
    from quantgran._moe import EXPERT_KEYS
    from quantgran.cuda_nf4 import _check_close
    from quantgran.mixed import _MixedLinear, _pack

    errors = {}
    torch.manual_seed(909)
    device = torch.device("cuda", 0)
    for mid in (512, 768):
        block = Block(mid, device)
        for i in range(block.experts.num_experts):
            expert = getattr(block.experts, str(i))
            for j, key in enumerate(EXPERT_KEYS):
                n, k = (2048, mid) if key == "down_proj" else (mid, 2048)
                layer = torch.nn.Linear(k, n, bias=False, dtype=torch.float16, device=device)
                fmt = ("nf4", "uniform", "int8", "original")[(i+j) % 4]
                if fmt != "original":
                    codes, scales = _pack(layer.weight, fmt)
                    layer = _MixedLinear(layer, fmt, codes, scales, torch.float16)
                setattr(expert, key, layer)
        block.eval()
        x = torch.randn(65, 2048, device=device, dtype=torch.float16)
        ids = torch.randn(65, 16, device=device).topk(8).indices
        weights = torch.randn(65, 8, device=device).softmax(-1).half()
        expected = block.experts(x, ids, weights)
        with moe_decode(block, prefill=True) as stats:
            errors[str(mid)] = _check_close(block.experts(x, ids, weights), expected)
            if stats.prefill_calls != 1 or stats.fallback_calls:
                raise RuntimeError("Expected a single prompt dispatch")
    return errors


def session_check(model, prompt):
    """Exercise public selection, cache reset and streaming separately from the timed trials."""
    print("Checking automatic selection and token streaming", flush=True)
    with inference_session(model, prompt, new_tokens=5, repeats=1) as session:
        expected = session.generate(prompt)
        session.generate(prompt.flip(1))
        actual = torch.cat(list(session.stream(prompt)), dim=1)
        if not torch.equal(expected, actual):
            raise RuntimeError("Streaming disagrees with generation after a prompt change")
        print("Automatic selection", session.backend, flush=True)
        return dict(backend=session.backend, measurements=session.measurements,
                    prompt_tokens=prompt.size(1), new_tokens=5, stream_match=True)


def kernel_hash():
    return hashlib.sha256(b"\n".join(files("quantgran").joinpath(name).read_bytes()
                           for name in ("qwen_nf4.cu", "moe.cu", "moe_prefill.cu"))).hexdigest()


@contextmanager
def _decoder(model, prompt, steps, name):
    if name == "grouped08":
        with moe_decode(model) as stats:
            decoder = _Eager(model)
            decoder.stats = stats
            yield decoder
    else:
        with _open(model, prompt, steps + 1, name) as decoder:
            yield decoder


def _forced(decoder, prompt, continuation):
    first = decoder.prefill(prompt).clone()
    logits = []
    for token in continuation[:, :-1].split(1, 1):
        decoder.step(token)
        logits.append(decoder.logits[0].detach().to("cpu", copy=True))
    return first.item(), torch.stack(logits)


def _measure(decoder, prompt, continuation, repeats, reference):
    device = prompt.device
    steps = continuation.size(1) - 1
    first, logits = _forced(decoder, prompt, continuation)
    expected, targets = reference[1], continuation[0, 1:].cpu()
    scores = _scores(logits, targets, expected)
    match = (expected.argmax(-1) == logits.argmax(-1)).sum().item() / steps
    kl = scores["kl_sum"] / steps
    quality = dict(prefill_match=first == reference[0], top1_agreement=match, kl=kl,
                   correct=scores["correct"], positions=steps, mean_nll=scores["nll_sum"]/steps)
    quality["accepted"] = quality["prefill_match"] and kl <= .005 and match >= .95
    prefill, decode, requests = [], [], []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    for trial in range(repeats + 1):
        start = time.perf_counter()
        decoder.prefill(prompt)
        torch.cuda.synchronize(device)
        mid = time.perf_counter()
        for _ in range(steps):
            decoder.step()
        torch.cuda.synchronize(device)
        end = time.perf_counter()
        if not torch.isfinite(decoder.logits).all():
            raise ValueError("Nonfinite greedy logits")
        if trial:
            prefill.append((mid - start) * 1000)
            decode.append(steps / (end - mid))
            requests.append((end - start) * 1000)
        torch.cuda.synchronize(device)
    return dict(quality=quality, raw_prefill_ms=prefill, raw_decode_tokens_s=decode,
                raw_request_ms=requests, prefill_ms=median(prefill), decode_tokens_s=median(decode),
                request_ms=median(requests), peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device), dispatch=asdict(decoder.stats))


def _candidate(model, prompt, continuation, repeats, name, reference):
    steps = continuation.size(1) - 1
    torch.cuda.synchronize(prompt.device)
    start = time.perf_counter()
    with _decoder(model, prompt, steps, name) as decoder:
        torch.cuda.synchronize(prompt.device)
        setup = time.perf_counter() - start
        before = asdict(decoder.stats)
        row = _measure(decoder, prompt, continuation, repeats, reference)
        row["setup_seconds"] = setup
        row["setup_dispatch"] = before
        stats = row["dispatch"]
        prefill_calls = stats["layers"] * (2 + repeats)
        expected = (0, prefill_calls) if name == "grouped08" else (prefill_calls, 0)
        actual = tuple(stats[k] - before[k] for k in ("prefill_calls", "fallback_calls"))
        if (expected != actual or stats["grouped_calls"] - before["grouped_calls"]
                != (0 if name == "moe_graph" else steps * prefill_calls)):
            raise RuntimeError(f"Unexpected dispatch for {name}: {stats}")
        return row


@torch.inference_mode()
def run(model, samples, steps=16, repeats=3):
    results = []
    for ids in samples:
        prompt = ids[:, :-steps-1]
        continuation = ids[:, -steps-1:]
        available = inference_options(model, prompt, new_tokens=steps + 1)["candidates"]
        print("Prompt", prompt.size(1), "eligible", available, flush=True)
        reference = _forced(_Eager(model), prompt, continuation)
        row = dict(prompt_tokens=prompt.size(1), methods={})
        for name in PATHS:
            if name != "grouped08" and name not in available:
                row["methods"][name] = dict(error="Ineligible configuration")
                continue
            try:
                candidate = _candidate(model, prompt, continuation, repeats, name, reference)
            except (ValueError, RuntimeError, OSError, AttributeError, TypeError, ImportError) as exc:
                if name == "grouped08":
                    raise
                row["methods"][name] = dict(error=str(exc)[:500])
                print(name, "failed", str(exc)[:500], flush=True)
                continue
            row["methods"][name] = candidate
            print(f"{name:12} {candidate['prefill_ms']:.2f} ms prefill   "
                  f"{candidate['decode_tokens_s']:.2f} tok/s   {candidate['request_ms']:.2f} ms request   "
                  f"{candidate['peak_allocated_bytes']/2**30:.3f} GiB   "
                  f"KL {candidate['quality']['kl']:.6f}   top1 {candidate['quality']['top1_agreement']:.3f}   "
                  f"accepted {candidate['quality']['accepted']}", flush=True)
        valid = [k for k, x in row["methods"].items() if x.get("quality", {}).get("accepted")]
        row["fastest_accepted"] = min(valid, key=lambda k: row["methods"][k]["request_ms"], default=None)
        results.append(row)
    return results


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability(0) < (7, 5):
        parser.error("Requires an NVIDIA GPU with compute capability 7.5 or higher")
    torch.cuda.set_device(0)
    env = environment(torch)
    if env["free_bytes"] < 22 << 30:
        parser.error("Allow 22 GiB free for this comparison")
    meta = json.loads((args.packed / "quantgran.json").read_bytes())
    info = meta["plan"]
    if (info["model_type"] != "qwen3_moe" or info["moe"]["routed_layers"] != 48
            or info["moe"]["experts_per_layer"] != 128):
        parser.error("Expected a packed Qwen3-30B-A3B export")
    text = (Path(__file__).resolve().parents[1] / "benchmarks" / "moe-input.txt").read_text(encoding="utf8")
    tokenizer = AutoTokenizer.from_pretrained(args.packed, local_files_only=True, trust_remote_code=False)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if ids.size(1) < 610:
        parser.error("Need at least 610 prompt tokens")
    samples = [ids[:, :81].cuda(), ids[:, 81:610].cuda()]
    errors = mixed_prompts()
    print("Mixed prompt checks", errors, flush=True)
    torch.cuda.empty_cache()
    print("Loading the existing export", info["counts"], flush=True)
    model = load_mixed(args.packed, device="cuda:0", compute_dtype=torch.float16)
    data = dict(version=__version__, environment=env, packed_version=meta["version"],
                payload_bytes=info["payload_bytes"], counts=info["counts"],
                text_sha256=hashlib.sha256(text.encode()).hexdigest(), kernel_sha256=kernel_hash(),
                steps=16, repeats=3, mixed_prompt_relative_l2=errors, rows=run(model, samples),
                session=session_check(model, samples[0][:, :64]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, data)


if __name__ == "__main__":
    main()
